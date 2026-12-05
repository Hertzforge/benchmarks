"""Run a MIMO TWR job list: every job (problem, record kind, reference kind, law, guard) through a runner, then the
scorer.

    python twr/batch.py --problems <problems folder> --out <runs folder> --name <batch> --runner <mtwr_run> \
        --cases <case folder> [--jobs <jobs.json>] [--workers N] [--nice 10] [--only frame-6x6_s00,...] \
        [--laws matrix] [--kinds stationary] [--refs own] [--min-free-gb 50] [--min-free-make-gb 120] \
        [--job-timeout 7200] \
        [--big-systems 24x12] [--big-at-once 2] [--cpu-share 0.5] [--cpu-poll 5] \
        [--random <Random problems folder> [--resident 2] [--gen-kinds ...] [--gen-refs ...] [--held-back]]

--runner is the shipped runner (`mtwr_run`) or the Python loop (`twr/pyloop/run_case.py`, run with this
interpreter); the two read the same case and write the same run format. --workers: processes at once, by default
half of the machine's cores (`sysctl -n hw.ncpu`), and at most 9 (this machine's cap for a batch). Every process the
batch starts (runner, scorer, problem maker) is started under `nice -n <--nice>` (10 by default) with RAYON_NUM_THREADS,
OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, VECLIB_MAXIMUM_THREADS and NUMBA_NUM_THREADS set to 1, so each
uses one core. Before a process starts, the machine's CPU use is read (`ps -A -o %cpu`, summed over every process, in
cores); while it is over --cpu-share of the cores (half by default), nothing starts, and it is read again every
--cpu-poll seconds. Jobs on a --big-systems system (24x12 by default) are spread through the list and at most
--big-at-once of them run at once. The order and the limits change no number a run gives (each run is one process on
its own case).

With --random, the batch makes its problems as it goes, one structure at a time, from the Random suite's problems
in that folder (twr/make_twr_problem.py, every --gen-kinds and --gen-refs reference, all by default), into --problems,
which is then a work folder: a structure is made, its cases are written into --cases, its jobs run, and its folder is
deleted when its jobs are done. A member (twr_model.member_of) is made before the structures that take their scale
from it, and kept until they are made, even when it has no jobs of its own. At most --resident structures with jobs
left are on disk at once (2 by default); while the jobs on disk are fewer than the workers, the next structure is made.
The structures are made with the frames interleaved: a --big-systems structure only while the big-system jobs still
to start are fewer than --big-at-once, enough to keep that cap busy, and otherwise the next structure of another
frame, so the other workers are kept busy while big-system jobs remain. The jobs still to start are those on disk and
those of the structures waiting on a member being made or made (a member counts for its dependents' jobs), and a
structure whose member is made is made next.
No structure is made while the free disk is under --min-free-make-gb (--min-free-gb when not given): the runs of the
structures already made go on, and the batch then ends. A structure whose jobs are all scored is not made again
unless a structure still to run takes its scale from it; a structure folder left by an earlier start that did not end
is removed at the start (and made again if it is needed), so a batch is continued by starting it again. After every
task the batch writes <out>/<batch>/progress.json: the runs scored, failed, skipped, running and left, the same by
frame, the free disk, the measured rate of this start and the time it puts the end at.

--cases: the set's case folder (twr/record_jobs.py writes it; each case is <cases>/<case_id>.json). --jobs: the job
list (its entries carry their case_id); without it the matrix of twr/plan.py at the runs of record's guard, its
cases written into --cases by twr/make_cases.py first.

A job's run folder is <out>/<batch>/<problem>/<case_id>/: the runner writes run.json (and timing.json) there with
`<runner> <case> --root <problems> --out <run folder>`; the batch adds batch.json (the suite's code hash, the runner's
SHA-256, the case's SHA-256, the runner's exit status, times, the run's own processor seconds and largest resident
set, read from os.wait4) and the scorer's card.json, which holds the code hash too. A job whose run folder already
holds card.json is skipped (a batch can be continued). Before a job starts, the free disk under --out and on / is read
(the smaller); under --min-free-gb the batch starts no more jobs and the rest are skipped.

The log (<out>/<batch>/batch.log) says which job ran, failed or was skipped and why; it gives no outcome of a run and
no count of outcomes (the cards hold them). Its last line is `BATCH END <batch>: N done, F failed, S skipped`.
A job is done when the runner wrote its run folder (exit status 0 or 1) and the scorer wrote a card; failed when the
runner refused the case (2), wrote nothing, timed out, or the scorer failed.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_cases  # noqa: E402
import make_twr_problem as mk  # noqa: E402
import plan  # noqa: E402
import twr_model as tm  # noqa: E402

MAX_WORKERS = 9                      # the cap for a batch of benchmark runs on this machine
DEFAULT_NICE = 10
BIG_SYSTEMS = ('24x12',)
BIG_AT_ONCE = 2
THREAD_VARS = ('RAYON_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
               'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS')
CPU_SHARE = 0.5                      # no process starts while the machine's CPU use is over this share of its cores
CPU_POLL_S = 5.0
RESIDENT = 2
MAKER = os.path.join(HERE, 'make_twr_problem.py')
SCORER = os.path.join(HERE, 'twr_scorer.py')


def cores():
    """The machine's cores: `sysctl -n hw.ncpu` (os.cpu_count() where sysctl does not answer)."""
    try:
        return int(subprocess.run(['sysctl', '-n', 'hw.ncpu'], capture_output=True, text=True, check=True).stdout)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return os.cpu_count() or 1


def default_workers(n_cores=None):
    """Half of the cores, at least 1 and at most MAX_WORKERS."""
    return max(1, min(MAX_WORKERS, (cores() if n_cores is None else n_cores) // 2))


def run_env(base=None):
    """The environment every process of the batch starts with: the given one (this process's when None) with every
    THREAD_VARS entry set to 1."""
    env = dict(os.environ if base is None else base)
    env.update({k: '1' for k in THREAD_VARS})
    return env


def machine_cpu_cores():
    """The machine's CPU use now, in cores: `ps -A -o %cpu` summed over every process, over 100."""
    out = subprocess.run(['ps', '-A', '-o', '%cpu='], capture_output=True, text=True).stdout
    total = 0.0
    for t in out.split():
        try:
            total += float(t.replace(',', '.'))
        except ValueError:
            pass
    return total / 100


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def code_hash():
    """One SHA-256 over the suite's code: every .py of twr/ and twr/pyloop/ (not the tests), reference_model.py,
    shock/shock_model.py (the scorer's SRS) and sine/pyloop/fitted.py (the linear tier's step), by name and bytes."""
    h = hashlib.sha256()
    files = (sorted(f for f in os.listdir(HERE) if f.endswith('.py'))
             + sorted('pyloop/' + f for f in os.listdir(os.path.join(HERE, 'pyloop')) if f.endswith('.py'))
             + ['../reference_model.py', '../shock/shock_model.py', '../sine/pyloop/fitted.py'])
    for f in files:
        p = os.path.normpath(os.path.join(HERE, f))
        h.update(f.encode() + b'\0' + open(p, 'rb').read() + b'\0')
    return h.hexdigest()


def free_gb(path):
    """Free disk under `path` and on /, the smaller, GB."""
    return min(shutil.disk_usage(path).free, shutil.disk_usage('/').free) / 1e9


def system_of(problem):
    """The system (controls x drives) of a problem id: frame-24x12-realistic_s03 -> 24x12."""
    return problem.split('-')[1].split('_')[0]


def interleave(jobs, big):
    """The jobs with those for which big(job) is true spread evenly among the others, each group in its own order."""
    b = [j for j in jobs if big(j)]
    o = [j for j in jobs if not big(j)]
    if not b or not o:
        return list(jobs)
    out, k = [], 0
    for i, j in enumerate(o):
        while k < len(b) and (k + 0.5) * len(o) / len(b) <= i:
            out.append(b[k]); k += 1
        out.append(j)
    return out + b[k:]


def run_measured(cmd, timeout, env=None):
    """Run cmd in `env` (run_env() when None); return (exit status or None if it timed out, stderr, the process's own
    user and system seconds and its largest resident set in bytes, from os.wait4). The reading changes nothing the run
    gives."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         env=run_env() if env is None else env)
    got = {}
    readers = [threading.Thread(target=lambda k=k, f=f: got.__setitem__(k, f.read())) for k, f in (('out', p.stdout),
                                                                                                      ('err', p.stderr))]
    for t in readers:
        t.start()
    deadline, timed_out = time.time() + timeout, False
    while True:
        pid, status, ru = os.wait4(p.pid, os.WNOHANG)
        if pid:
            break
        if time.time() > deadline:
            p.kill()
            pid, status, ru = os.wait4(p.pid, 0)
            timed_out = True
            break
        time.sleep(0.05)
    for t in readers:
        t.join()
    p.returncode = os.waitstatus_to_exitcode(status)
    use = dict(user_s=round(ru.ru_utime, 3), sys_s=round(ru.ru_stime, 3),
               max_rss_bytes=int(ru.ru_maxrss) * (1 if sys.platform == 'darwin' else 1024))
    if timed_out:
        return None, f'timed out after {timeout:g} s', use
    return p.returncode, got.get('err', ''), use


def runner_cmd(runner, nice=DEFAULT_NICE):
    cmd = [sys.executable, runner] if runner.endswith('.py') else [runner]
    return (['nice', '-n', str(int(nice))] + cmd) if nice else cmd


class Batch:
    def __init__(self, a):
        self.a = a
        self.root = os.path.join(a.out, a.name)
        os.makedirs(self.root, exist_ok=True)
        self.log_fh = open(os.path.join(self.root, 'batch.log'), 'a', buffering=1)
        self.lock = threading.Lock()
        self.stop = None
        self.code = code_hash()
        self.runner_sha = sha256(a.runner)
        self.counts = dict(done=0, failed=0, skipped=0)
        self.big = set(a.big_systems.split(',')) if a.big_systems else set()
        self.big_running = 0
        self.most_big_at_once = 0
        self.n_cores = cores()
        self.cpu_now = machine_cpu_cores
        self.gate_lock = threading.Lock()
        self.cpu_waits = 0
        self.problem_bytes_peak = 0
        self.make_stop = None

    def cpu_gate(self):
        """Return once the machine's CPU use is at most --cpu-share of the cores (one caller reads it at a time)."""
        limit = self.a.cpu_share * self.n_cores
        with self.gate_lock:
            waited = False
            while True:
                busy = self.cpu_now()
                if busy <= limit:
                    break
                if not waited:
                    waited = True
                    with self.lock:
                        self.cpu_waits += 1
                    self.log(f'waiting: machine CPU use {busy:.2f} cores, over {limit:g}')
                time.sleep(self.a.cpu_poll)
            if waited:
                self.log(f'starting again: machine CPU use {busy:.2f} cores')

    def log(self, line):
        with self.lock:
            self.log_fh.write(f"{time.strftime('%H:%M:%S')} {line}\n")

    def count(self, k):
        with self.lock:
            self.counts[k] += 1

    def job(self, j):
        a = self.a
        cid = j['case_id']
        rd = os.path.join(self.root, j['problem'], cid)
        if os.path.exists(os.path.join(rd, 'card.json')):
            self.count('skipped'); self.log(f'skipped {cid}: already scored')
            return 'skipped'
        with self.lock:
            if self.stop is None:
                g = free_gb(self.root)
                if g < a.min_free_gb:
                    self.stop = f'free disk {g:.1f} GB under {a.min_free_gb:g} GB'
                    self.log_fh.write(f"{time.strftime('%H:%M:%S')} BATCH STOP {a.name}: {self.stop}; no more jobs start\n")
            stopped = self.stop
        if stopped:
            self.count('skipped'); self.log(f'skipped {cid}: {stopped}')
            return 'skipped'
        case = case_path(a, j)
        if not os.path.exists(case):
            self.count('failed'); self.log(f'failed {cid}: no case file in the set')
            return 'failed'
        if os.path.isdir(rd):
            shutil.rmtree(rd)                         # a run folder without a card is a run that did not finish
        os.makedirs(os.path.dirname(rd), exist_ok=True)
        self.cpu_gate()
        t0 = time.time()
        code, err, use = run_measured(runner_cmd(a.runner, a.nice) + [case, '--root', a.problems, '--out', rd],
                                      a.job_timeout)
        err = err[-2000:]
        t_run = time.time() - t0
        info = dict(schema='hertzforge-benchmark-twr-batch-job/0.1-draft', batch=a.name, case_id=cid,
                    case_file=os.path.basename(case), case_sha256=sha256(case),
                    code_sha256=self.code, runner_sha256=self.runner_sha, runner_exit=code, run_s=round(t_run, 3), **use,
                    started=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(t0)))
        if code not in (0, 1) or not os.path.exists(os.path.join(rd, 'run.json')):
            os.makedirs(rd, exist_ok=True)
            info['failed'] = err.strip().splitlines()[-1] if err and err.strip() else f'runner exit {code}, no run.json'
            json.dump(info, open(os.path.join(rd, 'batch.json'), 'w'), indent=1)
            self.count('failed'); self.log(f"failed {cid}: the runner: {info['failed']}")
            return 'failed'
        json.dump(info, open(os.path.join(rd, 'batch.json'), 'w'), indent=1)
        t1 = time.time()
        q = subprocess.run(runner_cmd(SCORER, a.nice) + [rd, '--root', a.problems, '--out', os.path.join(rd, 'card.tmp')],
                           capture_output=True, text=True, env=run_env())
        info['score_s'] = round(time.time() - t1, 3)
        if q.returncode != 0 or not os.path.exists(os.path.join(rd, 'card.tmp')):
            info['failed'] = 'scorer: ' + (q.stderr.strip().splitlines()[-1] if q.stderr.strip() else f'exit {q.returncode}')
            json.dump(info, open(os.path.join(rd, 'batch.json'), 'w'), indent=1)
            self.count('failed'); self.log(f"failed {cid}: {info['failed']}")
            return 'failed'
        json.dump(info, open(os.path.join(rd, 'batch.json'), 'w'), indent=1)
        card = json.load(open(os.path.join(rd, 'card.tmp')))
        card['batch'] = dict(name=a.name, code_sha256=self.code, runner_sha256=self.runner_sha, runner_exit=code)
        json.dump(card, open(os.path.join(rd, 'card.json'), 'w'), indent=1, default=float)
        os.remove(os.path.join(rd, 'card.tmp'))
        self.count('done'); self.log(f'ran {cid} in {t_run:.1f} s')
        return 'done'

    def is_big(self, j):
        return system_of(j['problem']) in self.big

    def worker(self, queue, cond):
        """Take the first job in the queue that may start (a big system's only while fewer than big_at_once run)."""
        while True:
            with cond:
                while True:
                    if not queue:
                        return
                    k = next((i for i, j in enumerate(queue)
                              if not self.is_big(j) or self.big_running < self.a.big_at_once), None)
                    if k is not None:
                        break
                    cond.wait()
                j = queue.pop(k)
                big = self.is_big(j)
                if big:
                    self.big_running += 1
                    self.most_big_at_once = max(self.most_big_at_once, self.big_running)
            try:
                self.job(j)
            finally:
                if big:
                    with cond:
                        self.big_running -= 1
                        cond.notify_all()

    # ------------------------------------------------------------------ making the problems as the batch goes (--random)
    def problem_bytes(self):
        n = 0
        for d, _, fs in os.walk(self.a.problems):
            n += sum(os.path.getsize(os.path.join(d, f)) for f in fs)
        return n

    def generate(self, s):
        """Make structure s's problem and write the cases of its jobs still to run. Returns True when it was made."""
        a = self.a
        with self.lock:
            g = free_gb(a.problems)
            if self.stop is None and g < a.min_free_gb:
                self.stop = f'free disk {g:.1f} GB under {a.min_free_gb:g} GB'
                self.log_fh.write(f"{time.strftime('%H:%M:%S')} BATCH STOP {a.name}: {self.stop}; no more jobs start\n")
            if self.make_stop is None and self.stop is None:
                if g < a.min_free_make_gb:
                    self.make_stop = f'free disk {g:.1f} GB under {a.min_free_make_gb:g} GB'
                    self.log_fh.write(f"{time.strftime('%H:%M:%S')} MAKING STOP {a.name}: {self.make_stop}; no more "
                                      f"structures are made\n")
            if self.stop or self.make_stop:
                return False
        self.cpu_gate()
        t0 = time.time()
        cmd = runner_cmd(MAKER, a.nice) + ['--random', a.random, '--out', a.problems, '--structures', s,
                                           '--kinds', a.gen_kinds, '--refs', a.gen_refs,
                                           '--log', os.path.join(self.root, 'generate.log')]
        code, err, _ = run_measured(cmd + (['--held-back'] if a.held_back else []), a.job_timeout)
        if code != 0 or not os.path.exists(os.path.join(a.problems, s, 'problem.json')):
            why = err.strip().splitlines()[-1] if err and err.strip() else f'exit {code}'
            self.log(f'failed to make {s}: {why} (see generate.log)')
            return False
        b = self.problem_bytes()
        with self.lock:
            self.problem_bytes_peak = max(self.problem_bytes_peak, b)
        self.log(f'made {s} in {time.time() - t0:.1f} s; problems on disk {b / 1e9:.3f} GB')
        for j in list(self.unstarted[s]):
            try:
                case = make_cases.make_case(a.problems, j['problem'], j['kind'], j['ref'], j['law'], j['guard'],
                                            j.get('params'), j.get('tag'))
                if case['case_id'] != j['case_id']:
                    raise tm.Refused(f'the case is {case["case_id"]}')
                make_cases.write(case, a.cases)
            except (tm.Refused, OSError, KeyError) as ex:
                with self.lock:
                    self.unstarted[s].remove(j)
                self.count('failed'); self.log(f"failed {j['case_id']}: no case: {ex}")
        return True

    def residents(self):
        """Structures on disk (or being made) that still have jobs to start or running."""
        return sum(1 for s in self.order_s if self.state[s] in ('making', 'made')
                   and (self.unstarted[s] or self.running[s]))

    def next_to_make(self):
        """The next structure to make, the frames interleaved: a big system's structure only while the big-system jobs
        still to start are fewer than --big-at-once (enough to keep the big systems' cap busy, and no more), else the
        first other structure in the order. The jobs still to start are those on disk and those of the structures
        waiting on a member that is being made or is made: a member counts for its dependents' frame and their jobs.
        A structure whose member is not yet made waits for it; one whose member is made comes first (its jobs are
        already counted, and its member's folder is deleted once it is made)."""
        big_left = sum(self.promised(s) for s in self.order_s
                       if self.state[s] in ('making', 'made') and system_of(s) in self.big)
        want_big = big_left < self.a.big_at_once
        first = None
        for s in self.order_s:
            if self.state[s] == 'waiting' and self.needed[s]:
                m = tm.member_of(s)
                if m in self.state and self.state[m] in ('waiting', 'making'):
                    continue                       # its member first (it comes earlier in the order)
                if m in self.state and self.state[m] == 'made':
                    return s                       # its member is made: its jobs are counted already
                if (system_of(s) in self.big) == want_big:
                    return s
                if first is None and want_big:
                    first = s                      # no big system's structure may be made: the first other one
        return first

    def promised(self, s):
        """The jobs still to start that structure s (being made or made) stands for: its own, and those of the
        structures waiting on it as their member."""
        return len(self.unstarted[s]) + sum(len(self.unstarted[d]) for d in self.dependents[s]
                                            if self.state[d] == 'waiting' and self.needed[d])

    def pick(self):
        """The next task: ('make', s) or ('run', job), or None when nothing may start now."""
        runs = [j for s in self.order_s if self.state[s] == 'made' for j in self.unstarted[s]]
        run = next((j for j in runs if not self.is_big(j) or self.big_running < self.a.big_at_once), None)
        s = None if (self.stop or self.make_stop) else self.next_to_make()
        may_make = s is not None and self.residents() < self.a.resident
        if may_make and len(runs) < self.a.workers:
            return ('make', s)
        if run is not None:
            return ('run', run)
        if may_make:
            return ('make', s)
        return None

    def maybe_delete(self, s):
        """Delete s's folder once its jobs are done and every structure that takes its scale from it is made."""
        if s not in self.state or self.state[s] not in ('made', 'failed') or self.unstarted[s] or self.running[s]:
            return
        if any(self.state[d] in ('waiting', 'making') and self.needed[d] for d in self.dependents[s]):
            return
        folder = os.path.join(self.a.problems, s)
        if os.path.isdir(folder):
            shutil.rmtree(folder)
            self.log(f'deleted {s}')
        self.state[s] = 'deleted'

    def gen_worker(self, cond):
        while True:
            with cond:
                while True:
                    task = self.pick()
                    if task is not None or self.active == 0:
                        break
                    cond.wait()
                if task is None:
                    cond.notify_all()
                    return
                self.active += 1
                kind, x = task
                if kind == 'make':
                    self.state[x] = 'making'
                else:
                    s = x['problem']
                    self.unstarted[s].remove(x)
                    self.running[s] += 1
                    if self.is_big(x):
                        self.big_running += 1
                        self.most_big_at_once = max(self.most_big_at_once, self.big_running)
            ok = status = None
            try:
                if kind == 'make':
                    ok = self.generate(x)
                else:
                    status = self.job(x)
            finally:
                with cond:
                    self.active -= 1
                    if kind == 'make':
                        self.state[x] = 'made' if ok else 'failed'
                        if not ok:
                            halt = self.stop or self.make_stop
                            for j in self.unstarted[x]:
                                self.count('skipped' if halt else 'failed')
                                self.tally(j, 'skipped' if halt else 'failed')
                                self.log(f"{'skipped' if halt else 'failed'} {j['case_id']}: "
                                         f"{halt or 'its problem was not made'}")
                            self.unstarted[x] = []
                        self.maybe_delete(x)
                        if tm.member_of(x) is not None:
                            self.maybe_delete(tm.member_of(x))
                    else:
                        s = x['problem']
                        self.tally(x, status or 'failed')
                        self.running[s] -= 1
                        if self.is_big(x):
                            self.big_running -= 1
                        self.maybe_delete(s)
                    self.write_progress()
                    cond.notify_all()

    def tally(self, j, k):
        self.by_frame[system_of(j['problem'])][k] += 1

    def write_progress(self, final=False):
        """<out>/<batch>/progress.json, written after every task: the runs scored (this start and before it), failed,
        skipped, running and left, the same by frame, the free disk, this start's measured rate and the time it puts
        the end at. Written to a temporary file and renamed, so a reader never sees half of it."""
        now = time.time()
        c = self.counts
        frames = {}
        for f, k in sorted(self.by_frame.items()):
            frames[f] = dict(k, running=sum(self.running[s] for s in self.order_s if system_of(s) == f))
            frames[f]['left'] = k['jobs'] - k['done'] - k['scored_before'] - k['failed'] - k['skipped']
        finished = c['done'] + c['failed']
        hours = (now - self.t_start) / 3600
        rate = finished / hours if hours > 0 and finished else None
        left = sum(v['left'] for v in frames.values())
        eta_h = left / rate if rate else None
        p = dict(batch=self.a.name, final=final, jobs=self.n_jobs, scored=self.scored_before + c['done'],
                 scored_this_start=c['done'], scored_before=self.scored_before, failed=c['failed'],
                 skipped=c['skipped'] - self.scored_before, running=sum(self.running.values()), left=left,
                 by_frame=frames, started=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(self.t_start)),
                 last_update=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(now)),
                 free_gb=round(free_gb(self.a.problems), 1), rate_runs_per_h=None if rate is None else round(rate, 1),
                 eta_h=None if eta_h is None else round(eta_h, 2),
                 eta=None if eta_h is None else time.strftime('%Y-%m-%dT%H:%M', time.localtime(now + 3600 * eta_h)),
                 stop=self.stop, making_stop=self.make_stop)
        path = os.path.join(self.root, 'progress.json')
        with open(path + '.tmp', 'w') as fh:
            json.dump(p, fh, indent=1)
        os.replace(path + '.tmp', path)

    def run_generating(self, jobs):
        a = self.a
        by = {}
        for j in jobs:
            by.setdefault(j['problem'], []).append(j)
        self.order_s = mk.order_with_members(list(by))
        self.dependents = {s: [d for d in self.order_s if tm.member_of(d) == s] for s in self.order_s}
        self.unstarted, self.running, self.state, self.needed = {}, {}, {}, {}
        self.t_start, self.n_jobs, self.scored_before = time.time(), len(jobs), 0
        self.by_frame = {}
        for s in self.order_s:
            self.unstarted[s] = []
            for j in by.get(s, []):
                k = self.by_frame.setdefault(system_of(s), dict(jobs=0, scored_before=0, done=0, failed=0, skipped=0))
                k['jobs'] += 1
                if os.path.exists(os.path.join(self.root, s, j['case_id'], 'card.json')):
                    self.count('skipped'); self.log(f"skipped {j['case_id']}: already scored")
                    self.scored_before += 1
                    k['scored_before'] += 1
                else:
                    self.unstarted[s].append(j)
            self.running[s], self.state[s] = 0, 'waiting'
            folder = os.path.join(a.problems, s)
            if os.path.isdir(folder):              # left by an earlier start that did not end: made again if needed
                shutil.rmtree(folder)
                self.log(f'removed {s}: left from an earlier start')
        for s in reversed(self.order_s):
            self.needed[s] = bool(self.unstarted[s]) or any(self.needed[d] for d in self.dependents[s])
        self.active = 0
        self.log_fh.write(f"{time.strftime('%H:%M:%S')} BATCH START {a.name}: {len(jobs)} jobs on "
                          f"{len(by)} structures made as it goes ({len(self.order_s)} with members), {a.workers} "
                          f"workers, at most {a.resident} structures with jobs on disk, at most {a.big_at_once} on "
                          f"{','.join(sorted(self.big)) or 'no system'} at once, code {self.code[:16]}, "
                          f"runner {self.runner_sha[:16]}\n")
        os.makedirs(a.problems, exist_ok=True)
        self.write_progress()
        cond = threading.Condition()
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for f in [ex.submit(self.gen_worker, cond) for _ in range(a.workers)]:
                f.result()
        for s in self.order_s:                     # never made: the batch stopped first
            for j in self.unstarted[s]:
                self.count('skipped'); self.tally(j, 'skipped')
                self.log(f"skipped {j['case_id']}: {self.stop or self.make_stop or 'not made'}")
            self.unstarted[s] = []
        self.write_progress(final=True)
        self.log(f'problems on disk at most {self.problem_bytes_peak / 1e9:.3f} GB; left '
                 f'{sorted(s for s in self.order_s if os.path.isdir(os.path.join(a.problems, s)))}')
        return self.end_line()

    def end_line(self):
        c = self.counts
        line = f"BATCH END {self.a.name}: {c['done']} done, {c['failed']} failed, {c['skipped']} skipped"
        self.log_fh.write(f"{time.strftime('%H:%M:%S')} {line}\n")
        return line

    def run(self, jobs):
        a = self.a
        jobs = interleave(jobs, self.is_big)
        self.order = list(jobs)
        self.log_fh.write(f"{time.strftime('%H:%M:%S')} BATCH START {a.name}: {len(jobs)} jobs, {a.workers} workers, at most "
                          f"{a.big_at_once} on {','.join(sorted(self.big)) or 'no system'} at once, code {self.code[:16]}, "
                          f"runner {self.runner_sha[:16]}\n")
        queue, cond = list(jobs), threading.Condition()
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for f in [ex.submit(self.worker, queue, cond) for _ in range(a.workers)]:
                f.result()
        return self.end_line()


def case_path(a, j):
    return os.path.join(a.cases, j['case_id'] + '.json')


def select(jobs, a):
    def keep(v, arg):
        return arg is None or v in set(arg.split(','))
    return [j for j in jobs if keep(j['problem'], a.only) and keep(j['law'], a.laws) and keep(j['kind'], a.kinds)
            and keep(j['ref'], a.refs)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--problems', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--runner', required=True)
    ap.add_argument('--cases', required=True)
    ap.add_argument('--jobs', default=None)
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--nice', type=int, default=DEFAULT_NICE)
    ap.add_argument('--only', default=None)
    ap.add_argument('--laws', default=None)
    ap.add_argument('--kinds', default=None)
    ap.add_argument('--refs', default=None)
    ap.add_argument('--min-free-gb', type=float, default=50.0)
    ap.add_argument('--min-free-make-gb', type=float, default=None)
    ap.add_argument('--job-timeout', type=float, default=7200.0)
    ap.add_argument('--big-systems', default=','.join(BIG_SYSTEMS))
    ap.add_argument('--big-at-once', type=int, default=BIG_AT_ONCE)
    ap.add_argument('--cpu-share', type=float, default=CPU_SHARE)
    ap.add_argument('--cpu-poll', type=float, default=CPU_POLL_S)
    ap.add_argument('--random', default=None)
    ap.add_argument('--resident', type=int, default=RESIDENT)
    ap.add_argument('--gen-kinds', default=','.join(tm.KINDS))
    ap.add_argument('--gen-refs', default=','.join(tm.REF_KINDS))
    ap.add_argument('--held-back', action='store_true')
    a = ap.parse_args(argv)
    a.big_at_once = max(1, a.big_at_once)
    a.resident = max(1, a.resident)
    a.min_free_make_gb = a.min_free_gb if a.min_free_make_gb is None else max(a.min_free_make_gb, a.min_free_gb)
    a.workers = default_workers() if a.workers is None else max(1, min(a.workers, MAX_WORKERS))
    a.problems, a.out, a.runner, a.cases = (os.path.abspath(x) for x in (a.problems, a.out, a.runner, a.cases))
    if a.random:
        a.random = os.path.abspath(a.random)
        jobs = json.load(open(a.jobs)) if a.jobs else plan.jobs(structure_list=a.only.split(',') if a.only else None)[0]
        for j in jobs:
            j.setdefault('case_id', make_cases.case_id(j['problem'], j['kind'], j['ref'], j['law'], j['guard'],
                                                       j.get('tag')))
        line = Batch(a).run_generating(select(jobs, a))
        print(line)
        return 0
    if a.jobs:
        jobs = json.load(open(a.jobs))
    else:
        only = a.only.split(',') if a.only else None
        jobs = plan.jobs(a.problems, structure_list=only)[0] if only else plan.jobs(a.problems)[0]
        for j in jobs:
            case = make_cases.make_case(a.problems, j['problem'], j['kind'], j['ref'], j['law'], j['guard'])
            j['case_id'] = case['case_id']
            make_cases.write(case, a.cases)
    for j in jobs:
        j.setdefault('case_id', make_cases.case_id(j['problem'], j['kind'], j['ref'], j['law'], j['guard'],
                                                   j.get('tag')))
    jobs = select(jobs, a)
    line = Batch(a).run(jobs)
    print(line)
    return 0


if __name__ == '__main__':
    sys.exit(main())
