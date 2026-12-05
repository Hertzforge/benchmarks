"""The batch's defaults that keep a study from running the machine hot (one thread per process, nice, half the cores,
the start guard on the machine's CPU use), and the batch that makes its problems as it goes, one structure at a time,
on two tiny structures (a member and the linear structure that takes its scale)."""
import json
import os
import subprocess
import sys
import types

import pytest

import batch
import tiny

TWR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FAKE_RUNNER = '''import json, os, sys
rd = sys.argv[sys.argv.index('--out') + 1]
os.makedirs(rd, exist_ok=True)
env = {k: os.environ.get(k) for k in %r}
json.dump(dict(env=env, nice=os.getpriority(os.PRIO_PROCESS, 0)), open(os.path.join(rd, 'seen.json'), 'w'))
sys.exit(2)
''' % (batch.THREAD_VARS,)


def fake_batch(tmp_path, **kw):
    runner = tmp_path / 'runner.py'
    runner.write_text(FAKE_RUNNER)
    cases = tmp_path / 'cases'
    cases.mkdir(exist_ok=True)
    (cases / 'c1.json').write_text('{}')
    a = dict(out=str(tmp_path / 'runs'), name='b', runner=str(runner), cases=str(cases), problems=str(tmp_path),
             big_systems='', big_at_once=1, min_free_gb=0.0, job_timeout=60.0, nice=10, cpu_share=0.5,
             cpu_poll=0.01, workers=1)
    a.update(kw)
    return batch.Batch(types.SimpleNamespace(**a))


def test_every_run_starts_with_one_thread_per_library_under_nice_10(tmp_path, monkeypatch):
    for k in batch.THREAD_VARS:
        monkeypatch.setenv(k, '7')                         # the caller's settings are overridden
    b = fake_batch(tmp_path)
    b.cpu_now = lambda: 0.0
    b.job(dict(problem='p', case_id='c1'))
    seen = json.load(open(tmp_path / 'runs' / 'b' / 'p' / 'c1' / 'seen.json'))
    assert seen['env'] == {k: '1' for k in batch.THREAD_VARS}
    assert seen['nice'] == min(20, os.getpriority(os.PRIO_PROCESS, 0) + 10)
    assert set(batch.THREAD_VARS) == {'RAYON_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                      'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS'}
    assert batch.run_env({'OMP_NUM_THREADS': '8', 'X': 'y'}) == dict({k: '1' for k in batch.THREAD_VARS}, X='y')


def test_workers_default_to_half_the_cores_and_at_most_nine():
    assert batch.default_workers(18) == 9 and batch.default_workers(8) == 4 and batch.default_workers(1) == 1
    assert batch.default_workers(64) == 9
    q = subprocess.run(['sysctl', '-n', 'hw.ncpu'], capture_output=True, text=True)
    n = int(q.stdout) if q.returncode == 0 and q.stdout.strip() else os.cpu_count()   # Linux has no hw.ncpu
    assert batch.cores() == n and batch.default_workers() == min(9, n // 2)
    assert batch.CPU_SHARE == 0.5 and batch.DEFAULT_NICE == 10


def test_no_run_starts_while_the_machine_is_over_half_its_cores(tmp_path):
    b = fake_batch(tmp_path)
    b.n_cores = 4                                          # the line is 2 cores
    seen = tmp_path / 'runs' / 'b' / 'p' / 'c1' / 'seen.json'
    readings = iter([3.5, 2.01, 2.0])
    calls = []

    def now():
        calls.append(seen.exists())
        return next(readings)
    b.cpu_now = now
    b.job(dict(problem='p', case_id='c1'))
    assert calls == [False, False, False]                  # read three times, and the runner had not started
    assert seen.exists() and b.cpu_waits == 1
    log = open(tmp_path / 'runs' / 'b' / 'batch.log').read()
    assert 'waiting: machine CPU use 3.50 cores, over 2' in log and 'starting again: machine CPU use 2.00' in log


def test_the_machines_cpu_use_is_read_from_every_process():
    got = batch.machine_cpu_cores()
    assert isinstance(got, float) and 0.0 <= got <= 2 * batch.cores()
    out = subprocess.run(['ps', '-A', '-o', '%cpu='], capture_output=True, text=True).stdout.split()
    assert len(out) > 10                                   # every process, not this one alone


# ------------------------------------------------------------------------------- made as it goes, one at a time
def generating(tmp_path, jobs, *extra):
    random = tmp_path / 'random'
    member = tiny.write_random_problem(str(random), 'realistic')
    linear = tiny.write_random_problem(str(random), 'none')
    jf = tmp_path / 'jobs.json'
    jf.write_text(json.dumps([dict(problem={'m': member, 'l': linear}[p], kind='stationary', ref='own', law=law,
                                   guard='widened') for p, law in jobs]))
    cmd = [sys.executable, os.path.join(TWR, 'batch.py'), '--problems', str(tmp_path / 'work'), '--out',
           str(tmp_path / 'runs'), '--name', 'g', '--runner', os.path.join(TWR, 'pyloop', 'run_case.py'), '--cases',
           str(tmp_path / 'cases'), '--jobs', str(jf), '--random', str(random), '--gen-kinds', 'stationary',
           '--gen-refs', 'own', '--nice', '0', '--min-free-gb', '0'] + list(extra)
    q = subprocess.run(cmd, capture_output=True, text=True)
    assert q.returncode == 0, q.stderr
    log = [ln.split(' ', 1)[1] for ln in open(tmp_path / 'runs' / 'g' / 'batch.log').read().splitlines()]
    return member, linear, log


def at(log, start):
    return next(i for i, ln in enumerate(log) if ln.startswith(start))


def test_each_structure_is_made_run_and_deleted_and_a_member_kept_until_its_dependent_is_made(tmp_path):
    member, linear, log = generating(tmp_path, [('m', 'matrix'), ('l', 'matrix')], '--workers', '2',
                                     '--resident', '1')
    assert log[-1] == 'BATCH END g: 2 done, 0 failed, 0 skipped'
    assert at(log, f'made {member}') < at(log, f'ran {member}__') < at(log, f'made {linear}')
    assert at(log, f'made {linear}') < at(log, f'deleted {member}')             # kept until its dependent is made
    assert at(log, f'ran {linear}__') < at(log, f'deleted {linear}')
    assert os.listdir(tmp_path / 'work') == []                                 # nothing left
    for s in (member, linear):
        d = tmp_path / 'runs' / 'g' / s
        assert len(os.listdir(d)) == 1 and (d / os.listdir(d)[0] / 'card.json').exists()
    made = [ln for ln in log if ln.startswith('made ')]
    peak = max(float(ln.split('problems on disk ')[1].split()[0]) for ln in made)
    one = max(float(ln.split('problems on disk ')[1].split()[0]) for ln in made[:1])
    assert peak < 2.5 * one                                                     # never more than the two at once
    p = json.load(open(tmp_path / 'runs' / 'g' / 'progress.json'))
    assert p['final'] and p['jobs'] == 2 and p['scored'] == 2 and p['scored_this_start'] == 2
    assert p['failed'] == 0 and p['running'] == 0 and p['left'] == 0 and p['skipped'] == 0
    assert p['by_frame'] == {'3x2': dict(jobs=2, scored_before=0, done=2, failed=0, skipped=0, running=0, left=0)}
    assert p['rate_runs_per_h'] > 0 and p['eta_h'] == 0 and p['free_gb'] > 0
    # started again: nothing runs, nothing is made, the progress counts the runs scored before
    _, _, log2 = generating(tmp_path, [('m', 'matrix'), ('l', 'matrix')], '--workers', '2', '--resident', '1')
    assert log2[-1] == 'BATCH END g: 0 done, 0 failed, 2 skipped'
    assert not any(ln.startswith('made ') for ln in log2[len(log):])
    p = json.load(open(tmp_path / 'runs' / 'g' / 'progress.json'))
    assert p['scored'] == 2 and p['scored_before'] == 2 and p['scored_this_start'] == 0 and p['left'] == 0


def test_a_member_with_no_jobs_is_made_for_its_dependent_and_then_deleted(tmp_path):
    member, linear, log = generating(tmp_path, [('l', 'matrix'), ('l', 'gradient')], '--workers', '2')
    assert log[-1] == 'BATCH END g: 2 done, 0 failed, 0 skipped'
    assert at(log, f'made {member}') < at(log, f'made {linear}') < at(log, f'deleted {member}')
    assert not any(ln.startswith(f'ran {member}') for ln in log)
    assert os.listdir(tmp_path / 'work') == []


def test_the_making_line_stops_the_making_and_a_folder_left_before_is_removed(tmp_path):
    left = tmp_path / 'work' / 'frame-3x2-realistic_s00'
    left.mkdir(parents=True)
    (left / 'problem.json').write_text('{}')                                    # an earlier start's, half made
    member, linear, log = generating(tmp_path, [('m', 'matrix'), ('l', 'matrix')], '--min-free-make-gb', '1e9')
    assert member == 'frame-3x2-realistic_s00'
    assert log[-1] == 'BATCH END g: 0 done, 0 failed, 2 skipped'
    assert f'removed {member}: left from an earlier start' in log
    assert any(ln.startswith('MAKING STOP g: free disk') for ln in log)
    assert not any(ln.startswith('BATCH STOP') or ln.startswith('made ') for ln in log)
    assert os.listdir(tmp_path / 'work') == []
    p = json.load(open(tmp_path / 'runs' / 'g' / 'progress.json'))
    assert p['skipped'] == 2 and p['left'] == 0 and p['making_stop'].startswith('free disk')


def test_the_disk_guard_stops_the_making(tmp_path):
    member, linear, log = generating(tmp_path, [('m', 'matrix'), ('l', 'matrix')], '--min-free-gb', '1e9')
    assert log[-1] == 'BATCH END g: 0 done, 0 failed, 2 skipped'
    assert any(ln.startswith('BATCH STOP g: free disk') for ln in log)
    assert not any(ln.startswith('made ') for ln in log)
    assert os.listdir(tmp_path / 'work') == []



def _scheduled(tmp_path, names):
    """Run the job list (structure, jobs) through the batch's own scheduling, 9 workers, 4 structures on disk, 24x12
    at most 3 at once, with the making and the runs stood in for by short waits. Returns the batch, the trace of
    (time, jobs running, structure) at every start and end, and the 24x12 jobs still to start each time a 24x12
    structure is made: on disk, and those of the structures waiting on a member being made or made."""
    import threading
    import time
    a = types.SimpleNamespace(out=str(tmp_path / 'runs'), name='mix', runner=__file__, problems=str(tmp_path / 'work'),
                              workers=9, resident=4, big_systems='24x12', big_at_once=3, min_free_gb=0.0,
                              min_free_make_gb=0.0, cpu_share=1e9, cpu_poll=0.01)
    b = batch.Batch(a)
    jobs = [dict(problem=s, case_id=f'{s}__{k}', kind='stationary', ref='own', law='matrix', guard='widened')
            for s, n in names for k in range(n)]
    lock, running, trace, queued = threading.Lock(), [0], [], []

    def job(j):
        with lock:
            running[0] += 1
            trace.append((time.perf_counter(), running[0], j['problem']))
        time.sleep(0.03)
        with lock:
            running[0] -= 1
            trace.append((time.perf_counter(), running[0], j['problem']))
        b.count('done')
        return 'done'

    def generate(s):
        if '24x12' in s:
            with lock:
                queued.append(sum(len(b.unstarted[x]) for x in b.order_s if x != s and '24x12' in x
                                  and b.state[x] in ('making', 'made'))
                              + sum(len(b.unstarted[d]) for x in b.order_s if x != s and '24x12' in x
                                    and b.state[x] in ('making', 'made') for d in b.dependents[x]
                                    if d != s and b.state[d] == 'waiting' and b.needed[d]))
        time.sleep(0.005)
        return True
    b.job, b.generate = job, generate
    assert b.run_generating(jobs) == f'BATCH END mix: {len(jobs)} done, 0 failed, 0 skipped'
    assert b.most_big_at_once == 3
    return b, trace, queued


def test_the_workers_stay_filled_while_big_system_jobs_remain(tmp_path):
    """A mixed job list whose big-system (24x12) structures come first in name order, as in the study's list: while
    any 24x12 job is left, the workers stay filled (at least 70 percent; taking the structures in name order instead
    puts only 24x12 structures on disk, and the cap of three at once leaves most of the nine workers idle). And no
    24x12 structure is made while the 24x12 jobs on disk still to start already keep the cap busy, also when the other
    frames run out first."""
    names = ([(f'frame-24x12-realistic_s{i:02d}', 6) for i in range(12)]
             + [(f'frame-6x6-realistic_s{i:02d}', 12) for i in range(14)])
    b, trace, queued = _scheduled(tmp_path / 'mixed', names)
    assert len(queued) == 12 and max(queued) < 3
    end = max(t for t, _, p in trace if '24x12' in p)                # the last 24x12 job's end
    t0 = trace[0][0]
    pts = [(t, n) for t, n, _ in trace if t <= end]
    busy = sum(n * (t1 - t) for (t, n), (t1, _) in zip(pts, pts[1:])) / (end - t0)
    assert busy >= 0.7 * 9, f'{busy:.2f} of 9 workers busy while 24x12 jobs remain'
    # mostly 24x12: the other frames run out first, and the 24x12 structures still come one at a time
    _, _, queued = _scheduled(tmp_path / 'big', [(f'frame-24x12-realistic_s{i:02d}', 6) for i in range(10)]
                              + [(f'frame-6x6-realistic_s{i:02d}', 6) for i in range(2)])
    assert len(queued) == 10 and max(queued) < 3


def test_a_member_counts_for_the_jobs_of_the_structures_waiting_on_it(tmp_path):
    """24x12 linear structures, each taking its scale from a realistic member with no jobs of its own: a member being
    made, or made while its dependent waits, counts for that dependent's jobs, so the members are made one at a time
    as the cap needs them (counting only the jobs on disk makes every member at once, as at the amended study's
    start), and every dependent is made and run."""
    names = ([(f'frame-24x12_s{i:02d}', 6) for i in range(8)]
             + [(f'frame-6x6-realistic_s{i:02d}', 12) for i in range(10)])
    b, trace, queued = _scheduled(tmp_path / 'members', names)
    assert len(queued) == 16 and max(queued) < 3
    assert sum(1 for s in b.order_s if s.startswith('frame-24x12-realistic')) == 8
    assert all(b.state[s] == 'deleted' for s in b.order_s if '24x12' in s)


@pytest.mark.skipif(sys.platform != 'darwin', reason='a launchd agent: macOS only (plutil checks the plist)')
def test_the_agent_wrapper_writes_a_valid_plist_and_the_batch_command(tmp_path):
    env = dict(os.environ, TWR_AGENT_DRY='1', PYTHON='/opt/py/bin/python')
    q = subprocess.run(['sh', os.path.join(TWR, 'start_agent.sh'), 'hf.twr.t', str(tmp_path / 'ld'), '--',
                        '--name', 'study', '--out', str(tmp_path / 'runs dir')], capture_output=True, text=True,
                       env=env)
    assert q.returncode == 0 and 'not started' in q.stdout, q.stderr
    w = (tmp_path / 'ld' / 'hf.twr.t.sh').read_text().splitlines()
    assert w[-1] == (f"exec '/opt/py/bin/python' -B '{TWR}/batch.py' '--name' 'study' '--out' "
                     f"'{tmp_path / 'runs dir'}'")
    pl = (tmp_path / 'ld' / 'hf.twr.t.plist').read_text()
    assert '<string>hf.twr.t</string>' in pl and str(tmp_path / 'ld' / 'hf.twr.t.out') in pl
    assert subprocess.run(['plutil', '-lint', str(tmp_path / 'ld' / 'hf.twr.t.plist')]).returncode == 0


if __name__ == '__main__':
    sys.exit(pytest.main([__file__]))
