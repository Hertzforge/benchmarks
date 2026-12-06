"""The MIMO TWR audit's held-back structures and job list: ten seeds no study has read, the study's matrix on them.

    export PYTHONDONTWRITEBYTECODE=1
    python twr/heldout/gen_heldout.py seeds   --root <heldout folder> [--jobs 3]   # place each seed's member
    python twr/heldout/gen_heldout.py export  --root <heldout folder> [--jobs 3]   # the Random generator's exports
    python twr/heldout/gen_heldout.py stage   --root <heldout folder> [--jobs 3]   # Random format 0.2 folders + checks
    python twr/heldout/gen_heldout.py plan    --root <heldout folder>              # structures.txt and jobs.json

The rule (FORMAT_TWR.md section 8 and Freeze.md section 9, fixed before the study ran): seeds 110 to 119; a seed whose
member the Random generator cannot place (generator/obs_gen2.py choose gives no candidate) is replaced in order from
120 up, and the dropped seed is reported and not counted. A structure that a generation check refuses (the export's
frequency bound, the stager, or later the TWR problem maker's checks as the audit batch makes it) is reported and not
counted; it is not replaced.

Every step is the set's own code, unchanged: generator/obs_gen2.py (choose and export, one process per structure),
generator/stage2.py (make_problem.py per export and the stager's checks). The TWR problems are not made here: the
audit batch makes each one as it goes from the staged Random folders (twr/batch.py --random <root>/random_problems
--held-back), with the same maker as the study's problems, so the audit's problems are made the study's way. This
file only chooses the seeds, lists the structures and writes the job list: on the held-back seeds the matrix is the
study's (twr/plan.py heldout_structures: block A, every frame and tier; block D, 12x6 and 6x6, softening only and
hardening only at both tiers), the five shipped laws, three record kinds by two reference kinds, guard `widened`.
That is the one kind of run the study's claims rest on (the study ran the `study` set only, on the shipped runner;
no default-protection, repeat or Python-loop set was run, so none is audited).

Nothing here runs a law, makes a TWR problem or reads a reading. The only outputs are generation records and the
job list. The log lines say what was made or refused, never an outcome of a run.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TWR = os.path.dirname(HERE)
REPO = os.path.dirname(TWR)
GEN = os.path.join(REPO, 'generator')
sys.path.insert(0, TWR)
import make_cases  # noqa: E402
import plan  # noqa: E402
import twr_model as tm  # noqa: E402

FIRST, COUNT, REPLACE_FROM = tm.HELD_BACK_FIRST, 10, tm.HELD_BACK_FIRST + 10
SHAKERS_CONTROLS_A = ((3, 12), (6, 12), (12, 24), (6, 6), (12, 12))   # obs_gen2.RIGS (drives, controls): block A
SHAKERS_CONTROLS_D = ((6, 12), (6, 6))                                # obs_gen2.DIAG_RIGS: block D
VARIANTS = ('none', 'realistic', 'strong')
DIAG = ('realistic_soft', 'realistic_hard', 'strong_soft', 'strong_hard')


def stamp():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def check_seed(seed):
    if not tm.is_held_back(seed) or seed in tm.TUNING_SEEDS:
        raise SystemExit(f'seed {seed} is not a held-back seed; refused')


def exported(root, name):
    return (bool(glob.glob(os.path.join(root, 'exports', '*', name, 'meta_v2.json'))) and
            os.path.exists(os.path.join(root, 'exports', 'cases_v2', f'{name}_pinv_closed_default_line_hold_divopen.json')))


def env_for(root, threads=None):
    e = dict(os.environ, OBS_GEN_BULK=os.path.join(root, 'exports'), PYTHONDONTWRITEBYTECODE='1')
    if threads:
        for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
            e[v] = str(threads)
    return e


def gen(root, *args):
    return subprocess.run(['nice', '-n', '10', sys.executable, os.path.join(GEN, 'obs_gen2.py'), *args],
                          capture_output=True, text=True, env=env_for(root, threads=1))


def log(root, line):
    with open(os.path.join(root, 'heldout_generation.log'), 'a') as fh:
        fh.write(f'{stamp()} {line}\n')
    print(line, flush=True)


def seeds_path(root):
    return os.path.join(root, 'heldout_seeds.json')


def load_seeds(root):
    seeds = json.load(open(seeds_path(root)))['seeds']
    for s in seeds:
        check_seed(s)
    return seeds


def choose(root, seed):
    check_seed(seed)
    p = gen(root, 'choose', '--seed', str(seed))
    if p.returncode != 0:
        raise RuntimeError(f'seed {seed}: choose failed: {(p.stdout + p.stderr)[-600:]}')
    return json.load(open(os.path.join(root, 'exports', 'choices_v5', f's{seed}.json')))


def replace_seeds(first, chosen, choose_fn):
    """The seed rule as a pure function: first, the seeds in order; chosen, seed -> the generator's choice record;
    choose_fn, seed -> a choice record for a replacement. Returns (seeds, dropped)."""
    out, dropped, rep = [], [], REPLACE_FROM
    for sd in first:
        r = chosen[sd]
        while r['chosen'] is None:
            dropped.append(sd)
            sd, rep = rep, rep + 1
            r = choose_fn(sd)
        out.append(sd)
    return out, dropped


def cmd_seeds(a):
    from concurrent.futures import ThreadPoolExecutor
    if os.path.exists(seeds_path(a.root)):
        sys.exit(f'{seeds_path(a.root)} exists: the seeds are chosen once')
    os.makedirs(os.path.join(a.root, 'exports'), exist_ok=True)
    log(a.root, f'SEEDS START: {FIRST} to {FIRST + COUNT - 1}, replacements from {REPLACE_FROM}, {a.jobs} at once')
    first = list(range(FIRST, FIRST + COUNT))
    with ThreadPoolExecutor(a.jobs) as ex:
        res = dict(zip(first, ex.map(lambda s: choose(a.root, s), first)))

    out, dropped = replace_seeds(first, res, lambda sd: choose(a.root, sd))
    for sd in dropped:
        log(a.root, f'seed {sd}: no place and tuned frequency keeps the member mode; dropped, not counted, replaced')
    for sd in out:
        ch = json.load(open(os.path.join(a.root, 'exports', 'choices_v5', f's{sd}.json')))
        c = ch['chosen']
        log(a.root, f"seed {sd}: member placed (place {c['slot']}, {c['f_tuned']:.0f} Hz, least share {c['min_e_H']:.3f}, "
                    f"level flag {ch['level_flag']}, widened {ch['widened']})")
    doc = dict(rule=f'seeds {FIRST} to {FIRST + COUNT - 1}; a seed whose member cannot be placed is replaced in order '
                    f'from {REPLACE_FROM} up; the dropped seed is reported and not counted',
               seeds=out, dropped=dropped, made=stamp())
    json.dump(doc, open(seeds_path(a.root), 'w'), indent=1)
    log(a.root, f'SEEDS END: {len(out)} seeds {out}, dropped {dropped}')


def export_jobs(seeds):
    js = []
    for s in seeds:
        check_seed(s)
        js += [(s, ns, nc, v) for ns, nc in SHAKERS_CONTROLS_A for v in VARIANTS]
        js += [(s, ns, nc, v) for ns, nc in SHAKERS_CONTROLS_D for v in DIAG]
    return js


def cmd_export(a):
    from concurrent.futures import ThreadPoolExecutor
    seeds = load_seeds(a.root)
    scales = {}
    for sd in seeds:
        p = gen(a.root, 'scale', '--seed', str(sd))
        if p.returncode != 0:
            raise SystemExit(f'seed {sd}: scale failed: {(p.stdout + p.stderr)[-600:]}')
        scales[sd] = float(p.stdout.strip().splitlines()[-1])
    js = export_jobs(seeds)
    p = subprocess.run(['nice', '-n', '10', sys.executable, '-c',
                        'import sys; sys.path.insert(0, sys.argv[1]); import obs_gen2 as g; g.w_table()', GEN],
                       capture_output=True, text=True, env=env_for(a.root, threads=1))
    if p.returncode != 0:
        raise SystemExit(f'w_table failed: {p.stderr[-600:]}')
    already = [j for j in js if exported(a.root, f's{j[0]}_{j[1]}x{j[2]}_{j[3]}')]
    todo = [j for j in js if j not in already]
    log(a.root, f'EXPORT START: {len(todo)} structures of seeds {seeds} ({len(already)} already exported), '
                f'{a.jobs} at once')

    def one(job):
        s, ns, nc, v = job
        p = gen(a.root, 'export', '--seed', str(s), '--ns', str(ns), '--nc', str(nc), '--variant', v, '--scale',
                repr(scales[s]))
        return job, p.returncode, (p.stdout + p.stderr)[-600:]

    ok = bad = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for job, rc, tail in ex.map(one, todo):
            s, ns, nc, v = job
            if rc == 0:
                ok += 1
                log(a.root, f'exported s{s}_{ns}x{nc}_{v}')
            else:
                bad += 1
                log(a.root, f'EXPORT REFUSED s{s}_{ns}x{nc}_{v}: ' + ' '.join(tail.split())[-400:])
    log(a.root, f'EXPORT END: {ok + len(already)} exported, {bad} refused, of {len(js)}')


def cmd_stage(a):
    seeds = load_seeds(a.root)
    out = os.path.join(a.root, 'random_problems')
    os.makedirs(out, exist_ok=True)
    log(a.root, f'STAGE START: seeds {seeds} into {out}, {a.jobs} at once')
    with open(os.path.join(a.root, 'stage2.out'), 'w') as fh:
        p = subprocess.run(['nice', '-n', '10', sys.executable, os.path.join(GEN, 'stage2.py'),
                            '--seeds', ','.join(map(str, seeds)), '--out', out, '--jobs', str(a.jobs)],
                           stdout=fh, stderr=subprocess.STDOUT, env=env_for(a.root, threads=1))
    rows = json.load(open(os.path.join(out, 'stage2_summary.json')))['rows']
    failed = [r for r in rows if 'failed' in r]
    log(a.root, f'STAGE END: exit {p.returncode}, {len(rows) - len(failed)} staged, {len(failed)} failed, of {len(rows)}')


def audit_jobs(seeds, staged=None):
    """The audit's jobs on the held-back seeds: the study's matrix (plan.heldout_structures), the five shipped laws,
    every record and reference kind, guard `widened`. With `staged` (the names of the staged Random folders), a
    structure whose Random folder, or whose member's, was not staged is left out and returned apart."""
    for s in seeds:
        check_seed(s)
    sids = plan.heldout_structures(seeds)
    absent = []
    if staged is not None:
        def ok(s):
            m = tm.member_of(s)
            return s in staged and (m is None or m in staged)
        absent = [s for s in sids if not ok(s)]
        sids = [s for s in sids if ok(s)]
    js, _ = plan.jobs(structure_list=sids, version='hertzforge', guard=plan.GUARD)
    for j in js:
        j['case_id'] = make_cases.case_id(j['problem'], j['kind'], j['ref'], j['law'], j['guard'])
    return sids, js, absent


def cmd_plan(a):
    seeds = load_seeds(a.root)
    rp = os.path.join(a.root, 'random_problems')
    staged = {d for d in os.listdir(rp) if os.path.exists(os.path.join(rp, d, 'problem.json'))}
    sids, js, absent = audit_jobs(seeds, staged)
    jd = os.path.join(a.root, 'jobs')
    os.makedirs(jd, exist_ok=True)
    if os.path.exists(os.path.join(jd, 'jobs.json')):
        sys.exit(f'{jd}/jobs.json exists: the job list is written once')
    open(os.path.join(jd, 'structures.txt'), 'w').write(','.join(sids) + '\n')
    with open(os.path.join(jd, 'jobs.json'), 'w') as fh:
        json.dump(js, fh, indent=0)
    for s in absent:
        log(a.root, f'PLAN: {s} left out: its Random folder or its member\'s was not staged')
    log(a.root, f'PLAN: {len(sids)} structures, {len(js)} jobs, {len(absent)} structures left out')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('seeds', 'export', 'stage', 'plan'))
    ap.add_argument('--root', required=True)
    ap.add_argument('--jobs', type=int, default=3)
    a = ap.parse_args(argv)
    a.jobs = max(1, min(a.jobs, 9))
    a.root = os.path.abspath(a.root)
    os.makedirs(a.root, exist_ok=True)
    dict(seeds=cmd_seeds, export=cmd_export, stage=cmd_stage, plan=cmd_plan)[a.cmd](a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
