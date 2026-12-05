"""Clock time and disk of a batch of MIMO TWR runs (twr/batch.py's folder), and a projection of a whole matrix from
it. Reads only; starts nothing, and gives no reading of a run's result beyond its outcome class and whether a law
call went over the law-call budget.

    python twr/pilot.py <batch folder> --problems <problems folder> [--out pilot.json] [--workers 9] [--big-at-once 3]

Per run: the runner's wall seconds (`batch.json` `run_s`), the scorer's (`score_s`), the run folder's bytes, the
outcome class, and the law calls over their budget (`timing.json` `law_call_s` against `law_budget_s`, where the
runner writes them). The batch: its wall clock from the first job's start to the last job's end, and the processes
busy on average (the jobs' seconds over that wall clock, the runner's alone and with the scorer's). Tables by law, by
frame and by tier.

The projection (`project`): a matrix given as structure counts by frame and by linear or level-rule tiers, each with
`runs_per_structure` runs. Its assumptions, printed with it:
- a run takes the pilot's mean job seconds (runner and scorer) of its frame and kind of tier (linear, or with a level
  rule), measured at the pilot's concurrency; a frame with no linear structure in the pilot takes its level-rule
  mean times the pilot's linear-over-level-rule ratio, pooled over the frames that have both;
- the batch keeps `workers` processes busy, with at most `big_at_once` runs of the big frame at once, so its wall
  clock is at least the larger of all job seconds over `workers` and the big frame's job seconds over `big_at_once`;
  the estimate divides that bound by the pilot's measured share of busy workers;
- run folders take the pilot's mean bytes of their frame (no record); a problem folder takes the size measured on the
  problems folder for its frame.
"""
import argparse
import collections
import glob
import json
import os
import sys
import time

BIG = '24x12'


def frame_of(problem):
    return problem.split('_s')[0].split('-')[1]


def tier_of(problem):
    parts = problem.rsplit('_s', 1)[0].split('-')
    return '-'.join(parts[2:]) if len(parts) > 2 else 'linear'


def folder_bytes(d):
    return sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(d) for f in fs)


def runs_of(batch):
    out = []
    for b in sorted(glob.glob(os.path.join(batch, '*', '*', 'batch.json'))):
        d = os.path.dirname(b)
        info = json.load(open(b))
        problem = os.path.basename(os.path.dirname(d))
        row = dict(case_id=info['case_id'], problem=problem, frame=frame_of(problem), tier=tier_of(problem),
                   law=info['case_id'].split('__')[2], run_s=info.get('run_s'), score_s=info.get('score_s') or 0.0,
                   started=time.mktime(time.strptime(info['started'], '%Y-%m-%dT%H:%M:%S')),
                   bytes=folder_bytes(d), exit=info.get('runner_exit'), failed=info.get('failed'),
                   outcome=None, reason=None, over_budget=0, law_calls=0, law_call_max_s=None)
        rp = os.path.join(d, 'run.json')
        if os.path.exists(rp):
            o = json.load(open(rp))['outcome']
            row.update(outcome=o['class'], reason=o.get('reason'), detail=o.get('detail'))
        tp = os.path.join(d, 'timing.json')
        if os.path.exists(tp):
            t = json.load(open(tp))
            calls = [(c, bd) for c, bd in zip(t.get('law_call_s') or [], t.get('law_budget_s') or []) if c is not None]
            row.update(law_calls=len(calls), over_budget=sum(1 for c, bd in calls if bd is not None and c > bd),
                       law_call_max_s=max((c for c, _ in calls), default=None),
                       law_call_max_share=max((c / bd for c, bd in calls if bd), default=None))
        out.append(row)
    return out


def table(rows, key):
    g = collections.defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    out = []
    for k in sorted(g):
        rs = g[k]
        s = [r['run_s'] for r in rs]
        out.append(dict(key=k, runs=len(rs), run_s_total=sum(s), run_s_mean=sum(s) / len(s), run_s_max=max(s),
                        score_s_mean=sum(r['score_s'] for r in rs) / len(rs),
                        bytes_total=sum(r['bytes'] for r in rs), bytes_mean=sum(r['bytes'] for r in rs) / len(rs),
                        law_faults=sum(1 for r in rs if r['outcome'] == 'law_fault'),
                        over_budget_calls=sum(r['over_budget'] for r in rs)))
    return out


def batch_clock(rows):
    t0 = min(r['started'] for r in rows)
    t1 = max(r['started'] + r['run_s'] + r['score_s'] for r in rows)
    wall = t1 - t0
    return dict(wall_s=wall, busy_runner=sum(r['run_s'] for r in rows) / wall,
                busy_jobs=sum(r['run_s'] + r['score_s'] for r in rows) / wall)


def problem_bytes(problems):
    by = collections.defaultdict(list)
    for p in os.listdir(problems):
        d = os.path.join(problems, p)
        if os.path.exists(os.path.join(d, 'problem.json')):
            by[frame_of(p)].append(folder_bytes(d))
    return {k: sum(v) / len(v) for k, v in by.items()}


def project(rows, mix, runs_per_structure, workers, big_at_once, busy_share, pbytes):
    """`mix`: {frame: {'linear': n, 'level': n}}. Returns the estimate and its parts."""
    sec = collections.defaultdict(list)
    byt = collections.defaultdict(list)
    for r in rows:
        k = (r['frame'], 'linear' if r['tier'] == 'linear' else 'level')
        sec[k].append(r['run_s'] + r['score_s'])
        byt[r['frame']].append(r['bytes'])
    mean = {k: sum(v) / len(v) for k, v in sec.items()}
    both = [f for f in {k[0] for k in mean} if (f, 'linear') in mean and (f, 'level') in mean]
    ratio = (sum(mean[(f, 'linear')] for f in both) / sum(mean[(f, 'level')] for f in both)) if both else 1.0
    total = big = 0.0
    runs = 0
    parts = {}
    run_bytes = 0.0
    prob_bytes = 0.0
    for f, m in mix.items():
        for kind, n in m.items():
            s = mean.get((f, kind))
            how = 'measured'
            if s is None and kind == 'linear' and (f, 'level') in mean:
                s, how = mean[(f, 'level')] * ratio, f'level-rule mean x {ratio:.3f}'
            if s is None:
                raise ValueError(f'no pilot runs for {f} {kind}')
            js = n * runs_per_structure
            runs += js
            total += js * s
            if f == BIG:
                big += js * s
            run_bytes += js * sum(byt[f]) / len(byt[f])
            prob_bytes += n * pbytes[f]
            parts[f'{f} {kind}'] = dict(structures=n, runs=js, job_s=s, how=how)
    bound = max(total / workers, big / big_at_once)
    return dict(runs=runs, job_s_total=total, big_job_s_total=big, bound_wall_s=bound,
                wall_s=bound / busy_share, busy_share=busy_share, linear_over_level=ratio, run_folders_bytes=run_bytes,
                problem_folders_bytes=prob_bytes, parts=parts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('batch')
    ap.add_argument('--problems', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--big-at-once', type=int, default=3)
    a = ap.parse_args(argv)
    rows = runs_of(a.batch)
    rep = dict(runs=len(rows), clock=batch_clock(rows), by_law=table(rows, 'law'), by_frame=table(rows, 'frame'),
               by_tier=table(rows, 'tier'),
               outcomes=dict(collections.Counter(r['outcome'] for r in rows)),
               law_faults=[dict(case_id=r['case_id'], detail=r.get('detail'), over_budget_calls=r['over_budget'],
                                law_call_max_s=r['law_call_max_s']) for r in rows if r['outcome'] == 'law_fault'],
               over_budget_runs=sum(1 for r in rows if r['over_budget']),
               law_call_max_s=max((r['law_call_max_s'] for r in rows if r['law_call_max_s'] is not None), default=None),
               problem_bytes=problem_bytes(a.problems), rows=rows)
    if a.out:
        json.dump(rep, open(a.out, 'w'), indent=1)
    c = rep['clock']
    print(f"PILOT: {len(rows)} runs, wall {c['wall_s']:.0f} s, busy {c['busy_runner']:.2f} runner / "
          f"{c['busy_jobs']:.2f} with the scorer, {rep['over_budget_runs']} runs with a call over its budget")
    return rep


if __name__ == '__main__':
    main()
    sys.exit(0)
