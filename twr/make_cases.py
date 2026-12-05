"""Write `mtwr-case/1` cases (the runner's case format, its FORMAT_RUN.md) from MIMO TWR problem folders.

    python twr/make_cases.py --problems <problems folder> --out <cases folder> --jobs <jobs.json>
    python twr/make_cases.py --problems <problems folder> --out <cases folder> --problem frame-6x6_s00 \
        --kind stationary --ref own --law matrix [--guard widened]

Every path in a case is relative to the problems folder, which is the runner's `--root`. A case names the problem's
structure, its reference at the controls, and the held-out gauges with their full-level reference. A Field case also
names the reachable reference as `judge_reference`, so every error is judged against it (FORMAT_TWR.md section 3);
an Own case has none. `drive_gain` is the problem's (the yardstick drive's peak at full level, structure volts per
engine volt). The measurement noise is 1e-3 times the reference's rms over all controls, seed 11. The ladder, the
rung rule and the identification's level rule are the product's defaults (left out of the case). Each case is checked
against the runner's schema before it is written; the case file is `<case_id>.json`.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import case_schema  # noqa: E402
import twr_model as tm  # noqa: E402

NOISE_REL = 1e-3
NOISE_SEED = 11
LAWS = ('matrix', 'gradient', 'paired', 'followed', 'tempered')


def case_id(problem, kind, ref, law, guard='widened', tag=None):
    return f'{problem}__{kind}_{ref}__{law}__{guard}' + (f'__{tag}' if tag else '')


def joined(problem, spec):
    return dict(file=f'{problem}/{spec["file"]}', sha256=spec['sha256'])


def make_case(problems, problem, kind, ref, law, guard='widened', params=None, tag=None):
    """One case as a dict. Refuses a problem that is held back or a tuning structure (never scored)."""
    folder = os.path.join(problems, problem)
    meta = json.load(open(os.path.join(folder, 'problem.json')))
    if meta.get('held_back') and not os.environ.get('TWR_HELD_BACK'):
        raise tm.Refused(f'{problem}: a held-back structure; its cases are written only with TWR_HELD_BACK set')
    key = f'{kind}_{ref}'
    if key not in meta['references']:
        raise tm.Refused(f'{problem}: no {key} reference')
    rmeta = json.load(open(os.path.join(folder, meta['references'][key]['file'])))
    rf = rmeta['run_files']
    data = np.fromfile(os.path.join(folder, rmeta['files']['reference']['file']), '<f8')
    noise = float(NOISE_REL * np.sqrt(np.mean(data ** 2)))
    case = dict(schema='mtwr-case/1', case_id=case_id(problem, kind, ref, law, guard, tag),
                structure=dict(file=f'{problem}/{meta["structure"]["file"]}', sha256=meta['structure']['sha256']),
                controls=rmeta['controls'], held_out=rmeta['held_out'],
                grid=dict(fs_hz=rmeta['fs_hz'], record_len=rmeta['frames'],
                          section=[rmeta['section']['first'], rmeta['section']['frames']]),
                band_hz=rmeta['band_hz'], drive_gain=rmeta['drive_gain'],
                reference=joined(problem, rf['reference']),
                judge_reference=joined(problem, rf['judge_reference']) if ref == 'field' else None,
                held_out_reference=joined(problem, rf['held_out_reference']),
                run=dict(law=dict(id=law, params=dict(params or {})), guard=guard,
                         noise=dict(rms=noise, seed=NOISE_SEED)))
    errs = case_schema.check(case)
    if errs:
        raise tm.Refused(f'{case["case_id"]}: ' + '; '.join(errs))
    return case


def write(case, out):
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, case['case_id'] + '.json')
    with open(path, 'w') as fh:
        json.dump(case, fh, indent=1)
        fh.write('\n')
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--problems', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', default=None, help='a jobs.json from plan.py')
    ap.add_argument('--problem')
    ap.add_argument('--kind')
    ap.add_argument('--ref')
    ap.add_argument('--law')
    ap.add_argument('--guard', default='widened', choices=('widened', 'default'))
    a = ap.parse_args(argv)
    if a.jobs:
        jobs = json.load(open(a.jobs))
    else:
        jobs = [dict(problem=a.problem, kind=a.kind, ref=a.ref, law=a.law, guard=a.guard)]
    n = bad = 0
    for j in jobs:
        try:
            write(make_case(a.problems, j['problem'], j['kind'], j['ref'], j['law'], j.get('guard', 'widened'),
                            j.get('params'), j.get('tag')), a.out)
            n += 1
        except (tm.Refused, FileNotFoundError, KeyError) as ex:
            bad += 1
            print(f'REFUSED {j}: {ex}')
    print(f'CASES: {n} written, {bad} refused')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
