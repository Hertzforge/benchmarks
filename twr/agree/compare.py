"""Compare the agreement set's two arms (the shipped runner's and the Python loop's runs of the same cases) against
the tolerance, which is fixed here before any run:

  outcome   the same `outcome.class` on at least 95 percent of the cases both arms ran
  error     the error reading `e` (the worst control's rms error on the last play at the highest rung reached,
            `outcome.final_worst_rms_error_pct`) within 0.5 dB in the median: the median over the cases of
            |20 log10(e_python / e_engine)| at most 0.5 dB (the signed median is reported beside it)

    python twr/agree/compare.py <engine batch folder> <python batch folder> [--out report.json]

Each batch folder is twr/batch.py's <out>/<name>/, its runs at <problem>/<case_id>/run.json. A case one arm lacks is
listed and left out of both readings. Exit status 0 when both readings are inside, 1 otherwise. The last line is
`AGREEMENT: <cases> cases, outcome <share> percent same, error median <dB> dB: inside|outside`.
"""
import argparse
import json
import math
import os
import sys

OUTCOME_SHARE_MIN = 95.0
ERROR_MEDIAN_DB_MAX = 0.5


def runs_of(folder):
    out = {}
    for p in sorted(os.listdir(folder)):
        d = os.path.join(folder, p)
        if not os.path.isdir(d):
            continue
        for c in sorted(os.listdir(d)):
            f = os.path.join(d, c, 'run.json')
            if os.path.isfile(f):
                out[c] = json.load(open(f))
    return out


def median(v):
    v = sorted(v)
    n = len(v)
    if n == 0:
        return None
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def compare(engine, python):
    """Two dicts case_id -> run file. Returns the report."""
    both = sorted(set(engine) & set(python))
    rows, same, ddb = [], 0, []
    for c in both:
        a, b = engine[c]['outcome'], python[c]['outcome']
        ea, eb = a.get('final_worst_rms_error_pct'), b.get('final_worst_rms_error_pct')
        d = (20 * math.log10(eb / ea) if ea and eb and ea > 0 and eb > 0 else None)
        s = a['class'] == b['class']
        same += s
        if d is not None:
            ddb.append(d)
        rows.append(dict(case_id=c, class_engine=a['class'], class_python=b['class'], same_class=s,
                         e_engine_pct=ea, e_python_pct=eb, e_diff_db=d, plays_engine=a.get('plays'),
                         plays_python=b.get('plays')))
    share = 100.0 * same / len(both) if both else 0.0
    med_abs = median([abs(x) for x in ddb])
    inside = bool(both) and share >= OUTCOME_SHARE_MIN and med_abs is not None and med_abs <= ERROR_MEDIAN_DB_MAX
    return dict(tolerance=dict(outcome_share_min_pct=OUTCOME_SHARE_MIN, error_median_abs_db_max=ERROR_MEDIAN_DB_MAX),
                cases=len(both), only_engine=sorted(set(engine) - set(python)),
                only_python=sorted(set(python) - set(engine)), outcome_same_pct=share,
                error_median_abs_db=med_abs, error_median_signed_db=median(ddb),
                error_cases=len(ddb), inside=inside, rows=rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('engine')
    ap.add_argument('python')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    rep = compare(runs_of(a.engine), runs_of(a.python))
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(rep, fh, indent=1)
    for r in rep['rows']:
        if not r['same_class'] or (r['e_diff_db'] is not None and abs(r['e_diff_db']) > ERROR_MEDIAN_DB_MAX):
            print(f"{r['case_id']}: {r['class_engine']} / {r['class_python']}, e {r['e_engine_pct']} / "
                  f"{r['e_python_pct']}")
    med = rep['error_median_abs_db']
    print(f"AGREEMENT: {rep['cases']} cases, outcome {rep['outcome_same_pct']:.1f} percent same, error median "
          f"{'none' if med is None else f'{med:.3f}'} dB: {'inside' if rep['inside'] else 'outside'}")
    return 0 if rep['inside'] else 1


if __name__ == '__main__':
    sys.exit(main())
