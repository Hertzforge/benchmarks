"""The agreement set's job list: cases run by both the shipped runner and the Python loop, then compared
(twr/agree/compare.py). Starts nothing.

    python twr/agree/jobs.py --problems <problems folder> --base <folder> [--structures a,b,...] [--max 120]

Every combination of record kind, reference kind and law (3 x 2 x 5 = 30) appears in turn, four times in the 120
cases of the default: the k-th case is combination k mod 30 on structure (k + k // 5 + k // 30) mod (structures) of
the list, so the laws are spread over the frames, every frame is in the set, and on ten structures a combination's
four cases are on four different structures. The first 60 cases are the same at any --max of 60 or more. The structures are those given, else the problems
present in --problems in name order (held-back ones never: their cases are refused). Writes <base>/cases/ (the cases,
by twr/make_cases.py) and <base>/jobs.json; both arms run the same jobs.json through twr/batch.py:

    python twr/batch.py --problems <p> --out <runs> --name agree_engine --runner <mtwr_run> --cases <base>/cases \
        --jobs <base>/jobs.json
    python twr/batch.py --problems <p> --out <runs> --name agree_python --runner twr/pyloop/run_case.py \
        --cases <base>/cases --jobs <base>/jobs.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import make_cases  # noqa: E402
import plan  # noqa: E402


def agreement_jobs(structures, n_max=120):
    combos = [(k, r, law) for k in plan.KINDS for r in plan.REFS for law in plan.LAWS]
    out, seen = [], set()
    for i in range(n_max):
        k, r, law = combos[i % len(combos)]
        p = structures[(i + i // len(plan.LAWS) + i // len(combos)) % len(structures)]
        if (p, k, r, law) in seen:                 # few structures: a combination already on this one
            continue
        seen.add((p, k, r, law))
        out.append(dict(problem=p, kind=k, ref=r, law=law, guard=plan.GUARD))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--problems', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--structures', default=None)
    ap.add_argument('--max', type=int, default=120)
    a = ap.parse_args(argv)
    ss = a.structures.split(',') if a.structures else sorted(
        p for p in os.listdir(a.problems) if os.path.exists(os.path.join(a.problems, p, 'problem.json')))
    js = agreement_jobs(ss, a.max)
    for j in js:
        case = make_cases.make_case(a.problems, j['problem'], j['kind'], j['ref'], j['law'], j['guard'])
        j['case_id'] = case['case_id']
        make_cases.write(case, os.path.join(a.base, 'cases'))
    with open(os.path.join(a.base, 'jobs.json'), 'w') as fh:
        json.dump(js, fh, indent=0)
    print(f'AGREEMENT SET: {len(js)} cases on {len(set(j["problem"] for j in js))} structures')
    return 0


if __name__ == '__main__':
    sys.exit(main())
