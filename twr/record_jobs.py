"""The MIMO TWR study's and audit's job lists for twr/batch.py, with each set's case files. Starts nothing.

    python twr/record_jobs.py --problems <study problems> --base <jobs folder> [--heldout <held-back problems>]

Each set is a folder <base>/<set>/ holding cases/<case_id>.json (written by twr/make_cases.py, checked against the
runner's schema) and jobs.json (a list of {problem, kind, ref, law, guard[, tag]}); <base>/sets.json lists every set,
its count and the batch command that runs it. The sets, for each version (the shipped runner's and, with the suffix
`_py`, the Python loop's):

  study            every job of the matrix (twr/plan.py) whose problem is in --problems, at the runs of record's guard
                   (`widened`), noise seed 11
  study_defaults   the default check: frames 12x6 and 6x6, every tier, the first two study seeds, every job of each,
                   at the product's protective defaults (`default`)
  study_repeat_<k> the repeat set, k = 1, 2, 3: every job of frame-6x6-realistic_s00 and of frame-12x6-strong_s01, each
                   with a noise seed of its own for k (crc32 of "<case_id>/repeat<k>"), to measure the run-to-run
                   spread the noise makes
  audit, audit_defaults, audit_repeat_<k>
                   the same on the held-back structures, only when --heldout is given (its folder is made by the
                   held-back generation; this script reads only its problem.json files to list the jobs)

A set whose problem lacks a reference is written without that job; the count of jobs left out is printed.
"""
import argparse
import json
import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_cases  # noqa: E402
import plan  # noqa: E402

DEFAULT_SYSTEMS = ('12x6', '6x6')
REPEATS = 3


def crc(s):
    return zlib.crc32(s.encode()) & 0x7FFFFFFF


def present(problems):
    return sorted(p for p in os.listdir(problems) if os.path.exists(os.path.join(problems, p, 'problem.json')))


def matrix_jobs(problems, version, structure_list):
    have = set(present(problems))
    js, nb = plan.jobs(problems, version, plan.GUARD, [p for p in structure_list if p in have])
    return js, nb


def default_jobs(all_jobs, seeds):
    keep = {plan.sid(r, t, s) for r in DEFAULT_SYSTEMS for t in plan.TIERS for s in seeds}
    return [dict(j, guard='default') for j in all_jobs if j['problem'] in keep]


def repeat_jobs(all_jobs, s0, s1, k):
    pick = {plan.sid('6x6', 'realistic', s0), plan.sid('12x6', 'strong', s1)}
    return [dict(j, tag=f'repeat{k}') for j in all_jobs if j['problem'] in pick]


def write_set(base, name, problems, jobs):
    d = os.path.join(base, name)
    cases = os.path.join(d, 'cases')
    for j in jobs:
        case = make_cases.make_case(problems, j['problem'], j['kind'], j['ref'], j['law'], j['guard'], None,
                                    j.get('tag'))
        if j.get('tag', '').startswith('repeat'):
            case['run']['noise']['seed'] = crc(f"{make_cases.case_id(j['problem'], j['kind'], j['ref'], j['law'], j['guard'])}/{j['tag']}")
        j['case_id'] = case['case_id']
        make_cases.write(case, cases)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'jobs.json'), 'w') as fh:
        json.dump(jobs, fh, indent=0)
    return dict(name=name, jobs=len(jobs), structures=len({j['problem'] for j in jobs}), problems=problems,
                cases=cases, jobs_file=os.path.join(d, 'jobs.json'))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--problems', required=True)
    ap.add_argument('--heldout', default=None)
    ap.add_argument('--base', required=True)
    ap.add_argument('--runs', default='<runs folder>', help='the --out to write into each batch command')
    ap.add_argument('--runner', default='<mtwr_run>', help='the shipped runner, for the batch commands')
    a = ap.parse_args(argv)
    base = os.path.abspath(a.base)
    if os.path.exists(os.path.join(base, 'sets.json')):
        sys.exit(f'{base} holds job lists already; write to a new folder')
    roots = [('study', os.path.abspath(a.problems), plan.structures(), plan.RANDOM_STUDY_SEEDS[:2])]
    if a.heldout:
        os.environ['TWR_HELD_BACK'] = '1'
        roots.append(('audit', os.path.abspath(a.heldout), plan.heldout_structures(), plan.HELD_BACK_SEEDS[:2]))
    sets, left = [], 0
    for version, suffix in (('hertzforge', ''), ('python', '_py')):
        for name, problems, slist, seeds in roots:
            js, nb = matrix_jobs(problems, version, slist)
            left += nb
            vs = [write_set(base, f'{name}{suffix}', problems, js),
                  write_set(base, f'{name}{suffix}_defaults', problems, default_jobs(js, seeds))]
            vs += [write_set(base, f'{name}{suffix}_repeat_{k}', problems, repeat_jobs(js, *seeds, k))
                   for k in range(1, REPEATS + 1)]
            for s in vs:
                s['version'] = version
                runner = a.runner if version == 'hertzforge' else 'twr/pyloop/run_case.py'
                s['batch_command'] = ['python', 'twr/batch.py', '--problems', problems, '--out', a.runs, '--name',
                                      s['name'], '--runner', runner, '--cases', s['cases'], '--jobs', s['jobs_file'],
                                      '--workers', '9', '--min-free-gb', '50']
                print(f"{s['name']}: {s['jobs']} jobs on {s['structures']} structures")
            sets += vs
    with open(os.path.join(base, 'sets.json'), 'w') as fh:
        json.dump(dict(sets=sets), fh, indent=1)
    print('TOTAL:', sum(s['jobs'] for s in sets), 'jobs in', len(sets), 'sets;', left, 'left out as not built')
    return 0


if __name__ == '__main__':
    sys.exit(main())
