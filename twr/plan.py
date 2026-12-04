"""The MIMO TWR suite's matrix as code: which structures, which references, which laws. Writes the structure list and
the jobs file the batch reads.

    python twr/plan.py --out <folder> [--problems <problems folder>] [--version hertzforge|python]

Blocks (FORMAT_TWR.md section 8):
  A  frames 12x3, 12x6, 24x12, 6x6, 12x12 (controls x drives), linear, realistic and strong, the twenty study seeds:
     300 structures
  D  frames 12x6 and 6x6, softening only and hardening only at both tiers, the first ten study seeds: 80 structures
Each structure carries three record kinds (stationary, level, transient) by two reference kinds (own, field). A job is
(problem, record kind, reference kind, law, guard) for every law of the version, at the guard of the runs of record
(`widened`). With `--problems`, a reference the problem does not hold is left out and counted.

Two versions, each its own set of jobs: the shipped engine's runner (the runs of record for the five built-in laws)
and the Python loop (`twr/pyloop/run_case.py`), the same five laws on the same cases, for the agreement of the two and
as the base a law not built in the engine is compared on. Held-back structures (seeds 110 to 119, replacements from
120) are never in these lists: `heldout_structures` names them for the audit's own folder. Tuning seeds (30, 31, 40,
41) are never scored and never listed.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twr_model as tm  # noqa: E402

RANDOM_STUDY_SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 32, 33, 12, 13, 14, 15, 34, 17, 35, 19]   # the MIMO Random study's
RIGS_A = ['12x3', '12x6', '24x12', '6x6', '12x12']
RIGS_D = ['12x6', '6x6']
TIERS = [None, 'realistic', 'strong']
KINDS = list(tm.KINDS)
REFS = list(tm.REF_KINDS)
LAWS = ['matrix', 'gradient', 'paired', 'followed', 'tempered']
VERSIONS = {'hertzforge': LAWS, 'python': LAWS}
GUARD = 'widened'
HELD_BACK_SEEDS = list(range(tm.HELD_BACK_FIRST, tm.HELD_BACK_FIRST + 10))


def sid(rig, tier, seed, effect=None):
    return f'frame-{rig}' + (f'-{tier}' if tier else '') + (f'_{effect}' if effect else '') + f'_s{seed:02d}'


def block_a(seeds=RANDOM_STUDY_SEEDS):
    return [sid(r, t, s) for r in RIGS_A for t in TIERS for s in seeds]


def block_d(seeds=RANDOM_STUDY_SEEDS[:10]):
    return [sid(r, t, s, e) for r in RIGS_D for t in ('realistic', 'strong') for e in ('soft', 'hard') for s in seeds]


def structures():
    out = block_a() + block_d()
    assert not any(tm.is_held_back(int(p.rsplit('_s', 1)[1])) or int(p.rsplit('_s', 1)[1]) in tm.TUNING_SEEDS
                   for p in out)
    return out


def heldout_structures(seeds=HELD_BACK_SEEDS):
    """The audit's structures on the held-back seeds (block A on all of them, block D on all of them)."""
    return block_a(seeds) + block_d(seeds)


def jobs_for(p, problems=None, version='hertzforge', guard=GUARD):
    """The jobs of one problem in one version. With `problems`, a reference the problem does not hold is left out.
    Returns (jobs, left out as not built)."""
    held = None
    if problems is not None:
        meta = json.load(open(os.path.join(problems, p, 'problem.json')))
        held = set(meta['references'])
    out, nb = [], 0
    for kind in KINDS:
        for ref in REFS:
            for law in VERSIONS[version]:
                if held is not None and f'{kind}_{ref}' not in held:
                    nb += 1
                    continue
                out.append(dict(problem=p, kind=kind, ref=ref, law=law, guard=guard))
    return out, nb


def jobs(problems=None, version='hertzforge', guard=GUARD, structure_list=None):
    out, nb = [], 0
    for p in structure_list or structures():
        j, n = jobs_for(p, problems, version, guard)
        out += j
        nb += n
    return out, nb


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--problems', default=None)
    ap.add_argument('--version', default='hertzforge', choices=sorted(VERSIONS))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    js, nb = jobs(a.problems, a.version)
    open(os.path.join(a.out, 'structures.txt'), 'w').write(','.join(structures()) + '\n')
    json.dump(js, open(os.path.join(a.out, 'jobs.json'), 'w'), indent=0)
    print(len(structures()), 'structures,', len(js), 'jobs,', nb, 'not built')
    return 0


if __name__ == '__main__':
    sys.exit(main())
