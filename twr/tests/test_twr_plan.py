"""The matrix, the job lists, the batch's ordering and the agreement comparison's tolerance."""
import json
import os

import pytest

import batch
import plan
import twr_model as tm
from agree import compare, jobs as agree_jobs


def test_the_matrix_counts():
    s = plan.structures()
    assert len(s) == 380 and len(set(s)) == 380
    assert len(plan.block_a()) == 300 and len(plan.block_d()) == 80
    js, nb = plan.jobs()
    assert len(js) == 380 * 3 * 2 * 5 and nb == 0
    assert {j['guard'] for j in js} == {'widened'}


def test_no_held_back_or_tuning_structure_is_in_the_matrix():
    for p in plan.structures():
        seed = int(p.rsplit('_s', 1)[1])
        assert not tm.is_held_back(seed) and seed not in tm.TUNING_SEEDS
    h = plan.heldout_structures()
    assert h and all(tm.is_held_back(int(p.rsplit('_s', 1)[1])) for p in h)
    assert set(h).isdisjoint(plan.structures())


def test_the_agreement_set_covers_every_combination_four_times_on_four_structures():
    ss = [f's{i}' for i in range(10)]
    js = agree_jobs.agreement_jobs(ss)
    assert len(js) == 120
    assert agree_jobs.agreement_jobs(ss, 30) == js[:30]       # the earlier sets are its first cases
    assert agree_jobs.agreement_jobs(ss, 60) == js[:60]
    combos = {}
    for j in js:
        combos.setdefault((j['kind'], j['ref'], j['law']), set()).add(j['problem'])
    assert len(combos) == 30 and all(len(v) == 4 for v in combos.values())
    assert {j['problem'] for j in js} == set(ss)
    assert len(agree_jobs.agreement_jobs(ss[:1])) == 30       # one structure: each combination once
    by_law = {}
    for j in js:
        by_law.setdefault(j['law'], set()).add(j['problem'])
    assert all(len(v) >= 5 for v in by_law.values())          # each law on several structures


def test_the_batch_spreads_big_systems_and_caps_its_workers():
    jobs = [dict(problem=f'frame-{"24x12" if i % 5 == 0 else "6x6"}_s{i:02d}') for i in range(20)]
    out = batch.interleave(jobs, lambda j: batch.system_of(j['problem']) == '24x12')
    assert sorted(map(str, out)) == sorted(map(str, jobs))
    assert batch.MAX_WORKERS == 9 and batch.DEFAULT_NICE == 10
    assert batch.runner_cmd('x.py', 10)[:3] == ['nice', '-n', '10']


def run(cls, e):
    return dict(outcome={'class': cls, 'final_worst_rms_error_pct': e, 'plays': 3})


def test_agreement_inside_its_tolerance():
    eng = {f'c{i}': run('completed', 8.0) for i in range(20)}
    py = {f'c{i}': run('completed', 8.0 * 10 ** (0.4 / 20)) for i in range(20)}
    r = compare.compare(eng, py)
    assert r['inside'] and r['outcome_same_pct'] == 100.0 and abs(r['error_median_abs_db'] - 0.4) < 1e-9


def test_agreement_outside_on_the_error():
    eng = {f'c{i}': run('completed', 8.0) for i in range(20)}
    py = {f'c{i}': run('completed', 8.0 * 10 ** (0.6 / 20)) for i in range(20)}
    assert not compare.compare(eng, py)['inside']


def test_agreement_outside_on_the_outcome():
    eng = {f'c{i}': run('completed', 8.0) for i in range(20)}
    py = dict(eng)
    py['c0'] = run('not_passed', 8.0)
    assert compare.compare(eng, py)['outcome_same_pct'] == 95.0 and compare.compare(eng, py)['inside']
    py['c1'] = run('diverged', 8.0)
    assert not compare.compare(eng, py)['inside']


def test_agreement_leaves_out_a_case_one_arm_lacks():
    eng = {'a': run('completed', 8.0), 'b': run('completed', 8.0)}
    r = compare.compare(eng, {'a': run('completed', 8.0)})
    assert r['cases'] == 1 and r['only_engine'] == ['b']
