"""The Python loop: parity with the product's law math crate, the built-in laws' mapping, the run file it writes,
and the whole chain (case, loop, record, scorer, batch) on the tiny structure."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from pyloop import harness, laws, parity, run_case as rc

TWR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = parity.TOL


def test_parity_with_the_crate_matrix_gradient_paired_and_prediction():
    rows = parity.crate_rows()
    assert len(rows) == 99
    assert all(r[2] < TOL for r in rows), [r for r in rows if not r[2] < TOL]


def test_parity_with_the_crate_followed_closed_loop():
    rows = parity.closed_loop_rows(os.path.join(parity.DATA, 'mimo_twr_followed_parity.json'), 'followed')
    assert len(rows) == 30 and all(r[2] < TOL for r in rows), [r for r in rows if not r[2] < TOL]


def test_parity_with_the_crate_tempered_closed_loop():
    rows = parity.closed_loop_rows(os.path.join(parity.DATA, 'mimo_twr_tempered_parity.json'), 'tempered')
    assert len(rows) == 45 and all(r[2] < TOL for r in rows), [r for r in rows if not r[2] < TOL]


def test_the_five_built_in_laws_and_their_research_names():
    assert laws.SHIPPED == {'matrix': 'matrix', 'gradient': 'gradient', 'paired': 'paired',
                            'followed': 'matrix_updating', 'tempered': 'gain_rule'}
    for law_id in laws.SHIPPED:
        assert laws.make_shipped(law_id).name == law_id
    with pytest.raises(ValueError):
        laws.make_shipped('k3')
    m = laws.make_shipped('matrix')
    assert m.params['gain'] == 0.25 and m.params['floor'] == 0.01


def test_paired_spreads_its_drives_over_the_controls():
    assert laws.pairing_rule('spread', 12, 3) == [0, 4, 8]
    assert laws.pairing_rule('spread', 6, 6) == [0, 1, 2, 3, 4, 5]
    assert laws.pairing_rule('in_order', 12, 3) == [0, 1, 2]


def test_growth_limits_are_the_tighter_of_the_guard_and_the_law():
    g = harness.GUARDS['runner_widened']
    a = harness.limits_of(g, harness.LAW_LIMITS['gradient'])
    assert (a.max_db_per_play, a.max_peak_db_per_play, a.floor_db) == (6.0, 6.0, 40.0)
    b = harness.limits_of(harness.GUARDS['runner_default'], harness.LAW_LIMITS['matrix'])
    assert (b.max_db_per_play, b.max_peak_db_per_play, b.floor_db) == (10.0, 10.0, 40.0)


def test_numbers_are_rounded_to_nine_digits_and_non_finite_is_null():
    assert rc.rounded([1.23456789012, float('nan'), float('inf'), np.float64(2.0), True, 3]) == [
        1.23456789, None, None, 2.0, True, 3]


@pytest.mark.parametrize('end,top,want', [
    ('completed', 0.0, ('completed', None)), ('rung_not_passed', 0.0, ('not_passed', None)),
    ('rung_not_passed', -6.0, ('rung_not_left', None)), ('diverged', -3.0, ('diverged', None)),
    ('envelope_abort', -12.0, ('tripped', 'envelope')), ('drive_ceiling', -9.0, ('tripped', 'drive_vpk')),
    ('not_finite', 0.0, ('station_fault', None)), ('first_drive', None, ('law_fault', None)),
])
def test_the_loops_ends_map_onto_the_run_files_classes(end, top, want):
    assert rc.outcome_of(dict(end=end, plays=[dict(rung_db=top)]), [-12.0, -9.0, -6.0, -3.0, 0.0]) == want


def test_a_refusal_at_the_start_is_the_engines_and_after_a_play_the_laws():
    lad = [-12.0, 0.0]
    assert rc.outcome_of(dict(end='refused', plays=[]), lad)[0] == 'refused_by_engine'
    assert rc.outcome_of(dict(end='refused', plays=[dict(rung_db=-12.0)]), lad)[0] == 'law_fault'


# ------------------------------------------------------------------------------------------------ the whole chain
SHORT = dict(rungs_db=[-6.0, 0.0], max_plays_per_rung=3)
COMMON = ('schema', 'source', 'producer', 'case_id', 'case_sha256', 'case', 'options', 'structure', 'grid',
          'reference', 'law', 'settings', 'outcome', 'plays')


@pytest.fixture(scope='module')
def tiny_cases(tiny_problem, tmp_path_factory):
    import make_cases
    root, name = tiny_problem
    d = tmp_path_factory.mktemp('cases')
    out = []
    for ref, law in (('own', 'matrix'), ('field', 'followed')):
        c = make_cases.make_case(root, name, 'stationary', ref, law)
        c['run']['ladder'] = dict(SHORT)
        out.append(make_cases.write(c, str(d)))
    return root, name, str(d), out


def test_a_run_through_the_loop_writes_the_run_format_and_the_scorer_reads_its_record(tiny_cases, tmp_path):
    import twr_scorer as sc
    root, name, _, cases = tiny_cases
    rd = str(tmp_path / 'run')
    assert rc.main([cases[0], '--root', root, '--out', rd, '--record']) in (0, 1)
    run = json.load(open(os.path.join(rd, 'run.json')))
    for k in COMMON:
        assert k in run, k
    assert run['schema'] == 'mtwr-run/1' and run['source'] == 'SIM'
    assert run['case']['run']['ladder'] == dict(SHORT, rung_rule='when_settled')
    assert run['settings']['exposure'] == dict(window=1024, hop=512, floor=0.1, overtest_db=3.0)
    assert 1 <= len(run['plays']) <= 6 and run['plays'][0]['kind'] == 'seed'
    for p in run['plays']:
        assert len(p['rms_error_pct']) == 3 and len(p['drive_peak_v']) == 2
        assert len(p['exposure']['short_time_db_held_out']) == 4
    assert open(os.path.join(rd, 'run.json')).read().count('\n') == 0           # compact
    card = sc.score(rd, root)
    rec = json.load(open(os.path.join(rd, 'record', 'record.json')))
    assert rec['files']['controls.f8'] == run['structure']['controls']          # the runner's layout
    if rec['play']['rung_db'] == 0.0:
        assert card['from_record']['taken']
        # the record's controls give the run file's own error to its nine digits
        mine = card['record_readings']['controls']['error']['rms_error_pct']
        last = [p for p in run['plays'] if p['full_level']][-1]['rms_error_pct']
        assert np.allclose(mine, last, rtol=1e-8)
        assert card['record_readings']['drive']['opposition_ratio'] >= 1 - 1e-9          # ||D|| / ||H+ H D|| >= 1
    else:
        assert not card['from_record']['taken']


def test_the_same_case_gives_the_same_run_file(tiny_cases, tmp_path):
    root, _, _, cases = tiny_cases
    a, b = str(tmp_path / 'a'), str(tmp_path / 'b')
    rc.main([cases[0], '--root', root, '--out', a])
    rc.main([cases[0], '--root', root, '--out', b])
    assert open(os.path.join(a, 'run.json'), 'rb').read() == open(os.path.join(b, 'run.json'), 'rb').read()


def test_a_case_is_refused_on_a_wrong_hash_and_a_non_empty_folder(tiny_cases, tmp_path):
    root, _, d, cases = tiny_cases
    c = json.load(open(cases[0]))
    c['reference']['sha256'] = '0' * 64
    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps(c))
    assert rc.main([str(bad), '--root', root, '--out', str(tmp_path / 'r1')]) == 2
    assert not (tmp_path / 'r1').exists()
    full = tmp_path / 'full'
    full.mkdir()
    (full / 'x').write_text('x')
    assert rc.main([cases[0], '--root', root, '--out', str(full)]) == 2


def test_the_batch_runs_the_loop_scores_and_ends_with_its_line(tiny_cases, tmp_path):
    root, name, d, cases = tiny_cases
    jobs = [dict(problem=name, kind='stationary', ref=r, law=l, guard='widened',
                 case_id=os.path.basename(c)[:-5]) for c, (r, l) in zip(cases, (('own', 'matrix'),
                                                                               ('field', 'followed')))]
    jf = tmp_path / 'jobs.json'
    jf.write_text(json.dumps(jobs))
    cmd = [sys.executable, os.path.join(TWR, 'batch.py'), '--problems', root, '--out', str(tmp_path / 'runs'),
           '--name', 'b', '--runner', os.path.join(TWR, 'pyloop', 'run_case.py'), '--cases', d, '--jobs', str(jf),
           '--workers', '2', '--nice', '0']
    q = subprocess.run(cmd, capture_output=True, text=True)
    assert q.returncode == 0, q.stderr
    log = open(tmp_path / 'runs' / 'b' / 'batch.log').read().splitlines()
    assert log[-1].endswith('BATCH END b: 2 done, 0 failed, 0 skipped')
    for j in jobs:
        rd = tmp_path / 'runs' / 'b' / name / j['case_id']
        card = json.load(open(rd / 'card.json'))
        assert card['case_id'] == j['case_id'] and card['batch']['name'] == 'b'
        assert json.load(open(rd / 'batch.json'))['runner_exit'] in (0, 1)
    q = subprocess.run(cmd, capture_output=True, text=True)                   # continued: nothing runs again
    assert open(tmp_path / 'runs' / 'b' / 'batch.log').read().splitlines()[-1].endswith(
        'BATCH END b: 0 done, 0 failed, 2 skipped')


# ------------------------------------------------------------------------------------------------ the engine's details
def test_the_engines_plateau_asks_only_of_the_last_step_and_excludes_exactly_the_fraction():
    e = [0.30, 0.20, 0.195]
    assert harness.stall_decision(e, [False, True, False], top=False) is None            # the testbed: both steps
    assert harness.stall_decision(e, [False, True, False], top=False, engine=True) == 'plateau'
    g = [1.0, 0.5, 0.625]                    # a change of exactly the fraction (0.25 here, exact in binary)
    assert harness.stall_decision(g, [False] * 3, top=False, fraction=0.25) == 'plateau'
    assert harness.stall_decision(g, [False] * 3, top=False, fraction=0.25, engine=True) is None


def test_divergence_is_judged_before_the_pass_under_the_engines_rules():
    assert harness.diverging([0.04, 0.07])                                                # over 1.5 times the best
    assert not harness.diverging([0.04, 0.05])
    assert harness.diverging([0.04, 0.045, 0.05])                                         # two rises over 5 %


def test_widened_has_the_runners_ceiling_in_the_cases_volts():
    assert harness.GUARDS['runner_widened']['ceiling_v'] == 1000.0
    assert harness.GUARDS['runner_default']['ceiling_v'] == 10.0


def test_an_own_case_answers_a_hold_under_widened_and_ends_held_under_default(tiny_cases, tmp_path, monkeypatch):
    root, _, _, cases = tiny_cases
    real = rc.lm.predict

    def out_of_reach(*a, **k):
        p = real(*a, **k)
        p['unreachable_pct'] = np.array(p['unreachable_pct'], float)
        p['unreachable_pct'][0] = 50.0
        return p
    monkeypatch.setattr(rc.lm, 'predict', out_of_reach)
    c = json.load(open(cases[0]))
    rc.main([cases[0], '--root', root, '--out', str(tmp_path / 'w')])
    w = json.load(open(tmp_path / 'w' / 'run.json'))
    assert w['prediction']['held'] and w['prediction']['hold_answered']
    assert w['prediction']['judged_reachable_controls'] == [c['controls'][0]] and w['outcome']['class'] != 'held'
    c['run']['guard'] = 'default'
    (tmp_path / 'd.json').write_text(json.dumps(c))
    assert rc.main([str(tmp_path / 'd.json'), '--root', root, '--out', str(tmp_path / 'd')]) == 1
    d = json.load(open(tmp_path / 'd' / 'run.json'))
    assert d['outcome']['class'] == 'held' and not d['prediction']['hold_answered']


def test_the_first_drive_check_reads_about_one_for_the_ideal_drive(tiny_problem):
    import twr_model as tm
    from pyloop import ident, lawmath as lm
    root, name = tiny_problem
    folder = os.path.join(root, name)
    bench = tm.load(folder)
    meta = json.load(open(os.path.join(folder, 'reference_stationary_own.json')))
    R = np.fromfile(os.path.join(folder, meta['files']['reference']['file']), '<f8').reshape(bench.n, -1)
    D = np.fromfile(os.path.join(folder, meta['files']['yardstick_drive']['file']), '<f8').reshape(bench.m, -1)
    model = ident.small_signal(bench, tm.FS)
    grid = lm.ModelGrid(model['df_hz'], model['H'], model['trusted'])
    r1 = harness.first_drive_ratio(grid, tm.FS, tm.BAND, np.ones(bench.n), D, R)
    assert 0.8 < r1 < 1.25, r1
    assert abs(harness.first_drive_ratio(grid, tm.FS, tm.BAND, np.ones(bench.n), 2 * D, R) - 2 * r1) < 1e-9 * r1
