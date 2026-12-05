"""The Python loop: parity with the product's law math crate, the built-in laws' mapping, the run file it writes,
and the whole chain (case, loop, record, scorer, batch) on the tiny structure."""
import itertools
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from pyloop import harness, laws, parity, run_case as rc

TWR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = parity.TOL
CLOSED_LOOP_TOL = parity.CLOSED_LOOP_TOL


def test_parity_with_the_crate_matrix_gradient_paired_and_prediction():
    rows = parity.crate_rows()
    assert len(rows) == 99
    assert all(r[2] < TOL for r in rows), [r for r in rows if not r[2] < TOL]


def test_parity_with_the_crate_followed_closed_loop():
    rows = parity.closed_loop_rows(os.path.join(parity.DATA, 'mimo_twr_followed_parity.json'), 'followed')
    bad = [r for r in rows if not r[2] < CLOSED_LOOP_TOL]
    assert len(rows) == 30 and not bad, bad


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
def test_the_engines_plateau_asks_only_of_the_last_step_and_takes_its_upper_end_only():
    e = [0.30, 0.20, 0.195]
    assert harness.stall_decision(e, [False, True, False], top=False) is None            # the testbed: both steps
    assert harness.stall_decision(e, [False, True, False], top=False, engine=True) == 'plateau'
    # the engine's `rung_step`: (1 - f) prior < e <= (1 + f) prior; f = 0.25 and prior 0.5 make both ends exact
    up, down = [1.0, 0.5, 0.625], [1.0, 0.5, 0.375]
    assert harness.stall_decision(up, [False] * 3, top=False, fraction=0.25, engine=True) == 'plateau'
    assert harness.stall_decision(down, [False] * 3, top=False, fraction=0.25, engine=True) is None
    assert harness.stall_decision(down, [False] * 3, top=False, fraction=0.25) == 'plateau'     # the testbed's


def test_the_engine_leaves_a_rung_as_improving_only_when_no_cap_acted_on_the_last_step():
    e = [0.5, 0.4, 0.3]
    assert harness.stall_decision(e, [False, False, True], top=False, max_plays=3) == 'improving'
    assert harness.stall_decision(e, [False, False, True], top=False, max_plays=3, engine=True) == 'exhausted'
    assert harness.stall_decision(e, [False, True, False], top=False, max_plays=3, engine=True) == 'improving'


def _flat_grid(gain, lines=4097, n=2):
    from pyloop import lawmath as lm
    H = np.zeros((lines, n, n), complex)
    H[:, np.arange(n), np.arange(n)] = gain
    return lm.ModelGrid(1.0, H, np.zeros((n, lines), bool))          # no line trusted


def test_the_first_drive_check_is_the_engines_every_line_every_element_and_the_peak_about_the_mean():
    rng = np.random.default_rng(5)
    D = rng.standard_normal((2, 8192)) + 0.5                          # a mean, as the response has
    R = D + 5.0                                                        # the same about the mean, far off it in all
    R[1] = 7.0                                                         # a flat reference reads 0
    r = harness.first_drive_ratio(_flat_grid(2.0), 8192.0, (20.0, 2000.0), np.ones(2), D, R)
    want = 2 * np.max(np.abs(D[0] - D[0].mean())) / np.max(np.abs(R[0] - R[0].mean()))
    assert abs(r - want) < 1e-12 * want and abs(r - 2.0) < 1e-12


def test_the_held_out_noise_is_a_stream_of_its_own(monkeypatch):
    asked = []
    real = np.random.default_rng

    def spy(s=None):
        asked.append(list(s) if isinstance(s, (list, tuple)) else s)
        return real(s)
    monkeypatch.setattr(harness.np.random, 'default_rng', spy)
    import types
    from pyloop import ident
    st = fitted_structure()
    bench = types.SimpleNamespace(st=st, controls=np.array([0, 1, 2]), n=3, m=2, name='t', tier='none', frame='',
                                  sha256='0')
    model = ident.small_signal(bench, 8192.0)
    R = 0.01 * real(1).standard_normal((3, 8192))
    law = laws.make('matrix')
    harness.run(bench, law, R, None, model, guard='runner_widened', seed=12, ladder=(0.0,), max_plays=1,
                held_out=dict(rows=[3, 4], reference=R[:2]), engine_rules=True)
    assert [12, 3] in asked and [12, 2] not in asked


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


def test_the_hold_is_judged_on_the_unreachable_part_and_the_untrusted_share_together(tiny_cases, tmp_path,
                                                                                       monkeypatch):
    """The engine holds a control on what is out of reach: the part unreachable on the trusted lines and the share on
    lines it does not trust, root of the sum of their squares (its `out_of_reach_pct`). A control under the gate on
    each alone and over it on both is held; the run file's `out_of_reach_pct` is that number."""
    root, _, _, cases = tiny_cases
    real = rc.lm.predict

    def shares(*a, **k):
        p = real(*a, **k)
        p['unreachable_pct'] = np.array(p['unreachable_pct'], float)
        p['not_judged_pct'] = np.array(p['not_judged_pct'], float)
        p['unreachable_pct'][:] = 1.0
        p['not_judged_pct'][:] = 1.0
        p['unreachable_pct'][0], p['not_judged_pct'][0] = 8.0, 8.0          # hypot 11.3 over the 10 percent gate
        return p
    monkeypatch.setattr(rc.lm, 'predict', shares)
    c = json.load(open(cases[0]))
    rc.main([cases[0], '--root', root, '--out', str(tmp_path / 'w')])
    w = json.load(open(tmp_path / 'w' / 'run.json'))
    assert w['prediction']['held'] and w['prediction']['held_controls'] == [c['controls'][0]]
    assert abs(w['prediction']['out_of_reach_pct'][0] - np.hypot(8.0, 8.0)) < 1e-6
    assert abs(w['prediction']['out_of_reach_pct'][1] - np.hypot(1.0, 1.0)) < 1e-6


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


# ------------------------------------------------------------------------------------------- the linear tier's step
def fitted_structure():
    """The tiny structure's article modes as a linear-tier structure, stepped by the simulator's fitted filters."""
    import tiny
    from pyloop import rm
    raw = tiny.structure('none')
    raw['modes'] = [m for m in raw['modes'] if m['f_hz'] >= 90.0]
    raw.update(n_modes=len(raw['modes']), rigid_modes=0)
    raw['simulator'].pop('step')
    raw['simulator']['discretization'] = dict(kind='fitted', band_hz=2200.0, taps=9, delay=4)
    return rm.Structure(raw)


def _rel(A, B):
    return float(np.max(np.linalg.norm(A - B, axis=(1, 2)) / np.linalg.norm(B, axis=(1, 2))))


def test_the_linear_tier_is_the_continuous_response_delayed_and_not_the_triangle_hold():
    from pyloop import rm, stepper
    st, fs, f = fitted_structure(), 8192.0, np.arange(20.0, 2001.0)
    cont = rm.frf(st, f, rows=[0, 1, 2]) * np.exp(-2j * np.pi * f * 4 / fs)[:, None, None]
    assert stepper.kind(st) == 'fitted'
    assert _rel(stepper.discrete_frf(st, f, fs, rows=[0, 1, 2]), cont) < 1e-3
    assert _rel(rm.discrete_frf(st, f, fs, rows=[0, 1, 2]), rm.frf(st, f, rows=[0, 1, 2])) > 1e-2


def test_the_linear_tiers_step_is_its_response_and_continues_from_its_state():
    from pyloop import stepper
    st, fs, N = fitted_structure(), 8192.0, 16384
    d = np.zeros((N, 2))
    d[0, 0] = 1.0
    y = stepper.simulate_level(st, d, fs, rows=[0, 1, 2]).outputs
    H = stepper.discrete_frf(st, np.fft.rfftfreq(N, 1 / fs), fs, rows=[0, 1, 2])[:, :, 0]
    assert np.max(np.abs(np.fft.rfft(y, axis=0) - H)) < 1e-6 * np.max(np.abs(H))
    a = stepper.simulate_level(st, d[:5000], fs, rows=[0, 1, 2])
    b = stepper.simulate_level(st, d[5000:], fs, rows=[0, 1, 2], state=a.state)
    assert np.array_equal(np.vstack([a.outputs, b.outputs]), y)
    assert np.array_equal(stepper.simulate_level(st, d, fs, rows=[0, 1, 2]).outputs, y)      # from rest again


def test_the_loop_plays_and_identifies_on_the_plant():
    import types
    from pyloop import ident, stepper
    assert harness.stepper is stepper and ident.stepper is stepper
    st = fitted_structure()
    bench = types.SimpleNamespace(st=st, controls=np.array([0, 1, 2]), n=3, m=2)
    m = ident.small_signal(bench, 8192.0)
    f = np.arange(m['H'].shape[0]) * m['df_hz']
    assert np.array_equal(m['H'], stepper.discrete_frf(st, f, 8192.0, rows=[0, 1, 2]))


@pytest.mark.skipif(not os.environ.get('TWR_RANDOM'), reason='needs the Random suite problems (TWR_RANDOM)')
def test_a_linear_structure_of_the_set_is_stepped_by_its_fitted_filters():
    from pyloop import rm, stepper
    st = rm.load_structure(os.path.join(os.environ['TWR_RANDOM'], 'frame-6x6_s00', 'structure.json'))
    rows = [i for i, o in enumerate(st.raw['outputs']) if o['role'] == 'control']
    f, fs = np.arange(20.0, 2001.0), 8192.0
    late = np.exp(-2j * np.pi * f * 4 / fs)[:, None, None]
    assert stepper.kind(st) == 'fitted'
    assert _rel(stepper.discrete_frf(st, f, fs, rows=rows), rm.frf(st, f, rows=rows) * late) < 1e-4
    assert _rel(rm.discrete_frf(st, f, fs, rows=rows), rm.frf(st, f, rows=rows)) > 0.1


def test_a_line_is_trusted_at_the_floor_as_the_engine_trusts_it():
    import types
    from pyloop import ident
    st = fitted_structure()
    bench = types.SimpleNamespace(st=st, controls=np.array([0, 1, 2]), n=3, m=2, name='t', sha256='0')
    R = 0.01 * np.random.default_rng(1).standard_normal((3, 8192))
    c = ident.random_h1(bench, 8192.0, R, 1e-3, 12, use_cache=False)['coherence'][0, 300]
    m = ident.random_h1(bench, 8192.0, R, 1e-3, 12, coherence_floor=c, use_cache=False)  # the same record again
    assert m['coherence'][0, 300] == c and m['trusted'][0, 300]


# ------------------------------------------------------------------------------- an engine run's model: --ident, --guard-ident
def _bench_of(root, case):
    import twr_model as tm
    from pyloop import rm
    st = rm.load_structure(os.path.join(root, case['structure']['file']))
    names = [o['name'] for o in st.raw['outputs']]
    ctl = np.array([names.index(x) for x in case['controls']])
    return tm, st, ctl


def write_engine_run(folder, root, case, turn=7, source='ideal_frf', scale=1.0, H=None, trusted=None):
    """An engine run folder as the runner's --write-model writes it (its FORMAT_RUN.md, as the second agreement's plan
    states it): run.json's keys the loop reads and law_identification.f8. By default the file holds the structure's
    exact small-signal response turned into the engine's alignment, per case volt."""
    import hashlib
    import types
    from pyloop import ident, stepper
    tm, st, ctl = _bench_of(root, case)
    fs, g = case['grid']['fs_hz'], case['drive_gain']
    bench = types.SimpleNamespace(st=st, controls=ctl, n=len(ctl), m=st.n_drives)
    m = ident.small_signal(bench, fs)
    L, n, nd = m['H'].shape
    f = np.arange(L) * m['df_hz']
    if H is None:
        H = m['H'] * np.exp(2j * np.pi * f * turn / fs)[:, None, None] * g * scale
    tr = np.ones((L, n)) if trusted is None else trusted
    cols = [f[:, None], H.real.reshape(L, -1), H.imag.reshape(L, -1), np.ones((L, n)), tr, np.ones((L, 1))]
    a = np.ascontiguousarray(np.concatenate(cols, axis=1), '<f8')
    os.makedirs(folder, exist_ok=True)
    a.tofile(os.path.join(folder, 'law_identification.f8'))
    sha = hashlib.sha256(a.tobytes()).hexdigest()
    run = dict(case_id=case['case_id'], grid=case['grid'],
               structure=dict(sha256=case['structure']['sha256'], controls=case['controls'],
                              drives=[d['name'] for d in st.raw['drives']]),
               settings=dict(drive_gain=float(f'{g:.9g}')),
               identification=dict(source=source, grid_points=2 * (L - 1), grid_df_hz=m['df_hz'], blocks=63,
                                   level_db=-12.0, control_level_db=[-11.0, -12.0, -13.0][:n],
                                   drive_vrms=[0.5] * nd, delay_turn_samples=turn,
                                   law_given=dict(file='law_identification.f8', sha256=sha, lines=L, controls=n,
                                                  limits=0, drives=nd, builds=1, columns=rc.LAW_GIVEN_COLUMNS,
                                                  units='output per case volt')))
    json.dump(run, open(os.path.join(folder, 'run.json'), 'w'))
    return m['H'], f


def test_an_engine_runs_model_is_read_per_structure_volt_with_its_turn(tiny_cases, tmp_path):
    root, _, _, cases = tiny_cases
    c = json.load(open(cases[0]))
    H, f = write_engine_run(str(tmp_path / 'e'), root, c, turn=7)
    _, st, _ = _bench_of(root, c)
    m = rc.engine_model(str(tmp_path / 'e'), c, [d['name'] for d in st.raw['drives']], c['grid']['fs_hz'])
    assert m['turn'] == 7 and m['given']['delay_turn_samples'] == 7 and m['trusted'].all()
    back = m['H'] * np.exp(-2j * np.pi * f * 7 / c['grid']['fs_hz'])[:, None, None]
    assert np.max(np.abs(back - H)) <= 1e-12 * np.max(np.abs(H))
    assert rc.turn_proof(str(tmp_path / 'e'), cases[0], root) < 1e-9
    write_engine_run(str(tmp_path / 'w'), root, c, turn=7, H=H * c['drive_gain'] *
                     np.exp(2j * np.pi * f * 6 / c['grid']['fs_hz'])[:, None, None])    # turned by one sample less
    assert rc.turn_proof(str(tmp_path / 'w'), cases[0], root) > 1e-3


@pytest.mark.parametrize('spoil', ['sha', 'size', 'turn', 'law_given', 'controls', 'drive_gain', 'structure'])
def test_an_engine_run_that_does_not_match_the_case_is_refused(tiny_cases, tmp_path, spoil):
    root, _, _, cases = tiny_cases
    c = json.load(open(cases[0]))
    d = str(tmp_path / 'e')
    write_engine_run(d, root, c)
    run = json.load(open(os.path.join(d, 'run.json')))
    f8 = os.path.join(d, 'law_identification.f8')
    if spoil == 'sha':
        a = np.fromfile(f8, '<f8')
        a[-3] += 1.0                                      # a trust entry of the last line: no other check sees it
        a.tofile(f8)
    elif spoil == 'size':
        open(f8, 'ab').write(b'\0' * 8)
    elif spoil == 'turn':
        del run['identification']['delay_turn_samples']
    elif spoil == 'law_given':
        run['identification']['law_given'] = None
    elif spoil == 'controls':
        run['structure']['controls'] = run['structure']['controls'][::-1]
    elif spoil == 'drive_gain':
        run['settings']['drive_gain'] *= 2
    elif spoil == 'structure':
        run['structure']['sha256'] = '0' * 64
    json.dump(run, open(os.path.join(d, 'run.json'), 'w'))
    assert rc.main([cases[0], '--root', root, '--out', str(tmp_path / 'o'), '--ident', d]) == 2
    assert rc.main([cases[0], '--root', root, '--out', str(tmp_path / 'p'), '--guard-ident', d]) == 2


def test_a_play_is_judged_advanced_by_the_turn(tiny_cases, tmp_path):
    root, _, _, cases = tiny_cases
    c = json.load(open(cases[0]))
    c['run']['noise']['rms'] = 0.0
    p = tmp_path / 'c.json'
    p.write_text(json.dumps(c))
    runs = {}
    for t in (0, 9):
        write_engine_run(str(tmp_path / f'e{t}'), root, c, turn=t)
        assert rc.main([str(p), '--root', root, '--out', str(tmp_path / f'o{t}'), '--ident', str(tmp_path / f'e{t}'),
                        '--record']) in (0, 1)
        runs[t] = json.load(open(tmp_path / f'o{t}' / 'run.json'))
    a, b = runs[0], runs[9]
    assert a['identification']['delay_turn_samples'] == 0 and b['identification']['delay_turn_samples'] == 9
    # the law is given the same structure in either alignment: the plays agree to the record's ends
    assert len(a['plays']) == len(b['plays'])
    for x, y in zip(a['plays'], b['plays']):
        assert np.allclose(x['rms_error_pct'], y['rms_error_pct'], rtol=1e-3)
    # the loop's own exact model, given the engine run's turn by --guard-ident, is the file's model: the same run
    assert rc.main([str(p), '--root', root, '--out', str(tmp_path / 'g9'), '--ident', 'small_signal',
                    '--guard-ident', str(tmp_path / 'e9')]) in (0, 1)
    g = json.load(open(tmp_path / 'g9' / 'run.json'))
    assert np.allclose([x['rms_error_pct'] for x in g['plays']], [x['rms_error_pct'] for x in b['plays']], rtol=1e-6,
                       atol=0.0)
    # unturned, the model is nine samples off the plays: the same law does worse
    write_engine_run(str(tmp_path / 'u'), root, c, turn=0)
    run_u = json.load(open(tmp_path / 'u' / 'run.json'))
    run_u['identification']['delay_turn_samples'] = 9
    json.dump(run_u, open(tmp_path / 'u' / 'run.json', 'w'))
    rc.main([str(p), '--root', root, '--out', str(tmp_path / 'ou'), '--ident', str(tmp_path / 'u')])
    u = json.load(open(tmp_path / 'ou' / 'run.json'))
    assert u['plays'][-1]['worst_rms_error_pct'] > 1.5 * b['plays'][-1]['worst_rms_error_pct']


def test_the_run_file_carries_the_engines_keys(tiny_cases, tmp_path):
    root, _, _, cases = tiny_cases
    c = json.load(open(cases[0]))
    d = str(tmp_path / 'e')
    tr = np.zeros((4097, 3))
    tr[20:2001] = 1.0                                     # the band's grid lines only, as the engine trusts
    write_engine_run(d, root, c, turn=3, trusted=tr)
    assert rc.main([cases[0], '--root', root, '--out', str(tmp_path / 'o'), '--ident', 'small_signal',
                    '--guard-ident', d, '--noise-seed', '13']) in (0, 1)
    r = json.load(open(tmp_path / 'o' / 'run.json'))
    i = r['identification']
    assert i['kind'] == 'small_signal' and i['guard_given']['delay_turn_samples'] == 3 and i['law_given'] is None
    assert i['level_db'] == -12.0 and i['drive_vrms'] == [0.5, 0.5] and i['trusted_pct'] == [100.0] * 3
    assert r['settings']['noise_seed'] == 13
    assert len(r['plays'][0]['first_drive_ratio']) == 3
    for p in r['plays']:
        assert len(p['engine_rms_error_pct']) == 3 and isinstance(p['limited'], bool)
        assert p['passed'] == (max(p['engine_rms_error_pct']) <= 10.0)


def test_the_loops_own_identification_reports_as_the_engine_does(tiny_cases, tmp_path):
    root, _, _, cases = tiny_cases
    c = json.load(open(cases[0]))
    rc.main([cases[0], '--root', root, '--out', str(tmp_path / 'o')])
    i = json.load(open(tmp_path / 'o' / 'run.json'))['identification']
    assert abs(i['level_db'] - np.mean(i['control_level_db'])) < 1e-6
    assert len(i['drive_vrms']) == 2 and i['drive_vrms'][0] > 0
    assert len(i['trusted_pct']) == 3 and i['delay_turn_samples'] == 0


def test_the_first_drive_check_reads_the_guard_model(tiny_cases, tmp_path):
    root, _, _, cases = tiny_cases
    c = json.load(open(cases[0]))
    write_engine_run(str(tmp_path / 'e'), root, c, turn=0, scale=20.0)     # the engine's model 20 times the structure
    assert rc.main([cases[0], '--root', root, '--out', str(tmp_path / 'o'), '--ident', 'small_signal',
                    '--guard-ident', str(tmp_path / 'e')]) == 1
    r = json.load(open(tmp_path / 'o' / 'run.json'))
    assert r['outcome']['class'] == 'law_fault' and not r['plays']
    assert 15.0 < max(r['outcome']['first_drive_ratio']) < 25.0


def test_a_field_run_reports_what_the_pass_judges(tiny_cases, tmp_path):
    root, _, _, cases = tiny_cases
    rc.main([cases[1], '--root', root, '--out', str(tmp_path / 'o')])
    r = json.load(open(tmp_path / 'o' / 'run.json'))
    assert r['settings']['judge_reachable'] and r['plays']
    for p in r['plays']:
        assert p['passed'] == (max(p['engine_rms_error_pct']) <= 10.0)
    assert any(p['engine_rms_error_pct'] != p['rms_error_pct'] for p in r['plays'])


def _leaving(engine_rules, gate, noise_rel=0.0, seed=11):
    import types
    from pyloop import ident
    st = fitted_structure()
    bench = types.SimpleNamespace(st=st, controls=np.array([0, 1, 2]), n=3, m=2, name='t', tier='none', frame='',
                                  sha256='0')
    model = ident.small_signal(bench, 8192.0)
    R = 0.01 * np.random.default_rng(1).standard_normal((3, 8192))
    return harness.run(bench, laws.make('matrix'), R, None, model, guard='runner_widened', ladder=(-6.0, 0.0),
                       max_plays=3, gate=gate, noise_rel=noise_rel, seed=seed, engine_rules=engine_rules)


def _drive_at_full(p):
    return np.array(p['drive_rms_v']) / 10 ** (p['rung_db'] / 20)


@pytest.mark.parametrize('gate,left,last', [(0.95, 'pass', 0), (0.10, 'plateau', 1)])
def test_the_engine_leaves_a_rung_from_its_last_play_corrected_by_the_law(gate, left, last):
    """The engine leaves a rung from its best play; when that is the last play (a pass, or a plateau or a leave as
    improving at the last play), the law corrects it as ever and the next rung starts from the corrected drive
    (the engine's rung step: "The best play the last: the law corrects it as ever"). The testbed's rule hands on the
    drive played. (The tiny structure's three controls on two drives: a random reference is out of reach, so at the
    10 percent gate the first rung is left on a plateau at its second play, its best.)"""
    out = _leaving(True, gate)
    assert out['rungs'][0]['left'] == left and out['rungs'][0].get('best_play', 1) == last + 1
    lp, nx = out['plays'][last], out['plays'][last + 1]
    assert lp['rung_db'] == -6.0 and nx['rung_db'] == 0.0
    assert lp['law_s'] is not None                                     # the law was called on the rung's last play
    assert np.max(np.abs(_drive_at_full(nx) / _drive_at_full(lp) - 1)) > 1e-6
    out = _leaving(False, gate)
    lp, nx = out['plays'][last], out['plays'][last + 1]
    assert lp['law_s'] is None and nx['rung_db'] == 0.0
    assert np.max(np.abs(_drive_at_full(nx) / _drive_at_full(lp) - 1)) < 1e-9


def test_the_engine_leaves_a_rung_from_an_earlier_best_play_as_it_was_played():
    """A plateau whose best play is not the last (noise makes the second play a little worse): the next rung starts
    from the best play's drive as it was played, and the law is not called again."""
    out = _leaving(True, 0.10, noise_rel=0.01, seed=9)
    assert out['rungs'][0]['left'] == 'plateau' and out['rungs'][0]['best_play'] == 1
    best, last, nx = out['plays'][0], out['plays'][1], out['plays'][2]
    assert last['law_s'] is None and nx['rung_db'] == 0.0
    assert np.max(np.abs(_drive_at_full(nx) / _drive_at_full(best) - 1)) < 1e-9


def _clamping(law, guard_limits):
    """The tiny structure on a reachable reference, so the law's step is large enough for its growth clamp to act."""
    import types
    from pyloop import ident, stepper
    st = fitted_structure()
    bench = types.SimpleNamespace(st=st, controls=np.array([0, 1, 2]), n=3, m=2, name='t', tier='none', frame='',
                                  sha256='0')
    model = ident.small_signal(bench, 8192.0)
    R = stepper.simulate_level(st, np.random.default_rng(1).standard_normal((2, 8192)).T, 8192.0,
                               rows=bench.controls).outputs.T
    guard = 'runner_widened'
    if guard_limits is not None:
        harness.GUARDS['_tight'] = dict(harness.GUARDS['runner_widened'], limits=guard_limits)
        guard = '_tight'
    try:
        return harness.run(bench, laws.make(law), R, None, model, guard=guard, ladder=(-6.0, 0.0), max_plays=6,
                           gate=0.05, noise_rel=0.0, seed=11, engine_rules=True, law_limits=harness.LAW_LIMITS[law])
    finally:
        harness.GUARDS.pop('_tight', None)


def test_a_play_is_limited_only_when_the_guards_cap_is_tighter_than_the_laws_own():
    """The engine caps the law's answer by its own limits after the law has clamped it by the law's own, and marks
    the play limited only when its cap acts (run.rs, `guarded`: `!c.used || !c.limited_by.is_empty()`). `gradient`
    clamps at its own 6 dB; under `widened` the engine's cap is 120 dB, so the clamp is the law's: the play it made
    is not limited, and the rung is left on a plateau at its second play. Under a guard of 3 dB, tighter than the
    law's own, the clamp is the guard's and the play is limited."""
    out = _clamping('gradient', None)
    assert out['plays'][0]['clamped_lines'] > 0                       # the law's own clamp acted on the step
    assert not any(p['limited'] for p in out['plays'])
    assert out['rungs'][0]['left'] == 'plateau' and out['rungs'][0]['plays'] == 2
    out = _clamping('gradient', (3.0, 3.0, 40.0))
    assert out['plays'][0]['clamped_lines'] > 0 and out['plays'][1]['limited']
    assert out['rungs'][0]['left'] is None
    assert harness.step_limited(dict(clamped_lines=0, peak_scale_min=0.9), (3.0, 3.0, 40.0), (6.0, 6.0, 40.0), True)
    assert not harness.step_limited(dict(clamped_lines=0, peak_scale_min=0.9), (3.0, 9.0, 40.0), (6.0, 6.0, 40.0),
                                    True)


def _watch_rs(target, own, Y, abort_frac, alarm_frac, points_out):
    """watch.rs's control loop, sample by sample, as written there (one block, every control to the end)."""
    pk = [min(np.max(np.abs(t - t.mean())), np.max(np.abs(o - o.mean()))) for t, o in zip(target, own)]
    trips, alarmed = [], []
    for c in range(Y.shape[0]):
        s = rs = 0.0
        row, al = 0, False
        abort, alarm = abort_frac * pk[c], alarm_frac * pk[c]
        for i in range(Y.shape[1]):
            v, r = Y[c, i], target[c, i]
            s += v
            rs += r
            e = abs((v - s / (i + 1)) - (r - rs / (i + 1)))
            if e > abort:
                row += 1
                if row >= max(points_out, 1):
                    trips.append((i, c, e))
                    break
            else:
                row = 0
            if e > alarm and not al:
                al = True
                alarmed.append((i, c))
    return min(trips) if trips else None, alarmed


@pytest.mark.parametrize('points_out', [1, 8, 64])
def test_the_envelope_watch_is_the_engines_sample_by_sample(points_out):
    """The loop's envelope watch against watch.rs restated sample by sample: about running means, on the target, the
    band a fraction of the target's peak no more than the reference's, and the trip at the points_out-th sample in a
    row over it."""
    rng = np.random.default_rng(4)
    own = rng.standard_normal((3, 4000))
    target = 0.6 * own + 0.1 * rng.standard_normal((3, 4000))
    drift = np.linspace(0, 1.5, 4000) * rng.standard_normal((3, 4000)) + np.r_[np.zeros(2000), np.ones(2000)]
    for (tg, ow), frac in itertools.product(((target, own), (own, target)), (0.5, 1.0, 3.0)):
        Y = tg + drift      # the second pair: a target whose peak is over the reference's, so the band is the latter's
        want, alarmed = _watch_rs(tg, ow, Y, frac, 0.25, points_out)
        trip, alarms = harness.engine_envelope(tg, ow, Y, frac, 0.25, points_out)
        if want is None:
            assert trip is None
            assert alarms == len(alarmed)
        else:
            assert (trip['frame'], trip['control']) == want[:2] and abs(trip['value'] - want[2]) < 1e-12
            assert alarms == len({c for i, c in alarmed if i < want[0]})


def _watched(decide_reachable, guard_abort=0.5):
    """The tiny structure's three controls on two drives and a random reference, mostly out of reach; the exact model,
    so the seed's response is the reachable part."""
    import types
    from pyloop import ident, lawmath as lm
    st = fitted_structure()
    bench = types.SimpleNamespace(st=st, controls=np.array([0, 1, 2]), n=3, m=2, name='t', tier='none', frame='',
                                  sha256='0')
    model = ident.small_signal(bench, 8192.0)
    R = 0.01 * np.random.default_rng(1).standard_normal((3, 8192))
    grid = lm.ModelGrid(model['df_hz'], model['H'], model['trusted'])
    reach = lm.predict(grid, 8192.0, (20.0, 2000.0), np.ones(3), R)['reachable']
    harness.GUARDS['_watch'] = dict(harness.GUARDS['runner_widened'], envelope_abort=guard_abort, envelope_samples=1)
    try:
        return harness.run(bench, laws.make('matrix'), R, None, model, guard='_watch', ladder=(-6.0, 0.0),
                           max_plays=2, gate=0.10, noise_rel=0.0, seed=11, engine_rules=True,
                           decide=reach if decide_reachable else None)
    finally:
        harness.GUARDS.pop('_watch', None)


def test_the_envelope_watch_judges_a_control_against_what_it_is_judged_against():
    """A control judged against the reachable reference is watched against it, with a band of the reachable
    reference's peak (the engine's `control_envelope`): a response that is the reachable part does not trip. Watched
    against the reference, the unreachable part trips it on the first play."""
    out = _watched(True)
    assert out['end'] != 'envelope_abort' and len(out['plays']) >= 2
    out = _watched(False)
    assert out['end'] == 'envelope_abort' and len(out['plays']) == 1
    t = out['plays'][0]['envelope_trip']
    assert t['value'] > t['bound'] and f"frame {t['frame']}" in out['end_detail']


def test_the_envelope_watch_trips_on_the_first_control_and_counts_alarms_before_the_trip():
    """Two controls over the abort band at the same frame: the trip is the first control's (the engine judges the
    controls in order). An excursion over the alarm band after the trip raises no alarm; one before it does."""
    target = np.tile(np.sin(np.arange(1000) * 0.05), (3, 1))
    Y = target.copy()
    Y[1, 50] += 0.4                       # over the alarm band (0.25) and under the abort band (1.0), before the trip
    Y[[0, 2], 100] += 5.0                 # over the abort band, both at frame 100
    Y[1, 200] += 0.4                      # over the alarm band, after the trip
    Y[0, 300] += 0.4
    trip, alarms = harness.engine_envelope(target, target, Y, 1.0, 0.25, 1)
    assert (trip['control'], trip['frame']) == (0, 100) and alarms == 1
