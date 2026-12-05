"""The reference synthesis without the set's data: the record kinds, the seeding, the members, the held-back refusal,
the sizing rule on a tiny structure, and (with the set's data and the research testbed's cached references named by
environment variables) the bit-identity of the suite's references with the testbed's."""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import make_twr_problem as mk
import tiny
import twr_model as tm

TWR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_grid_fills_a_power_of_two():
    assert tm.PAD_PRE + tm.SECTION + tm.PAD_POST == tm.N == 2 ** 17
    assert tm.FS == 8192.0 and tm.BAND == (20.0, 2000.0)


def test_forcing_is_unit_rms_band_limited_and_padded():
    for kind in tm.KINDS:
        u, info = tm.forcing(3, kind, [0, 3, tm.KINDS.index(kind), 0, 29])
        assert u.shape == (3, tm.N)
        assert np.all(u[:, :tm.PAD_PRE] == 0) and np.all(u[:, tm.PAD_PRE + tm.SECTION:] == 0)
        assert abs(np.sqrt(np.mean(u[:, tm.PAD_PRE:tm.PAD_PRE + tm.SECTION] ** 2)) - 1) < 1e-12
        X = np.abs(np.fft.rfft(u[:, tm.PAD_PRE:tm.PAD_PRE + tm.SECTION], axis=1))
        f = np.fft.rfftfreq(tm.SECTION, 1 / tm.FS)
        out = (f < 10) | (f > 2500)                          # the ramp spreads the band edges a little
        assert X[:, out].max() < 1e-3 * X.max()


def test_forcing_is_seeded_and_the_tier_is_not_in_the_seed():
    a, _ = tm.forcing(2, 'level', [5, 6, 1, 1, 29])
    b, _ = tm.forcing(2, 'level', [5, 6, 1, 1, 29])
    c, _ = tm.forcing(2, 'level', [5, 6, 1, 0, 29])
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    bench = type('B', (), dict(seed=7, n=6))()
    assert tm.seed_list(bench, 'transient', 'field') == [7, 6, 2, 1, 29]


def test_level_kind_has_its_eight_stretches():
    env, levels = tm.level_envelope(np.random.default_rng(3))
    assert sorted(levels.tolist()) == sorted(tm.LEVEL_STEPS_DB)
    edges = np.linspace(0, tm.SECTION, 9)
    for i, lv in enumerate(levels):
        mid = int(0.5 * (edges[i] + edges[i + 1]))
        assert abs(20 * np.log10(env[mid]) - lv) < 1e-9


def test_transients_are_apart_and_inside():
    t = tm.transient_times(np.random.default_rng(4))
    assert t.size == tm.TRANSIENTS
    assert np.all(np.diff(t) >= tm.TRANSIENT_GAP_S * tm.FS)
    assert t.min() > tm.RAMP_S * tm.FS and t.max() + tm.TRANSIENT_S * tm.FS < tm.SECTION - tm.RAMP_S * tm.FS


def test_members():
    assert tm.member_of('frame-6x6_s00') == 'frame-6x6-realistic_s00'
    assert tm.member_of('frame-6x6-realistic_s00') is None
    assert tm.member_of('frame-12x6-strong_s03') is None
    assert tm.member_of('frame-12x6-strong_soft_s03') == 'frame-12x6-strong_s03'
    assert tm.member_of('frame-6x6-realistic_hard_s01') == 'frame-6x6-realistic_s01'
    assert mk.order_with_members(['frame-6x6_s00', 'frame-6x6-realistic_soft_s00']) == [
        'frame-6x6-realistic_s00', 'frame-6x6_s00', 'frame-6x6-realistic_soft_s00']


def test_held_back_structures_are_refused_without_the_flag(tmp_path):
    assert tm.is_held_back(110) and tm.is_held_back(125) and not tm.is_held_back(35)
    with pytest.raises(tm.Refused, match='held-back'):
        mk.make(str(tmp_path / 'nowhere'), str(tmp_path / 'out'), 'frame-6x6-realistic_s110', ['stationary'], ['own'])
    assert not (tmp_path / 'out').exists()                 # nothing read, nothing written


def test_sizing_meets_the_random_full_level_on_a_tiny_structure(tmp_path):
    name = tiny.write_random_problem(str(tmp_path), 'realistic')
    bench = tm.load(str(tmp_path / name))
    u, _ = tm.forcing(bench.m, 'stationary', tm.seed_list(bench, 'stationary', 'own'))
    s, info = tm.size_full_level(bench.st, u)
    am = tm.article_modes(bench.st)
    want = float(np.median(np.abs(np.asarray(bench.st.raw['level_targets']['frequency_change'])[am])))
    A = tm.linear_peaks(bench.st, u)
    got = float(np.median(tm.effect_size(bench.st, s * A / bench.st.reference_amplitude)[am]))
    assert abs(got - want) <= 1e-8 * want
    assert tm.SIZE_BOUNDS[0] < s < tm.SIZE_BOUNDS[1]


def test_a_structure_that_reaches_nyquist_is_refused(tmp_path):
    name = tiny.write_random_problem(str(tmp_path), 'realistic')
    p = tmp_path / name / 'structure.json'
    st = json.load(open(p))
    st['modes'][-1]['f_hz'] = 4100.0
    json.dump(st, open(p, 'w'))
    meta = json.load(open(tmp_path / name / 'problem.json'))
    meta['structure']['sha256'] = tm.sha256(str(p))
    json.dump(meta, open(tmp_path / name / 'problem.json', 'w'))
    with pytest.raises(tm.Refused, match='Nyquist'):
        tm.load(str(tmp_path / name))


def test_a_structure_whose_hash_differs_is_refused(tmp_path):
    name = tiny.write_random_problem(str(tmp_path), 'realistic')
    p = tmp_path / name / 'structure.json'
    p.write_text(p.read_text().replace('"seed": 0', '"seed": 0 '))
    with pytest.raises(tm.Refused, match='hashes to'):
        tm.load(str(tmp_path / name))


def _at_rest(x, fraction=1e-3):
    """The engine's rest check, written out apart from the suite's: per row, |first| and |last| <= fraction * peak."""
    x = np.atleast_2d(x)
    peak = np.max(np.abs(x), axis=1)
    return bool(np.all(np.abs(x[:, 0]) <= fraction * peak) and np.all(np.abs(x[:, -1]) <= fraction * peak))


def test_the_rest_window_is_the_engines_taper():
    w = tm.rest_window()
    assert w.shape == (tm.N,) and w[0] == 0.0 and w[-1] == 0.0
    assert np.all(w[tm.PAD_PRE // 2:tm.N - tm.PAD_POST // 2] == 1.0)
    assert np.all(np.diff(w[:tm.PAD_PRE // 2 + 1]) > 0) and np.all(np.diff(w[tm.N - tm.PAD_POST // 2 - 1:]) < 0)
    u, t = tm.PAD_PRE // 2, tm.PAD_POST // 2
    assert w[u // 2] == 0.5 * (1 - np.cos(np.pi * (u // 2) / u))
    assert w[tm.N - t + t // 2 - 1] == 0.5 * (1 + np.cos(np.pi * (t // 2) / t))
    assert tm.REST_END_FRACTION == 1e-3


def test_the_rest_check_refuses_what_does_not_end_at_rest():
    x = np.sin(np.linspace(0, 20, 1000))[None, :] + 0.0
    x[0, 0] = 0.0
    x[0, -1] = 2e-3 * np.max(np.abs(x))
    assert not tm.ends_at_rest(x)[0] and not _at_rest(x)
    x[0, -1] = 0.5e-3 * np.max(np.abs(x))
    assert tm.ends_at_rest(x)[0] and _at_rest(x)


def test_to_rest_is_the_window_times_the_untapered_reference(tmp_path):
    """The taper is the only change: inside the window's flat part the tapered reference is the untapered one to the
    last bit, and everywhere it is the untapered one times the window to the last bit."""
    name = tiny.write_random_problem(str(tmp_path), 'realistic')
    bench = tm.load(str(tmp_path / name))
    d = tm.make(bench, 'stationary', 'field')
    r = tm.to_rest(d)
    w = tm.rest_window()
    flat = w == 1.0
    for k in ('R', 'R_held_out', 'R_reach'):
        assert np.array_equal(r[k], d[k] * w), k
        assert np.array_equal(r[k][:, flat], d[k][:, flat]), k
        assert np.all(tm.ends_at_rest(r[k])) and _at_rest(r[k]), k
    assert not _at_rest(d['R_reach'])                       # untapered, the reachable reference leaks into the rests
    assert r['info']['rms_per_control'] == tm.lm_rms(r['R']).tolist()
    assert 0 < r['info']['at_rest']['changed_pct_max']['R_reach'] < 5


def test_every_file_of_a_generated_problem_is_at_rest(tiny_problem):
    out, name = tiny_problem
    checked = _files_at_rest(os.path.join(out, name))
    assert checked == 2 * 3                                 # 2 references x (reference, held-out, reachable)


def _files_at_rest(folder):
    meta = json.load(open(os.path.join(folder, 'problem.json')))
    checked = 0
    for key, r in meta['references'].items():
        rec = json.load(open(os.path.join(folder, r['file'])))
        for mine in ('reference', 'held_out', 'reachable'):
            f = rec['files'][mine]
            x = np.fromfile(os.path.join(folder, f['file']), '<f8').reshape(f['shape'])
            assert _at_rest(x), (folder, key, mine)
            checked += 1
    return checked


# ------------------------------------------------------------------------------------------------ with the set's data
PROBLEMS = os.environ.get('TWR_PROBLEMS')            # a folder of generated MIMO TWR problems
TESTBED_CACHE = os.environ.get('MTWR_TESTBED_CACHE')  # the research testbed's cached references (suite/*.npz)
RANDOM = os.environ.get('TWR_RANDOM')                # the Random suite's problems, the structures' source


STEP_PREFIX = 4096      # frames of an Own reference stepped again to tell the step it was made on


def _step_of_problem(meta, st):
    """The step a problem was made on: the reference model for a structure with no fitted discretization; for the
    linear tier, the fitted modal filters, or the reference model's triangle hold (problems made before the fitted
    step), as its record states."""
    if not tm.fitted.is_fitted(st):
        return 'reference_model'
    return 'triangle_hold' if meta['level_rule_in_time'].startswith('reference_model.') else 'fitted'


def _step_of_cache(st, name, sha12, suffix, cache):
    """The step a testbed cache file was made on, which its name does not say (the suffix hashes the testbed's code):
    the reference model for a structure with no fitted discretization; for the linear tier, read from an Own
    reference of the same structure and suffix, whose stored drive is stepped again on both steps over its first
    `STEP_PREFIX` frames and compared with its response. None when no such reference is cached."""
    if not tm.fitted.is_fitted(st):
        return 'reference_model'
    for path in sorted(glob.glob(os.path.join(cache, f'{name}_*_own_{sha12}_{suffix}.npz'))):
        z = np.load(path, allow_pickle=True)
        u, R = z['ideal'][:, :STEP_PREFIX], z['R'][:, :STEP_PREFIX]
        rows = st.rows('control')
        for step, y in (('fitted', tm.simulate(st, u.T, tm.FS, rows=rows).outputs.T),
                        ('triangle_hold', tm.rm.simulate_level(st, u.T, tm.FS, rows=rows).outputs.T)):
            if np.max(np.abs(y - R)) <= 1e-9 * np.max(np.abs(R)):
                return step
    return None


def _testbed_reference(name, key, meta, st, cache, other_step=False):
    """The testbed's cache file for problem `name`'s reference `key`, made on the same step as the problem (or, with
    `other_step`, on another step: the falsification), or None. A cache may hold one file per step for a structure
    of the linear tier."""
    sha12 = meta['structure']['sha256'][:12]
    want = _step_of_problem(meta, st)
    for path in sorted(glob.glob(os.path.join(cache, f'{name}_{key}_{sha12}_*.npz'))):
        suffix = os.path.basename(path)[:-len('.npz')].rsplit('_', 1)[1]
        got = _step_of_cache(st, name, sha12, suffix, cache)
        if got is not None and (got != want) == other_step:
            return path
    return None


@pytest.mark.skipif(not PROBLEMS, reason='needs TWR_PROBLEMS')
def test_every_file_of_the_generated_problems_is_at_rest():
    folders = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(PROBLEMS, '*', 'problem.json')))
    assert folders and sum(_files_at_rest(f) for f in folders) > 0


@pytest.mark.skipif(not (PROBLEMS and TESTBED_CACHE), reason='needs TWR_PROBLEMS and MTWR_TESTBED_CACHE')
def test_references_equal_the_testbeds_bit_for_bit():
    """Every reference of every generated problem the testbed's cache also holds: R, the held-out reference and the
    reachable reference, before the taper equal to the testbed's to the last bit (on the frames the taper leaves
    alone, the file itself; on all frames, the file is the testbed's times the rest window to the last bit). Each is
    compared with the cache file made on the problem's own step; every step the cache holds a problem's references
    on must be compared."""
    w = tm.rest_window()
    flat = w == 1.0
    compared = 0
    steps_cached, steps_compared = set(), set()
    for pj in sorted(glob.glob(os.path.join(PROBLEMS, '*', 'problem.json'))):
        meta = json.load(open(pj))
        folder = os.path.dirname(pj)
        name = os.path.basename(folder)
        st = tm.load(folder).st
        for key, r in meta['references'].items():
            if glob.glob(os.path.join(TESTBED_CACHE, f"{name}_{key}_{meta['structure']['sha256'][:12]}_*.npz")):
                steps_cached.add(_step_of_problem(meta, st))
            hit = _testbed_reference(name, key, meta, st, TESTBED_CACHE)
            if hit is None:
                continue
            steps_compared.add(_step_of_problem(meta, st))
            z = np.load(hit, allow_pickle=True)
            rec = json.load(open(os.path.join(folder, r['file'])))
            for mine, theirs in (('reference', 'R'), ('held_out', 'R_held_out'), ('reachable', 'R_reach')):
                f = rec['files'][mine]
                x = np.fromfile(os.path.join(folder, f['file']), '<f8').reshape(f['shape'])
                assert np.array_equal(x[:, flat], z[theirs][:, flat]), (name, key, mine)
                assert np.array_equal(x, z[theirs] * w), (name, key, mine)
            compared += 1
    assert compared > 0 and steps_compared == steps_cached, (steps_compared, steps_cached)


@pytest.mark.skipif(not (PROBLEMS and TESTBED_CACHE and RANDOM),
                    reason='needs TWR_PROBLEMS, MTWR_TESTBED_CACHE and TWR_RANDOM')
def test_an_untapered_reference_equals_the_testbeds_bit_for_bit():
    """One reference made again before the taper, on every frame, equal to the testbed's to the last bit: the first
    generated problem sized on its own (no member) that the cache holds, its first reference, compared with the cache
    file made on the problem's own step."""
    for pj in sorted(glob.glob(os.path.join(PROBLEMS, '*', 'problem.json'))):
        meta = json.load(open(pj))
        folder = os.path.dirname(pj)
        name = os.path.basename(folder)
        if tm.member_of(name) is not None:
            continue
        st = tm.load(folder).st
        for key in meta['references']:
            hit = _testbed_reference(name, key, meta, st, TESTBED_CACHE)
            if hit is None:
                continue
            kind, ref = key.rsplit('_', 1)
            d = tm.make(tm.load(os.path.join(RANDOM, name)), kind, ref)
            z = np.load(hit, allow_pickle=True)
            for k in ('R', 'R_held_out', 'R_reach'):
                assert np.array_equal(d[k], z[k]), (name, key, k)
            return
    pytest.fail('no generated problem sized on its own is in the cache')


# ------------------------------------------------------------------------------------------- the linear tier's step
def _fitted_module():
    """The simulator's fitted modal filters, restated in the Sine suite (`sine/pyloop/fitted.py`), loaded apart from the
    suite's own loading of it."""
    import importlib.util
    p = os.path.join(os.path.dirname(TWR), 'sine', 'pyloop', 'fitted.py')
    spec = importlib.util.spec_from_file_location('fitted_for_test', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _linear_pair(tmp_path, fitted=True):
    tiny.write_random_problem(str(tmp_path), 'realistic')
    name = tiny.write_random_problem(str(tmp_path), 'none', fitted=fitted)
    return tm.load(str(tmp_path / name)), tm.load(str(tmp_path / 'frame-3x2-realistic_s00'))


def test_the_linear_tiers_references_are_the_engine_simulators_fitted_step(tmp_path):
    bench, member = _linear_pair(tmp_path)
    fit = _fitted_module()
    assert fit.is_fitted(bench.st)
    d = tm.make(bench, 'stationary', 'own', member=member)
    rows = np.concatenate([bench.controls, bench.held_out])
    y = fit.FittedModal(bench.st, rows, tm.FS).step(d['ideal'].T).T
    assert np.array_equal(d['R'], y[:bench.n]) and np.array_equal(d['R_held_out'], y[bench.n:])
    tri = tm.rm.simulate_level(bench.st, d['ideal'].T, tm.FS, rows=bench.controls).outputs.T
    assert np.max(tm.lm_rms(tri - d['R']) / tm.lm_rms(d['R'])) > 1e-2           # the triangle hold is not it


def test_the_linear_tiers_reachable_part_and_yardstick_are_on_the_fitted_step(tmp_path):
    bench, member = _linear_pair(tmp_path)
    fit = _fitted_module()
    R = np.random.default_rng(3).standard_normal((bench.n, 8192))
    f = np.fft.rfftfreq(8192, 1 / tm.FS)
    k = np.nonzero((f >= tm.BAND[0]) & (f <= tm.BAND[1]))[0]
    H = fit.FittedModal(bench.st, bench.controls, tm.FS).frf(f[k])
    Rf = np.fft.rfft(R, axis=1)
    want = np.zeros_like(Rf)
    want[:, k] = np.einsum('lnm,lmc,cl->nl', H, np.linalg.pinv(H), Rf[:, k])
    Rr, _ = tm.reachable_part(bench, R)
    assert np.max(np.abs(Rr - np.fft.irfft(want, 8192, axis=1))) <= 1e-12 * np.max(np.abs(Rr))
    D = np.zeros((bench.m, Rf.shape[1]), complex)
    D[:, k] = np.einsum('lmc,cl->ml', np.linalg.pinv(H), Rf[:, k])
    got = tm.least_squares_drive(bench, R)
    assert np.max(np.abs(got - np.fft.irfft(D, 8192, axis=1))) <= 1e-12 * np.max(np.abs(got))


def test_the_maker_and_the_loop_step_the_linear_tier_alike(tmp_path):
    """The maker's step and the Python loop's (`pyloop/stepper.py`) are one: the same samples and the same response, to
    the last bit. The loop's test holds the step to its own response and to the continuous response delayed."""
    from pyloop import stepper
    bench, _ = _linear_pair(tmp_path)
    d = np.random.default_rng(5).standard_normal((4096, bench.m))
    a = tm.simulate(bench.st, d, tm.FS, rows=bench.controls).outputs
    assert np.array_equal(a, stepper.simulate_level(bench.st, d, tm.FS, rows=bench.controls).outputs)
    f = np.arange(0.0, 4097.0)
    assert np.array_equal(tm.small_signal_frf(bench.st, f, tm.FS, rows=bench.controls),
                          stepper.discrete_frf(bench.st, f, tm.FS, rows=bench.controls))


def test_the_scorer_reads_the_linear_tier_on_the_fitted_step(tmp_path):
    import twr_scorer as sc
    bench, _ = _linear_pair(tmp_path)
    fit = _fitted_module()
    D = np.random.default_rng(4).standard_normal((bench.m, 8192))
    X = np.fft.rfft(D, axis=1)
    f = np.fft.rfftfreq(8192, 1 / tm.FS)
    k = np.nonzero((f >= 20.0) & (f <= 2000.0))[0]
    one = bench.controls[:1]                        # one control, two drives: H+ H is a projection that depends on H
    H = fit.FittedModal(bench.st, one, tm.FS).frf(f[k])
    x = X[:, k].T[:, :, None]
    want = np.sqrt(np.sum(np.abs(x) ** 2) / np.sum(np.abs((np.linalg.pinv(H) @ H) @ x) ** 2))
    got = sc.opposition(bench.st, D, tm.FS, (20.0, 2000.0), one)
    assert abs(got - want) <= 1e-12 * want


@pytest.mark.skipif(subprocess.run(['git', '-C', TWR, 'cat-file', '-e', '72b887a^{commit}'],
                                   capture_output=True).returncode != 0, reason='needs the repository at 72b887a')
def test_jointed_and_unfitted_problems_are_made_as_at_72b887a_to_the_bit(tmp_path):
    """The problem maker at 72b887a (before the linear tier's fitted step) and now, on a jointed structure and a modal
    structure with no fitted discretization: every array and record of the folders the same, byte for byte, apart
    from the copied code."""
    import tarfile
    import io
    random = tmp_path / 'random'
    tiny.write_random_problem(str(random), 'realistic')
    tiny.write_random_problem(str(random), 'none')
    old = tmp_path / 'old'
    arc = subprocess.run(['git', '-C', os.path.dirname(TWR), 'archive', '72b887a', 'reference_model.py', 'twr'],
                         capture_output=True, check=True).stdout
    tarfile.open(fileobj=io.BytesIO(arc)).extractall(old)
    args = ['--random', str(random), '--structures', 'frame-3x2-realistic_s00,frame-3x2_s00',
            '--kinds', 'stationary,transient', '--refs', 'own,field']
    for code, out in ((old / 'twr', tmp_path / 'p_old'), (TWR, tmp_path / 'p_new')):
        r = subprocess.run([sys.executable, os.path.join(str(code), 'make_twr_problem.py'), *args, '--out', str(out),
                            '--log', str(tmp_path / f'{out.name}.log')], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr + open(tmp_path / f'{out.name}.log').read()
    skip = {'twr_model.py', 'reference_model.py', 'fitted.py'}
    for d in ('frame-3x2-realistic_s00', 'frame-3x2_s00'):
        a, b = tmp_path / 'p_old' / d, tmp_path / 'p_new' / d
        fa = sorted(str(p.relative_to(a)) for p in a.rglob('*') if p.is_file() and p.name not in skip)
        fb = sorted(str(p.relative_to(b)) for p in b.rglob('*') if p.is_file() and p.name not in skip)
        assert fa == fb and len(fa) > 10
        for rel in fa:
            assert (a / rel).read_bytes() == (b / rel).read_bytes(), f'{d}/{rel}'
    # the folder alone remakes its references: its twr_model.py reads the fitted.py beside it
    folder = tmp_path / 'p_new' / 'frame-3x2_s00'
    assert (folder / 'fitted.py').read_bytes() == open(os.path.join(os.path.dirname(TWR), 'sine', 'pyloop',
                                                                     'fitted.py'), 'rb').read()
    code = 'import sys; sys.path.insert(0, "."); import twr_model; print(twr_model.FITTED_PATH)'
    r = subprocess.run([sys.executable, '-I', '-c', code], cwd=str(folder), capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == str(folder / 'fitted.py'), r.stderr
