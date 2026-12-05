"""The MIMO TWR suite's model (draft 0.1): the record grid, the three record kinds, the two reference kinds, the
full-level sizing rule, the reachable part, and the checks at generation. NumPy only. A copy is in every problem
folder, beside `reference_model.py`, so the folder alone remakes its references.

Every reference is the response of the structure as it is in service to a stated forcing, played from rest, stepped
as the engine's simulator plays it (`simulate`): a structure with a fitted discretization (the linear tier) by its
fitted modal filters (`fitted.py`, the Sine suite's restatement of the simulator's `fitted.rs`, copied beside this file
in a problem folder), every other structure by `reference_model.simulate_level`, so the level rule acts:

- `own`: the forcing is played on the structure's own shakers; the response at the controls is the reference and the
  forcing, at full level, is the ideal drive. Every channel can be reached exactly by some drive (that one).
- `field`: a derived structure is made for reference making only: the same modes, output shapes and simulator
  settings, with its drive shapes replaced by the output shapes at every held-out gauge (the gauges the law never
  sees), used as force points by reciprocity. It is passed to the unchanged stepper. The forcing is applied at those
  points; the response at the controls is the reference. The derived structure's `residual` is emptied (a
  shaker-to-gauge term with the shakers' column count) and its `feedthrough` set to 0 (a shaker term). The force
  scale is arbitrary and is fixed by the sizing rule. No ideal drive exists.

The reachable reference, stored for both kinds and the one a Field reference is judged against: on the record's own
lines inside the band (20 to 2 000 Hz), the reference projected on what the shakers can reach in the structure's exact
small-signal response at the controls as the simulator plays it (`small_signal_frf`: the fitted filters' response
for the linear tier, else `reference_model.discrete_frf` at amplitude ratio 0, delays and the equalized step
included), H H+ R per line (Moore-Penrose, unweighted, no regularization), zero outside the band. The
unreachable part is R minus that, per control, in percent of the control's rms about the mean.

The record grid: 131 072 frames at 8 192 Hz (16 s), a section of 129 024 frames (15.75 s) with 512 frames of rest
before it and 1 536 after (the response's ring-down). Each forcing channel is composed in the section, band-limited to
20 to 2 000 Hz on the section's lines, its mean removed, under 0.1 s cosine ramps, then padded:

- `stationary`: Gaussian random, independent per channel, flat in the band, at a steady level.
- `level`: the same kind of record under one slowly changing level common to every channel: eight equal stretches
  at levels (dB) a seeded order of 0, -3, -6, -9, -12, -3, -6, -9, joined in dB by 0.25 s raised cosines.
- `transient`: a stationary background at -12 dB with eight transients riding on it, at seeded times (at least 1 s
  apart, away from the ramps), common to every channel: each a 40 ms Hann burst of Gaussian noise, independent per
  channel, at four times the unit rms.

The forcing is seeded from the structure's seed, the frame's control count, the record kind and the reference kind,
never the tier, so a frame's tiers at one seed share one forcing.

The full-level sizing rule (Shock's rule applied to a record): the peak modal envelope per unit scale A from a play
small enough that the level rule does not act; the scale s at which the median over the article's modes (those
carrying a level rule, 20 to 2 000 Hz) of the rule's change of size at s A / a_ref equals the median |frequency
change| of the Random suite's full level (`level_targets.frequency_change` of the structure), by bisection between
1e-6 and 1e6. A full level beyond the rule's reachable change by at most REACH_TOL is sized to the reachable change;
beyond that, or a search that ends at its bound, is a refusal. A linear structure takes the scale of its realistic
member (same frame, seed, record kind and reference kind), so the tiers of a structure share one level.

Checks at generation (a refusal stops it): the structure's highest reachable frequency under the Nyquist frequency,
and the full-level forcing and the same 6 dB higher play to finite responses.

The construction is the research testbed's (`mtwr_gym.suite`, `references`, `structures`), moved here with its
numbers unchanged; the stepper of every structure but the linear tier is the reference model's own, to which the
testbed's compiled stepper is held to the last bit, so those references are the same to the last bit (the suite's
tests check it where the testbed's references are present). The testbed stepped the linear tier with the reference
model's triangle hold, which the simulator does not use; the linear tier's references differ from it.
"""
import copy
import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np

try:
    import reference_model as rm
except ImportError:                       # imported from the repository root's parent
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import reference_model as rm



def _load_fitted():
    """The simulator's fitted modal filters (the linear tier's step, `fitted.rs`), restated in the Sine suite's
    `sine/pyloop/fitted.py`: the copy beside this file in a problem folder, else the repository's."""
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, 'fitted.py'), os.path.join(os.path.dirname(here), 'sine', 'pyloop', 'fitted.py')):
        if os.path.isfile(p):
            spec = importlib.util.spec_from_file_location('twr_fitted', p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod, p
    raise ImportError('fitted.py: neither beside twr_model.py nor at sine/pyloop/fitted.py')


fitted, FITTED_PATH = _load_fitted()


class _FittedRun:
    def __init__(self, outputs, state, peak_envelope):
        self.outputs, self.state, self.peak_envelope = outputs, state, peak_envelope


def simulate(st, drive, fs, rows=None, **kw):
    """Step `drive` (samples, drives) through the structure as the engine's simulator plays it, from rest: a structure
    with a fitted discretization (the linear tier) by its fitted modal filters, every other structure by
    `reference_model.simulate_level`. Returns an object with `outputs` (samples, rows) and `peak_envelope` (zero for
    the fitted filters, which carry no level rule)."""
    if not fitted.is_fitted(st):
        return rm.simulate_level(st, drive, fs, rows=rows, **kw)
    rr = np.arange(st.n_outputs) if rows is None else np.asarray(rows, int)
    fm = fitted.FittedModal(st, rr, fs)
    y = fm.step(np.atleast_2d(np.asarray(drive, float)))
    return _FittedRun(y, fm.w.copy(), np.zeros(st.n_modes))


def small_signal_frf(st, f_hz, fs, rows=None):
    """The exact small-signal response of the structure as the engine's simulator plays it, (lines, rows, drives) per
    volt: the fitted filters' for the linear tier, else `reference_model.discrete_frf`."""
    if not fitted.is_fitted(st):
        return rm.discrete_frf(st, f_hz, fs, rows=rows)
    rr = np.arange(st.n_outputs) if rows is None else np.asarray(rows, int)
    return fitted.FittedModal(st, rr, fs).frf(f_hz)


MODEL_VERSION = '0.1-draft'
FS = 8192.0
N = 131072
PAD_PRE = 512
PAD_POST = 1536
SECTION = N - PAD_PRE - PAD_POST
RAMP_S = 0.1
BAND = (20.0, 2000.0)
KINDS = ('stationary', 'level', 'transient')
REF_KINDS = ('own', 'field')
LEVEL_STEPS_DB = (0.0, -3.0, -6.0, -9.0, -12.0, -3.0, -6.0, -9.0)
LEVEL_JOIN_S = 0.25
TRANSIENTS = 8
TRANSIENT_S = 0.040
TRANSIENT_GAIN = 4.0
TRANSIENT_BACKGROUND_DB = -12.0
TRANSIENT_GAP_S = 1.0
REACH_TOL = 1e-9
SIZE_BOUNDS = (1e-6, 1e6)
OVER_DB = 6.0                              # the finite-play check's margin over full level
TIER_OF_VARIANT = {'none': 'linear'}


class Refused(Exception):
    pass


# ---------------------------------------------------------------------------------------------- the structure
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Bench:
    """One structure as the suite uses it, loaded from a MIMO Random problem folder."""
    name: str             # the folder name, e.g. frame-6x6-strong_s30
    frame: str            # frame-6x6
    tier: str             # linear, realistic, strong (or a single-effect variant)
    seed: int
    st: object            # the reference model's Structure
    controls: np.ndarray  # output rows with role control
    held_out: np.ndarray  # output rows with role held_out
    sha256: str
    folder: str
    problem: dict

    @property
    def n(self):
        return self.controls.size

    @property
    def m(self):
        return self.st.n_drives


def folder_name(frame, tier, seed):
    suffix = '' if tier == 'linear' else '-' + tier
    return f'{frame}{suffix}_s{seed:02d}'


def load(folder):
    """A Random problem folder's structure, checked by SHA-256 against the problem's own record, and refused when a
    mode can reach the Nyquist frequency (the simulator's bound)."""
    meta = rm.load_json(os.path.join(folder, 'problem.json'))
    path = os.path.join(folder, meta['structure']['file'])
    got = sha256(path)
    want = meta['structure']['sha256']
    if got != want:
        raise Refused(f'{os.path.basename(folder)}: structure.json hashes to {got}, its problem record says {want}')
    st = rm.load_structure(path)
    s = meta['structure']
    if s['seed'] != st.raw['seed']:
        raise Refused(f'{os.path.basename(folder)}: seed {st.raw["seed"]} in the structure, {s["seed"]} in the record')
    frame = s['id'].split('-')[0] + '-' + s['id'].split('-')[1]
    tier = TIER_OF_VARIANT.get(s['variant'], s['variant'])
    fmax = rm.max_frequency(st)
    if np.any(fmax >= 0.5 * FS) or np.any(st.f_hz <= 0):
        raise Refused(f'{os.path.basename(folder)}: a mode can reach {float(fmax.max()):.1f} Hz, at or above the '
                      f'Nyquist frequency {0.5 * FS:.0f} Hz')
    return Bench(name=os.path.basename(os.path.normpath(folder)), frame=frame, tier=tier, seed=int(s['seed']), st=st,
                 controls=st.rows('control'), held_out=st.rows('held_out'), sha256=got, folder=folder, problem=meta)


def realistic_member(bench):
    return load(os.path.join(os.path.dirname(os.path.normpath(bench.folder)),
                             folder_name(bench.frame, 'realistic', bench.seed)))


def lm_rms(x):
    """rms about the mean of each row (or of a 1-D record)."""
    x = np.asarray(x, float)
    return np.sqrt(np.mean((x - x.mean(axis=-1, keepdims=True)) ** 2, axis=-1))


# ---------------------------------------------------------------------------------------------- the record kinds
def ramp(n, fs=FS, ramp_s=RAMP_S):
    w = np.ones(n)
    k = int(round(ramp_s * fs))
    r = 0.5 * (1 - np.cos(np.pi * np.arange(k) / k))
    w[:k] = r
    w[n - k:] = r[::-1]
    return w


def seed_list(bench, kind, ref_kind):
    return [int(bench.seed), int(bench.n), KINDS.index(kind), REF_KINDS.index(ref_kind), 29]


def _band_limit(x, fs=FS, band=BAND):
    X = np.fft.rfft(x, axis=1)
    f = np.fft.rfftfreq(x.shape[1], 1.0 / fs)
    X[:, (f < band[0]) | (f > band[1])] = 0.0
    return np.fft.irfft(X, x.shape[1], axis=1)


def level_envelope(rng, n=SECTION, fs=FS):
    """The `level` kind's common level, linear, (n,): eight stretches joined in dB."""
    levels = np.asarray(LEVEL_STEPS_DB)[rng.permutation(len(LEVEL_STEPS_DB))]
    edges = np.linspace(0, n, len(levels) + 1)
    t = np.arange(n)
    db = np.full(n, levels[0])
    k = int(round(LEVEL_JOIN_S * fs))
    for i in range(1, len(levels)):
        c = edges[i]
        x = np.clip((t - (c - k / 2)) / k, 0.0, 1.0)
        db = db + (levels[i] - levels[i - 1]) * 0.5 * (1 - np.cos(np.pi * x))
    return 10 ** (db / 20), levels


def transient_times(rng, n=SECTION, fs=FS):
    lo = int(round((RAMP_S + 0.2) * fs))
    hi = n - lo - int(round(TRANSIENT_S * fs))
    gap = int(round(TRANSIENT_GAP_S * fs))
    for _ in range(10000):
        t = np.sort(rng.integers(lo, hi, TRANSIENTS))
        if np.all(np.diff(t) >= gap):
            return t
    raise Refused('no transient times found')


def forcing(n_ch, kind, seeds, fs=FS):
    """The unit forcing (n_ch, N) of a record kind and its description."""
    rng = np.random.default_rng(seeds)
    g = rng.standard_normal((n_ch, SECTION))
    info = dict(record_kind=kind)
    if kind == 'stationary':
        x = g
    elif kind == 'level':
        env, levels = level_envelope(rng)
        x = g * env[None, :]
        info['levels_db'] = levels.tolist()
    elif kind == 'transient':
        x = g * 10 ** (TRANSIENT_BACKGROUND_DB / 20)
        times = transient_times(rng)
        k = int(round(TRANSIENT_S * fs))
        w = np.hanning(k + 2)[1:-1]
        for t0 in times:
            x[:, t0:t0 + k] += TRANSIENT_GAIN * w[None, :] * rng.standard_normal((n_ch, k))
        info['transient_times_s'] = (times / fs + PAD_PRE / fs).round(4).tolist()
    else:
        raise ValueError(kind)
    x = _band_limit(x, fs)
    x = (x - x.mean(axis=1, keepdims=True)) * ramp(SECTION, fs)[None, :]
    x = x / np.sqrt(np.mean(x ** 2))                     # unit rms over the section and the channels
    out = np.zeros((n_ch, N))
    out[:, PAD_PRE:PAD_PRE + SECTION] = x
    return out, info


def force_structure(bench):
    """The Field kind's derived structure: drive shapes replaced by the held-out gauges' output shapes (force points
    by reciprocity). For reference making only; not a structure of the set."""
    raw = copy.deepcopy(bench.st.raw)
    ho = [int(i) for i in bench.held_out]
    raw['n_drives'] = len(ho)
    raw['drives'] = [dict(id=f'force_at_{bench.st.outputs[i].get("id", i)}', note='held-out gauge as a force point')
                     for i in ho]
    for mo in raw['modes']:
        mo['drive_shape'] = [mo['output_shape'][i] for i in ho]
    sim = raw.setdefault('simulator', {})
    sim['residual'] = []
    sim['feedthrough'] = 0.0
    raw['derived_for'] = 'MIMO TWR Field reference making only; not a structure of the set'
    return rm.Structure(raw)


# ---------------------------------------------------------------------------------------------- the full level
def article_modes(st, band=BAND):
    """Modes carrying a level rule (not the suspension's) inside the band (Shock's rule)."""
    if st.rules is None:
        return np.zeros(st.n_modes, bool)
    return (st.reference_amplitude < 1e29) & (st.f_hz >= band[0]) & (st.f_hz <= band[1])


def effect_size(st, r):
    R = st.rules
    r = np.broadcast_to(np.asarray(r, float), st.f_hz.shape)
    return (R['drop'] * np.minimum(1.0, r) ** R['drop_exponent']
            + R['rise'] * np.minimum(R['rise_cap'], r) ** R['rise_exponent'])


def linear_peaks(st, u, fs=FS, step=None):
    """Peak modal envelope per unit scale, from a play small enough that the rule does not act."""
    step = step or simulate
    s = 1.0
    am = article_modes(st, (0.0, fs))
    for _ in range(3):
        run = step(st, (u * s).T, fs, rows=np.arange(min(1, st.n_outputs)))
        r = run.peak_envelope / st.reference_amplitude
        top = float(np.max(r[am])) if st.rules is not None else 0.0
        if top <= 1e-4:
            break
        s *= 1e-5 / top
    return run.peak_envelope / s


def size_full_level(st, u, name='', step=None):
    """The full-level scale of the unit forcing `u` played through `st` (module notes), and its record."""
    A = linear_peaks(st, u, step=step)
    am = article_modes(st)
    if not am.any():
        raise Refused(f'{name}: no mode carries a level rule in the band; a linear structure takes its realistic '
                      f'member\'s scale')
    want = float(np.median(np.abs(np.asarray(st.raw['level_targets']['frequency_change'])[am])))

    def med(s):
        return float(np.median(effect_size(st, s * A / st.reference_amplitude)[am]))
    lo, hi = LO0, HI0 = SIZE_BOUNDS
    reach = med(HI0)
    if want > reach * (1 + REACH_TOL):
        raise Refused(f'{name}: the full level\'s median change {want!r} is beyond the reachable change {reach!r}')
    capped = want > reach
    aim = reach if capped else want
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if med(mid) < aim else (lo, mid)
        if hi / lo < 1 + 1e-9:
            break
    s = float(np.sqrt(lo * hi))
    if s >= HI0 * (1 - 1e-6) or s <= LO0 * (1 + 1e-6):
        raise Refused(f'{name}: the full-level search ended at its bound (scale {s!r})')
    r = s * A / st.reference_amplitude
    rec = dict(random_median_change=want, median_change_linear=med(s), modes_counted=int(am.sum()),
               peak_ratio_p10_p50_p90_linear=[float(x) for x in np.percentile(r[am], [10, 50, 90])])
    if capped:
        rec.update(reachable_change=reach, sized_to='the reachable change (within REACH_TOL)')
    return s, rec


# ---------------------------------------------------------------------------------------------- the reachable part
def reachable_part(bench, R, fs=FS, band=BAND):
    """(reachable reference (n, N), unreachable percent per control): H H+ R on the record's band lines, H the exact
    small-signal response at the controls."""
    nr = R.shape[1]
    f = np.fft.rfftfreq(nr, 1.0 / fs)
    k = np.nonzero((f >= band[0]) & (f <= band[1]))[0]
    Rf = np.fft.rfft(R, axis=1)
    reach = np.zeros_like(Rf)
    for a in range(0, k.size, 4096):
        kk = k[a:a + 4096]
        H = small_signal_frf(bench.st, f[kk], fs, rows=bench.controls)        # (lines, n, m)
        Hp = np.linalg.pinv(H)                                                # (lines, m, n)
        reach[:, kk] = np.einsum('lnm,lmc,cl->nl', H, Hp, Rf[:, kk])
    Rr = np.fft.irfft(reach, nr, axis=1)
    base = lm_rms(R)
    un = 100 * lm_rms(R - Rr) / np.where(base > 0, base, 1.0)
    return Rr, un


def least_squares_drive(bench, R, fs=FS, band=BAND):
    """The small-signal least-squares drive of a reference, H+ R on the record's band lines (structure volts, (m, N)):
    the drive that plays the reachable reference in the small-signal model. The yardstick of a Field reference's
    drive, which has no ideal drive."""
    nr = R.shape[1]
    f = np.fft.rfftfreq(nr, 1.0 / fs)
    k = np.nonzero((f >= band[0]) & (f <= band[1]))[0]
    Rf = np.fft.rfft(R, axis=1)
    D = np.zeros((bench.m, Rf.shape[1]), complex)
    for a in range(0, k.size, 4096):
        kk = k[a:a + 4096]
        H = small_signal_frf(bench.st, f[kk], fs, rows=bench.controls)
        D[:, kk] = np.einsum('lmc,cl->ml', np.linalg.pinv(H), Rf[:, kk])
    return np.fft.irfft(D, nr, axis=1)


# ---------------------------------------------------------------------------------------------- at rest
REST_END_FRACTION = 1e-3                   # the engine's rest check: first and last sample at most this of the peak


def rest_window(frames=N, pad_pre=PAD_PRE, pad_post=PAD_POST):
    """The engine's own taper of a drive to rest, applied to the references: the outer half of the rest before the
    section rises from 0 at the first frame on a raised cosine, and the outer half of the rest after it falls to 0 at
    the last frame; 1 everywhere else (the section and the inner halves of the rests are untouched)."""
    w = np.ones(frames)
    u = pad_pre // 2
    w[:u] = 0.5 * (1 - np.cos(np.pi * np.arange(u) / u))
    t = pad_post // 2
    w[frames - t:] = 0.5 * (1 + np.cos(np.pi * np.arange(1, t + 1) / t))
    return w


def ends_at_rest(x, fraction=REST_END_FRACTION):
    """Per row: the first and the last sample at most `fraction` of the row's largest magnitude (the engine's check
    on a reference column)."""
    x = np.atleast_2d(x)
    bound = fraction * np.max(np.abs(x), axis=1)
    return (np.abs(x[:, 0]) <= bound) & (np.abs(x[:, -1]) <= bound)


def to_rest(d):
    """A reference made by `make` brought to rest: the reference, its held-out reference and its reachable reference
    each times `rest_window`, the readings of `info` that depend on them taken again on the tapered arrays, and how
    much the taper changed each (percent of the untapered rms about the mean, the largest over the channels)."""
    w = rest_window(d['R'].shape[1])
    out = dict(d)
    changed = {}
    for k in ('R', 'R_held_out', 'R_reach'):
        out[k] = d[k] * w
        b = lm_rms(d[k])
        changed[k] = float(np.max(100 * lm_rms(d[k] - out[k]) / np.where(b > 0, b, 1.0))) if d[k].size else 0.0
    R, Rr = out['R'], out['R_reach']
    base = lm_rms(R)
    un = 100 * lm_rms(R - Rr) / np.where(base > 0, base, 1.0)
    out['info'] = dict(d['info'], rms_mean=float(np.mean(base)), rms_per_control=base.tolist(),
                       peak_over_rms_max=float(np.max(np.max(np.abs(R), axis=1) / base)),
                       unreachable_pct=un.tolist(), unreachable_pct_max=float(un.max()),
                       unreachable_pct_rms=float(100 * np.sqrt(np.sum(lm_rms(R - Rr) ** 2) / np.sum(base ** 2))),
                       at_rest=dict(rule='rest_window: raised cosines over the outer half of each rest',
                                    end_fraction=REST_END_FRACTION, changed_pct_max=changed))
    return out


# ---------------------------------------------------------------------------------------------- one reference
def make(bench, kind, ref_kind, fs=FS, step=None, member=None):
    """One reference: dict with R (n, N), R_held_out (h, N), R_reach (n, N), ideal (m, N) or None, info.

    `member`: for a linear structure, its realistic member's Bench (loaded from beside it when None). `step`: the
    stepper (`simulate` when None: the engine simulator's step; any stepper equal to it to the last bit gives the
    same)."""
    if kind not in KINDS or ref_kind not in REF_KINDS:
        raise ValueError((kind, ref_kind))
    step = step or simulate
    st = bench.st if ref_kind == 'own' else force_structure(bench)
    u, finfo = forcing(st.n_drives, kind, seed_list(bench, kind, ref_kind), fs)
    if bench.tier == 'linear':
        rb = member or realistic_member(bench)
        rst = rb.st if ref_kind == 'own' else force_structure(rb)
        s, sizing = size_full_level(rst, u, rb.name, step=step)
        sizing = dict(sizing, from_member=rb.name)
    else:
        s, sizing = size_full_level(st, u, bench.name, step=step)
    rows = np.concatenate([bench.controls, bench.held_out])
    run = step(st, (u * s).T, fs, rows=rows)
    Y = run.outputs.T
    run6 = step(st, (u * s * 10 ** (OVER_DB / 20)).T, fs, rows=bench.controls)
    if not (np.all(np.isfinite(Y)) and np.all(np.isfinite(run6.outputs))):
        raise Refused(f'{bench.name} {kind} {ref_kind}: the full-level forcing or 6 dB over does not play to finite '
                      f'responses')
    n = bench.n
    R, Rh = Y[:n].copy(), Y[n:].copy()
    Rr, un = reachable_part(bench, R, fs)
    pk = (lambda rn: None if st.rules is None else dict(
        max=float(np.max(rn.peak_envelope / st.reference_amplitude)),
        p50_article=float(np.median((rn.peak_envelope / st.reference_amplitude)[article_modes(st)]))))
    info = dict(kind=kind, ref_kind=ref_kind, structure=bench.name, tier=bench.tier, frame=bench.frame,
                seed_list=seed_list(bench, kind, ref_kind), frames=N, section=SECTION, pad_pre=PAD_PRE,
                pad_post=PAD_POST, band_hz=list(BAND), forcing_channels=int(st.n_drives), forcing=finfo, scale=s,
                sizing=sizing, rms_mean=float(np.mean(lm_rms(R))), rms_per_control=lm_rms(R).tolist(),
                peak_over_rms_max=float(np.max(np.max(np.abs(R), axis=1) / lm_rms(R))),
                unreachable_pct=un.tolist(), unreachable_pct_max=float(un.max()),
                unreachable_pct_rms=float(100 * np.sqrt(np.sum(lm_rms(R - Rr) ** 2) / np.sum(lm_rms(R) ** 2))),
                peak_ratio_full=pk(run), peak_ratio_6db_over=pk(run6), finite_full_and_6db_over=True,
                held_out_rows=[int(i) for i in bench.held_out])
    return dict(R=R, R_held_out=Rh, R_reach=Rr, ideal=(u * s) if ref_kind == 'own' else None, info=info)


def clean(x):
    """A record made safe for JSON: arrays and NumPy scalars to Python values."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def dumps(x):
    return json.dumps(clean(x), indent=1)


# ---------------------------------------------------------------------------------------------- the seeds and the ladder
HELD_BACK_FIRST = 110                      # held-back structures: seeds 110 to 119, replacements from 120
TUNING_SEEDS = (30, 31, 40, 41)            # never scored


def is_held_back(seed):
    return int(seed) >= HELD_BACK_FIRST


SINGLE_EFFECT = ('_soft', '_hard')


def member_of(sid):
    """The structure whose full-level scale `sid` takes, or None when it is sized on its own: a linear structure
    takes its realistic member's (`frame-6x6_s00` -> `frame-6x6-realistic_s00`), a single-effect variant its
    two-effect member's at the same tier (`frame-6x6-strong_soft_s00` -> `frame-6x6-strong_s00`)."""
    base, sd = sid.rsplit('_s', 1)
    for e in SINGLE_EFFECT:
        if base.endswith(e):
            return f'{base[:-len(e)]}_s{sd}'
    if '-realistic' in base or '-strong' in base:
        return None
    return f'{base}-realistic_s{sd}'


LADDER = dict(levels_db=[-12.0, -9.0, -6.0, -3.0, 0.0], max_plays_a_rung=8, gate_pct=10.0, rung_rule='when_settled',
              what="the product's MIMO TWR defaults: a lower rung is left when the worst control's error has settled "
                   "(within 5 percent of the rung's best after at least two plays) or is still improving at the "
                   "rung's eighth play, and then only when the rung's best is at most 5 times the gate (otherwise the run "
                   "ends at that rung as not passed); full level is left only on a pass (every control's rms error about the mean "
                   "at most the gate); two rises in a row of more than 5 percent, or an error over 1.5 times the "
                   "rung's best, end the run as diverged; each play from rest")
DRIVE_HEADROOM_DB = 6.0                    # the ceiling over the yardstick drive's peak (1 engine volt)
