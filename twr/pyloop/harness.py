"""The harness: the product's level ladder, the guards, the plays and the readings.

The ladder (the product's TWR defaults, `crates/hertzforge-twr`): rungs at -12, -9, -6, -3 and
0 dB; at most 8 plays a rung; a rung is passed when every control's rms error about the mean is
at most 10 percent of its reference's rms about the mean; a rung not passed in 8 plays ends the
run (the product's gate fail aborts); a passed rung hands its drive to the next rung unchanged
(the product carries the converged drive forward). A play: the law's full-level drive times the
rung's factor is stepped through the structure (`stepper.simulate_level`, at the control rows; the `stepper` module),
from rest unless `carry_state`, Gaussian measurement noise is added at sigma = 1e-3 x the
full-level reference's rms over all controls (rng `default_rng([seed, 1])`, the Shock suite's
convention), and the response divided by the factor is what the law is given.

Guards, in two settings (`GUARDS`):

- `default`, the product's: the drive ceiling 5 V peak (refuse, never clip), on amplifier volts,
  with the amplifier gain set so the yardstick drive (the ideal drive of a reachable reference,
  else the model's prediction `lawmath.predict` first drive) peaks at 1 V at full level; checked
  on the full-level drive before each rung and on the played drive before each play. The law's
  growth caps 6 dB a line, 6 dB on the peak, 40 dB floor. The envelope abort: the error about the
  mean past 0.5 of the control's reference peak at that rung for 8 consecutive samples (the
  alarm, 0.25, is counted). The divergence stop: 3 consecutive rises of the worst control's rms
  error, each over 10 percent, both values above the 10 percent gate, on one rung.
- `widened`: no ceiling, growth caps at 120 dB (not a cap), no envelope abort, no divergence stop.

Ladder rules (`ladder_rule`). `stall` is the default, as the product's (its `when_settled` rung
rule); `pass` is kept as a setting.

- `pass` (the product's): a rung is left only on a pass; a rung not passed in 8 plays ends the run.
- `stall` (a diverging run must not climb the ladder; the
  rule and its numbers are in `stall_decision` and the constants above it): after each play not
  passed, in this order,
  1. diverged: the worst control's error at this rung has risen on two plays in a row, each rise
     by more than the plateau fraction over the play before (a rise inside the fraction is noise
     on a flat error and does not count), or stands
     more than `DIVERGE_RATIO` (1.5) times the rung's best; the run ends there (`end`
     `diverged`), and the record's `final` is the rung's best play (`final_last` the last);
  2. plateau (rungs below full level only): at least `PLATEAU_MIN_PLAYS` (2) plays at the rung,
     the last error within `PLATEAU_FRACTION` (5 percent, relative) of the best error before it,
     either side (no worse than 1.05 times it, and if better, by less than 5 percent), and no
     growth cap acted on the steps that made the last two drives (the guard that can act
     without ending a run; the guards that end a run end it first under either rule);
  3. at the eighth play of a rung below full level, not passed and not on a plateau: if the last
     error is the rung's best (still improving), the rung is left as on a plateau (`left`
     `improving`); otherwise the run ends (`rung_not_passed`).
  A rung left on a plateau or as improving hands on the drive of its best play (the one played
  at the lowest worst-control error), not its last. Full level is left only on a pass, as under
  `pass`, but the divergence end applies there too. Each rung records `left` (`pass`, `plateau`,
  `improving` or None) and, when not left on a pass, `best_play`.

The `ideal` arm (the yardstick) plays each rung once and is not stopped by the gate; whether it
would have passed is recorded. The published arm has no growth caps of its own whatever the setting; the other guards apply to
it as to every arm.
"""
import time

import numpy as np

from . import ident, lawmath as lm, laws, rm, stepper   # stepper: the runner's simulator's step

LADDER_DB = (-12.0, -9.0, -6.0, -3.0, 0.0)
MAX_PLAYS = 8
GATE = 0.10
NOISE_REL = 1e-3

# the stall rule (`stall_decision`)
PLATEAU_FRACTION = 0.05
PLATEAU_MIN_PLAYS = 2
DIVERGE_RISES = 2
DIVERGE_RATIO = 1.5


def diverging(errors, fraction=PLATEAU_FRACTION):
    """The stall rule's divergence end on the worst control's errors at a rung so far (the last the play just made):
    two rises in a row each over the plateau fraction, or the last over DIVERGE_RATIO times the rung's best."""
    e = list(errors)
    # a rise counts only when it exceeds the plateau fraction (measurement noise on a flat error is
    # not a rise)
    if len(e) > DIVERGE_RISES and all(b > a * (1.0 + fraction) for a, b in zip(e[-DIVERGE_RISES - 1:], e[-DIVERGE_RISES:])):
        return True
    return e[-1] > DIVERGE_RATIO * min(e)


def first_drive_ratios(grid, fs, D, reference):
    """Each control's first-drive ratio, as `first_drive_ratio` reads it (a list, as the engine's)."""
    N = reference.shape[1]
    f = np.arange(N // 2 + 1) * fs / N
    Y = np.einsum('lcr,rl->cl', grid.response_at(f), np.fft.rfft(D, axis=1))
    y = np.fft.irfft(Y, N, axis=1)
    pr = np.max(np.abs(reference - reference.mean(axis=1, keepdims=True)), axis=1)
    py = np.max(np.abs(y - y.mean(axis=1, keepdims=True)), axis=1)
    return np.where(pr > 0, py / np.where(pr > 0, pr, 1.0), 0.0)


def first_drive_ratio(grid, fs, band_hz, weights, D, reference):
    """The engine's first-drive check (the runner's `first_drive_ratios`): the model's response at the controls to the
    full-level first drive, on every line of the record (0 to half the rate), every element of the model taken as
    trusted and read as the law math reads it (`ModelGrid.response_at`); each control's peak about the mean over its
    reference's peak about the mean (0 for a flat reference); the largest over the controls. `band_hz` and `weights`
    are not used: the engine's check reads neither."""
    return float(np.max(first_drive_ratios(grid, fs, D, reference)))


def stall_decision(errors, capped, top, max_plays=MAX_PLAYS, fraction=PLATEAU_FRACTION, engine=False):
    """The stall rule after a play not passed. `errors`: the worst control's rms error of each
    play at this rung so far (the last is the play just made); `capped[i]`: whether a growth cap
    acted on the step that made play i's drive (same length); `top`: this is full level.
    `engine`: the engine's form (its `rung_step`): the plateau and the leave as improving both ask that no growth cap
    acted on the step that made the last drive (the testbed asks the plateau of the last two and the leave of none),
    and the plateau is (1 - fraction) prior < e <= (1 + fraction) prior, prior the best before the last (the testbed's
    takes both ends).
    Returns 'diverged', 'plateau', 'improving', 'exhausted' or None (play on)."""
    e = list(errors)
    best = min(e)
    if diverging(e, fraction):
        return 'diverged'
    if not top and len(e) >= PLATEAU_MIN_PLAYS:
        prior = min(e[:-1])
        near = ((1.0 - fraction) * prior < e[-1] <= (1.0 + fraction) * prior if engine
                else abs(e[-1] - prior) <= fraction * prior)
        if near and not capped[-1] and (engine or not capped[-2]):
            return 'plateau'
    if len(e) >= max_plays:
        return 'improving' if (not top and e[-1] == best and not (engine and capped[-1])) else 'exhausted'
    return None


GUARDS = {
    'default': dict(ceiling_v=5.0, limits=(6.0, 6.0, 40.0), envelope_abort=0.5, envelope_alarm=0.25,
                    envelope_samples=8, divergence=(3, 0.10, 0.10)),
    'widened': dict(ceiling_v=np.inf, limits=(120.0, 120.0, 40.0), envelope_abort=None, envelope_alarm=0.25,
                    envelope_samples=8, divergence=None),
}


# The runner's two guard settings (its FORMAT_RUN.md, `run.guard`), as near as this loop has them: the drive ceiling
# 10 V peak in both; growth caps 10 dB (default) or 120 dB (widened); the envelope abort at 0.5 of the control's
# reference peak for 1 sample (default) or 1.0 for 64 samples (widened); the setup's divergence count 3 (default) or
# off (widened).
GUARDS['runner_default'] = dict(first_drive_ratio=2.0, ceiling_v=10.0, limits=(10.0, 10.0, 40.0), envelope_abort=0.5, envelope_alarm=0.25,
                                envelope_samples=1, divergence=(3, 0.10, 0.10))
GUARDS['runner_widened'] = dict(first_drive_ratio=10.0, ceiling_v=1000.0, limits=(120.0, 120.0, 40.0), envelope_abort=1.0,
                                envelope_alarm=0.25, envelope_samples=64, divergence=None)

# Each built-in law's own growth limits (`hertzforge-law-sdk` `twr_mimo::builtin`): `matrix`, `followed` and
# `tempered` 120 dB a line, 120 dB a peak, floor 40 dB; `gradient` and `paired` the law math's 6, 6 and 40.
LAW_LIMITS = {'matrix': (120.0, 120.0, 40.0), 'followed': (120.0, 120.0, 40.0), 'tempered': (120.0, 120.0, 40.0),
              'gradient': (6.0, 6.0, 40.0), 'paired': (6.0, 6.0, 40.0)}


def limits_of(guard, law_limits=None):
    """The growth limits a law is given: the guard's, or with `law_limits` (a law's own, as LAW_LIMITS) the tighter of
    the two in each of the growth caps, and the law's own floor."""
    a, b, c = guard['limits']
    if law_limits is not None:
        a, b, c = min(a, law_limits[0]), min(b, law_limits[1]), law_limits[2]
    return lm.GrowthLimits(a, b, c, check=False)


def step_limited(ls, guard_limits, law_limits=None, engine=False):
    """Whether a growth cap acted on the step the law just made (`ls`, its `last_step`). The testbed's: the law's
    clamp acted. The engine's (`engine`): the engine caps the law's answer by its own limits, after the law has
    clamped it by the law's own (`guard_answer`), and marks the play limited only when that cap acts (its rung step's
    `guarded`: `!c.used || !c.limited_by.is_empty()`). The loop gives the law the tighter of the two
    (`limits_of`), so a clamp of the line cap or the peak cap is the engine's only when the guard's limit in that cap
    is tighter than the law's own; a clamp at the law's own limit is the law's."""
    if not ls:
        return False
    line, peak = ls.get('clamped_lines', 0) > 0, ls.get('peak_scale_min', 1.0) < 1.0
    if engine and law_limits is not None:
        line = line and guard_limits[0] < law_limits[0]
        peak = peak and guard_limits[1] < law_limits[1]
    return bool(line or peak)


def peak_about_mean(x):
    """Per row: the largest |x - the row's mean|."""
    x = np.atleast_2d(np.asarray(x, float))
    return np.max(np.abs(x - x.mean(axis=1, keepdims=True)), axis=1)


def engine_envelope(target, own, Y, abort_frac, alarm_frac, points_out):
    """The engine's envelope watch on one play (`watch.rs`, `BlockJudge::judge`; its bands from `run.rs`
    `control_envelope` and `watch_plan`), every array at full level (the watch's, at a rung, are all scaled alike).
    Each control's response and its target (the reachable reference for a control judged reachable, else its
    reference) are each taken about their running means over the play's frames so far, and the error is the
    absolute difference. The bands are fractions of `envelope_peak`, the target's peak about its mean but never
    more than the reference's (`own`; `REACHABLE_BAND_FACTOR` 1). A control trips at the `points_out`-th sample in
    a row over the abort band. (A widened tolerance grows both bands by the unreachable part; the loop answers a
    hold by judging reachable only, so no control is widened here.)
    Returns (trip, alarms): the earliest trip as dict(control, frame, value, bound), or None; and the number of
    controls over the alarm band at some frame before the trip."""
    target, Y = np.asarray(target, float), np.asarray(Y, float)
    k = np.arange(1, Y.shape[1] + 1)
    e = np.abs((Y - np.cumsum(Y, axis=1) / k) - (target - np.cumsum(target, axis=1) / k))
    pk = np.minimum(peak_about_mean(target), peak_about_mean(own))
    abort, alarm = abort_frac * pk[:, None], alarm_frac * pk[:, None]
    p = max(int(points_out), 1)
    over = e > abort
    c = np.cumsum(np.concatenate([np.zeros((over.shape[0], 1)), over], axis=1), axis=1)
    run_end = np.zeros_like(over)
    run_end[:, p - 1:] = (c[:, p:] - c[:, :-p]) >= p          # sample i ends p samples in a row over the band
    trip, last = None, Y.shape[1]
    for i in range(Y.shape[0]):
        hit = np.flatnonzero(run_end[i])
        if hit.size and hit[0] < last:
            last = int(hit[0])
            trip = dict(control=i, frame=last, value=float(e[i, last]), bound=float(abort[i, 0]))
    alarms = int(np.sum(np.any((e > alarm)[:, :last], axis=1)))
    return trip, alarms


def run_length_over(mask, k):
    """Per row: True where `mask` holds for at least k consecutive samples."""
    if mask.shape[1] < k:
        return np.zeros(mask.shape[0], bool)
    c = np.cumsum(np.concatenate([np.zeros((mask.shape[0], 1)), mask.astype(float)], axis=1), axis=1)
    return np.any(c[:, k:] - c[:, :-k] >= k, axis=1)


def band_error_pct(R, Y, band_hz, fs):
    """Per control: the rms of the error on the record's lines inside the band (the lines a law
    may change), in percent of the reference's rms about the mean."""
    E = np.fft.rfft(R - Y, axis=1)
    f = np.fft.rfftfreq(R.shape[1], 1.0 / fs)
    E[:, (f < band_hz[0]) | (f > band_hz[1])] = 0.0
    e = np.fft.irfft(E, R.shape[1], axis=1)
    r = R - R.mean(axis=1, keepdims=True)
    return (100 * np.sqrt(np.mean(e ** 2, axis=1)) / np.sqrt(np.mean(r ** 2, axis=1))).tolist()


THIRD_OCTAVES_HZ = tuple(float(1000 * 2 ** (k / 3)) for k in range(-17, 4))     # 20 Hz to 2 kHz centers


def spectral_readings(R, Y, band_hz, fs):
    """Where the error sits in frequency, summed over controls: the error's rms over the
    reference's rms in each third-octave band (percent), and the share of the band's error power
    held by the largest 5 percent of its 1 Hz bins."""
    f = np.fft.rfftfreq(R.shape[1], 1.0 / fs)
    pe = np.sum(np.abs(np.fft.rfft(R - Y, axis=1)) ** 2, axis=0)
    pr = np.sum(np.abs(np.fft.rfft(R, axis=1)) ** 2, axis=0)
    rel = []
    for c in THIRD_OCTAVES_HZ:
        sel = (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6)) & (f >= band_hz[0]) & (f <= band_hz[1])
        rel.append(float(100 * np.sqrt(pe[sel].sum() / pr[sel].sum())) if sel.any() and pr[sel].sum() > 0 else None)
    inb = (f >= band_hz[0]) & (f <= band_hz[1])
    bins = np.bincount(np.floor(f[inb]).astype(int), pe[inb])
    bins = np.sort(bins[bins > 0])[::-1]
    top = max(1, int(round(0.05 * bins.size)))
    return dict(third_octave_rel_err_pct=rel, top5pct_bins_share=float(bins[:top].sum() / bins.sum()) if bins.size else None)


EXPOSURE_WINDOW = 1024          # 0.125 s at 8 192 Hz: at most 1 percent of the 16 s record (525.2 4.2.2 b(3))
EXPOSURE_HOP = 512
EXPOSURE_FLOOR = 0.1            # a window counts where the reference's window rms is at least this times its rms
OVERTEST_DB = 3.0


def exposure(R, Yp, section=None):
    """Exposure of one play (screening plan section 5): the played response `Yp` (rows, frames)
    at the rung's level against the full-level reference `R`, per row. Short-time rms: windows of
    EXPOSURE_WINDOW samples at a hop of EXPOSURE_HOP inside `section` (a slice; the whole record if
    None), counted where the reference's window rms is at least EXPOSURE_FLOOR times the row's rms
    over the section; the largest ratio of the response's window rms to the reference's, dB. Peak:
    the response's largest absolute value over the reference's, dB, over the section. Returns
    (short-time dB per row, peak dB per row)."""
    if section is not None:
        R, Yp = R[:, section], Yp[:, section]
    nw = 1 + (R.shape[1] - EXPOSURE_WINDOW) // EXPOSURE_HOP
    idx = np.arange(nw)[:, None] * EXPOSURE_HOP + np.arange(EXPOSURE_WINDOW)[None, :]
    rw = np.sqrt(np.mean(R[:, idx] ** 2, axis=2))
    yw = np.sqrt(np.mean(Yp[:, idx] ** 2, axis=2))
    ok = rw >= EXPOSURE_FLOOR * np.sqrt(np.mean(R ** 2, axis=1, keepdims=True))
    with np.errstate(divide='ignore', invalid='ignore'):
        st = np.where(ok, 20 * np.log10(yw / np.where(rw > 0, rw, 1.0)), -np.inf)
        pk = 20 * np.log10(np.max(np.abs(Yp), axis=1) / np.max(np.abs(R), axis=1))
    return np.max(st, axis=1), pk


def readings(R, Y, weights=None):
    """Errors about the mean, at full level: per control rms and peak in percent of the
    reference's rms (and peak) about the mean; the energy-weighted global rms error in percent."""
    r = R - R.mean(axis=1, keepdims=True)
    e = (R - Y) - (R - Y).mean(axis=1, keepdims=True)
    rr = np.sqrt(np.mean(r ** 2, axis=1))
    er = np.sqrt(np.mean(e ** 2, axis=1))
    rp = np.max(np.abs(r), axis=1)
    ep = np.max(np.abs(e), axis=1)
    w = np.ones(R.shape[0]) if weights is None else np.asarray(weights, float)
    glob = float(100 * np.sqrt(np.sum(w * er ** 2) / np.sum(w * rr ** 2)))
    return dict(rms_err_pct=(100 * er / rr).tolist(), peak_err_pct=(100 * ep / rp).tolist(), global_rms_err_pct=glob)


def run(bench, law, reference, ideal, model, guard='widened', seed=11, carry_state=False, weights=None,
        band_hz=(20.0, 2000.0), fs=8192.0, ladder=LADDER_DB, max_plays=MAX_PLAYS, gate=GATE, noise_rel=NOISE_REL,
        models=None, spectral=False, ladder_rule='stall', stall_fraction=0.05, judge=None, held_out=None,
        exposure_section=None, law_limits=None, amp_gain=None, rung_leave_max=None, keep_last=False, decide=None,
        engine_rules=False, guard_model=None, turn=0):
    """One law through the ladder. `reference` (n, frames) at full level; `ideal` its ideal drive
    or None; `model` the identification dict (ident.small_signal / random_h1). `noise_rel` the
    measurement noise's sigma over the full-level reference's rms (0 for none). Returns a small
    dict: settings, one row per play, the end state. Each play also carries `band_rms_err_pct`,
    the error on the band's lines alone (the part a law can act on). `models`: an optional dict
    rung (dB) -> identification dict; the law is started again on that rung's model at the start
    of each rung after the first (the model retaken at each rung; the drive carries on unchanged),
    and `model` is the first rung's. `spectral`: add `spectral_readings` to each play.
    `ladder_rule`: `pass` or `stall` (module notes), `stall_fraction` the stall rule's fraction.

    The suite's readings: `judge`, an optional (n, frames) reference the error is judged
    against (the gate, the stall rule and every error reading of a play), in place of
    `reference`; the law is still given `reference`. The Field kind passes its reachable
    reference here; each play then also carries the errors against `reference` (`*_full`).
    `held_out`, an optional dict(rows=output rows, reference=(h, frames) full-level reference
    there): each play is also stepped at those rows (no noise, never shown to the law) for the
    exposure reading. Every play carries its exposure (`exposure`, against the full-level
    `reference` and the held-out reference, over `exposure_section`) and its drive norm
    (`drive_norm`: the root of the sum over drives of the full-level drive's mean square, in
    structure volts). `law_limits`: the law's own growth limits (`limits_of`).
    `amp_gain`: the amplifier's gain (structure volts per amplifier volt) in place of the yardstick's peak.
    `rung_leave_max`: the product's bound on leaving a lower rung under `stall` (its RUNG_LEAVE_MAX_TOLERANCES): a
    rung is left on a plateau or as improving only when its best play's worst error is at most this many times the
    gate; otherwise the run ends there (`rung_not_passed`, the rung's `left` None and `over_leave_bound` True).
    `decide`: an optional (n, frames) reference the pass, the rung rule and the divergence guard judge against in
    place of `judge` (the readings stay against `judge`, else the reference): the engine judges a control against the
    reachable reference of its own prediction when it is judged reachable.
    `engine_rules`: the engine's details where they differ from the testbed's (the runner's FORMAT_RUN.md): the rung
    rule's divergence is checked before the pass, the plateau as `stall_decision(engine=True)`, a rung left from its
    last play (a pass, or a plateau or a leave as improving whose best play is the last) hands on that play's drive
    corrected by the law (one more law call, as the engine's rung step), and the held-out gauges carry the
    measurement noise as the controls do (a stream of their own, so the controls' noise is the same).
    `guard_model`: the identification the prediction (the yardstick, the reachable share) and the first-drive check
    are formed from, in place of `model` (which the law is still built on): the engine's measured model when the law
    is given another. `turn`: the engine's alignment, in samples (0 or more): every play's response (controls and
    held-out gauges, with their noise) is advanced by `turn` samples, the record followed by `turn` samples at rest
    and read from sample `turn`, as the engine judges a play aligned by its measured lag.
    `keep_last`: keep the last play's arrays as played at its rung in `out['last_arrays']` (dict rung_db, controls
    with their noise, held_out, drives in amplifier volts), for a run file's record."""
    if ladder_rule not in ('pass', 'stall'):
        raise ValueError(f'ladder_rule {ladder_rule}')
    g = GUARDS[guard]
    n, m = bench.n, bench.m
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    grid = lm.ModelGrid(model['df_hz'], model['H'], model['trusted'])
    ggrid = grid if guard_model is None else lm.ModelGrid(guard_model['df_hz'], guard_model['H'], guard_model['trusted'])
    turn = int(turn)
    if turn < 0:
        raise ValueError(f'turn {turn}: the engine\'s alignment is never negative')
    rng = np.random.default_rng([seed, 1])
    rng_h = np.random.default_rng([seed, 3])   # its own stream: [seed, 2] is the identification's
    sigma = noise_rel * float(np.sqrt(np.mean(reference ** 2)))
    J = reference if judge is None else np.asarray(judge, float)
    rows = bench.controls if held_out is None else np.concatenate([bench.controls, np.asarray(held_out['rows'])])
    setup = laws.Setup(grid, fs, band_hz, w, reference, limits_of(g, law_limits), ident_kind=model['kind'], ideal=ideal,
                       coherence=model.get('coherence'), noise_sigma=sigma)
    pred = lm.predict(ggrid, fs, band_hz, w, reference)
    yard = ideal if ideal is not None else pred['first_drive']
    amp_gain = float(np.max(np.abs(yard))) if amp_gain is None else float(amp_gain)   # structure V per amplifier V
    ref_peak = np.max(np.abs(reference - reference.mean(axis=1, keepdims=True)), axis=1)
    out = dict(structure=bench.name, tier=bench.tier, frame=bench.frame, sha256=bench.sha256, guard=guard,
               guard_settings={k: (None if v is None or (isinstance(v, float) and not np.isfinite(v)) else v)
                               for k, v in g.items()},
               seed=seed, carry_state=carry_state, ident=model['kind'], noise_rel=noise_rel, noise_sigma=sigma, amp_gain=amp_gain,
               unreachable_pct=pred['unreachable_pct'].tolist(),
               models_by_rung=None if models is None else {str(k): v.get('level_db') for k, v in models.items()}, ladder_db=list(ladder), gate=gate, max_plays=max_plays,
               ladder_rule=ladder_rule, stall_fraction=stall_fraction if ladder_rule == 'stall' else None,
               judged_against='reference' if judge is None else 'judge', held_out_rows=None if held_out is None else
               [int(i) for i in held_out['rows']], plays=[], rungs=[])
    try:
        law.start(setup)
        D, t = laws.timed(law.seed)
    except lm.Refusal as ex:
        out.update(end='refused', end_detail=str(ex))
        return out
    out['law'] = law.describe()
    out['seed_s'] = t
    fdr = g.get('first_drive_ratio')
    if fdr is not None:
        rs = first_drive_ratios(ggrid, fs, D, reference)
        r1 = float(np.max(rs))
        out['first_drive_ratio'] = r1
        out['first_drive_ratios'] = rs.tolist()
        if not r1 <= fdr:
            out.update(end='first_drive', end_detail=f'the first drive\'s predicted response peak is {r1:.4g} times '
                                                     f'the reference\'s, over the bound {fdr:g}')
            return out
    state = None
    end, detail = 'completed', ''
    yard_rms = np.sqrt(np.mean(yard ** 2, axis=1))
    last_capped = False           # the seed: no cap acts on it
    for ri, rung in enumerate(ladder):
        fac = 10 ** (rung / 20)
        if models is not None and ri > 0 and rung in models:
            mr = models[rung]
            gr = lm.ModelGrid(mr['df_hz'], mr['H'], mr['trusted'])
            law.start(laws.Setup(gr, fs, band_hz, w, reference, limits_of(g, law_limits), ident_kind=mr['kind'], ideal=ideal,
                                 coherence=mr.get('coherence'), noise_sigma=sigma))
        worst_hist = []
        capped = [last_capped]    # per play at this rung: did a growth cap act on the step that made its drive
        drives = []               # stall rule: the full-level drive of each play at this rung
        rows_here = []
        passed = False
        stalled = False           # stall rule: the rung was left on a plateau or as improving
        decision = None
        over_bound = False
        plays_here = 0
        if not np.all(np.isfinite(D)):
            end, detail = 'not_finite', 'drive'
            break
        if np.max(np.abs(D)) / amp_gain > g['ceiling_v']:
            end, detail = 'drive_ceiling', f'full-level drive before rung {rung}'
            break
        for k in range(max_plays):
            if not np.all(np.isfinite(D)):
                end, detail = 'not_finite', 'drive'
                break
            Dp = D * fac
            if np.max(np.abs(Dp)) / amp_gain > g['ceiling_v']:
                end, detail = 'drive_ceiling', f'played drive, rung {rung} play {k + 1}'
                break
            sim = stepper.simulate_level(bench.st, Dp.T, fs, rows=rows, state=state if carry_state else None)
            if carry_state:
                state = sim.state
            if turn:
                sim.outputs = np.concatenate([sim.outputs, np.zeros((turn, sim.outputs.shape[1]))])[turn:turn + reference.shape[1]]
            Yh = sim.outputs.T[n:] if held_out is not None else None
            if Yh is not None and engine_rules:
                Yh = Yh + sigma * rng_h.standard_normal(Yh.shape)
            Yp = sim.outputs.T[:n] + sigma * rng.standard_normal((n, reference.shape[1]))
            plays_here += 1
            if keep_last:
                out['last_arrays'] = dict(rung_db=rung, play=len(out['plays']) + 1, controls=Yp, held_out=Yh,
                                          drives=Dp / amp_gain)
            if not np.all(np.isfinite(Yp)):
                end, detail = 'not_finite', 'response'
                break
            Y = Yp / fac
            rd = readings(J, Y, w)
            rd['band_rms_err_pct'] = band_error_pct(J, Y, band_hz, fs)
            if judge is not None:
                rf = readings(reference, Y, w)
                rd.update(rms_err_full_pct=rf['rms_err_pct'], global_rms_err_full_pct=rf['global_rms_err_pct'],
                          worst_rms_err_full_pct=max(rf['rms_err_pct']))
            if spectral:
                rd.update(spectral_readings(J, Y, band_hz, fs))
            if np.all(np.isfinite(Yp)):
                xs, xp = exposure(reference, Yp, exposure_section)
                ex = dict(short_time_db_controls=xs.tolist(), peak_db_controls=xp.tolist(),
                          overtest_controls=int(np.sum(xs > OVERTEST_DB)))
                if held_out is not None and np.all(np.isfinite(Yh)):
                    hs, hp = exposure(held_out['reference'], Yh, exposure_section)
                    ex.update(short_time_db_held_out=hs.tolist(), peak_db_held_out=hp.tolist(),
                              overtest_held_out=int(np.sum(hs > OVERTEST_DB)))
                ex['worst_db'] = float(max(np.max(v) for k, v in ex.items() if k.endswith(('controls', 'held_out'))
                                           and not k.startswith('overtest')))
                rd['exposure'] = ex
            rd['drive_norm'] = float(np.sqrt(np.sum(np.mean(D ** 2, axis=1))))
            trip = None
            if engine_rules:      # the engine's watch: on the target, about running means, at its band
                trip, alarm = engine_envelope(reference if decide is None else decide, reference, Y,
                                              np.inf if g['envelope_abort'] is None else g['envelope_abort'],
                                              g['envelope_alarm'], g['envelope_samples'])
            else:
                ep = np.abs((reference - Y) - (reference - Y).mean(axis=1, keepdims=True))   # the product's guard: its reference
                alarm = int(np.sum(run_length_over(ep > g['envelope_alarm'] * ref_peak[:, None], g['envelope_samples'])))
            row = dict(rung_db=rung, play=k + 1, **rd,
                       drive_rms_v=(np.sqrt(np.mean(Dp ** 2, axis=1)) / amp_gain).tolist(),
                       drive_peak_v=(np.max(np.abs(Dp), axis=1) / amp_gain).tolist(),
                       drive_rms_over_yardstick=(np.sqrt(np.mean(D ** 2, axis=1)) / np.where(yard_rms > 0, yard_rms, 1)).tolist(),
                       peak_ratio_max=(float(np.max(sim.peak_envelope / bench.st.reference_amplitude))
                                       if bench.st.rules is not None else None),
                       envelope_alarm_controls=alarm)
            row['worst_rms_err_pct'] = 100 * (max(rd['rms_err_pct']) / 100)
            decided = rd['rms_err_pct'] if decide is None else readings(decide, Y, w)['rms_err_pct']
            worst = max(decided) / 100
            row['decided_rms_err_pct'] = list(decided)
            row['limited'] = bool(capped[k])
            if decide is not None:
                row['decided_worst_rms_err_pct'] = 100 * worst
            if trip is not None or (not engine_rules and g['envelope_abort'] is not None and np.any(
                    run_length_over(ep > g['envelope_abort'] * ref_peak[:, None], g['envelope_samples']))):
                row['law_s'] = None
                if trip is not None:
                    row['envelope_trip'] = trip
                out['plays'].append(row)
                end, detail = 'envelope_abort', f'rung {rung} play {k + 1}' + (
                    '' if trip is None else f' control {trip["control"]} frame {trip["frame"]}')
                break
            if getattr(law, 'yardstick', False):
                row['law_s'] = None
                out['plays'].append(row)
                passed = worst <= gate
                break
            if engine_rules and ladder_rule == 'stall' and worst_hist and diverging(worst_hist + [worst], stall_fraction):
                row['law_s'] = None
                out['plays'].append(row)
                end, detail = 'diverged', f'rung {rung} play {k + 1}'
                decision = 'diverged'
                worst_hist.append(worst)
                rows_here.append(row)
                drives.append(D)
                break
            if worst <= gate:
                row['law_s'] = None
                out['plays'].append(row)
                passed = True
                break
            worst_hist.append(worst)
            if g['divergence'] is not None:
                nr, rise, gt = g['divergence']
                h = worst_hist[-(nr + 1):]
                if len(h) == nr + 1 and all(b > a * (1 + rise) and a > gt and b > gt for a, b in zip(h, h[1:])):
                    row['law_s'] = None
                    out['plays'].append(row)
                    end, detail = 'divergence', f'rung {rung} play {k + 1}'
                    break
            if ladder_rule == 'stall':
                drives.append(D)
                rows_here.append(row)
                decision = stall_decision(worst_hist, capped[:len(worst_hist)], top=ri == len(ladder) - 1,
                                          max_plays=max_plays, fraction=stall_fraction,
                                          engine=engine_rules)
                if decision is not None:
                    row['law_s'] = None
                    out['plays'].append(row)
                    if decision == 'diverged':
                        end, detail = 'diverged', f'rung {rung} play {k + 1}'
                    stalled = decision in ('plateau', 'improving')
                    if stalled and rung_leave_max is not None and min(worst_hist) > rung_leave_max * gate:
                        stalled = False
                        over_bound = True
                    break
            if k + 1 == max_plays:
                row['law_s'] = None
                out['plays'].append(row)
                break
            play = dict(reference=reference, response=Y, drive=D, rung_db=rung, index=k + 1)
            try:
                D, t = laws.timed(law.iterate, play)
            except lm.Refusal as ex:
                row['law_s'] = None
                out['plays'].append(row)
                end, detail = 'refused', str(ex)
                break
            row['law_s'] = t
            ls = getattr(law, 'last_step', None)
            if ls:
                row.update(ls)
            capped.append(step_limited(ls, g['limits'], law_limits, engine_rules))
            out['plays'].append(row)
        last_capped = capped[-1]   # a rung left on a pass hands on the drive it last played
        corrected = False
        if (engine_rules and end == 'completed' and ri < len(ladder) - 1 and not getattr(law, 'yardstick', False)
                and (passed or (stalled and int(np.argmin(worst_hist)) == len(worst_hist) - 1))):
            # the engine leaves a rung from its best play; when that is the rung's last play, the law corrects it as
            # ever, and the next rung starts from the corrected drive
            try:
                D, t = laws.timed(law.iterate, dict(reference=reference, response=Y, drive=D, rung_db=rung,
                                                    index=k + 1))
                corrected = True
            except lm.Refusal as ex:
                end, detail = 'refused', str(ex)
            else:
                row = out['plays'][-1]
                row['law_s'] = t
                ls = getattr(law, 'last_step', None)
                if ls:
                    row.update(ls)
                last_capped = step_limited(ls, g['limits'], law_limits, engine_rules)
        rr = dict(rung_db=rung, plays=plays_here, passed=passed)
        if ladder_rule == 'stall':
            rr['left'] = 'pass' if passed else (decision if stalled else None)
            if over_bound:
                rr['over_leave_bound'] = True
            if not passed and worst_hist:
                jb = int(np.argmin(worst_hist))
                rr['best_play'] = jb + 1
                if stalled or end == 'diverged':
                    best_row = rows_here[jb]
                if stalled and not corrected:     # the next rung starts from the rung's best play's drive
                    D = drives[jb]
                    last_capped = capped[jb]
        out['rungs'].append(rr)
        if end != 'completed':
            break
        if not passed and not stalled and not getattr(law, 'yardstick', False):
            end, detail = 'rung_not_passed', f'rung {rung}'
            break
    out.update(end=end, end_detail=detail)
    last = out['plays'][-1] if out['plays'] else None

    def summary(last):
        return None if last is None else dict(rung_db=last['rung_db'], worst_rms_err_pct=last['worst_rms_err_pct'],
                                                   global_rms_err_pct=last['global_rms_err_pct'],
                                                   worst_peak_err_pct=max(last['peak_err_pct']),
                                                   drive_peak_v_max=max(last['drive_peak_v']),
                                                   drive_rms_over_yardstick_max=max(last['drive_rms_over_yardstick']))
    out['final'] = summary(last)
    if end == 'diverged':        # the record keeps the drive of the rung's best play
        out['final_last'] = out['final']
        out['final'] = summary(best_row)
    out['plays_total'] = len(out['plays'])
    lt = [p['law_s'] for p in out['plays'] if p.get('law_s') is not None]
    out['law_s_mean'] = float(np.mean(lt)) if lt else None
    return out


def reference_rms(x):
    return ident.lm_rms(x)
