"""Identification: the model a law is given.

The grid is the product's rule (design D4): the rate over a power of two, the smallest that gives
a spacing of 1 Hz or finer (8 192 points, 1 Hz, at 8 192 Hz); grid line k at k Hz from 0 Hz.

- `small_signal`: the stepped structure's exact small-signal response at the controls
  (`stepper.discrete_frf`: the fitted filters' response for the linear tier, else
  `reference_model.discrete_frf`, what `simulate_level` gives at a steady low level, delays and
  the equalized step included), every line trusted. The measured plays carry measurement noise
  (the harness's `noise`), as the Shock suite's harness does; the model itself is noiseless.
- `random_h1`: simulated random identification. Independent Gaussian random on every drive, flat
  from 15 to 2 050 Hz, stepped through the structure as it is (`stepper.simulate_level`, so a structure
  that changes with level is identified at the level it is driven at), Gaussian measurement noise
  on every control. The level: the drive's rms is set, from the small-signal response, so that
  the control nearest its reference reaches `below_db` (default 12) under its reference's rms;
  where the stepped level is more than 0.5 dB off (the level rule), the rms is corrected once and
  the record stepped again; the level reached is measured and recorded (`level_db` the largest control's, the level
  rule's; `control_level_db` each control's). Frames of one grid length (8 192) under a Hann
  window at 50 percent overlap, the larger of ten per drive and 64 (D4), after one grid length of
  lead-in that is discarded. H1 = G_yx G_xx^-1 per line; the multiple coherence of control c,
  (G_yx G_xx^-1 G_xy)_cc / G_yy,cc; a line is trusted for a control where its coherence is at least
  the floor (the engine's rule) (default 0.8).
"""
import hashlib
import os

import numpy as np

from . import rm, stepper   # stepper: the runner's simulator's step (the fitted filters for the linear tier)
CACHE = os.environ.get('MTWR_IDENT_CACHE')    # a folder to cache random identifications in; none by default


def grid_points(fs):
    """The product's grid: the smallest power of two N with fs / N <= 1 Hz (capped at 16 384)."""
    n = 1
    while fs / n > 1.0 and n < 16384:
        n *= 2
    return n


def small_signal(bench, fs):
    nfft = grid_points(fs)
    f = np.arange(nfft // 2 + 1) * fs / nfft
    H = stepper.discrete_frf(bench.st, f, fs, rows=bench.controls)
    trusted = np.ones((bench.n, f.size), bool)
    coh = np.ones((bench.n, f.size))
    return dict(kind='small_signal', df_hz=fs / nfft, H=H, trusted=trusted, coherence=coh, level_db=None,
                frames=0, nfft=nfft)


def _flat_random(n, m, fs, band, rng):
    X = np.fft.rfft(rng.standard_normal((n, m)), axis=0)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    X[(f < band[0]) | (f > band[1])] = 0.0
    x = np.fft.irfft(X, n, axis=0)
    return x / np.sqrt(np.mean(x ** 2, axis=0))


def random_h1(bench, fs, reference, noise_sigma, seed, below_db=12.0, coherence_floor=0.8, band=(15.0, 2050.0),
              use_cache=None, drive_vrms=None):
    """Simulated random identification at `below_db` under the reference (rows: controls,
    (n, frames) full level). `drive_vrms`, if given, sets the rms of every drive directly (no
    level search; `below_db` is then only recorded), for an identification at a stated drive
    level."""
    nfft = grid_points(fs)
    m, n = bench.m, bench.n
    frames = max(10 * m, 64)
    hop = nfft // 2
    total = nfft + (frames + 1) * hop
    key = hashlib.sha256((f'{bench.sha256}|{stepper.kind(bench.st)}|{fs}|{below_db}|{coherence_floor}|{band}|{seed}|{noise_sigma!r}|'
                          f'{hashlib.sha256(np.ascontiguousarray(reference).tobytes()).hexdigest()}'
                          + ('' if drive_vrms is None else f'|vrms{drive_vrms!r}')).encode()).hexdigest()[:20]
    use_cache = bool(CACHE) if use_cache is None else (use_cache and bool(CACHE))
    path = os.path.join(CACHE, f'{bench.name}_{key}.npz') if CACHE else None
    if use_cache and os.path.exists(path):
        z = np.load(path)
        return dict(kind='random_h1', df_hz=fs / nfft, H=z['H'], trusted=z['trusted'], coherence=z['coherence'],
                    level_db=float(z['level_db']), control_level_db=z['control_level_db'].tolist(),
                    drive_vrms=float(z['drive_vrms']), frames=frames, nfft=nfft, cached=True)
    rng = np.random.default_rng([seed, 2])
    x = _flat_random(total, m, fs, band, rng)
    # the drive rms from the small-signal response: each control's rms per volt rms on every drive
    f = np.arange(nfft // 2 + 1) * fs / nfft
    inb = (f >= band[0]) & (f <= band[1])
    H0 = stepper.discrete_frf(bench.st, f[inb], fs, rows=bench.controls)
    per_volt = np.sqrt(np.mean(np.sum(np.abs(H0) ** 2, axis=2), axis=0))
    ref_rms = lm_rms(reference)
    want = ref_rms * 10 ** (-below_db / 20)
    vrms = float(np.min(want / per_volt)) if drive_vrms is None else float(drive_vrms)
    # stepped once at that rms; where the level rule moves the level, rescaled once and stepped again
    for attempt in range(2 if drive_vrms is None else 1):
        y = stepper.simulate_level(bench.st, x * vrms, fs, rows=bench.controls).outputs
        control_db = 20 * np.log10(lm_rms(y[nfft:].T) / ref_rms)
        level_db = float(np.max(control_db))
        if drive_vrms is None and attempt == 0 and abs(level_db + below_db) > 0.5:
            vrms *= 10 ** ((-below_db - level_db) / 20)
        else:
            break
    x = x * vrms
    y = y + noise_sigma * rng.standard_normal(y.shape)
    xs, ys = x[nfft:], y[nfft:]
    win = np.hanning(nfft + 1)[:-1]
    Gxx = np.zeros((nfft // 2 + 1, m, m), complex)
    Gyx = np.zeros((nfft // 2 + 1, n, m), complex)
    Gyy = np.zeros((nfft // 2 + 1, n))
    for s in range(frames):
        a = s * hop
        X = np.fft.rfft(xs[a:a + nfft] * win[:, None], axis=0)
        Y = np.fft.rfft(ys[a:a + nfft] * win[:, None], axis=0)
        Gxx += X[:, :, None] * np.conj(X[:, None, :])
        Gyx += Y[:, :, None] * np.conj(X[:, None, :])
        Gyy += np.abs(Y) ** 2
    ok = np.linalg.cond(Gxx) < 1e12
    Gi = np.zeros_like(Gxx)
    Gi[ok] = np.linalg.inv(Gxx[ok])
    H = np.einsum('lcj,ljk->lck', Gyx, Gi)
    num = np.real(np.einsum('lcj,lcj->lc', H, np.conj(Gyx)))
    coh = np.where(Gyy > 0, num / np.where(Gyy > 0, Gyy, 1.0), 0.0).T
    coh = np.clip(coh, 0.0, 1.0)
    trusted = coh >= coherence_floor
    if use_cache:
        os.makedirs(CACHE, exist_ok=True)
        np.savez(path, H=H, trusted=trusted, coherence=coh, level_db=level_db, control_level_db=control_db,
                 drive_vrms=vrms)
    return dict(kind='random_h1', df_hz=fs / nfft, H=H, trusted=trusted, coherence=coh, level_db=level_db,
                control_level_db=control_db.tolist(), drive_vrms=vrms, frames=frames, nfft=nfft, cached=False)


def lm_rms(x):
    """rms about the mean of each row (or of a 1-D record)."""
    x = np.asarray(x, float)
    return np.sqrt(np.mean((x - x.mean(axis=-1, keepdims=True)) ** 2, axis=-1))
