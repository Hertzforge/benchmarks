"""A Python restatement of the MIMO TWR law math (`hertzforge-mimo-twr-law-math`, the Hertzforge
repository's crate): the model on its grid and its interpolation, the
per-line inverse by shape, the growth clamps, `matrix`, `gradient`, `paired`, the prediction
before the first play, and the segment split of the segmented law call. Held to the crate's
parity vectors (`tests/data/mimo_twr_parity.json`) by `tests/test_parity.py`.

Same conventions as the crate: records flat or (channels, frames), a power of two of at least 4
frames; spectra the one-sided negative-exponent transform (numpy's rfft); the model `H` maps
drive spectra to control spectra, (lines, controls, drives) on its grid from 0 Hz; everything at
full level; rms about the mean. Here the record lines are handled as arrays (the crate walks
them one at a time and holds no matrix per line); the arithmetic per line is the crate's.
"""
import numpy as np

TAU = 2.0 * np.pi
EPS = np.finfo(float).eps


class Refusal(Exception):
    """A refusal by name, as the crate's `Refusal::name()`."""

    def __init__(self, name, detail=''):
        super().__init__(f'{name}: {detail}' if detail else name)
        self.name = name


def _round_half_away(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def in_range(name, v, lo, hi):
    if not (np.isfinite(v) and lo <= v <= hi):
        raise Refusal('parameter', f'{name} {v} outside {lo} to {hi}')


def valid_len(n):
    return n >= 4 and (n & (n - 1)) == 0


def rms_about_mean(x, axis=-1):
    x = np.asarray(x, float)
    return np.sqrt(np.mean((x - x.mean(axis=axis, keepdims=True)) ** 2, axis=axis))


# ---------------------------------------------------------------------------------------------- the model
class ModelGrid:
    """The identification's model on its grid: `response` (lines, controls, drives) complex,
    grid line k at k * df_hz; `trusted` (controls, lines) bool. Magnitude and phase unwrapped
    along the grid (each step under half a turn), interpolated linearly between the two grid
    lines around a record line; a frequency past the last line is held at the last."""

    def __init__(self, df_hz, response, trusted):
        response = np.asarray(response, complex)
        trusted = np.asarray(trusted, bool)
        L, n, m = response.shape
        if not (np.isfinite(df_hz) and df_hz > 0):
            raise Refusal('model', f'grid spacing {df_hz}')
        if L < 2 or n == 0 or m == 0:
            raise Refusal('model', f'{L} lines, {n} by {m}')
        if trusted.shape != (n, L):
            raise Refusal('model', f'trust mask {trusted.shape}, ({n}, {L}) expected')
        if not np.all(np.isfinite(response)):
            raise Refusal('non_finite', 'model')
        self.df_hz, self.lines, self.controls, self.drives = float(df_hz), L, n, m
        self.trusted = trusted
        self.mag = np.abs(response)
        raw = np.arctan2(response.imag, response.real)
        ph = np.empty_like(raw)
        ph[0] = raw[0]
        for k in range(1, L):
            ph[k] = raw[k] + TAU * _round_half_away((ph[k - 1] - raw[k]) / TAU)
        self.phase = ph

    @property
    def top_hz(self):
        return (self.lines - 1) * self.df_hz

    def bracket(self, f_hz):
        f_hz = np.asarray(f_hz, float)
        pos = np.maximum(f_hz / self.df_hz, 0.0)
        lo = np.minimum(np.floor(pos), self.lines - 1).astype(int)
        end = lo >= self.lines - 1
        lo = np.where(end, self.lines - 1, lo)
        hi = np.where(end, self.lines - 1, lo + 1)
        t = np.where(end, 0.0, pos - lo)
        return lo, hi, t

    def response_at(self, f_hz):
        """(len(f), controls, drives)."""
        lo, hi, t = self.bracket(f_hz)
        t = t[:, None, None]
        mag = self.mag[lo] + t * (self.mag[hi] - self.mag[lo])
        ph = self.phase[lo] + t * (self.phase[hi] - self.phase[lo])
        return mag * np.cos(ph) + 1j * (mag * np.sin(ph))

    def response_on_grid(self, k):
        return self.response_at(np.asarray(k, float) * self.df_hz)

    def trusted_at(self, f_hz):
        """(len(f), controls) bool: both grid lines around f trusted."""
        lo, hi, _ = self.bracket(f_hz)
        return (self.trusted[:, lo] & self.trusted[:, hi]).T


class Prepared:
    """The checked model and context: rate, band (inclusive), square roots of the weights."""

    def __init__(self, grid, fs_hz, band_hz, weights):
        if not (np.isfinite(fs_hz) and fs_hz > 0):
            raise Refusal('rate', str(fs_hz))
        lo, hi = band_hz
        if not (np.isfinite(lo) and np.isfinite(hi) and lo >= 0 and hi > lo and hi <= fs_hz / 2):
            raise Refusal('band', f'{lo} to {hi}')
        if grid.top_hz < min(hi, fs_hz / 2) - grid.df_hz:
            raise Refusal('model', f'the grid ends at {grid.top_hz} Hz, under the band top {hi} Hz')
        w = np.asarray(weights, float)
        if w.size != grid.controls or np.any(~np.isfinite(w)) or np.any(w < 0) or np.all(w == 0):
            raise Refusal('weights', str(weights))
        self.grid, self.fs_hz, self.band_hz, self.sqrt_w = grid, float(fs_hz), (float(lo), float(hi)), np.sqrt(w)

    @property
    def n(self):
        return self.grid.controls

    @property
    def m(self):
        return self.grid.drives

    def lines_of(self, nr):
        """The record's lines a law may change: indices k, their frequencies, the model's
        matrices there, and the masked square-root weights (zero for an untrusted control)."""
        f_all = np.arange(nr // 2 + 1) * self.fs_hz / nr
        inb = (f_all >= self.band_hz[0]) & (f_all <= self.band_hz[1])
        k = np.nonzero(inb)[0]
        f = f_all[k]
        w = np.where(self.grid.trusted_at(f), self.sqrt_w[None, :], 0.0)
        keep = np.any(w > 0, axis=1)
        k, f, w = k[keep], f[keep], w[keep]
        return k, f, self.grid.response_at(f), w, inb


def _records(what, x, channels):
    x = np.asarray(x, float)
    if x.ndim == 1:
        if channels == 0 or x.size % channels:
            raise Refusal('record_length', f'{what} {x.size}')
        x = x.reshape(channels, -1)
    if x.shape[0] != channels or not valid_len(x.shape[1]):
        raise Refusal('record_length', f'{what} {x.shape}')
    if not np.all(np.isfinite(x)):
        raise Refusal('non_finite', what)
    return x


# ---------------------------------------------------------------------------------------------- inverse and clamps
def _svd(Hw):
    U, S, Vh = np.linalg.svd(Hw, full_matrices=False)
    return U, S, Vh


def line_inverse(H, sqrt_w, reg, mu=0.0, condition_limit=None, mu_line=None):
    """Z (lines, drives, controls) of the weighted matrices diag(sqrt_w) H, and the singular
    values. reg: 'tikhonov' (f = s / (s^2 + mu^2)) or 'truncate' (f = 1/s above s_max /
    condition_limit, the line's own s_max). Values at or under max(n, m) eps s_max dropped.
    `mu_line` (research option, not the product's): when given, the Tikhonov floor of each line is
    mu_line x that line's own largest weighted singular value, in place of the one `mu`."""
    n, m = H.shape[1], H.shape[2]
    Hw = H * sqrt_w[:, :, None]
    U, S, Vh = _svd(Hw)
    smax = S[:, :1]
    floor = max(n, m) * EPS * smax
    if reg == 'tikhonov' and mu_line is not None:
        mu = mu_line * smax
    if reg == 'tikhonov':
        with np.errstate(invalid='ignore', divide='ignore'):     # a line with no response: dropped below
            f = S / (S * S + mu * mu)
    elif reg == 'truncate':
        f = np.where(S > smax / condition_limit, 1.0 / np.where(S > 0, S, 1.0), 0.0)
    else:
        raise Refusal('parameter', f'regularization {reg}')
    f = np.where(S <= floor, 0.0, f)
    V = np.conj(np.transpose(Vh, (0, 2, 1)))                  # (lines, m, k)
    Z = np.einsum('lrk,lk,lck->lrc', V, f, np.conj(U)) * sqrt_w[:, None, :]
    return Z, S


def tikhonov_mu(p, floor):
    """floor x the largest weighted (unmasked) singular value over the grid lines in the band."""
    g = p.grid
    k = np.arange(g.lines)
    fk = k * g.df_hz
    k = k[(fk >= p.band_hz[0]) & (fk <= p.band_hz[1])]
    H = g.response_on_grid(k)
    S = np.linalg.svd(H * p.sqrt_w[None, :, None], compute_uv=False)
    smax = float(S[:, 0].max()) if S.size else 0.0
    if smax <= 0:
        raise Refusal('model', 'no response inside the band')
    return floor * smax


def clamp_lines(old, new, max_db, base):
    """Per line (rows of old/new, lines x drives): new may not exceed 10^(max_db/20) x
    max(|old|, base) in norm; scaled back along its own direction. Returns the clamped mask."""
    cap = np.maximum(np.sqrt(np.sum(np.abs(old) ** 2, axis=1)), base) * 10 ** (max_db / 20)
    nn = np.sqrt(np.sum(np.abs(new) ** 2, axis=1))
    hit = (nn > cap) & (nn > 0)
    s = np.where(hit, cap / np.where(nn > 0, nn, 1.0), 1.0)
    return new * s[:, None], hit


def clamp_peak(old, new, max_db):
    """One drive: where peak(new) > 10^(max_db/20) peak(old), new = old + s (new - old), s the
    largest in (0, 1] meeting the cap by 40 bisections. Returns (new, s)."""
    p_old = float(np.max(np.abs(old))) if old.size else 0.0
    if p_old <= 0:
        return new, 1.0
    cap = p_old * 10 ** (max_db / 20)
    if float(np.max(np.abs(new))) <= cap:
        return new, 1.0
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if float(np.max(np.abs(old + mid * (new - old)))) <= cap:
            lo = mid
        else:
            hi = mid
    return old + lo * (new - old), lo


class GrowthLimits:
    def __init__(self, max_db_per_play=6.0, max_peak_db_per_play=6.0, floor_db=40.0, check=True):
        if check:
            in_range('max_db_per_play', max_db_per_play, 1.0, 9.0)
            in_range('max_peak_db_per_play', max_peak_db_per_play, 1.0, 12.0)
            in_range('floor_db', floor_db, 10.0, 120.0)
        self.max_db_per_play, self.max_peak_db_per_play, self.floor_db = max_db_per_play, max_peak_db_per_play, floor_db


# ---------------------------------------------------------------------------------------------- the walk over lines
class Step:
    def __init__(self, drive, corrected_lines, clamped_lines, peak_scale):
        self.drive, self.corrected_lines, self.clamped_lines, self.peak_scale = drive, corrected_lines, clamped_lines, peak_scale


class RecordLaw:
    id = ''

    def __init__(self, p, limits, start_scale_db):
        self.p, self.limits = p, limits
        self.scale = 10 ** (start_scale_db / 20)

    @property
    def controls(self):
        return self.p.n

    @property
    def drives(self):
        return self.p.m

    def _line(self, H, w, x, iterate):
        """(dv (lines, m), changed (lines,) bool)."""
        raise NotImplementedError

    def seed(self, reference):
        R = _records('reference', reference, self.p.n)
        nr = R.shape[1]
        r = np.fft.rfft(R, axis=1)
        k, f, H, w, _ = self.p.lines_of(nr)
        dv, ok = self._line(H, w, r[:, k].T, False)
        d = np.zeros((self.p.m, nr // 2 + 1), complex)
        d[:, k[ok]] = (dv[ok] * self.scale).T
        return Step(np.fft.irfft(d, nr, axis=1), int(ok.sum()), 0, np.ones(self.p.m))

    def iterate(self, reference, response, drive):
        R = _records('reference', reference, self.p.n)
        Y = _records('response', response, self.p.n)
        Dr = _records('drive', drive, self.p.m)
        nr = R.shape[1]
        if Y.shape[1] != nr or Dr.shape[1] != nr:
            raise Refusal('record_length', 'response or drive')
        e = np.fft.rfft(R - Y, axis=1)
        d = np.fft.rfft(Dr, axis=1)
        k, f, H, w, inb = self.p.lines_of(nr)
        largest = float(np.sqrt(np.sum(np.abs(d[:, inb]) ** 2, axis=0)).max()) if inb.any() else 0.0
        base = largest * 10 ** (-self.limits.floor_db / 20)
        dv, ok = self._line(H, w, e[:, k].T, True)
        k = k[ok]
        old = d[:, k].T
        new, hit = clamp_lines(old, old + dv[ok], self.limits.max_db_per_play, base)
        d[:, k] = new.T
        nxt = np.fft.irfft(d, nr, axis=1)
        scales = np.ones(self.p.m)
        for j in range(self.p.m):
            nxt[j], scales[j] = clamp_peak(Dr[j], nxt[j], self.limits.max_peak_db_per_play)
        return Step(nxt, int(ok.sum()), int(hit.sum()), scales)


class MatrixLaw(RecordLaw):
    """D_0 = s Z R; D+ = D + g Z (R - Y) on trusted lines in the band; Tikhonov (default) or
    truncation; the growth clamps."""
    id = 'matrix'

    def __init__(self, grid, fs_hz, band_hz, weights, gain=0.25, regularization='tikhonov', floor=0.01,
                 condition_limit=1000.0, start_scale_db=0.0, limits=None, floor_relative_to='band'):
        """`floor_relative_to`: 'band' (the product's: the Tikhonov floor is `floor` x the largest
        weighted singular value over the band's grid lines, one value for every line) or 'line'
        (research option: `floor` x each line's own largest weighted singular
        value)."""
        in_range('gain', gain, 0.05, 1.0)
        if floor_relative_to not in ('band', 'line'):
            raise Refusal('parameter', f'floor_relative_to {floor_relative_to}')
        in_range('start_scale_db', start_scale_db, -12.0, 0.0)
        if regularization == 'tikhonov':
            in_range('floor', floor, 0.01, 0.3)
        else:
            in_range('condition_limit', condition_limit, 10.0, 10000.0)
        p = Prepared(grid, fs_hz, band_hz, weights)
        super().__init__(p, limits or GrowthLimits(), start_scale_db)
        self.gain, self.reg, self.condition_limit = gain, regularization, condition_limit
        self.mu = tikhonov_mu(p, floor) if regularization == 'tikhonov' else 0.0
        self.floor_relative_to = floor_relative_to
        self.mu_line = floor if (regularization == 'tikhonov' and floor_relative_to == 'line') else None

    def _line(self, H, w, x, iterate):
        Z, _ = line_inverse(H, w, self.reg, self.mu, self.condition_limit, mu_line=self.mu_line)
        dv = np.einsum('lrc,lc->lr', Z, x)
        if iterate:
            dv = dv * self.gain
        return dv, np.ones(H.shape[0], bool)


class GradientLaw(RecordLaw):
    """D_0 = s a H^H W R; D+ = D + g a H^H W (R - Y), a = 1 / s_max(W^1/2 H)^2 per line."""
    id = 'gradient'

    def __init__(self, grid, fs_hz, band_hz, weights, gain=0.5, start_scale_db=0.0, limits=None):
        in_range('gain', gain, 0.05, 1.0)
        in_range('start_scale_db', start_scale_db, -12.0, 0.0)
        super().__init__(Prepared(grid, fs_hz, band_hz, weights), limits or GrowthLimits(), start_scale_db)
        self.gain = gain

    def _line(self, H, w, x, iterate):
        S = np.linalg.svd(H * w[:, :, None], compute_uv=False)
        smax = S[:, 0]
        ok = smax > 0
        wx = x * (w * w)
        out = np.einsum('lcr,lc->lr', np.conj(H), wx)
        a = (self.gain if iterate else 1.0) / np.where(ok, smax * smax, 1.0)
        return out * a[:, None], ok


class PairedLaw(RecordLaw):
    """Each drive j corrected from control pairing[j] through H_ij alone:
    G = conj(H_ij) / (|H_ij|^2 + eps_j), eps_j = (floor x max over the band's grid lines |H_ij|)^2."""
    id = 'paired'

    def __init__(self, grid, fs_hz, band_hz, weights, pairing, gain=0.5, floor=0.05, start_scale_db=0.0, limits=None):
        if grid.controls < grid.drives:
            raise Refusal('wide_setup', 'paired')
        in_range('gain', gain, 0.05, 1.0)
        in_range('start_scale_db', start_scale_db, -12.0, 0.0)
        in_range('floor', floor, 0.01, 0.3)
        p = Prepared(grid, fs_hz, band_hz, weights)
        n, m = p.n, p.m
        pairing = [int(i) for i in pairing]
        if len(pairing) != m or any(i < 0 or i >= n for i in pairing) or len(set(pairing)) != m:
            raise Refusal('pairing', str(pairing))
        super().__init__(p, limits or GrowthLimits(), start_scale_db)
        k = np.arange(grid.lines)
        fk = k * grid.df_hz
        k = k[(fk >= p.band_hz[0]) & (fk <= p.band_hz[1])]
        H = grid.response_on_grid(k)
        hmax = np.array([np.abs(H[:, i, j]).max() if k.size else 0.0 for j, i in enumerate(pairing)])
        if np.any(hmax <= 0):
            raise Refusal('model', 'a drive has no response at its paired control in the band')
        self.eps = (floor * hmax) * (floor * hmax)
        self.pairing, self.gain = pairing, gain

    def _line(self, H, w, x, iterate):
        g = self.gain if iterate else 1.0
        L = H.shape[0]
        out = np.zeros((L, self.p.m), complex)
        anyp = np.zeros(L, bool)
        for j, i in enumerate(self.pairing):
            tr = w[:, i] != 0.0
            hij = H[:, i, j]
            val = x[:, i] * np.conj(hij) / (np.abs(hij) ** 2 + self.eps[j]) * g
            out[:, j] = np.where(tr, val, 0.0)
            anyp |= tr
        return out, anyp


# ---------------------------------------------------------------------------------------------- prediction
def predict(grid, fs_hz, band_hz, weights, reference, **matrix_params):
    """The prediction before the first play (the crate's `predict`): matrix's first drive; the reachable reference,
    on each record line of the band where some control is trusted, the model's response at each control to the
    drive H+ R the trusted controls ask for (weighted Moore-Penrose, no regularization, the untrusted controls'
    weights zero), a control untrusted there held to at most its reference's own magnitude on that line, zero where
    no control is trusted and outside the band; per control in percent of its reference's rms about the mean: the
    unreachable part on its trusted lines (`unreachable_pct`), the reference less the reachable reference over every
    line (`unreachable_total_pct`) and the reference's content on its untrusted lines of the band
    (`not_judged_pct`); the first drive's peak and rms per drive; the unweighted condition number per grid line."""
    law = MatrixLaw(grid, fs_hz, band_hz, weights, **matrix_params)
    p = law.p
    R = _records('reference', reference, p.n)
    nr = R.shape[1]
    first = law.seed(R).drive
    r = np.fft.rfft(R, axis=1)
    k, f, H, w, inb = p.lines_of(nr)
    Z, _ = line_inverse(H, w, 'truncate', 0.0, np.inf)
    dv = np.einsum('lrc,lc->lr', Z, r[:, k].T)
    yv = np.einsum('lcr,lr->lc', H, dv).T                       # (n, lines driven)
    tr = (w > 0).T                                              # trusted, (n, lines driven)
    rk = r[:, k]
    cap, a = np.abs(rk), np.abs(yv)
    held = np.where(a > cap, yv * (cap / np.where(a > 0, a, 1.0)), yv)
    reach = np.zeros_like(r)
    unjudged = np.zeros_like(r)
    reach[:, k] = np.where(tr, yv, held)
    unjudged[:, k] = np.where(tr, 0.0, rk - held)
    none = inb.copy()
    none[k] = False                                             # in the band, no control trusted
    unjudged[:, none] = r[:, none]
    untrusted = np.zeros(r.shape, bool)
    untrusted[:, k] = ~tr
    untrusted[:, none] = True
    untrusted[:, 0] = False
    twice = np.full(r.shape[1], 2.0)
    twice[0] = 1.0
    if nr % 2 == 0:
        twice[-1] = 1.0
    share = np.sum(np.where(untrusted, twice[None, :] * np.abs(r) ** 2, 0.0), axis=1)
    reachable = np.fft.irfft(reach, nr, axis=1)
    unj = np.fft.irfft(unjudged, nr, axis=1)
    base = rms_about_mean(R)
    safe = np.where(base > 0, base, 1.0)
    un = np.where(base > 0, 100 * rms_about_mean(R - reachable - unj) / safe, 0.0)
    total = np.where(base > 0, 100 * rms_about_mean(R - reachable) / safe, 0.0)
    nj = np.where(base > 0, 100 * np.sqrt(share / (nr * nr)) / safe, 0.0)
    S = np.linalg.svd(grid.response_on_grid(np.arange(grid.lines)), compute_uv=False)
    smin = S[:, -1]
    cond = np.where(smin > 0, S[:, 0] / np.where(smin > 0, smin, 1.0), np.inf)
    return dict(first_drive=first, reachable=reachable, unreachable_pct=un, unreachable_total_pct=total,
                not_judged_pct=nj, drive_peak=np.max(np.abs(first), axis=1), drive_rms=rms_about_mean(first),
                condition=cond)


# ---------------------------------------------------------------------------------------------- segments
class SegmentPlan:
    """2N/L - 1 half-overlapped segments of L frames, joined under periodic Hann windows that sum
    to one (the first segment's first half and the last's second half are one)."""

    def __init__(self, record_len, segment_len):
        if not valid_len(record_len) or not valid_len(segment_len) or segment_len > record_len:
            raise Refusal('segment', f'{segment_len} over {record_len}')
        self.record_len, self.segment_len = record_len, segment_len

    @classmethod
    def for_cap(cls, record_len, weight, cap):
        n = record_len
        while n >= 4 and weight * n > cap:
            n //= 2
        return cls(record_len, n)

    @property
    def count(self):
        return 1 if self.segment_len == self.record_len else 2 * self.record_len // self.segment_len - 1

    @property
    def hop(self):
        return self.segment_len // 2

    def window(self, s):
        L = self.segment_len
        i = np.arange(L)
        w = np.sin(np.pi * i / L) ** 2
        if s == 0:
            w[:L // 2] = 1.0
        if s == self.count - 1:
            w[L // 2:] = 1.0
        return w

    def split(self, x, s):
        a = s * self.hop
        return x[:, a:a + self.segment_len]

    def join(self, segs, channels):
        out = np.zeros((channels, self.record_len))
        for s, g in enumerate(segs):
            a = s * self.hop
            out[:, a:a + self.segment_len] += self.window(s)[None, :] * g
        return out


def keep_band(x, fs_hz, band_hz):
    """Every record line outside the band, and DC, set to zero (the crate's `segment::keep_band`)."""
    n = x.shape[1]
    X = np.fft.rfft(x, axis=1)
    f = np.arange(n // 2 + 1) * (fs_hz / n)
    keep = (np.arange(n // 2 + 1) > 0) & (f >= band_hz[0]) & (f <= band_hz[1])
    X[:, ~keep] = 0.0
    return np.fft.irfft(X, n, axis=1)


def join_in_band(plan, segs, channels, fs_hz, band_hz):
    """The crate's `SegmentPlan::join_in_band`: the cross-faded join, then (when the record was split) the band
    kept, since the cross-fade puts energy outside the band and at DC that no segment's drive had."""
    joined = plan.join(segs, channels)
    return joined if plan.count == 1 else keep_band(joined, fs_hz, band_hz)


def _joined(plan, steps, m, law=None):
    segs = [s.drive for s in steps]
    drive = plan.join(segs, m) if law is None else join_in_band(plan, segs, m, law.p.fs_hz, law.p.band_hz)
    return Step(drive, sum(s.corrected_lines for s in steps),
                sum(s.clamped_lines for s in steps), np.min([s.peak_scale for s in steps] + [np.ones(m)], axis=0))


def seed_segmented(law, plan, reference):
    R = _records('reference', reference, law.controls)
    return _joined(plan, [law.seed(plan.split(R, s)) for s in range(plan.count)], law.drives, law)


def iterate_segmented(law, plan, reference, response, drive):
    R = _records('reference', reference, law.controls)
    Y = _records('response', response, law.controls)
    D = _records('drive', drive, law.drives)
    return _joined(plan, [law.iterate(plan.split(R, s), plan.split(Y, s), plan.split(D, s)) for s in range(plan.count)],
                   law.drives, law)
