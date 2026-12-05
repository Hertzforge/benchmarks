"""The research testbed's candidate laws, moved here unchanged. Two of them are built into the
product: `gain_rule` is the product's `tempered` and `matrix_updating` its `followed`.

Every arm here is a `laws.Law` built on the product's law math (`lawmath.py`): the model on its
grid and its interpolation, the per-line Tikhonov inverse of `matrix`, and the growth clamps
(per line and on the peak, with the setup's limits), applied after each arm's own step exactly as
`lawmath.RecordLaw.iterate` applies them. Like `matrix`, each corrects only the trusted lines
inside the band and leaves every other line of the drive as it was. Each arm's base `matrix`
settings are the `matrix` default (Tikhonov floor 0.01, gain 0.25).

- `gain_rule` (C2): `matrix` with a gain per line and play. Choices where the catalog is open are
  in the class's docstring.
- `matrix_updating` (C3): `matrix` with the model moved between plays toward what the plays
  measured, by the two estimates of the catalog's section 7 (the one-play estimate where the
  drives are independent enough, the regularized two-play update from plays at one rung where
  they are not; not the plain secant form).
- `least_effort` (C5): the step that also penalizes the drive, with the fixed point
  `D* = (H^^H W H + rho_d I)^-1 H^^H W R` (H the structure, H^ the model).
- `band_transition` (C7): `matrix` weighted per line: every control below the transition, a
  chosen subset of as many controls as drives above it, a blend between.
- The level-indexed start (C10) is not a law of its own: it is a model per rung, built once by a
  pretest and stored (`level_store.py`), handed to the harness's `models=` so the law is started
  on the stored model of each rung before that rung is played. The law inside is `matrix` or
  `matrix_updating` (the catalog: "screened as a variant of C3's start").
"""
import numpy as np

from . import lawmath as lm
from . import laws
from .harness import THIRD_OCTAVES_HZ

TRUST_FLOOR = 0.8          # the identification's coherence floor (ident.random_h1's default)


# ---------------------------------------------------------------------------------------------- shared pieces
def clamped_drive(p, limits, Dr, d, k, new):
    """The growth clamps of `lawmath.RecordLaw.iterate`, applied to a proposed new spectrum
    `new` (lines, m) on record lines `k`: per line against the last drive, then per drive on the
    peak. `d` the last drive's spectrum (m, lines of the record), changed in place. Returns
    (drive (m, frames), clamped line count, peak scale per drive)."""
    nr = Dr.shape[1]
    f_all = np.arange(nr // 2 + 1) * p.fs_hz / nr
    inb = (f_all >= p.band_hz[0]) & (f_all <= p.band_hz[1])
    largest = float(np.sqrt(np.sum(np.abs(d[:, inb]) ** 2, axis=0)).max()) if inb.any() else 0.0
    base = largest * 10 ** (-limits.floor_db / 20)
    old = d[:, k].T
    out, hit = lm.clamp_lines(old, new, limits.max_db_per_play, base)
    d[:, k] = out.T
    nxt = np.fft.irfft(d, nr, axis=1)
    scales = np.ones(p.m)
    for j in range(p.m):
        nxt[j], scales[j] = lm.clamp_peak(Dr[j], nxt[j], limits.max_peak_db_per_play)
    return nxt, int(hit.sum()), scales


def tikhonov_solve(H, w, mu, x):
    """The `matrix` inverse applied: Z x per line, Z the Tikhonov inverse of W^1/2 H."""
    Z, _ = lm.line_inverse(H, w, 'tikhonov', mu)
    return np.einsum('lrc,lc->lr', Z, x)


def grid_bin(f, df):
    """The model's grid line nearest each record frequency (the record lines inside one grid
    line, `q` of them: 16 at a 0.0625 Hz record and a 1 Hz grid)."""
    return np.floor(np.asarray(f) / df + 0.5).astype(int)


class _LineLaw(laws.Law):
    """Common start: the prepared model, the record lines a law may change, the setup's limits."""
    base_name = 'line_law'

    def start(self, setup):
        super().start(setup)
        self._prepare(setup.grid)
        self.rung = None

    def _prepare(self, grid):
        s = self.setup
        self.p = lm.Prepared(grid, s.fs_hz, s.band_hz, s.weights)
        self.k, self.f, self.H, self.w, self.inb = self.p.lines_of(s.frames)

    def _step_out(self, Dr, d, new):
        drive, clamped, scales = clamped_drive(self.p, self.setup.limits, Dr, d, self.k, new)
        self.last_step = dict(corrected_lines=int(self.k.size), clamped_lines=clamped,
                              peak_scale_min=float(np.min(scales)))
        return drive


# ---------------------------------------------------------------------------------------------- C2
class GainRuleLaw(_LineLaw):
    """C2, `matrix` with `gain_rule = scheduled` (`gain_rule = fixed` is `matrix` itself, line for
    line). Per line: `g = gain x min(1, coherence_margin) x step_factor`; the step factor halves
    on a line whose error grew over the last play and recovers by 1.5 a play (to at most 1) on a
    line whose error fell; the law keeps the best drive seen per band and steps back to it when
    a band's error grew by more than 1 dB. Choices made where the catalog is open:

    - "Line" is the model's grid line (1 Hz): the error of a grid line is the weighted error power
      summed over the record lines nearest it (16 of them), since one record line's error is too
      noisy to steer by near convergence. Every record line takes its grid line's gain.
    - `coherence_margin` of a grid line: `(gamma2 - 0.8) / (0.95 - 0.8)`, gamma2 the lowest
      multiple coherence of the identification over the controls with weight there (0.8 the
      trust floor; full gain from 0.95 up). A model with no coherence (the small-signal response)
      has margin 1.
    - "Band" is a third octave (the harness's 21 bands, 20 Hz to 2 kHz centers, cut to the band).
      "Grew by more than 1 dB" is against the best play of that band at the rung: the band's
      error power over its best power above 10^0.1. Stepping back puts the best drive back on
      that band's lines (the step is not applied there this play).
    - Errors at different rungs are not compared: at a new rung the step factors return to 1 and
      the bests are cleared.
    - The step factor has no lower bound (after eight plays it is at least 2^-7)."""
    name = 'gain_rule'

    def __init__(self, gain=0.25, floor=0.01, gain_rule='scheduled', margin_full=0.95, step_back_db=1.0):
        lm.in_range('gain', gain, 0.05, 1.0)
        lm.in_range('floor', floor, 0.01, 0.3)
        if gain_rule not in ('fixed', 'scheduled'):
            raise lm.Refusal('parameter', f'gain_rule {gain_rule}')
        self.gain, self.floor, self.gain_rule = gain, floor, gain_rule
        self.margin_full, self.step_back_db = margin_full, step_back_db

    def start(self, setup):
        super().start(setup)
        self.mu = lm.tikhonov_mu(self.p, self.floor)
        g = setup.grid
        self.bin = grid_bin(self.f, g.df_hz)
        self.nbins = g.lines
        if setup.coherence is not None:
            coh = np.asarray(setup.coherence)[:, np.clip(self.bin, 0, g.lines - 1)].T        # (lines, n)
            used = self.w > 0
            low = np.where(used, coh, np.inf).min(axis=1)
            low = np.where(np.isfinite(low), low, 1.0)
            self.margin = np.clip((low - TRUST_FLOOR) / (self.margin_full - TRUST_FLOOR), 0.0, None)
        else:
            self.margin = np.ones(self.k.size)
        edges = [(c * 2 ** (-1 / 6), c * 2 ** (1 / 6)) for c in THIRD_OCTAVES_HZ]
        self.band_of = np.full(self.k.size, -1)
        for b, (lo, hi) in enumerate(edges):
            self.band_of[(self.f >= lo) & (self.f < hi)] = b
        self.nbands = len(edges)
        self._reset()

    def _reset(self):
        self.sf = np.ones(self.nbins)
        self.prev_bin = None
        self.best_pow = np.full(self.nbands, np.inf)
        self.best_drive = [None] * self.nbands

    def seed(self):
        R = self.setup.reference
        r = np.fft.rfft(R, axis=1)
        dv = tikhonov_solve(self.H, self.w, self.mu, r[:, self.k].T)
        d = np.zeros((self.p.m, R.shape[1] // 2 + 1), complex)
        d[:, self.k] = dv.T
        return np.fft.irfft(d, R.shape[1], axis=1)

    def iterate(self, play):
        R, Y, Dr = play['reference'], play['response'], play['drive']
        if play['rung_db'] != self.rung:
            self.rung = play['rung_db']
            self._reset()
        e = np.fft.rfft(R - Y, axis=1)[:, self.k].T                      # (lines, n)
        d = np.fft.rfft(Dr, axis=1)
        old = d[:, self.k].T.copy()
        dv = tikhonov_solve(self.H, self.w, self.mu, e)
        if self.gain_rule == 'fixed':
            new = old + self.gain * dv
            self.last_rule = dict(step_back_bands=0, mean_gain=self.gain)
            return self._step_out(Dr, d, new)
        pw = np.sum(np.abs(e) ** 2 * self.w ** 2, axis=1)                  # weighted error power per line
        pbin = np.bincount(self.bin, pw, minlength=self.nbins)
        if self.prev_bin is not None:
            grew = pbin > self.prev_bin
            self.sf = np.where(grew, 0.5 * self.sf, np.minimum(1.0, 1.5 * self.sf))
        self.prev_bin = pbin
        g = self.gain * np.minimum(1.0, self.margin) * self.sf[self.bin]
        new = old + g[:, None] * dv
        back = 0
        for b in range(self.nbands):
            sel = self.band_of == b
            if not sel.any():
                continue
            pb = float(pw[sel].sum())
            if pb > self.best_pow[b] * 10 ** (self.step_back_db / 10):
                new[sel] = self.best_drive[b]
                back += 1
            elif pb < self.best_pow[b]:
                self.best_pow[b] = pb
                self.best_drive[b] = old[sel].copy()
        self.last_rule = dict(step_back_bands=back, mean_gain=float(np.mean(g)))
        out = self._step_out(Dr, d, new)
        self.last_step.update(self.last_rule)
        return out

    def describe(self):
        return dict(name=self.name, gain=self.gain, floor=self.floor, gain_rule=self.gain_rule,
                    margin_full=self.margin_full, step_back_db=self.step_back_db)


# ---------------------------------------------------------------------------------------------- C3
def welch_spectra(D, Y, nfft):
    """Hann-windowed, half-overlapped segments of `nfft` frames over the whole record: G_dd
    (lines, m, m), G_yd (lines, n, m), G_yy (lines, n) on the grid's lines (0 to fs/2)."""
    win = np.hanning(nfft + 1)[:-1]
    hop = nfft // 2
    segs = (D.shape[1] - nfft) // hop + 1
    L = nfft // 2 + 1
    m, n = D.shape[0], Y.shape[0]
    Gdd = np.zeros((L, m, m), complex)
    Gyd = np.zeros((L, n, m), complex)
    Gyy = np.zeros((L, n))
    for s in range(segs):
        a = s * hop
        X = np.fft.rfft(D[:, a:a + nfft] * win, axis=1).T            # (L, m)
        Yf = np.fft.rfft(Y[:, a:a + nfft] * win, axis=1).T           # (L, n)
        Gdd += X[:, :, None] * np.conj(X[:, None, :])
        Gyd += Yf[:, :, None] * np.conj(X[:, None, :])
        Gyy += np.abs(Yf) ** 2
    return Gdd, Gyd, Gyy, segs


def one_play_estimate(D, Y, nfft, lines, condition_limit=1000.0):
    """The one-play estimate on grid lines `lines`: H_play = G_yd G_dd^-1, the condition number
    of G_dd, and each control's multiple coherence (G_yd G_dd^-1 G_dy)_cc / G_yy,cc; formed only
    where the condition number is at most `condition_limit` (zero elsewhere)."""
    Gdd, Gyd, Gyy, segs = welch_spectra(D, Y, nfft)
    Gdd, Gyd, Gyy = Gdd[lines], Gyd[lines], Gyy[lines]
    sv = np.linalg.svd(Gdd, compute_uv=False)
    cond = np.where(sv[:, -1] > 0, sv[:, 0] / np.where(sv[:, -1] > 0, sv[:, -1], 1.0), np.inf)
    ok = cond <= condition_limit
    Hp = np.zeros_like(Gyd)
    Hp[ok] = np.einsum('lcj,ljk->lck', Gyd[ok], np.linalg.inv(Gdd[ok]))
    num = np.real(np.einsum('lcj,lcj->lc', Hp, np.conj(Gyd)))
    coh = np.clip(np.where(Gyy > 0, num / np.where(Gyy > 0, Gyy, 1.0), 0.0), 0.0, 1.0)
    cond = np.where(ok, cond, np.inf)
    return Hp, cond, coh, segs


class UpdatingLaw(_LineLaw):
    """C3, `matrix_updating`: after each play the model on its grid moves toward what the play
    measured, then `matrix`'s step is taken with the new model's inverse (Tikhonov floor and gain
    as `matrix`, the floor's value recomputed from the new model, as `matrix` sets it from the
    model it is given). The two estimates of the catalog's section 7, each where it is sound,
    both only from plays at the rung being played:

    (a) one play, on grid lines where G_dd's condition number is at most `condition_limit` (1 000,
        `matrix`'s truncation default): per control row, `H^ <- (1 - w c) H^ + w c H_play`, c the
        control's multiple coherence of the play, 0 under the trust floor 0.8;
    (b) two plays at one rung, on the grid lines (a) refused for conditioning, where the drive
        change is above `noise_multiple` (10) times the drive noise:
        `H^ <- H^ + w (dY - H^ dD) dD^H (dD dD^H + delta I)^-1`, with dD (m by q) and dY (n by q)
        the changes in drive and response spectra over the q record lines nearest the grid line.

    `w` is `update_ratio`, 0 to 0.5 (default 0.25). Choices made where the catalog is open:

    - The spectra of (a) are Welch averages over the whole played record with the grid's own
      segment length (8 192 frames, Hann, half overlap: 31 segments of a 131 072-frame record).
    - The drive noise and `delta`: the response noise per record line (the setup's noise sigma,
      referred to full level by the rung's factor: N sigma^2 / factor^2 in the unnormalized
      transform), doubled for a difference of two plays, referred to the drive through the
      model's largest singular value at the grid line: sigma_dn^2 = 2 N sigma^2 / (factor s_max)^2,
      the drive change whose response through the model's strongest direction is as large as the
      noise. `delta = q sigma_dn^2`; the update is applied where the drive change's norm over
      the q lines exceeds `noise_multiple x sqrt(q) x sigma_dn`.
    - (b) is not used where (a) was refused only for coherence (a low coherence is noise or
      distortion, which a second play does not remove).
    - The model carries across rungs: a new rung starts from the last updated model; only the
      estimates are kept to one rung (the two-play pair is cleared at a new rung).
    - The trust mask stays the identification's; the update does not change which lines are
      corrected."""
    name = 'matrix_updating'

    def __init__(self, gain=0.25, floor=0.01, update_ratio=0.25, condition_limit=1000.0, noise_multiple=10.0):
        lm.in_range('gain', gain, 0.05, 1.0)
        lm.in_range('floor', floor, 0.01, 0.3)
        lm.in_range('update_ratio', update_ratio, 0.0, 0.5)
        self.gain, self.floor, self.update_ratio = gain, floor, update_ratio
        self.condition_limit, self.noise_multiple = condition_limit, noise_multiple

    def start(self, setup):
        super().start(setup)
        g = setup.grid
        self.Hg = g.response_on_grid(np.arange(g.lines))                 # complex, (L, n, m)
        self.trusted = g.trusted
        self.df = g.df_hz
        self.nfft = 2 * (g.lines - 1)
        kk = np.arange(g.lines) * g.df_hz
        self.glines = np.nonzero((kk >= setup.band_hz[0]) & (kk <= setup.band_hz[1]))[0]
        self.mu = lm.tikhonov_mu(self.p, self.floor)
        self.prev = None
        self.updates = []

    def _rebuild(self):
        grid = lm.ModelGrid(self.df, self.Hg, self.trusted)
        self._prepare(grid)
        self.mu = lm.tikhonov_mu(self.p, self.floor)

    def seed(self):
        R = self.setup.reference
        r = np.fft.rfft(R, axis=1)
        dv = tikhonov_solve(self.H, self.w, self.mu, r[:, self.k].T)
        d = np.zeros((self.p.m, R.shape[1] // 2 + 1), complex)
        d[:, self.k] = dv.T
        return np.fft.irfft(d, R.shape[1], axis=1)

    def update_model(self, D, Y, rung_db):
        """Move the grid model toward the play (D, Y at full level). Returns counts."""
        w = self.update_ratio
        info = dict(a_lines=0, b_lines=0)
        if w <= 0:
            return info
        gl = self.glines
        Hp, cond, coh, _ = one_play_estimate(D, Y, self.nfft, gl, self.condition_limit)
        good = cond <= self.condition_limit
        c = np.where(coh >= TRUST_FLOOR, coh, 0.0) * good[:, None]           # (lines, n)
        H = self.Hg[gl]
        H = (1 - w * c)[:, :, None] * H + (w * c)[:, :, None] * Hp
        info['a_lines'] = int(good.sum())
        nr = D.shape[1]
        dspec = np.fft.rfft(D, axis=1)
        yspec = np.fft.rfft(Y, axis=1)
        if self.prev is not None and self.prev[0] == rung_db and (~good).any():
            fac = 10 ** (rung_db / 20)
            sig = self.setup.noise_sigma or 0.0
            f = np.arange(nr // 2 + 1) * self.setup.fs_hz / nr
            b = grid_bin(f, self.df)
            dD = dspec - self.prev[1]
            dY = yspec - self.prev[2]
            for i in np.nonzero(~good)[0]:
                sel = np.nonzero(b == gl[i])[0]
                q = sel.size
                if q == 0:
                    continue
                Hl = H[i]
                smax = float(np.linalg.svd(Hl, compute_uv=False)[0])
                if smax <= 0:
                    continue
                sdn2 = 2 * nr * sig ** 2 / (fac * smax) ** 2
                A, B = dD[:, sel], dY[:, sel]
                if np.linalg.norm(A) <= self.noise_multiple * np.sqrt(q * sdn2):
                    continue
                delta = q * sdn2
                # dD^H (dD dD^H + delta I)^-1 by the SVD of dD, which stays exact where dD is of low rank
                U, S, Vh = np.linalg.svd(A, full_matrices=False)
                K = np.conj(Vh.T) @ np.diag(S / (S * S + delta)) @ np.conj(U.T)
                H[i] = Hl + w * (B - Hl @ A) @ K
                info['b_lines'] += 1
        self.Hg = self.Hg.copy()
        self.Hg[gl] = H
        self.prev = (rung_db, dspec, yspec)
        self._rebuild()
        return info

    def iterate(self, play):
        R, Y, Dr = play['reference'], play['response'], play['drive']
        if play['rung_db'] != self.rung:
            self.rung = play['rung_db']
            self.prev = None
        info = self.update_model(Dr, Y, play['rung_db'])
        e = np.fft.rfft(R - Y, axis=1)[:, self.k].T
        d = np.fft.rfft(Dr, axis=1)
        new = d[:, self.k].T + self.gain * tikhonov_solve(self.H, self.w, self.mu, e)
        out = self._step_out(Dr, d, new)
        self.last_step.update(info)
        return out

    def describe(self):
        return dict(name=self.name, gain=self.gain, floor=self.floor, update_ratio=self.update_ratio,
                    condition_limit=self.condition_limit, noise_multiple=self.noise_multiple)


# ---------------------------------------------------------------------------------------------- C5
class LeastEffortLaw(_LineLaw):
    """C5, `least_effort`. Per line the next drive minimizes
    `(R - Y)^H W (R - Y) + rho_d D^H D + mu (D - D_k)^H (D - D_k)` with `Y = Y_k + H^ (D - D_k)`:

        D_{k+1} = D_k + (H^^H W H^ + (rho_d + mu) I)^-1 [H^^H W (R - Y_k) - rho_d D_k]

    whose fixed point, the structure H being linear, is `D* = (H^^H W H + rho_d I)^-1 H^^H W R`
    (the ridge solution only when H^ = H). `rho_d` and `mu` are given as fractions of the largest
    singular value squared of W^1/2 H^ on the line (`scale='line'`, the catalog's words), or of
    the band's largest (`scale='band'`, as `matrix`'s floor is set; with `rho_frac = 0` and unit
    weights that is `matrix` with Tikhonov at gain 1 and floor sqrt(mu_frac), line for line).
    Choices made where the catalog is open:

    - Defaults `rho_frac = 0.01` (a direction whose singular value is under a tenth of the line's
      largest is given up rather than driven) and `mu_frac = 3.0` (the strongest direction moves
      about a quarter of the way a play, as the `matrix` gain 0.25 does; 1.0 was also tried, a
      half, as the earlier gain 0.5). Neither is tuned.
    - The first drive is the step from D_0 = 0 and Y_0 = 0: `(H^^H W H^ + (rho_d + mu) I)^-1
      H^^H W R`.
    - W is the setup's weights with the trust mask (an untrusted control has weight 0 on the
      line), as `matrix` uses them."""
    name = 'least_effort'

    def __init__(self, rho_frac=0.01, mu_frac=3.0, scale='line'):
        if not (np.isfinite(rho_frac) and rho_frac >= 0):
            raise lm.Refusal('parameter', f'rho_frac {rho_frac}')
        if not (np.isfinite(mu_frac) and mu_frac > 0):
            raise lm.Refusal('parameter', f'mu_frac {mu_frac}')
        if scale not in ('line', 'band'):
            raise lm.Refusal('parameter', f'scale {scale}')
        self.rho_frac, self.mu_frac, self.scale = rho_frac, mu_frac, scale

    def start(self, setup):
        super().start(setup)
        Hw = self.H * self.w[:, :, None]
        self.HwH = np.einsum('lcr,lcs->lrs', np.conj(Hw), Hw)                 # H^H W H, (lines, m, m)
        if self.scale == 'line':
            s2 = np.linalg.svd(Hw, compute_uv=False)[:, 0] ** 2
        else:
            s2 = np.full(self.k.size, lm.tikhonov_mu(self.p, 1.0) ** 2)
        self.rho = self.rho_frac * s2
        mu = self.mu_frac * s2
        eye = np.eye(self.p.m)[None]
        self.Ainv = np.linalg.inv(self.HwH + (self.rho + mu)[:, None, None] * eye)

    def _rhs(self, x, dk):
        Hw2 = self.H * (self.w ** 2)[:, :, None]                                # W H
        return np.einsum('lcr,lc->lr', np.conj(Hw2), x) - self.rho[:, None] * dk

    def seed(self):
        R = self.setup.reference
        r = np.fft.rfft(R, axis=1)
        dv = np.einsum('lrs,ls->lr', self.Ainv, self._rhs(r[:, self.k].T, 0.0))
        d = np.zeros((self.p.m, R.shape[1] // 2 + 1), complex)
        d[:, self.k] = dv.T
        return np.fft.irfft(d, R.shape[1], axis=1)

    def iterate(self, play):
        R, Y, Dr = play['reference'], play['response'], play['drive']
        e = np.fft.rfft(R - Y, axis=1)[:, self.k].T
        d = np.fft.rfft(Dr, axis=1)
        old = d[:, self.k].T.copy()
        new = old + np.einsum('lrs,ls->lr', self.Ainv, self._rhs(e, old))
        return self._step_out(Dr, d, new)

    def describe(self):
        return dict(name=self.name, rho_frac=self.rho_frac, mu_frac=self.mu_frac, scale=self.scale)


# ---------------------------------------------------------------------------------------------- C7
class BandTransitionLaw(_LineLaw):
    """C7, `matrix` with `band_transition`: every control is used (tall, weighted least squares)
    below the transition, and only a chosen subset of as many controls as drives (square) above
    it, with a blend between. Built as `matrix` with a weight per line: the subset's controls keep
    their weights everywhere; every other control's weight is multiplied by b(f), 1 below
    `f_lo`, 0 above `f_hi`, linear in log frequency between. Choices made where the catalog is
    open:

    - The transition at `transition_hz = 500` Hz with a blend one octave wide, from 500 / sqrt 2
      to 500 x sqrt 2 Hz (354 to 707 Hz). Not tuned.
    - The subset: the controls the paired law would pair with the drives, by the same rule
      (`laws.pairing_from_model`: the assignment that maximizes the mean of log10 |H_ij|) over
      the model's grid lines from `f_lo` to the band's top.
    - On a square or wide setup the subset is every control, so the law is `matrix` line for line.
    - The Tikhonov floor's value is `matrix`'s, from the band's largest singular value with the
      full weights."""
    name = 'band_transition'

    def __init__(self, gain=0.25, floor=0.01, transition_hz=500.0, blend_octaves=1.0):
        lm.in_range('gain', gain, 0.05, 1.0)
        lm.in_range('floor', floor, 0.01, 0.3)
        self.gain, self.floor = gain, floor
        self.transition_hz, self.blend_octaves = float(transition_hz), float(blend_octaves)

    def start(self, setup):
        super().start(setup)
        self.mu = lm.tikhonov_mu(self.p, self.floor)
        n, m = self.p.n, self.p.m
        self.f_lo = self.transition_hz * 2 ** (-self.blend_octaves / 2)
        self.f_hi = self.transition_hz * 2 ** (self.blend_octaves / 2)
        if n > m:
            lo = self.f_lo if self.f_lo < setup.band_hz[1] - setup.grid.df_hz else setup.band_hz[0]
            self.subset = sorted(set(laws.pairing_from_model(setup.grid, (max(lo, setup.band_hz[0]), setup.band_hz[1]))))
        else:
            self.subset = list(range(n))
        lf = np.log(self.f)
        b = np.clip((np.log(self.f_hi) - lf) / (np.log(self.f_hi) - np.log(self.f_lo)), 0.0, 1.0)
        mult = np.ones((self.k.size, n))
        others = [c for c in range(n) if c not in self.subset]
        mult[:, others] = b[:, None]
        self.w = self.w * np.sqrt(mult)              # sqrt weights: the weight on the squared error is b

    def seed(self):
        R = self.setup.reference
        r = np.fft.rfft(R, axis=1)
        dv = tikhonov_solve(self.H, self.w, self.mu, r[:, self.k].T)
        d = np.zeros((self.p.m, R.shape[1] // 2 + 1), complex)
        d[:, self.k] = dv.T
        return np.fft.irfft(d, R.shape[1], axis=1)

    def iterate(self, play):
        R, Y, Dr = play['reference'], play['response'], play['drive']
        e = np.fft.rfft(R - Y, axis=1)[:, self.k].T
        d = np.fft.rfft(Dr, axis=1)
        new = d[:, self.k].T + self.gain * tikhonov_solve(self.H, self.w, self.mu, e)
        return self._step_out(Dr, d, new)

    def describe(self):
        return dict(name=self.name, gain=self.gain, floor=self.floor, transition_hz=self.transition_hz,
                    blend_octaves=self.blend_octaves, subset=getattr(self, 'subset', None))


CANDIDATES = dict(gain_rule=GainRuleLaw, matrix_updating=UpdatingLaw, least_effort=LeastEffortLaw,
                  band_transition=BandTransitionLaw)
