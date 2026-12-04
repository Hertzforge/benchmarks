"""The harness's law interface and the baseline arms.

A law is given a `Setup` by `start(setup)`, makes the first drive by `seed()`, and the next drive
from each play by `iterate(play)`. Everything a law sees is at full level: the reference, the
drive it returns, and the response of each play referred to full level (the harness plays the
drive at the rung's level and divides the response by it). The truth (the structure, the ideal
drive) is never in the setup a law is given, except to the `ideal` arm, which is the yardstick
and not a law.

Arms:

- `matrix`, `gradient`, `paired`: the product's law math (`lawmath.py`, held to the crate's
  parity vectors), with the setup's growth limits. `paired` takes the product's pairing rule
  (`spread` by default, drive j with control j x controls / drives; `in_order`, drive j with
  control j); the testbed's pairing from the model, the assignment of drives to distinct controls
  that maximizes the mean over the band of log10 |H_ij|, is `pairing='model'` and needs SciPy.
  Optional segmented call (`segment_len`).
- `published`: the fixed-gain iteration as the road-simulation sources print it, and nothing
  more. U_1 = a G+ R (the sources start from u = y = 0, so the first error is the reference),
  U_k+1 = U_k + a G+ (R - Y_k), with a uniform gain a = 0.5 (S66 prints 0 < a <= 1; S3's M is
  diagonal with values 0 to 1), G+ the pseudo-inverse per line by SVD leaving out singular values
  under 1/1000 of the line's largest (the 1000 traces to S2), corrected on the band's lines only
  (S5's truncated norm over [w_min, w_max]). No weights, no trust mask, no regularization floor,
  no growth clamps, no peak cap: the harness's guards still apply to it as to every arm. One
  addition the sources do not state and a record law cannot do without: the model is taken from
  its grid to the record's lines by the same magnitude and unwrapped-phase interpolation the
  product uses.
- `ideal`: plays the stored ideal drive of a reachable reference every time; the yardstick for
  drive effort (and the error floor under the noise). Not a law.
"""
import time

import numpy as np
from . import lawmath as lm


class Setup:
    """What a law is given: the identified model, rate, band, weights, record length, the
    growth limits of the guard setting, and the reference at full level (n, frames). The candidates
    adds the identification's multiple coherence on its grid (`coherence`, (controls, grid lines),
    None where the identification has none) and the measurement noise's sigma per sample
    (`noise_sigma`, the noise floor the product measures with its identification), for the
    candidates that use them; the baselines read neither."""

    def __init__(self, grid, fs_hz, band_hz, weights, reference, limits, ident_kind='', ideal=None, coherence=None,
                 noise_sigma=None):
        self.grid, self.fs_hz, self.band_hz = grid, float(fs_hz), tuple(band_hz)
        self.coherence = None if coherence is None else np.asarray(coherence, float)   # (controls, grid lines)
        self.noise_sigma = noise_sigma    # the measurement noise's sigma per sample (the identification's floor)
        self.weights = np.asarray(weights, float)
        self.reference = np.asarray(reference, float)
        self.limits = limits
        self.ident_kind = ident_kind
        self._ideal = ideal           # only the ideal arm reads it

    @property
    def n(self):
        return self.grid.controls

    @property
    def m(self):
        return self.grid.drives

    @property
    def frames(self):
        return self.reference.shape[1]


class Law:
    """The interface. `start(setup)`; `seed()` -> drive (m, frames) at full level;
    `iterate(play)` -> drive, where `play` is a dict with `reference`, `response` (referred to
    full level), `drive` (the drive played, at full level), `rung_db`, `index`."""
    name = 'law'

    def start(self, setup):
        self.setup = setup

    def seed(self):
        raise NotImplementedError

    def iterate(self, play):
        raise NotImplementedError

    def describe(self):
        return dict(name=self.name)


def pairing_from_model(grid, band_hz):
    k = np.arange(grid.lines)
    fk = k * grid.df_hz
    k = k[(fk >= band_hz[0]) & (fk <= band_hz[1])]
    H = grid.response_on_grid(k)
    score = np.mean(np.log10(np.abs(H) + 1e-300), axis=0)      # (n, m)
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(-score)
    pairing = np.empty(grid.drives, int)
    pairing[cols] = rows
    return [int(i) for i in pairing]


def pairing_rule(rule, controls, drives):
    """The product's pairing rules (`hertzforge-law-sdk` `twr_mimo::builtin::pairing`): for each drive, its control."""
    if rule == 'in_order':
        return list(range(drives))
    if rule == 'spread':
        return [j * controls // drives for j in range(drives)]
    raise lm.Refusal('parameter', f'pairing {rule}')


class CrateLaw(Law):
    """matrix, gradient or paired from the product's law math."""

    def __init__(self, kind, segment_len=None, **params):
        self.kind, self.segment_len, self.params = kind, segment_len, params
        self.name = kind if not segment_len else f'{kind}-seg{segment_len}'

    def start(self, setup):
        super().start(setup)
        s = setup
        args = (s.grid, s.fs_hz, s.band_hz, s.weights)
        if self.kind == 'matrix':
            self.law = lm.MatrixLaw(*args, limits=s.limits, **self.params)
        elif self.kind == 'gradient':
            self.law = lm.GradientLaw(*args, limits=s.limits, **self.params)
        elif self.kind == 'paired':
            params = dict(self.params)
            rule = params.pop('pairing', 'spread')
            self.pairing = (pairing_from_model(s.grid, s.band_hz) if rule == 'model'
                            else pairing_rule(rule, s.n, s.m))
            self.law = lm.PairedLaw(*args, self.pairing, limits=s.limits, **params)
        else:
            raise ValueError(self.kind)
        self.plan = lm.SegmentPlan(s.frames, self.segment_len) if self.segment_len else None

    def seed(self):
        R = self.setup.reference
        return (lm.seed_segmented(self.law, self.plan, R) if self.plan else self.law.seed(R)).drive

    def iterate(self, play):
        R, Y, D = play['reference'], play['response'], play['drive']
        st = lm.iterate_segmented(self.law, self.plan, R, Y, D) if self.plan else self.law.iterate(R, Y, D)
        self.last_step = dict(corrected_lines=st.corrected_lines, clamped_lines=st.clamped_lines,
                              peak_scale_min=float(np.min(st.peak_scale)))
        return st.drive

    def describe(self):
        d = dict(name=self.name, kind=self.kind, segment_len=self.segment_len, params=self.params)
        if self.kind == 'paired':
            d['pairing'] = getattr(self, 'pairing', None)
        return d


class PublishedLaw(Law):
    """The fixed-gain iteration as printed (see the module notes)."""
    name = 'published'

    def __init__(self, gain=0.5, threshold=1000.0):
        self.gain, self.threshold = gain, threshold

    def start(self, setup):
        super().start(setup)
        nr = setup.frames
        f = np.arange(nr // 2 + 1) * setup.fs_hz / nr
        self.k = np.nonzero((f >= setup.band_hz[0]) & (f <= setup.band_hz[1]))[0]
        H = setup.grid.response_at(f[self.k])
        U, S, Vh = np.linalg.svd(H, full_matrices=False)
        inv = np.where(S > S[:, :1] / self.threshold, 1.0 / np.where(S > 0, S, 1.0), 0.0)
        self.Gp = np.einsum('lkr,lk,lck->lrc', np.conj(Vh), inv, np.conj(U))     # (lines, m, n)

    def _correction(self, e):
        E = np.fft.rfft(e, axis=1)
        D = np.zeros((self.setup.m, E.shape[1]), complex)
        D[:, self.k] = self.gain * np.einsum('lrc,cl->rl', self.Gp, E[:, self.k])
        return np.fft.irfft(D, self.setup.frames, axis=1)

    def seed(self):
        return self._correction(self.setup.reference)

    def iterate(self, play):
        return play['drive'] + self._correction(play['reference'] - play['response'])

    def describe(self):
        return dict(name=self.name, gain=self.gain, threshold=self.threshold)


class IdealLaw(Law):
    """The stored ideal drive, every play. Not a law: the yardstick."""
    name = 'ideal'
    yardstick = True

    def start(self, setup):
        super().start(setup)
        if setup._ideal is None:
            raise lm.Refusal('no_ideal', 'the reference has no ideal drive')

    def seed(self):
        return self.setup._ideal.copy()

    def iterate(self, play):
        return self.setup._ideal.copy()


MATRIX_ARMS = {
    # the product's default: the setting the linear tier needs
    'matrix': dict(regularization='tikhonov', floor=0.01, gain=0.25),
    # an earlier setting, kept as a named comparison arm
    'matrix_e12': dict(regularization='tikhonov', floor=0.05, gain=0.5),
}
MATRIX_ARMS['matrix_light'] = MATRIX_ARMS['matrix']     # an earlier name for it
# research option: the same law with the Tikhonov floor
# relative to each line's own largest singular value instead of the band's
MATRIX_ARMS['matrix_line_floor'] = dict(MATRIX_ARMS['matrix'], floor_relative_to='line')


# The five built-in laws of the product's MIMO TWR module, by their catalog ids, and the research
# name each has here: `followed` is `matrix_updating` and `tempered` is `gain_rule`, at the same
# defaults (`hertzforge-law-sdk` `twr_mimo::builtin`).
SHIPPED = {'matrix': 'matrix', 'gradient': 'gradient', 'paired': 'paired', 'followed': 'matrix_updating',
           'tempered': 'gain_rule'}


def make_shipped(law_id, **params):
    """One of the product's five built-in laws by its catalog id."""
    if law_id not in SHIPPED:
        raise ValueError(f'not a built-in law: {law_id}')
    law = make(SHIPPED[law_id], **params)
    law.name = law_id
    return law


def make(name, **params):
    """An arm by name. `matrix` is the crate's matrix law at the product's default, Tikhonov floor
    0.01, gain 0.25; `matrix_e12` (0.05, 0.5) is kept as a named comparison arm; `matrix_light` is
    an earlier name for `matrix`. Parameters named override the arm's. The candidates
    (`gain_rule`, `matrix_updating`, `least_effort`, `band_transition`) are in `candidates.py`."""
    if name in MATRIX_ARMS:
        law = CrateLaw('matrix', **dict(MATRIX_ARMS[name], **params))
        law.name = name
        return law
    if name in ('gradient', 'paired'):
        return CrateLaw(name, **params)
    from . import candidates
    if name in candidates.CANDIDATES:
        return candidates.CANDIDATES[name](**params)
    if name == 'published':
        return PublishedLaw(**params)
    if name == 'ideal':
        return IdealLaw()
    raise ValueError(f'unknown law {name}')


def timed(fn, *a):
    t = time.perf_counter()
    out = fn(*a)
    return out, time.perf_counter() - t
