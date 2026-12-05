"""The loop's stepper: the structure stepped as the runner's simulator steps it.

A structure whose `simulator.discretization` is {"kind": "fitted", ...} (the benchmark set's linear tier) is stepped
by its fitted modal filters, the simulator's own (`fitted.rs`), restated in the Sine suite's `sine/pyloop/fitted.py`
and used here as it is. Every other structure is stepped by the reference model (`reference_model.simulate_level`
and `discrete_frf`), whose step is the simulator's for the jointed structures. The reference model's own step for a
modal structure is the triangle hold, which the runner does not use for the linear tier.

`simulate_level` and `discrete_frf` take the reference model's arguments and give its results' fields that the
loop reads: `outputs` (samples, rows), `state` (to continue a record) and `peak_envelope` (zero for the linear tier,
which has no level rule).
"""
import importlib.util
import os

import numpy as np

from . import rm

_FITTED_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                            'sine', 'pyloop', 'fitted.py')
_spec = importlib.util.spec_from_file_location('sine_fitted', _FITTED_PATH)
fitted = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fitted)

_CACHE = {}


def kind(st):
    """The stepper's name, as recorded in a run file: `fitted` for the fitted modal filters, else `reference_model`."""
    return 'fitted' if fitted.is_fitted(st) else 'reference_model'


def _rows(st, rows):
    return np.arange(st.n_outputs) if rows is None else np.asarray(rows, int)


def _filters(st, rows, fs):
    key = (id(st), tuple(int(r) for r in rows), float(fs))
    f = _CACHE.get(key)
    if f is None or f[0] is not st:
        f = (st, fitted.FittedModal(st, rows, fs))
        _CACHE[key] = f
    return f[1]


class Run:
    def __init__(self, outputs, state, peak_envelope):
        self.outputs, self.state, self.peak_envelope = outputs, state, peak_envelope


def simulate_level(st, drive, fs, rows=None, state=None, **kw):
    """Step `drive` (samples, drives) through the structure, from rest unless `state` (the `state` of the previous
    call with the same structure, fs and rows). Returns an object with `outputs` (samples, rows) and `state`."""
    if not fitted.is_fitted(st):
        return rm.simulate_level(st, drive, fs, rows=rows, state=state, **kw)
    rr = _rows(st, rows)
    fm = _filters(st, rr, fs)
    fm.w = np.zeros_like(fm.w) if state is None else np.array(state, float)
    y = fm.step(np.atleast_2d(np.asarray(drive, float)))
    return Run(y, fm.w.copy(), np.zeros(st.n_modes))


def discrete_frf(st, f_hz, fs, rows=None):
    """The exact response of the stepped structure at `f_hz`, (lines, rows, drives), per structure volt."""
    if not fitted.is_fitted(st):
        return rm.discrete_frf(st, f_hz, fs, rows=rows)
    return _filters(st, _rows(st, rows), fs).frf(f_hz)
