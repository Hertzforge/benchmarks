"""A tiny structure in the MIMO Random suite's problem-folder form, for tests that run the whole chain (generation,
case, loop, scorer, batch) without the set's data: 3 controls, 2 drives, 4 held-out gauges, two rigid suspension
modes and six article modes in the band, each article mode with a softening and hardening rule."""
import hashlib
import json
import os

import numpy as np

MODES_HZ = [3.0, 5.0, 90.0, 210.0, 380.0, 640.0, 1050.0, 1600.0]
RIGID = 2


def structure(variant='realistic', seed=0, n=3, m=2, h=4, effects=('soft', 'hard'), fitted=False):
    """`fitted`: the linear variant ('none') with the set's linear-tier step (the fitted discretization) in place of
    the equalized step."""
    rng = np.random.default_rng(1000 + seed)
    outs = ([dict(name=f'c{i + 1:02d}', role='control') for i in range(n)]
            + [dict(name=f'h{i + 1:02d}', role='held_out') for i in range(h)])
    modes, fc = [], []
    for k, f in enumerate(MODES_HZ):
        mo = dict(f_hz=f, zeta=0.02, drive_shape=(50 * rng.standard_normal(m)).tolist(),
                  output_shape=rng.standard_normal(n + h).tolist())
        if k < RIGID or variant == 'none':
            mo['reference_amplitude'] = 1e30
            fc.append(0.0)
        else:
            mo['reference_amplitude'] = 1e-4
            mo['level'] = dict(drop=0.04 if 'soft' in effects else 0.0, drop_exponent=1.0,
                               rise=0.002 if 'hard' in effects else 0.0, rise_exponent=2.0, rise_cap=4.0,
                               damping_gain=1.0, damping_exponent=1.0, damping_cap=1.0)
            fc.append(-0.02)
        modes.append(mo)
    sid = f'frame-3x2' + ('' if variant == 'none' else f'-{variant}')
    sim = dict(feedthrough=0.0, residual=[], transport_delay_samples=0, output_delays_s=[],
               step=dict(kind='equalized', band_hz=2000.0, half_taps=2))
    if fitted and variant == 'none':
        del sim['step']
        sim['discretization'] = dict(kind='fitted', band_hz=2200.0, taps=9, delay=4)
    return dict(schema='hertzforge-benchmark-structure/0.2-draft', structure_id=sid, seed=seed, variant=variant,
                kind='modal' if variant == 'none' else 'jointed', what='a tiny test structure',
                units=dict(drive='V', output='m/s^2'), n_modes=len(modes), n_drives=m, n_outputs=n + h,
                force_per_volt=1.0, rigid_modes=RIGID, drives=[dict(name=f'd{j + 1:02d}') for j in range(m)],
                outputs=outs, level_law=dict(kind='jointed', delta=0.0, damping_gain=0.0, freq_exponent=1.0,
                                             damping_exponent=1.0, decay_cycles=5.0),
                level_targets=dict(frequency_change=fc),
                simulator=sim, modes=modes)


def write_random_problem(root, variant='realistic', seed=0, **kw):
    """A Random-suite problem folder (structure.json and the problem.json fields the suite reads). Returns its name."""
    st = structure(variant, seed, **kw)
    name = st['structure_id'] + f'_s{seed:02d}'
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, 'structure.json')
    with open(p, 'w') as fh:
        json.dump(st, fh)
    sha = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    meta = dict(stage=2, effects=['softening', 'hardening'],
                structure=dict(id=st['structure_id'], seed=seed, variant=variant, level_word=variant,
                               cls='more controls than drives', controls=3, drives=2, modes=st['n_modes'],
                               file='structure.json', sha256=sha))
    with open(os.path.join(d, 'problem.json'), 'w') as fh:
        json.dump(meta, fh)
    return name
