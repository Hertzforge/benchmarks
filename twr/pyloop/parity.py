"""Parity of this loop's law math with the product's Rust law math crate (`hertzforge-mimo-twr-law-math`), on the
crate's own parity vectors (copied into `twr/tests/data`):

- `mimo_twr_parity.json`: `matrix` (at the vectors' settings, gain 0.5 and Tikhonov floor 0.05), `gradient` and
  `paired`, seed and one iteration each, and the prediction, on small setups;
- `mimo_twr_followed_parity.json`: `followed` (here `matrix_updating`) in closed loop, a seed and four plays;
- `mimo_twr_tempered_parity.json`: `tempered` (here `gain_rule`) in closed loop, a seed and seven plays.

Each comparison is the largest difference relative to the array's largest magnitude (the crate's own comparison).

    python twr/pyloop/parity.py [<data folder>]     # prints the worst of each file; exit 1 over the tolerance
"""
import json
import os
import sys

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = 'pyloop'
from pyloop import candidates as cd, lawmath as lm, laws  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tests', 'data')
TOL = 1e-12
CLOSED_LOOP_TOL = 1e-11   # `followed` revises its model play by play, so its rounding builds up: equal
                          # on macOS, 2.7e-12 at most on Linux's numpy, whose linear algebra rounds differently


def _arr(x):
    return np.array([np.nan if v is None else v for v in x], float)


def _rel(stored, fresh):
    s = _arr(stored)
    f = np.asarray(fresh, float).ravel()
    if s.shape != f.shape:
        return np.inf
    scale = float(np.nanmax(np.abs(s))) if s.size else 0.0
    if not np.array_equal(np.isnan(s), ~np.isfinite(f)):
        return np.inf
    d = np.abs(np.where(np.isnan(s), 0, s) - np.where(np.isfinite(f), f, 0))
    return float(d.max() / scale) if scale > 0 else float(d.max() if d.size else 0.0)


def crate_rows(path=os.path.join(DATA, 'mimo_twr_parity.json')):
    """One row per array of the crate's vectors: (case, what, max_rel); counts and refusals as rows whose max_rel is
    0 when equal and inf when not."""
    data = json.load(open(path))
    rows = []
    for c in data['cases']:
        n, m, L = c['controls'], c['drives'], c['model']['lines']
        resp = np.array(c['model']['response'], float)
        H = (resp[:, 0] + 1j * resp[:, 1]).reshape(L, n, m)
        grid = lm.ModelGrid(c['model']['df_hz'], H, np.array(c['model']['trusted'], bool).reshape(n, L))
        nr = c['record_len']
        R = np.array(c['reference'], float).reshape(n, nr)
        Y = np.array(c['response'], float).reshape(n, nr)
        D = np.array(c['drive'], float).reshape(m, nr)
        fs, band, w = c['fs_hz'], tuple(c['band_hz']), c['weights']
        built = dict(matrix=lambda: lm.MatrixLaw(grid, fs, band, w, gain=0.5, floor=0.05),
                     gradient=lambda: lm.GradientLaw(grid, fs, band, w),
                     paired=lambda: lm.PairedLaw(grid, fs, band, w, c['pairing']))
        for name in ('matrix', 'gradient', 'paired'):
            o = c['outputs'][name]
            try:
                law = built[name]()
            except lm.Refusal as ex:
                rows.append((c['name'], f'{name} refused', 0.0 if o.get('refused') == ex.name else np.inf))
                continue
            if 'refused' in o:
                rows.append((c['name'], f'{name} refused', np.inf))
                continue
            if c['segment_len']:
                plan = lm.SegmentPlan(nr, c['segment_len'])
                sd, it = lm.seed_segmented(law, plan, R), lm.iterate_segmented(law, plan, R, Y, D)
            else:
                sd, it = law.seed(R), law.iterate(R, Y, D)
            for tag, so, mine in (('seed', o['seed'], sd), ('iterate', o['iterate'], it)):
                rows.append((c['name'], f'{name}.{tag}.drive', _rel(so['drive'], mine.drive)))
                rows.append((c['name'], f'{name}.{tag}.peak_scale', _rel(so['peak_scale'], mine.peak_scale)))
                same = so['corrected_lines'] == mine.corrected_lines and so['clamped_lines'] == mine.clamped_lines
                rows.append((c['name'], f'{name}.{tag}.counts', 0.0 if same else np.inf))
        pr = lm.predict(grid, fs, band, w, R, gain=0.5, floor=0.05)
        for key in ('first_drive', 'reachable', 'unreachable_pct', 'not_judged_pct', 'unreachable_total_pct',
                    'drive_peak', 'drive_rms', 'condition'):
            rows.append((c['name'], f'prediction.{key}', _rel(c['outputs']['prediction'][key], pr[key])))
    return rows


def closed_loop_rows(path, law_id):
    """Replay a closed-loop vector (`followed` or `tempered`): the law is started on the stored identification, its
    seed compared with the stored seed drive, then each play is given the stored response to the stored drive and
    its next drive compared with the stored one; the counts of each play compared for equality."""
    data = json.load(open(path))
    p = {k: v for k, v in data['params'].items() if k != 'name'}
    limits = lm.GrowthLimits(*data['limits'])
    rows = []
    for c in data['cases']:
        n, m, L = c['controls'], c['drives'], c['lines']
        H = (np.array(c['model_re']) + 1j * np.array(c['model_im'])).reshape(L, n, m)
        trusted = np.array(c['trusted'], bool).reshape(n, L)
        nr = len(c['reference']) // n
        R = np.array(c['reference'], float).reshape(n, nr)
        coh = np.array(c['coherence'], float).reshape(n, L) if 'coherence' in c else None
        sigma = c.get('noise_sigma', 0.001 * float(np.sqrt(np.mean(R ** 2))))
        setup = laws.Setup(lm.ModelGrid(c['df_hz'], H, trusted), c['fs_hz'], tuple(c['band_hz']), c['weights'], R,
                           limits, coherence=coh, noise_sigma=sigma)
        law = cd.UpdatingLaw(**p) if law_id == 'followed' else cd.GainRuleLaw(**p)
        law.start(setup)
        D = law.seed()
        rows.append((c['name'], 'seed.drive', _rel(c['seed_drive'], D)))
        D = np.array(c['seed_drive'], float).reshape(m, nr)
        # the vectors' count names, and this loop's (`followed` counts its one-play and two-play lines as a_lines and
        # b_lines)
        counts = (dict(one_play_lines='a_lines', two_play_lines='b_lines', corrected_lines='corrected_lines',
                       clamped_lines='clamped_lines') if law_id == 'followed'
                  else dict(step_back_bands='step_back_bands', corrected_lines='corrected_lines',
                            clamped_lines='clamped_lines'))
        for i, pl in enumerate(c['plays']):
            Y = np.array(pl['response'], float).reshape(n, nr)
            nxt = law.iterate(dict(reference=R, response=Y, drive=D, rung_db=pl['rung_db'], index=i + 1))
            rows.append((c['name'], f'play{i + 1}.drive', _rel(pl['out_drive'], nxt)))
            st = law.last_step
            same = all(st.get(mine) == pl[k] for k, mine in counts.items())
            rows.append((c['name'], f'play{i + 1}.counts', 0.0 if same else np.inf))
            D = np.array(pl['out_drive'], float).reshape(m, nr)
        if 'final_model_re' in c:
            Hf = np.array(c['final_model_re']) + 1j * np.array(c['final_model_im'])
            rows.append((c['name'], 'final_model', max(_rel(Hf.real, law.Hg.real), _rel(Hf.imag, law.Hg.imag))))
    return rows


def all_rows(data=DATA):
    return dict(crate=crate_rows(os.path.join(data, 'mimo_twr_parity.json')),
                followed=closed_loop_rows(os.path.join(data, 'mimo_twr_followed_parity.json'), 'followed'),
                tempered=closed_loop_rows(os.path.join(data, 'mimo_twr_tempered_parity.json'), 'tempered'))


def main():
    data = sys.argv[1] if len(sys.argv) > 1 else DATA
    bad = 0
    for name, rows in all_rows(data).items():
        worst = max(rows, key=lambda r: r[2])
        over = [r for r in rows if not r[2] < TOL]
        bad += len(over)
        print(f'{name}: {len(rows)} comparisons, worst {worst[2]:.3g} ({worst[0]} {worst[1]}), {len(over)} over {TOL}')
    print('PARITY:', 'every comparison within tolerance' if bad == 0 else f'{bad} over tolerance')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
