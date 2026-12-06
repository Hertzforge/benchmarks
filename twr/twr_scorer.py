"""Score one MIMO TWR run folder (`mtwr-run/1`, from the shipped runner or the Python loop) against its problem.

    python twr/twr_scorer.py <run folder> --root <problems folder> [--out card.json]

No reading is the verdict and no law is graded as a whole: the card gives each reading of FORMAT_TWR.md section 6
per control, on the held-out gauges, and pooled, each with its line. Two sources:

- the run file alone (every run): ends, error rms, reachable, plays, completion, exposure, and the drive's voltages
  over the yardstick drive's;
- the run's record of its last play (`record/`, written for a diagnostic subset): short-time rms, spectrum, shock
  response (the transient kind), peaks, the held-out gauges' error and readings, the drive's norm, opposition ratio
  and largest share, and the state as tested. These readings are taken only when the recorded play is at full
  level; otherwise each is null and the card says why.

NumPy only (the reference model and the problem's own model file are NumPy only).
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twr_model as tm  # noqa: E402
rm = tm.rm

SCORER_VERSION = '0.1-draft'
GATE_PCT = 10.0                  # the product's gate, the suite's error line
GATE_STRICT_PCT = 5.0            # reported beside it (525.2 4.5.3: "e.g., 5 percent time average rms error")
PLAYS_CAP = 40                   # a run that never passes full level is scored this many plays
SHORT_WINDOW, SHORT_HOP, SHORT_FLOOR = 1024, 512, 0.1
SHORT_DB = 1.0                   # 525.2 4.2.2 c(3)(a): short-time rms within +-1 dB
SPECTRUM_NFFT = 8192             # 1 Hz lines at 8192 Hz
SPECTRUM_DB = 3.0                # 525.2 4.2.2 c(3)(b): normalized ASD within +-3 dB
SRS_Q = 10.0                     # 5 percent damping
SRS_DB = (-6.0, 3.0)             # 525.2 4.2.2 c(2)(a): SRS within -6/+3 dB at twelfth octave
SRS_K = np.arange(-67, 13)       # twelfth-octave points 1000 2^(k/12): 20.3 Hz to 2000 Hz
PEAKS = 8                        # the largest peaks of each reference channel
PEAK_GAP_S = 0.5                 # at least this far apart
PEAK_SEARCH_S = 0.002            # the response's largest magnitude within this of the reference's peak
PEAK_PCT = 20.0                  # 525.2 4.2.2 c(2)(b): major peaks within +-20 percent
OVERTEST_DB = 3.0


def db20(a, b):
    with np.errstate(divide='ignore', invalid='ignore'):
        return 20 * np.log10(np.asarray(a, float) / np.asarray(b, float))


def clean(x):
    return tm.clean(x)


def sha256(path):
    return tm.sha256(path)


def rms0(x):
    return tm.lm_rms(x)


def stats(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if v.size == 0:
        return None
    return dict(median=float(np.median(v)), worst=float(np.max(v)), best=float(np.min(v)))


# ------------------------------------------------------------------------------------------------- reading inputs
def resolve_data(root, rel):
    """A reference path in a run file: a `mtwr-reference/1` header or its data file. Returns the data path."""
    p = os.path.join(root, rel)
    if p.endswith('.json'):
        h = json.load(open(p))
        p = os.path.join(os.path.dirname(p), h['data']['file'])
    return p


def load_array(path, rows, frames, sha=None):
    if sha is not None and sha256(path) != sha:
        raise ValueError(f'{path}: SHA-256 differs from the run file\'s')
    return np.fromfile(path, '<f8').reshape(rows, frames)


def read_record(run_dir, run):
    """The run's `record/`, or None: `record.json` as the runner's FORMAT_RUN.md gives it (`play` with its `index`
    and `rung_db`, `frames`, and `files`, each file's name to its channels), the files `controls.f8`, `held_out.f8`
    and `drives.f8`. Each file's channels must be the run file's, in its order."""
    d = os.path.join(run_dir, 'record')
    if not os.path.isfile(os.path.join(d, 'record.json')):
        return None
    meta = json.load(open(os.path.join(d, 'record.json')))
    frames = int(meta['frames'])
    s = run['structure']
    names = dict(controls=s['controls'], held_out=s['held_out'], drives=s['drives'])
    play = meta['play']
    out = dict(index=play.get('index'), rung_db=float(play['rung_db']))
    files = meta.get('files') or {}
    for key in ('controls', 'held_out', 'drives'):
        f = os.path.join(d, key + '.f8')
        if os.path.isfile(f) and names[key]:
            if key + '.f8' in files and list(files[key + '.f8']) != list(names[key]):
                raise ValueError(f'{run_dir}: record/{key}.f8 holds other channels than the run file\'s')
            out[key] = np.fromfile(f, '<f8').reshape(len(names[key]), frames)
        else:
            out[key] = None
    return out


def kind_of(ref_file):
    m = re.search(r'reference_([a-z]+)_(own|field)\.', os.path.basename(ref_file))
    if not m:
        raise ValueError(f'{ref_file}: not a suite reference')
    return m.group(1), m.group(2)


# ------------------------------------------------------------------------------------------------- readings
def short_time(x, r, section):
    """Per row: the short-time rms ratio (dB) of each counted window (FORMAT_TWR.md 6.4), the share within the line
    and the worst; the windows pooled over rows."""
    x, r = x[:, section], r[:, section]
    nw = 1 + (r.shape[1] - SHORT_WINDOW) // SHORT_HOP
    idx = np.arange(nw)[:, None] * SHORT_HOP + np.arange(SHORT_WINDOW)[None, :]
    rw = np.sqrt(np.mean(r[:, idx] ** 2, axis=2))
    xw = np.sqrt(np.mean(x[:, idx] ** 2, axis=2))
    ok = rw >= SHORT_FLOOR * np.sqrt(np.mean(r ** 2, axis=1, keepdims=True))
    d = np.where(ok, db20(xw, np.where(rw > 0, rw, 1.0)), np.nan)
    inside = (np.abs(d) <= SHORT_DB) & ok
    share = 100 * inside.sum(axis=1) / np.maximum(ok.sum(axis=1), 1)
    worst = np.nanmax(np.abs(d), axis=1)
    return dict(line_db=SHORT_DB, share_inside_pct=share.tolist(), worst_abs_db=worst.tolist(),
                pooled_share_inside_pct=float(100 * inside.sum() / max(ok.sum(), 1)))


def welch(x, nfft=SPECTRUM_NFFT):
    hop = nfft // 2
    w = np.hanning(nfft + 1)[:-1]
    n = 1 + (x.shape[1] - nfft) // hop
    G = np.zeros((x.shape[0], nfft // 2 + 1))
    for k in range(n):
        G += np.abs(np.fft.rfft(x[:, k * hop:k * hop + nfft] * w, axis=1)) ** 2
    return G / n


def spectrum(x, r, section, fs, band):
    """Autospectrum of the response over the reference's on the 1 Hz lines in the band (FORMAT_TWR.md 6.5): the share
    of lines within +-3 dB, plain and normalized (each autospectrum over its own power in the band)."""
    f = np.fft.rfftfreq(SPECTRUM_NFFT, 1.0 / fs)
    inb = (f >= band[0]) & (f <= band[1])
    Gx, Gr = welch(x[:, section])[:, inb], welch(r[:, section])[:, inb]
    out = dict(line_db=SPECTRUM_DB)
    for name, a, b in (('plain', Gx, Gr), ('normalized', Gx / Gx.sum(axis=1, keepdims=True),
                                           Gr / Gr.sum(axis=1, keepdims=True))):
        with np.errstate(divide='ignore', invalid='ignore'):
            d = 10 * np.log10(a / b)
        inside = np.abs(d) <= SPECTRUM_DB
        out[name] = dict(share_inside_pct=(100 * inside.mean(axis=1)).tolist(),
                         worst_abs_db=np.nanmax(np.abs(d), axis=1).tolist(),
                         pooled_share_inside_pct=float(100 * inside.mean()))
    return out


def _srs_fn():
    spec = importlib.util.spec_from_file_location('shock_model', os.path.join(os.path.dirname(HERE), 'shock',
                                                                             'shock_model.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.srs


def shock_response(x, r, fs):
    """Maximax absolute-acceleration SRS, Q 10, at the twelfth-octave points of the band, of the response over the
    reference's (FORMAT_TWR.md 6.6; the Shock suite's calculation): the share of points within -6/+3 dB."""
    srs = _srs_fn()
    nat = 1000.0 * 2.0 ** (SRS_K / 12.0)
    d = db20(srs(x, fs, nat, SRS_Q), srs(r, fs, nat, SRS_Q))
    inside = (d >= SRS_DB[0]) & (d <= SRS_DB[1])
    return dict(line_db=list(SRS_DB), points_hz=[float(nat[0]), float(nat[-1]), int(nat.size)],
                share_inside_pct=(100 * inside.mean(axis=1)).tolist(), worst_low_db=np.min(d, axis=1).tolist(),
                worst_high_db=np.max(d, axis=1).tolist(), pooled_share_inside_pct=float(100 * inside.mean()))


def peak_times(r, fs, k=PEAKS, gap_s=PEAK_GAP_S):
    """The k largest magnitudes of a row at least gap_s apart (greedy, largest first)."""
    a = np.abs(r)
    gap = int(round(gap_s * fs))
    order = np.argsort(a)[::-1]
    taken = []
    for i in order:
        if all(abs(int(i) - t) >= gap for t in taken):
            taken.append(int(i))
            if len(taken) == k:
                break
    return np.array(sorted(taken))


def peaks(x, r, section, fs):
    """Each row's PEAKS largest reference peaks (at least PEAK_GAP_S apart, in the section) against the response's
    largest magnitude within PEAK_SEARCH_S of each (FORMAT_TWR.md 6.7): the share within +-20 percent, the worst."""
    x, r = x[:, section], r[:, section]
    s = int(round(PEAK_SEARCH_S * fs))
    share, worst = [], []
    for i in range(r.shape[0]):
        t = peak_times(r[i], fs)
        dev = []
        for j in t:
            lo, hi = max(0, j - s), min(r.shape[1], j + s + 1)
            dev.append(100 * (np.max(np.abs(x[i, lo:hi])) / abs(r[i, j]) - 1))
        dev = np.asarray(dev)
        share.append(float(100 * np.mean(np.abs(dev) <= PEAK_PCT)))
        worst.append(float(dev[np.argmax(np.abs(dev))]))
    return dict(line_pct=PEAK_PCT, peaks=PEAKS, share_inside_pct=share, worst_pct=worst,
                pooled_share_inside_pct=float(np.mean(share)))


def error_rms(x, r):
    e = (r - x) - (r - x).mean(axis=1, keepdims=True)
    er, rr = np.sqrt(np.mean(e ** 2, axis=1)), rms0(r)
    return dict(rms_error_pct=(100 * er / rr).tolist(), worst_pct=float(np.max(100 * er / rr)),
                median_pct=float(np.median(100 * er / rr)),
                global_pct=float(100 * np.sqrt(np.sum(er ** 2) / np.sum(rr ** 2))))


def opposition(st, D, fs, band, rows):
    """||D|| / ||H+ H D|| on the record's lines in the band, H the exact small-signal model at the controls: how much
    of the drive the controls cannot see (1 when none)."""
    X = np.fft.rfft(D, axis=1)
    f = np.fft.rfftfreq(D.shape[1], 1.0 / fs)
    kk = np.nonzero((f >= band[0]) & (f <= band[1]))[0]
    num = den = 0.0
    for c in np.array_split(kk, max(1, kk.size // 4096)):
        H = tm.small_signal_frf(st, f[c], fs, rows=rows)                # (lines, n, m)
        P = np.linalg.pinv(H) @ H                                       # (lines, m, m)
        x = X[:, c].T[:, :, None]                                       # (lines, m, 1)
        num += float(np.sum(np.abs(x) ** 2))
        den += float(np.sum(np.abs(P @ x) ** 2))
    return float(np.sqrt(num / den)) if den > 0 else None


def state_of(st, D, fs):
    run = tm.simulate(st, D.T, fs, rows=np.arange(1))
    r = run.peak_envelope / st.reference_amplitude
    return r


# ------------------------------------------------------------------------------------------------- the card
def over_names(ex, where, names):
    """The channels of one play's exposure over the over-test line. `overtest_<where>` is a list of names or a count
    (a producer may write either); the names are read from the short-time readings when it is a count."""
    v = ex.get(f'overtest_{where}')
    if isinstance(v, list):
        return v
    st = ex.get(f'short_time_db_{where}')
    return [] if not st else [n for n, x in zip(names, st) if x is not None and x > OVERTEST_DB]


def score(run_dir, root):
    run = json.load(open(os.path.join(run_dir, 'run.json')))
    if run.get('schema') != 'mtwr-run/1':
        raise ValueError(f'{run_dir}: schema {run.get("schema")!r}')
    if 'source' not in run:
        raise ValueError(f'{run_dir}: no source; refused')
    s, ref, grid, set_ = run['structure'], run['reference'], run['grid'], run['settings']
    problem = os.path.dirname(s['file'])
    pdir = os.path.join(root, problem)
    meta = json.load(open(os.path.join(pdir, 'problem.json')))
    if meta['structure']['sha256'] != s['sha256']:
        raise ValueError(f'{run_dir}: the structure is not the problem\'s')
    kind, rkind = kind_of(ref['file'])
    rmeta = json.load(open(os.path.join(pdir, meta['references'][f'{kind}_{rkind}']['file'])))
    fs, N = float(grid['fs_hz']), int(grid['record_len'])
    sec = slice(int(grid['section'][0]), int(grid['section'][0]) + int(grid['section'][1]))
    band = tuple(set_['band_hz'])
    plays = run['plays']
    o = run['outcome']
    full = [p for p in plays if p['full_level']]
    read = [p for p in full if p['rms_error_pct'] is not None]    # a play cut short by a guard has no readings
    last = read[-1] if read else None                              # the ends play
    ctl, ho = s['controls'], s['held_out']
    card = dict(schema='hertzforge-benchmark-twr-card/0.1-draft', scorer_version=SCORER_VERSION,
                source=run['source'], producer=run['producer'], case_id=run['case_id'],
                run_sha256=sha256(os.path.join(run_dir, 'run.json')), problem=problem, record_kind=kind,
                reference_kind=rkind, law=run['law']['id'], guard=set_['guard'], controls=ctl, held_out=ho,
                verdict=None, verdict_note='no reading is the verdict; each reading is given with its line')

    # ends and error (run file)
    if last is not None:
        e = last['rms_error_pct']
        card['ends'] = dict(line_pct=GATE_PCT, strict_line_pct=GATE_STRICT_PCT,
                            inside=bool(max(e) <= GATE_PCT), inside_strict=bool(max(e) <= GATE_STRICT_PCT),
                            controls_inside=int(sum(v <= GATE_PCT for v in e)),
                            controls_inside_strict=int(sum(v <= GATE_STRICT_PCT for v in e)), of=len(e),
                            judged_against=ref['judged_against'])
        card['error'] = dict(play=last['index'], rms_error_pct=e, worst_pct=max(e), median_pct=float(np.median(e)),
                             global_pct=last['global_rms_error_pct'], judged_against=ref['judged_against'])
        card['reachable'] = (None if last.get('rms_error_full_pct') is None else
                             dict(note='Field kind: the error against the reachable reference is the judged one; '
                                       'beside it the error against the reference itself',
                                  rms_error_against_reachable_pct=e,
                                  rms_error_against_reference_pct=last['rms_error_full_pct'],
                                  worst_against_reference_pct=last['worst_rms_error_full_pct'],
                                  unreachable_pct=rmeta['info']['unreachable_pct']))
    else:
        card['ends'] = dict(line_pct=GATE_PCT, strict_line_pct=GATE_STRICT_PCT, inside=False, inside_strict=False,
                            note='no full-level play' if not full else 'no full-level play with readings')
        card['error'] = None
        card['reachable'] = None
    card['error_at_top_rung'] = dict(rung_db=o['top_rung_db'], worst_pct=o['final_worst_rms_error_pct'],
                                     worst_against_reference_pct=o['final_worst_rms_error_full_pct'],
                                     best_worst_pct=o['best_worst_rms_error_pct'])
    first_pass = next((p['index'] for p in read if p['worst_rms_error_pct'] <= GATE_PCT), None)
    card['plays'] = dict(to_first_full_level_pass=first_pass, total=len(plays), full_level=len(full),
                         scored=min(len(plays), PLAYS_CAP) if first_pass is not None else PLAYS_CAP,
                         cap=PLAYS_CAP)
    card['completion'] = dict(reached_full_level=bool(full), outcome=o['class'], reached_end=o['reached_end'],
                              guard=o.get('guard'), channel=o.get('channel'), top_rung_db=o['top_rung_db'],
                              rungs_passed=o['rungs_passed'], detail=o.get('detail'))
    # exposure (run file, every play)
    ex = [p['exposure'] for p in plays if p.get('exposure') is not None]

    def worst_of(key):
        v = [max(x[key]) for x in ex if x.get(key)]
        return max(v) if v else None

    def per_channel(key):
        rows = [x[key] for x in ex if x.get(key)]
        return np.max(np.array(rows, float), axis=0).tolist() if rows else None
    card['exposure'] = dict(over_test_line_db=OVERTEST_DB, plays=len(ex),
                            short_time_db_controls=per_channel('short_time_db_controls'),
                            peak_db_controls=per_channel('peak_db_controls'),
                            short_time_db_held_out=per_channel('short_time_db_held_out'),
                            peak_db_held_out=per_channel('peak_db_held_out'),
                            worst_short_time_db_controls=worst_of('short_time_db_controls'),
                            worst_peak_db_controls=worst_of('peak_db_controls'),
                            worst_short_time_db_held_out=worst_of('short_time_db_held_out'),
                            worst_peak_db_held_out=worst_of('peak_db_held_out'),
                            over_test_controls=sorted({c for x in ex for c in over_names(x, 'controls', ctl)}),
                            over_test_held_out=sorted({c for x in ex for c in over_names(x, 'held_out', ho)}),
                            worst_db=max((x['worst_db'] for x in ex if x.get('worst_db') is not None), default=None))
    # drive voltages over the yardstick's (run file)
    yard = load_array(os.path.join(pdir, rmeta['files']['yardstick_drive']['file']), len(s['drives']), N,
                      rmeta['files']['yardstick_drive']['sha256'])
    g = float(set_['drive_gain'])
    ypk, yrms = np.max(np.abs(yard), axis=1) / g, rms0(yard) / g
    yrms_all = np.sqrt(np.mean(yard ** 2, axis=1)) / g
    pk = [max(p['drive_peak_v']) for p in plays if p.get('drive_peak_v')]      # a play cut short has none
    dpk = max(pk) if pk else None
    card['drive'] = dict(
        yardstick=rmeta['yardstick'], yardstick_peak_v=float(np.max(ypk)),
        largest_peak_v=dpk, largest_peak_over_yardstick_db=None if dpk is None else float(db20(dpk, np.max(ypk))),
        headroom_line_db=tm.DRIVE_HEADROOM_DB,
        over_headroom=None if dpk is None else bool(db20(dpk, np.max(ypk)) > tm.DRIVE_HEADROOM_DB),
        last_full_level_norm_over_yardstick=(None if last is None or not last.get('drive_rms_v') else float(
            np.sqrt(np.sum(np.square(last['drive_rms_v'])) / np.sum(yrms_all ** 2)))))

    # readings from the record
    rec = read_record(run_dir, run)
    need = None
    if rec is None:
        need = 'the run has no record of its last play (record/)'
    elif rec['rung_db'] != 0.0:
        need = f'the recorded play is at {rec["rung_db"]} dB, not full level'
    elif last is None and full:
        need = 'the recorded play was cut short; no full-level play has readings'
    elif last is not None and rec.get('index') is not None and rec['index'] != last['index']:
        need = 'the recorded play is not the last full-level play'
    card['from_record'] = dict(taken=need is None, why_not=need)
    if need is None:
        R = load_array(resolve_data(root, ref['file']), len(ctl), N)
        J = R if ref.get('judge_file') is None else load_array(resolve_data(root, ref['judge_file']), len(ctl), N)
        Y = rec['controls']
        fr = dict(controls=dict(error=error_rms(Y, J), error_against_reference=error_rms(Y, R),
                                short_time=short_time(Y, R, sec), spectrum=spectrum(Y, R, sec, fs, band),
                                peaks=peaks(Y, R, sec, fs)))
        if kind == 'transient':
            fr['controls']['shock_response'] = shock_response(Y[:, sec], R[:, sec], fs)
        if ho and rec.get('held_out') is not None and ref.get('held_out_file'):
            Rh = load_array(resolve_data(root, ref['held_out_file']), len(ho), N)
            Yh = rec['held_out']
            fr['held_out'] = dict(error=error_rms(Yh, Rh), short_time=short_time(Yh, Rh, sec),
                                  spectrum=spectrum(Yh, Rh, sec, fs, band), peaks=peaks(Yh, Rh, sec, fs))
            if kind == 'transient':
                fr['held_out']['shock_response'] = shock_response(Yh[:, sec], Rh[:, sec], fs)
        else:
            fr['held_out'] = None
        if rec.get('drives') is not None:
            st = rm.load_structure(os.path.join(root, s['file']))
            D = rec['drives'] * g                       # structure volts
            ms = np.mean(D ** 2, axis=1)
            rows = np.array([[o_['name'] for o_ in st.raw['outputs']].index(c) for c in ctl])
            fr['drive'] = dict(norm_over_yardstick=float(np.sqrt(ms.sum() / np.sum(np.mean(yard ** 2, axis=1)))),
                               peak_over_yardstick_db=float(db20(np.max(np.abs(D)), np.max(np.abs(yard)))),
                               largest_share_pct=float(100 * ms.max() / ms.sum()),
                               largest_share_drive=s['drives'][int(np.argmax(ms))],
                               opposition_ratio=opposition(st, D, fs, band, rows))
            if st.rules is not None:
                am = tm.article_modes(st)
                r_test = state_of(st, D, fs)
                info = rmeta['info']
                bench = tm.load(pdir)
                fst = st if rkind == 'own' else tm.force_structure(bench)
                u, _ = tm.forcing(fst.n_drives, kind, info['seed_list'])
                r_serv = state_of(fst, u * info['scale'], fs)
                d_test, d_serv = tm.effect_size(st, r_test)[am], tm.effect_size(st, r_serv)[am]
                fr['state'] = dict(what='each article mode\'s fractional frequency change from its peak modal '
                                        'envelope (the level rule), as tested on the last full-level play and in '
                                        'service under the forcing that made the reference',
                                   modes=int(am.sum()), as_tested_median=float(np.median(d_test)),
                                   in_service_median=float(np.median(d_serv)),
                                   difference_median=float(np.median(d_test - d_serv)),
                                   difference_worst=float(d_test[np.argmax(np.abs(d_test - d_serv))]
                                                          - d_serv[np.argmax(np.abs(d_test - d_serv))]))
            else:
                fr['state'] = dict(what='linear structure: no level rule', modes=0)
        card['record_readings'] = fr
    return clean(card)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    card = score(a.run, a.root)
    txt = tm.dumps(card)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(txt)
    else:
        print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
