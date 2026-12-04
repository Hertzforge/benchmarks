"""Run one `mtwr-case/1` case through the Python loop and write a `mtwr-run/1` run folder, the format the shipped
runner writes (the runner's FORMAT_RUN.md), so one scorer reads both producers.

    python twr/pyloop/run_case.py <case.json> --root <problem root> --out <run dir> [--record]
        [--ident random|small_signal]

What this producer writes: every key the format marks common; of the engine's keys, `plays[k].kind` and
`plays[k].passed`, and its own `identification` and `prediction` (the Python loop's, not the engine's, named by
`identification.kind`), and with `--record` the run file's `record/` (the last play's time histories, as the runner
writes them). The engine's keys it cannot know are null.

How the case maps onto the loop (`harness.run`):
- the ladder, its plays a rung and the rung rule (`when_settled` is the loop's `stall`, `on_pass` its `pass`); a lower
  rung is left only when its best play is at most 5 times the gate (the product's bound);
- the guard (`default`, `widened`) is the loop's `runner_default`, `runner_widened`; each law's own growth limits
  are its built-in defaults (`harness.LAW_LIMITS`), the tighter of the two applying;
- `drive_gain` is the amplifier's gain; `noise.rms` and `noise.seed` the measurement noise and its seed;
- `judge_reference`, when given, is what every error reading is against (the loop's `judge`); `held_out` and
  `held_out_reference` give the exposure reading at the held-out gauges, which carry the measurement noise as the
  controls do (the runner's simulator adds it to every output);
- what the pass and the rung rule judge against is the engine's (the runner's FORMAT_RUN.md, "Where this producer
  differs from the Python loop"): with `judge_reachable`, every control against the reachable reference of the
  loop's own prediction; without it, a control out of reach over its gate holds the run, which under `default`
  ends it (`held`) and under `widened` is answered `judge_reachable` for each held control (that control then
  judged against the prediction's reachable reference, the others against the reference). The engine's first-drive
  check is the loop's (`harness.first_drive_ratio`; 2 under `default`, 10 under `widened`): a first drive over it ends
  the run before any play, `law_fault`. The rung rule takes the
  engine's details: its divergence checked before the pass, and its plateau (`harness.stall_decision(engine=True)`);
- the identification is the loop's simulated random identification at 12 dB under the reference (`--ident random`,
  the default; the first rung's level), or the exact small-signal model (`--ident small_signal`).

Exit status as the runner's: 0 the run reached the end of its ladder, 1 it ended any other way, 2 the case was
refused (nothing is written).
"""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TWR = os.path.dirname(HERE)
if TWR not in sys.path:
    sys.path.insert(0, TWR)
if os.path.dirname(TWR) not in sys.path:
    sys.path.insert(0, os.path.dirname(TWR))
from pyloop import harness, ident, laws, lawmath as lm, rm  # noqa: E402
import case_schema  # noqa: E402
import twr_model as tm  # noqa: E402

PROGRAM = 'twr/pyloop/run_case.py'
LADDER_DEFAULT = [-12.0, -9.0, -6.0, -3.0, 0.0]
RUNG_LEAVE_MAX_TOLERANCES = 5.0
GUARD_OF = {'default': 'runner_default', 'widened': 'runner_widened'}
RUNG_RULE_OF = {'when_settled': 'stall', 'on_pass': 'pass'}


class CaseRefused(Exception):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def safe_join(root, rel):
    if os.path.isabs(rel) or '..' in rel.replace('\\', '/').split('/') or rel.startswith('~'):
        raise CaseRefused(f'not a relative path inside the root: {rel}')
    return os.path.join(root, rel)


def checked(root, spec, what):
    path = safe_join(root, spec['file'])
    if not os.path.isfile(path):
        raise CaseRefused(f'{what}: {spec["file"]} not found')
    got = sha256_file(path)
    if got != spec['sha256']:
        raise CaseRefused(f'{what}: {spec["file"]} hashes to {got}, the case says {spec["sha256"]}')
    return path


def read_reference(root, spec, channels, fs, frames, what):
    """A `mtwr-reference/1` header and its data, checked as the runner checks them. Returns (array, data path
    relative to the root, data sha256)."""
    hp = checked(root, spec, what)
    h = json.load(open(hp))
    if h.get('schema') != 'mtwr-reference/1':
        raise CaseRefused(f'{what}: schema {h.get("schema")!r}')
    if list(h['channels']) != list(channels):
        raise CaseRefused(f'{what}: channels {h["channels"]} are not {list(channels)}')
    if float(h['fs_hz']) != float(fs) or int(h['frames']) != int(frames):
        raise CaseRefused(f'{what}: {h["fs_hz"]} Hz and {h["frames"]} frames, the grid has {fs} Hz and {frames}')
    rel = os.path.join(os.path.dirname(spec['file']), h['data']['file'])
    dp = checked(root, dict(file=rel, sha256=h['data']['sha256']), what + ' data')
    if os.path.getsize(dp) != 8 * len(channels) * frames:
        raise CaseRefused(f'{what}: {os.path.getsize(dp)} bytes, wants {8 * len(channels) * frames}')
    x = np.fromfile(dp, '<f8').reshape(len(channels), frames)
    if not np.all(np.isfinite(x)):
        raise CaseRefused(f'{what}: a value is not finite')
    return x, rel, h['data']['sha256']


def filled(case, st):
    """The case with every default filled in (the runner's FORMAT_RUN.md)."""
    c = json.loads(json.dumps(case))
    outs = st.raw['outputs']
    if c.get('controls') is None:
        c['controls'] = [o['name'] for o in outs if o.get('role') == 'control']
    if c.get('held_out') is None:
        c['held_out'] = [o['name'] for o in outs if o.get('role') == 'held_out']
    g = c.get('grid') or {}
    c['grid'] = dict(fs_hz=g.get('fs_hz') if g.get('fs_hz') is not None else 8192.0,
                     record_len=g.get('record_len') if g.get('record_len') is not None else 131072,
                     section=g.get('section') if g.get('section') is not None else [512, 129024])
    c['band_hz'] = c.get('band_hz') if c.get('band_hz') is not None else [20.0, 2000.0]
    c['drive_gain'] = c.get('drive_gain') if c.get('drive_gain') is not None else 1.0
    c.setdefault('judge_reference', None)
    c.setdefault('held_out_reference', None)
    r = c['run']
    r['law']['params'] = r['law'].get('params') or {}
    lad = r.get('ladder') or {}
    r['ladder'] = dict(rungs_db=lad.get('rungs_db') if lad.get('rungs_db') is not None else LADDER_DEFAULT,
                       max_plays_per_rung=lad.get('max_plays_per_rung') or 8,
                       rung_rule=lad.get('rung_rule') or 'when_settled')
    r['identification'] = dict(level_rule=(r.get('identification') or {}).get('level_rule') or 'first_rung_drive')
    if r.get('judge_reachable') is None:
        r['judge_reachable'] = c['judge_reference'] is not None
    n = r.get('noise') or {}
    r['noise'] = dict(rms=n.get('rms') if n.get('rms') is not None else 0.0,
                      seed=n.get('seed') if n.get('seed') is not None else 11)
    return c


def rounded(x):
    """Numbers to 9 significant digits, a non-finite number null (the run file's rule)."""
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if not math.isfinite(x):
            return None
        return float(f'{x:.9g}')
    return x


def outcome_of(out, ladder):
    """The run's `outcome.class` and `guard` from the loop's end."""
    end, plays = out['end'], out['plays']
    top = plays[-1]['rung_db'] if plays else None
    if end == 'completed':
        return 'completed', None
    if end == 'rung_not_passed':
        return ('not_passed' if top == ladder[-1] else 'rung_not_left'), None
    if end in ('diverged', 'divergence'):
        return 'diverged', None
    if end == 'envelope_abort':
        return 'tripped', 'envelope'
    if end == 'drive_ceiling':
        return 'tripped', 'drive_vpk'
    if end == 'first_drive':                    # the engine refuses the law's first drive: a law fault
        return 'law_fault', None
    if end == 'refused':
        return ('law_fault' if plays else 'refused_by_engine'), None
    if end == 'not_finite':
        return 'station_fault', None
    raise ValueError(f'an end the run file has no class for: {end}')


def run_case(case_path, root, out_dir, ident_kind='random', record=False):
    raw = open(case_path, 'rb').read()
    case = json.loads(raw)
    errs = case_schema.check(case)
    if errs:
        raise CaseRefused('; '.join(errs))
    sp = checked(root, case['structure'], 'structure')
    st = rm.load_structure(sp)
    c = filled(case, st)
    names = [o['name'] for o in st.raw['outputs']]
    for nm in c['controls'] + c['held_out']:
        if nm not in names:
            raise CaseRefused(f'no output named {nm}')
    if set(c['controls']) & set(c['held_out']):
        raise CaseRefused('a held-out gauge is also a control')
    if c['held_out'] and c['held_out_reference'] is None:
        raise CaseRefused('held_out_reference is required when held_out is not empty')
    fs, N = float(c['grid']['fs_hz']), int(c['grid']['record_len'])
    s0, sn = c['grid']['section']
    if N & (N - 1) or s0 + sn > N:
        raise CaseRefused(f'grid: record_len {N}, section {c["grid"]["section"]}')
    ladder = [float(v) for v in c['run']['ladder']['rungs_db']]
    if ladder != sorted(ladder) or ladder[-1] != 0.0:
        raise CaseRefused(f'ladder {ladder}: ascending, ending at 0')
    law_id = c['run']['law']['id']
    R, r_file, r_sha = read_reference(root, c['reference'], c['controls'], fs, N, 'reference')
    J, j_file, j_sha = (None, None, None)
    if c['judge_reference'] is not None:
        J, j_file, j_sha = read_reference(root, c['judge_reference'], c['controls'], fs, N, 'judge_reference')
    Rh, h_file, h_sha = (None, None, None)
    if c['held_out']:
        Rh, h_file, h_sha = read_reference(root, c['held_out_reference'], c['held_out'], fs, N, 'held_out_reference')
    try:
        law = laws.make_shipped(law_id, **c['run']['law']['params'])
    except (TypeError, ValueError, lm.Refusal) as ex:
        raise CaseRefused(f'law {law_id}: {ex}')
    row = {nm: i for i, nm in enumerate(names)}
    bench = tm.Bench(name=st.raw['structure_id'] + f"_s{st.raw['seed']:02d}", frame='', tier=st.raw['variant'],
                     seed=int(st.raw['seed']), st=st, controls=np.array([row[x] for x in c['controls']]),
                     held_out=np.array([row[x] for x in c['held_out']], int), sha256=case['structure']['sha256'],
                     folder=os.path.dirname(sp), problem={})
    os.makedirs(out_dir, exist_ok=True)
    if os.listdir(out_dir):
        raise CaseRefused(f'{out_dir} is not empty')

    band = tuple(float(v) for v in c['band_hz'])
    sigma = float(c['run']['noise']['rms'])
    nseed = int(c['run']['noise']['seed'])
    ref_ms = float(np.sqrt(np.mean(R ** 2)))
    noise_rel = sigma / ref_ms if ref_ms > 0 else 0.0
    if ident_kind == 'random':
        model = ident.random_h1(bench, fs, R, sigma, nseed, below_db=-ladder[0])
    elif ident_kind == 'small_signal':
        model = ident.small_signal(bench, fs)
    else:
        raise CaseRefused(f'ident {ident_kind}')
    grid = lm.ModelGrid(model['df_hz'], model['H'], model['trusted'])
    pred = lm.predict(grid, fs, band, np.ones(bench.n), R)
    unreach = np.asarray(pred['unreachable_pct'], float)
    gate = harness.GATE
    over = unreach > 100 * gate
    widened = c['run']['guard'] == 'widened'
    decide = None
    if c['run']['judge_reachable']:             # every control judged against the prediction's reachable reference
        decide, judged_reachable = pred['reachable'], list(c['controls'])
    elif np.any(over) and widened:              # the hold answered `judge_reachable` for each held control
        decide = np.where(over[:, None], pred['reachable'], R)
        judged_reachable = [x for x, o in zip(c['controls'], over) if o]
    else:
        judged_reachable = []
    hold = dict(held=bool((not c['run']['judge_reachable']) and np.any(over)),
                held_controls=[] if c['run']['judge_reachable'] else [x for x, o in zip(c['controls'], over) if o],
                judged_reachable_controls=judged_reachable)
    hold['hold_answered'] = hold['held'] and widened
    held = hold['held'] and not widened
    held_out = None if not c['held_out'] else dict(rows=bench.held_out, reference=Rh)
    if held:
        out = dict(end='held', plays=[], rungs=[], end_detail='a control is out of reach over its gate')
    else:
        out = harness.run(bench, law, R, None, model, guard=GUARD_OF[c['run']['guard']], seed=nseed, band_hz=band,
                          fs=fs, ladder=tuple(ladder), max_plays=int(c['run']['ladder']['max_plays_per_rung']),
                          gate=gate, noise_rel=noise_rel, ladder_rule=RUNG_RULE_OF[c['run']['ladder']['rung_rule']],
                          judge=J, held_out=held_out, exposure_section=slice(s0, s0 + sn),
                          law_limits=harness.LAW_LIMITS[law_id], amp_gain=float(c['drive_gain']),
                          rung_leave_max=RUNG_LEAVE_MAX_TOLERANCES, keep_last=record, decide=decide,
                          engine_rules=True)
    doc = run_file(c, raw, st, case, out, ladder, law_id, model, pred, hold, held, (r_file, r_sha), (j_file, j_sha),
                   (h_file, h_sha), R, sigma, nseed, gate, record)
    with open(os.path.join(out_dir, 'run.json'), 'w') as fh:
        fh.write(json.dumps(rounded(doc), separators=(',', ':'), sort_keys=False))
    timing = dict(law_call_s=[p.get('law_s') for p in out['plays']], seed_s=out.get('seed_s'))
    with open(os.path.join(out_dir, 'timing.json'), 'w') as fh:
        fh.write(json.dumps(rounded(timing)))
    if record and out.get('last_arrays') is not None:
        write_record(out_dir, out['last_arrays'], c['controls'], c['held_out'], [d['name'] for d in st.raw['drives']])
    return doc


def write_record(out_dir, la, controls, held_out, drives):
    """`record/` as the runner writes it: record.json and the last play's controls, held-out gauges and drives as
    played (engine volts), little-endian float64, channels x frames."""
    d = os.path.join(out_dir, 'record')
    os.makedirs(d)
    files = {}
    for key, x, names in (('controls', la['controls'], controls), ('held_out', la['held_out'], held_out),
                          ('drives', la['drives'], drives)):
        if x is None or not len(names):
            continue
        np.ascontiguousarray(x, '<f8').tofile(os.path.join(d, key + '.f8'))
        files[key + '.f8'] = list(names)
    meta = dict(play=dict(index=la['play'], rung_db=la['rung_db']), frames=int(la['controls'].shape[1]), files=files,
                layout='little-endian float64, channels x frames, row-major')
    with open(os.path.join(d, 'record.json'), 'w') as fh:
        fh.write(json.dumps(rounded(meta)))


def run_file(c, raw, st, case, out, ladder, law_id, model, pred, hold, held, rf, jf, hf, R, sigma, nseed, gate, record):
    ctl, ho = c['controls'], c['held_out']
    judged = c['judge_reference'] is not None
    plays = []
    for i, p in enumerate(out['plays']):
        ex = p.get('exposure')
        e = None
        if ex is not None:
            e = dict(short_time_db_controls=ex['short_time_db_controls'], peak_db_controls=ex['peak_db_controls'],
                     short_time_db_held_out=ex.get('short_time_db_held_out'),
                     peak_db_held_out=ex.get('peak_db_held_out'),
                     overtest_controls=[ctl[k] for k, v in enumerate(ex['short_time_db_controls'])
                                        if v > harness.OVERTEST_DB],
                     overtest_held_out=(None if ex.get('short_time_db_held_out') is None else
                                        [ho[k] for k, v in enumerate(ex['short_time_db_held_out'])
                                         if v > harness.OVERTEST_DB]),
                     worst_db=ex['worst_db'])
        errs = p['rms_err_pct']
        w = int(np.argmax(errs))
        plays.append(dict(index=i + 1, kind='seed' if i == 0 else 'play', rung_db=p['rung_db'],
                          full_level=p['rung_db'] == 0.0, rms_error_pct=errs,
                          rms_error_full_pct=p.get('rms_err_full_pct') if judged else None,
                          worst_control=ctl[w], worst_rms_error_pct=errs[w],
                          worst_rms_error_full_pct=p.get('worst_rms_err_full_pct') if judged else None,
                          global_rms_error_pct=p['global_rms_err_pct'], drive_rms_v=p['drive_rms_v'],
                          drive_peak_v=p['drive_peak_v'], exposure=e,
                          passed=bool(p.get('decided_worst_rms_err_pct', max(errs)) <= 100 * gate),
                          engine_rms_error_pct=None, limited=None, trip=None, law_call_s=None))
    if held:
        cls, guard = 'held', None
    else:
        cls, guard = outcome_of(out, ladder)
    top = plays[-1]['rung_db'] if plays else None
    at_top = [p for p in plays if p['rung_db'] == top]
    full = [p for p in plays if p['full_level']]
    rungs = out.get('rungs', [])
    exp = [p['exposure']['worst_db'] for p in plays if p['exposure'] is not None]
    outcome = dict(**{'class': cls}, reached_end=cls in ('completed', 'not_passed'), engine_outcome=None,
                   reason=None, detail=out.get('end_detail') or None, guard=guard, channel=None,
                   rungs_reached=len({p['rung_db'] for p in plays}),
                   rungs_passed=sum(1 for r in rungs if r.get('passed')), top_rung_db=top, plays=len(plays),
                   full_level_plays=len(full),
                   final_worst_rms_error_pct=at_top[-1]['worst_rms_error_pct'] if at_top else None,
                   final_worst_rms_error_full_pct=(at_top[-1]['worst_rms_error_full_pct'] if judged else
                                                   at_top[-1]['worst_rms_error_pct']) if at_top else None,
                   best_worst_rms_error_pct=min(p['worst_rms_error_pct'] for p in at_top) if at_top else None,
                   ends_in_gate=bool(full and full[-1]['worst_rms_error_pct'] <= 100 * gate),
                   exposure_worst_db=max(exp) if exp else None)
    drives = [d['name'] for d in st.raw['drives']]
    s = st.raw
    ident_rec = dict(kind=model['kind'], level_rule=c['run']['identification']['level_rule'],
                     level_db=model.get('level_db'), drive_vrms=model.get('drive_vrms'), grid_points=model['nfft'],
                     grid_df_hz=model['df_hz'], blocks=model.get('frames'),
                     trusted_pct=(100 * np.mean(model['trusted'], axis=1)).tolist())
    return dict(
        schema='mtwr-run/1', source='SIM',
        producer=dict(program=PROGRAM, engine='twr/pyloop (the Python version of the loop)',
                      simulator='reference_model.simulate_level'),
        case_id=c['case_id'], case_sha256=hashlib.sha256(raw).hexdigest(), case=c, runner_sha256=None,
        code_commit=None, options=dict(record=bool(record)),
        structure=dict(file=case['structure']['file'], sha256=case['structure']['sha256'],
                       structure_id=s['structure_id'], variant=s['variant'], seed=s['seed'], kind=s['kind'],
                       controls=ctl, held_out=ho, drives=drives, n_modes=s['n_modes']),
        grid=c['grid'],
        reference=dict(file=rf[0], sha256=rf[1], judge_file=jf[0], judge_sha256=jf[1], held_out_file=hf[0],
                       held_out_sha256=hf[1], rms=tm.lm_rms(R).tolist(),
                       judged_against='judge_reference' if c['judge_reference'] is not None else 'reference'),
        law=dict(id=law_id, params=c['run']['law']['params'], name=laws.SHIPPED[law_id], version=None),
        settings=dict(guard=c['run']['guard'], gate_pct=100 * gate, ladder_db=ladder,
                      max_plays_per_rung=c['run']['ladder']['max_plays_per_rung'],
                      rung_rule=c['run']['ladder']['rung_rule'], level_rule=c['run']['identification']['level_rule'],
                      judge_reachable=c['run']['judge_reachable'], drive_gain=c['drive_gain'], band_hz=c['band_hz'],
                      noise_rms=sigma, noise_seed=nseed,
                      exposure=dict(window=harness.EXPOSURE_WINDOW, hop=harness.EXPOSURE_HOP,
                                    floor=harness.EXPOSURE_FLOOR, overtest_db=harness.OVERTEST_DB),
                      engine_config=None),
        identification=ident_rec,
        prediction=dict(unreachable_pct=np.asarray(pred['unreachable_pct']).tolist(),
                        not_judged_pct=np.asarray(pred['not_judged_pct']).tolist(),
                        out_of_reach_pct=np.asarray(pred['unreachable_pct']).tolist(), **hold,
                        condition_max=float(np.max(pred['condition'])),
                        condition_median=float(np.median(pred['condition'][np.isfinite(pred['condition'])])),
                        condition_lines=int(np.sum(np.isfinite(pred['condition'])))),
        outcome=outcome, plays=plays)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('case')
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ident', default='random', choices=('random', 'small_signal'))
    ap.add_argument('--record', action='store_true')
    a = ap.parse_args(argv)
    if os.path.isdir(a.out) and os.listdir(a.out):
        print(f'refused: {a.out} is not empty', file=sys.stderr)
        return 2
    try:
        doc = run_case(a.case, a.root, a.out, a.ident, a.record)
    except CaseRefused as ex:
        print(f'refused: {ex}', file=sys.stderr)
        return 2
    o = doc['outcome']
    print(f"{doc['case_id']}: {o['class']}, {o['plays']} plays, top rung {o['top_rung_db']} dB, "
          f"worst error {o['final_worst_rms_error_pct']}")
    return 0 if o['reached_end'] else 1


if __name__ == '__main__':
    sys.exit(main())
