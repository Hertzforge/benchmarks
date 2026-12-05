"""Make MIMO TWR problems (draft 0.1) on the MIMO Random suite's structures.

    python twr/make_twr_problem.py --random <folder of the Random set's problems> --out <problems folder> \
        --structures frame-6x6_s00,frame-12x6-strong_s01 [--kinds stationary,level,transient] [--refs own,field] \
        [--log make.log] [--held-back]

Each problem folder is named as the Random folder it is built on and holds that folder's `structure.json` byte for
byte (its SHA-256 is checked against the Random problem's own record), so a structure id means the same in every
suite. What is new: the references (three record kinds by two reference kinds), their full level, the reachable part
and the yardstick drives kept for scoring. FORMAT_TWR.md describes every file and field.

A structure whose full level is another's (a linear structure takes its realistic member's scale, a single-effect
variant its two-effect member's: `twr_model.member_of`) has that member made first when it is not in the list;
a member not in the list that --out already holds is not made again, its scales are read from its problem.json.

Checks at generation (a refusal stops the problem, the log says so, and the generation ends with a count): the
structure matches its Random record; every mode's highest reachable frequency is under FS / 2 (the simulator's
bound); the full-level forcing and the same 6 dB higher play to finite responses as the engine's simulator plays
them (`twr_model.simulate`: the fitted modal filters for the linear tier, else `reference_model.simulate_level`); the references and the yardstick drive are finite. Seeds from 110 up are the
held-back structures: they are refused unless `--held-back` is given. The log's last line is
`GENERATION END: <made> made, <refused> refused, of <n>`.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twr_model as tm  # noqa: E402
rm = tm.rm

FORMAT = '0.1-draft'
SCHEMA = 'hertzforge-benchmark-twr-problem/0.1-draft'
SCHEMA_REFERENCE = 'hertzforge-benchmark-twr-reference/0.1-draft'
SCHEMA_RUN_REFERENCE = 'mtwr-reference/1'


def sha(path):
    return tm.sha256(path)


def put_array(folder, rel, x):
    path = os.path.join(folder, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.ascontiguousarray(x, '<f8').tofile(path)
    return dict(file=rel, sha256=sha(path), shape=list(x.shape), dtype='<f8')


def put_header(folder, data, channels):
    """The runner's reference header (`mtwr-reference/1`, the runner's FORMAT_RUN.md) beside a data file written by
    `put_array`: `<data name>.ref.json`, naming the data file by its base name. Returns dict(file, sha256)."""
    rel = data['file'][:-len('.f8')] + '.ref.json'
    if data['shape'][0] != len(channels):
        raise tm.Refused(f'{rel}: {data["shape"][0]} rows for {len(channels)} channels')
    head = dict(schema=SCHEMA_RUN_REFERENCE, channels=list(channels), fs_hz=tm.FS, frames=int(data['shape'][1]),
                units='m/s**2', data=dict(file=os.path.basename(data['file']), sha256=data['sha256']))
    path = os.path.join(folder, rel)
    with open(path, 'w') as fh:
        fh.write(tm.dumps(head))
    return dict(file=rel, sha256=sha(path))


def seed_of(sid):
    return int(sid.rsplit('_s', 1)[1])


def make(random_root, out_root, sid, kinds, refs, member_scales=None, held_back=False):
    """Make one problem folder. `member_scales`: {(kind, ref): scale} of the member whose scale this structure takes
    (`twr_model.member_of`), None when it is sized on its own. Returns (folder, meta)."""
    if tm.is_held_back(seed_of(sid)) and not held_back:
        raise tm.Refused(f'{sid}: a held-back structure (seed {tm.HELD_BACK_FIRST} up); pass --held-back to make it')
    src = os.path.join(random_root, sid)
    bench = tm.load(src)
    rp = bench.problem
    folder = os.path.join(out_root, sid)
    os.makedirs(folder, exist_ok=True)
    shutil.copyfile(os.path.join(src, 'structure.json'), os.path.join(folder, 'structure.json'))
    shutil.copyfile(os.path.join(os.path.dirname(HERE), 'reference_model.py'), os.path.join(folder, 'reference_model.py'))
    shutil.copyfile(os.path.join(HERE, 'twr_model.py'), os.path.join(folder, 'twr_model.py'))
    shutil.copyfile(tm.FITTED_PATH, os.path.join(folder, 'fitted.py'))
    member = tm.member_of(sid)
    refs_meta = {}
    for kind in kinds:
        for ref in refs:
            key = f'{kind}_{ref}'
            if member is not None:
                if member_scales is None or (kind, ref) not in member_scales:
                    raise tm.Refused(f'{sid}: takes its scale from {member}; make that first')
                d = make_with_scale(bench, kind, ref, member_scales[(kind, ref)], member)
            else:
                d = tm.make(bench, kind, ref)
            d = tm.to_rest(d)
            for k in ('R', 'R_held_out', 'R_reach'):
                if not np.all(np.isfinite(d[k])):
                    raise tm.Refused(f'{sid} {key}: {k} is not finite')
                if d[k].size and not np.all(tm.ends_at_rest(d[k])):
                    raise tm.Refused(f'{sid} {key}: {k} does not start and end at rest')
            yard = d['ideal'] if d['ideal'] is not None else tm.least_squares_drive(bench, d['R'])
            if not np.all(np.isfinite(yard)) or not np.max(np.abs(yard)) > 0:
                raise tm.Refused(f'{sid} {key}: the yardstick drive is not finite and positive')
            files = dict(reference=put_array(folder, f'reference_{key}.f8', d['R']),
                         held_out=put_array(folder, f'scoring/held_out_{key}.f8', d['R_held_out']),
                         reachable=put_array(folder, f'scoring/reachable_{key}.f8', d['R_reach']),
                         yardstick_drive=put_array(folder, f'scoring/yardstick_drive_{key}.f8', yard))
            names_c = [bench.st.outputs[i]['name'] for i in bench.controls]
            names_h = [bench.st.outputs[i]['name'] for i in bench.held_out]
            run_files = dict(reference=put_header(folder, files['reference'], names_c),
                             judge_reference=put_header(folder, files['reachable'], names_c),
                             held_out_reference=put_header(folder, files['held_out'], names_h))
            info = d['info']
            gain = float(np.max(np.abs(yard)))
            rec = dict(schema=SCHEMA_REFERENCE, record_kind=kind, reference_kind=ref, units='m/s^2', fs_hz=tm.FS,
                       frames=tm.N, section=dict(first=tm.PAD_PRE, frames=tm.SECTION), band_hz=list(tm.BAND),
                       files=files, run_files=run_files, controls=names_c, held_out=names_h,
                       yardstick=('the ideal drive: the forcing that made the reference, at full level, structure '
                                  'volts' if ref == 'own' else
                                  'the small-signal least-squares drive H+ R on the band lines, structure volts (a '
                                  'Field reference has no ideal drive)'),
                       drive_gain=gain, drive_ceiling_vpk=float(10 ** (tm.DRIVE_HEADROOM_DB / 20)),
                       judged_against='reference' if ref == 'own' else 'reachable', info=info)
            path = os.path.join(folder, f'reference_{key}.json')
            with open(path, 'w') as fh:
                fh.write(tm.dumps(rec))
            refs_meta[key] = dict(file=f'reference_{key}.json', sha256=sha(path), scale=info['scale'],
                                  drive_gain=gain, run_files=run_files, unreachable_pct_rms=info['unreachable_pct_rms'],
                                  unreachable_pct_max=info['unreachable_pct_max'],
                                  peak_ratio_full=info['peak_ratio_full'], judged_against=rec['judged_against'])
    fmax = rm.max_frequency(bench.st)
    s = rp['structure']
    meta = dict(schema=SCHEMA, status='draft, not released', format=FORMAT, model_version=tm.MODEL_VERSION,
                set=dict(name='Hertzforge Open Benchmark Set', suite='MIMO TWR', version=FORMAT, tier='Frames'),
                evidence_level='simulator', stage=rp['stage'], effects=rp['effects'],
                held_back=tm.is_held_back(bench.seed), tuning=bench.seed in tm.TUNING_SEEDS,
                structure=dict({k: s[k] for k in ('id', 'seed', 'variant', 'level_word', 'cls', 'controls', 'drives',
                                                  'modes')},
                               file='structure.json', sha256=sha(os.path.join(folder, 'structure.json')),
                               same_as='the MIMO Random suite, version 0.2, folder ' + sid,
                               tier=bench.tier, frame=bench.frame,
                               control_rows=[int(i) for i in bench.controls],
                               held_out_rows=[int(i) for i in bench.held_out]),
                grid=dict(fs_hz=tm.FS, frames=tm.N, pad_pre=tm.PAD_PRE, section=tm.SECTION, pad_post=tm.PAD_POST,
                          band_hz=list(tm.BAND)),
                level_rule_in_time=("fitted.py FittedModal: the linear tier, stepped by the simulator's fitted modal "
                                    "filters, has no level rule; each play from rest" if tm.fitted.is_fitted(bench.st)
                                    else "reference_model.simulate_level: the structure's own rule, each mode's peak "
                                    "follower of its running amplitude (decay exp(-1) in decay_cycles periods), each "
                                    "play from rest"),
                full_level=dict(member=tm.member_of(sid),
                                what='the scale at which the record\'s peak modal envelope moves the structure as far '
                                     'as the MIMO Random suite\'s full level (median over the article\'s modes in the '
                                     'band), by bisection; a linear structure takes its realistic member\'s scale, a '
                                     'single-effect variant its two-effect member\'s'),
                given_to_the_law=['the reference at full level (reference_<kind>_<ref>.f8)', 'the identification the '
                                  'runner makes on the structure', 'the ladder'],
                kept_for_scoring=['scoring/held_out_*.f8', 'scoring/reachable_*.f8', 'scoring/yardstick_drive_*.f8'],
                ladder=tm.LADDER, references=refs_meta,
                checks=dict(highest_reachable_hz=float(fmax.max()), simulator_bound_hz=tm.FS / 2,
                            finite_at_full_and_6db_over=True),
                made=dict(by='twr/make_twr_problem.py', random_problem_record=s['sha256']))
    with open(os.path.join(folder, 'problem.json'), 'w') as fh:
        fh.write(tm.dumps(meta))
    return folder, meta


def make_with_scale(bench, kind, ref, scale, member_name):
    """`twr_model.make` with the scale taken from the member (the forcing is the same: it is seeded without the tier)."""
    st = bench.st if ref == 'own' else tm.force_structure(bench)
    u, finfo = tm.forcing(st.n_drives, kind, tm.seed_list(bench, kind, ref))
    if bench.tier == 'linear':
        # the reference model's own path: twr_model.make sizes a linear structure on its realistic member
        d = tm.make(bench, kind, ref, member=tm.load(os.path.join(os.path.dirname(os.path.normpath(bench.folder)),
                                                                   member_name)))
        if d['info']['scale'] != scale:
            raise tm.Refused(f'{bench.name} {kind} {ref}: the member\'s scale {scale!r} and the remade one '
                             f'{d["info"]["scale"]!r} differ')
        return d
    rows = np.concatenate([bench.controls, bench.held_out])
    run = tm.simulate(st, (u * scale).T, tm.FS, rows=rows)
    run6 = tm.simulate(st, (u * scale * 10 ** (tm.OVER_DB / 20)).T, tm.FS, rows=bench.controls)
    Y = run.outputs.T
    if not (np.all(np.isfinite(Y)) and np.all(np.isfinite(run6.outputs))):
        raise tm.Refused(f'{bench.name} {kind} {ref}: the full-level forcing or 6 dB over does not play to finite '
                         f'responses')
    n = bench.n
    R, Rh = Y[:n].copy(), Y[n:].copy()
    Rr, un = tm.reachable_part(bench, R)
    am = tm.article_modes(st)
    pk = (lambda rn: None if st.rules is None else dict(
        max=float(np.max(rn.peak_envelope / st.reference_amplitude)),
        p50_article=float(np.median((rn.peak_envelope / st.reference_amplitude)[am]))))
    info = dict(kind=kind, ref_kind=ref, structure=bench.name, tier=bench.tier, frame=bench.frame,
                seed_list=tm.seed_list(bench, kind, ref), frames=tm.N, section=tm.SECTION, pad_pre=tm.PAD_PRE,
                pad_post=tm.PAD_POST, band_hz=list(tm.BAND), forcing_channels=int(st.n_drives), forcing=finfo,
                scale=scale, sizing=dict(from_member=member_name),
                rms_mean=float(np.mean(tm.lm_rms(R))), rms_per_control=tm.lm_rms(R).tolist(),
                peak_over_rms_max=float(np.max(np.max(np.abs(R), axis=1) / tm.lm_rms(R))),
                unreachable_pct=un.tolist(), unreachable_pct_max=float(un.max()),
                unreachable_pct_rms=float(100 * np.sqrt(np.sum(tm.lm_rms(R - Rr) ** 2) / np.sum(tm.lm_rms(R) ** 2))),
                peak_ratio_full=pk(run), peak_ratio_6db_over=pk(run6), finite_full_and_6db_over=True,
                held_out_rows=[int(i) for i in bench.held_out])
    return dict(R=R, R_held_out=Rh, R_reach=Rr, ideal=(u * scale) if ref == 'own' else None, info=info)


def order_with_members(sids):
    """The structures to make, each member before the structures that take its scale."""
    out = []

    def add(s):
        m = tm.member_of(s)
        if m is not None and m not in out:
            add(m)
        if s not in out:
            out.append(s)
    for s in sids:
        add(s)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--random', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--structures', required=True)
    ap.add_argument('--kinds', default=','.join(tm.KINDS))
    ap.add_argument('--refs', default=','.join(tm.REF_KINDS))
    ap.add_argument('--log', default=None)
    ap.add_argument('--held-back', action='store_true', help='allow seeds from 110 up (the held-back structures)')
    a = ap.parse_args(argv)
    kinds, refs = a.kinds.split(','), a.refs.split(',')
    sids = order_with_members(a.structures.split(','))
    os.makedirs(a.out, exist_ok=True)
    log = open(a.log, 'a', buffering=1) if a.log else sys.stdout
    scales, made, refused, read = {}, 0, 0, 0
    asked = set(a.structures.split(','))
    for sid in sids:
        t0 = time.time()
        old = os.path.join(a.out, sid, 'problem.json')
        if sid not in asked and os.path.exists(old):      # a member made before: its scales are read, not made again
            meta = json.load(open(old))
            scales[sid] = {tuple(k.split('_')): v['scale'] for k, v in meta['references'].items()}
            read += 1
            log.write(f'read {sid}: made before; its scales are taken from it\n')
            continue
        try:
            mem = tm.member_of(sid)
            ms = None
            if mem is not None:
                if mem not in scales:
                    raise tm.Refused(f'{sid}: its member {mem} was not made')
                ms = scales[mem]
            folder, meta = make(a.random, a.out, sid, kinds, refs, ms, a.held_back)
            scales[sid] = {tuple(k.split('_')): v['scale'] for k, v in meta['references'].items()}
            made += 1
            log.write(f"made {sid} in {time.time() - t0:.1f} s: highest reachable "
                      f"{meta['checks']['highest_reachable_hz']:.1f} Hz\n")
        except tm.Refused as ex:
            refused += 1
            log.write(f'REFUSED {sid}: {ex}\n')
    log.write(f'GENERATION END: {made} made, {refused} refused, of {len(sids) - read}\n')
    return 0 if refused == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
