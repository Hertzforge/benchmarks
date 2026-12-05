"""The second agreement's comparison: two arms' runs of the same cases, compared pair by pair as the agreement plan's
sections 3 and 4 fix it (the lines, the per-pair criteria and the margins), and the checks of its section 2 (the
noise-0 proof pairs, the identification of the ideal arm, the noise spread).

    python twr/agree/pairs.py <engine batch folder> <loop batch folder> [--out report.json] [--name (b)]
    python twr/agree/pairs.py --proof <engine batch folder> <loop batch folder>
    python twr/agree/pairs.py --same-ident <hf_own batch folder> <hf_ideal batch folder>

Each batch folder is twr/batch.py's <out>/<name>/, its runs at <problem>/<case_id>/ with run.json and card.json (the
suite's scorer, the same for both arms). A case one arm lacks is listed and left out.

The lines (the first agreement's, fixed): the same `outcome.class` on at least 95 percent of the pairs, and the median
over the pairs of |20 log10(e_loop / e_engine)| at most 0.5 dB, e the run's `outcome.final_worst_rms_error_pct`.

A pair agrees on its outcome when the cards' `completion.outcome`, `completion.guard` and `completion.top_rung_db` are
equal and `plays.total` is within 2 plays or 10 percent of the larger. It agrees on its readings when every reading of
READINGS is within its tolerance (dB readings as a difference, percent and norm readings as 20 log10 of the ratio,
`unreachable_pct` in percentage points, counts in units); a reading present in one card and not the other is a
difference; a boolean agrees when equal or when the number it rests on (BOOLEANS) is within that number's tolerance.

The margin of a pair that differs on outcome: the line that decided it (`deciding_line`), and each producer's numbers
against that line at the lower of the two top rungs, from its plays' judged errors (`engine_rms_error_pct`, the worst
control's): divergence (the last two rises against 5 percent, in points; the last error over the rung's best against
1.5), plateau (the last error's change from the best before it against 5 percent), the bound on leaving a rung (the
best play's worst error against 5 times the gate), first drive (the seed play's largest `first_drive_ratio` against
the guard's bound), pass (the last play's worst judged error against the gate). Margins are line minus number, in
percentage points (a ratio's as a ratio). A pair is near its line when every deciding number of both producers is
within 1 percentage point of it (0.5 for a ratio).
"""
import argparse
import json
import math
import os
import sys

OUTCOME_SHARE_MIN = 95.0
ERROR_MEDIAN_DB_MAX = 0.5
GATE_PCT = 10.0
LEAVE_BOUND = 5.0                       # times the gate
PLATEAU_PCT = 5.0
DIVERGE_RATIO = 1.5
FIRST_DRIVE_BOUND = dict(widened=10.0, default=2.0)
NEAR_PP = 1.0
NEAR_RATIO = 0.5
PROOF_REL = 1e-5

# (card key path, kind, tolerance): 'ratio_db' 20 log10 of the ratio, 'db' a difference of dB readings, 'pp'
# percentage points, 'count' units. A path ending in a list compares each element.
READINGS = (
    ('error.worst_pct', 'ratio_db', 0.5),
    ('error.median_pct', 'ratio_db', 0.5),
    ('error.global_pct', 'ratio_db', 0.5),
    ('error_at_top_rung.worst_pct', 'ratio_db', 0.5),
    ('error_at_top_rung.best_worst_pct', 'ratio_db', 0.5),
    ('reachable.worst_against_reference_pct', 'ratio_db', 0.5),
    ('error.rms_error_pct', 'ratio_db', 1.0),
    ('reachable.rms_error_against_reference_pct', 'ratio_db', 1.0),
    ('exposure.worst_short_time_db_controls', 'db', 0.5),
    ('exposure.worst_peak_db_controls', 'db', 0.5),
    ('exposure.worst_short_time_db_held_out', 'db', 1.0),
    ('exposure.worst_peak_db_held_out', 'db', 1.0),
    ('exposure.worst_db', 'db', 1.0),
    ('drive.largest_peak_over_yardstick_db', 'db', 0.5),
    ('drive.last_full_level_norm_over_yardstick', 'ratio_db', 0.5),
    ('reachable.unreachable_pct', 'pp', 0.05),
    ('ends.controls_inside', 'count', 1),
    ('ends.controls_inside_strict', 'count', 1),
)
# a boolean and the reading it rests on
BOOLEANS = (
    ('ends.inside', 'error.worst_pct'),
    ('ends.inside_strict', 'error.worst_pct'),
    ('completion.reached_full_level', 'completion.top_rung_db'),
    ('drive.over_headroom', 'drive.largest_peak_over_yardstick_db'),
)
_ABSENT = object()


def get(card, path):
    x = card
    for k in path.split('.'):
        if not isinstance(x, dict) or k not in x:
            return _ABSENT
        x = x[k]
    return x


def _diff(a, b, kind):
    """The difference of two numbers as the kind reads it (None when it cannot be read: a sign change or a zero)."""
    if kind == 'ratio_db':
        if a == b:
            return 0.0
        if a is None or b is None or a <= 0 or b <= 0:
            return None
        return 20 * math.log10(b / a)
    return float(b) - float(a)


def _within(a, b, kind, tol):
    """(agrees, difference) for two values of one reading (numbers or lists of numbers; None for absent)."""
    if a is _ABSENT and b is _ABSENT:
        return True, None                  # in neither card (its section is null in both)
    if a is _ABSENT or b is _ABSENT or (a is None) != (b is None):
        return False, 'present in one card only'
    if a is None:
        return True, None
    if isinstance(a, list) or isinstance(b, list):
        if not (isinstance(a, list) and isinstance(b, list)) or len(a) != len(b):
            return False, 'lists differ in length'
        worst, ok = 0.0, True
        for x, y in zip(a, b):
            g, d = _within(x, y, kind, tol)
            ok &= g
            if d is None or isinstance(d, str):
                if not g:
                    worst = d if isinstance(d, str) else 'unreadable'
                continue
            if not isinstance(worst, str) and abs(d) > abs(worst):
                worst = d
        return ok, worst
    d = _diff(a, b, kind)
    if d is None:
        return False, None
    return abs(d) <= tol + 1e-12, d


def outcome_agrees(ca, cb):
    """(agrees, differences) on the pair's outcome: completion's outcome, guard and top rung equal, plays within 2 or
    10 percent of the larger."""
    diffs = []
    for k in ('completion.outcome', 'completion.guard', 'completion.top_rung_db'):
        a, b = get(ca, k), get(cb, k)
        if a is _ABSENT or b is _ABSENT or a != b:
            diffs.append(dict(item=k, a=None if a is _ABSENT else a, b=None if b is _ABSENT else b))
    pa, pb = get(ca, 'plays.total'), get(cb, 'plays.total')
    if pa is _ABSENT or pb is _ABSENT or pa is None or pb is None or \
            abs(pa - pb) > max(2, 0.10 * max(pa, pb)) + 1e-12:
        diffs.append(dict(item='plays.total', a=None if pa is _ABSENT else pa, b=None if pb is _ABSENT else pb))
    return not diffs, diffs


def readings_agree(ca, cb):
    """(agrees, differences) on the pair's readings (READINGS, BOOLEANS)."""
    diffs = []
    tol_of = {k: (kind, tol) for k, kind, tol in READINGS}
    for k, kind, tol in READINGS:
        ok, d = _within(get(ca, k), get(cb, k), kind, tol)
        if not ok:
            diffs.append(dict(item=k, diff=d, tolerance=tol, kind=kind))
    for k, rests_on in BOOLEANS:
        a, b = get(ca, k), get(cb, k)
        if a is _ABSENT and b is _ABSENT:
            continue
        if a is _ABSENT or b is _ABSENT or (a is None) != (b is None):
            diffs.append(dict(item=k, diff='present in one card only'))
            continue
        if a == b:
            continue
        if rests_on == 'completion.top_rung_db':
            ok = get(ca, rests_on) == get(cb, rests_on)
        else:
            kind, tol = tol_of[rests_on]
            ok, _ = _within(get(ca, rests_on), get(cb, rests_on), kind, tol)
        if not ok:
            diffs.append(dict(item=k, diff=f'{a} / {b}', rests_on=rests_on))
    return not diffs, diffs


def _worsts(run, rung):
    return [max(p['engine_rms_error_pct']) for p in run.get('plays') or []
            if p.get('rung_db') == rung and p.get('engine_rms_error_pct')]


def _fdr(run):
    p = (run.get('plays') or [{}])[0] if run.get('plays') else {}
    r = p.get('first_drive_ratio') or (run.get('outcome') or {}).get('first_drive_ratio')
    return max(r) if r else None


def deciding_line(ca, cb):
    """The line that decided a pair differing on outcome, from the two classes (and the bound when a rung was not
    left): 'divergence', 'first_drive', 'bound', 'plateau', 'pass' or 'guard'."""
    k = {ca, cb}
    if 'diverged' in k:
        return 'divergence'
    if 'law_fault' in k:
        return 'first_drive'
    if 'tripped' in k or 'held' in k or 'station_fault' in k or 'refused_by_engine' in k:
        return 'guard'
    if 'rung_not_left' in k:
        return 'rung'
    return 'pass'


def margins(ra, rb, guard='widened'):
    """The margin of a pair differing on outcome: the deciding line and each producer's numbers and margins."""
    line = deciding_line(ra['outcome']['class'], rb['outcome']['class'])
    tops = [r['outcome'].get('top_rung_db') for r in (ra, rb) if r['outcome'].get('top_rung_db') is not None]
    rung = min(tops) if tops else None
    out = dict(line=line, rung_db=rung, producers=[])
    for r in (ra, rb):
        e = _worsts(r, rung) if rung is not None else []
        m = dict(errors=e)
        if line == 'divergence' and len(e) >= 2:
            rises = [100 * (b / a - 1) for a, b in zip(e[-3:-1], e[-2:])]
            m['rises_pct'] = rises
            m['rise_margins_pp'] = [PLATEAU_PCT - x for x in rises]
            m['last_over_best'] = e[-1] / min(e)
            m['ratio_margin'] = DIVERGE_RATIO - m['last_over_best']
        elif line == 'first_drive':
            f = _fdr(r)
            m['first_drive_ratio'] = f
            m['ratio_margin'] = None if f is None else FIRST_DRIVE_BOUND.get(guard, 10.0) - f
        elif line == 'rung' and e:
            best = min(e)
            m['best_pct'] = best
            m['bound_margin_pp'] = LEAVE_BOUND * GATE_PCT - best
            if len(e) >= 2:
                prior = min(e[:-1])
                m['change_pct'] = 100 * (e[-1] / prior - 1)
                m['plateau_margin_pp'] = PLATEAU_PCT - abs(m['change_pct'])
        elif line == 'pass' and e:
            m['last_pct'] = e[-1]
            m['pass_margin_pp'] = GATE_PCT - e[-1]
        out['producers'].append(m)
    out['near'] = near(out)
    return out


def near(m):
    """Every deciding number of both producers within 1 percentage point of its line (0.5 for a ratio)."""
    keys = dict(divergence=(('rise_margins_pp', NEAR_PP), ('ratio_margin', NEAR_RATIO)),
                first_drive=(('ratio_margin', NEAR_RATIO),),
                rung=(('bound_margin_pp', NEAR_PP), ('plateau_margin_pp', NEAR_PP)),
                **{'pass': (('pass_margin_pp', NEAR_PP),)}).get(m['line'])
    if not keys:
        return False
    for p in m['producers']:
        vals = []
        for k, lim in keys:
            v = p.get(k)
            if v is None:
                continue
            v = v[-1] if isinstance(v, list) else v
            vals.append(abs(v) <= lim)
        if not vals or not any(vals):
            return False
    return True


def runs_of(folder):
    """case_id -> (run file, card) of a batch folder."""
    out = {}
    for p in sorted(os.listdir(folder)):
        d = os.path.join(folder, p)
        if not os.path.isdir(d):
            continue
        for c in sorted(os.listdir(d)):
            f, g = os.path.join(d, c, 'run.json'), os.path.join(d, c, 'card.json')
            if os.path.isfile(f) and os.path.isfile(g):
                out[c] = (json.load(open(f)), json.load(open(g)))
    return out


def median(v):
    v = sorted(v)
    n = len(v)
    if n == 0:
        return None
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def compare(eng, loop):
    """Two dicts case_id -> (run, card). The lines' readings and every pair's criteria and margin."""
    both = sorted(set(eng) & set(loop))
    rows, same, ddb = [], 0, []
    for c in both:
        (ra, ca), (rb, cb) = eng[c], loop[c]
        oa, ob = ra['outcome'], rb['outcome']
        ea, eb = oa.get('final_worst_rms_error_pct'), ob.get('final_worst_rms_error_pct')
        d = 20 * math.log10(eb / ea) if ea and eb and ea > 0 and eb > 0 else None
        s = oa['class'] == ob['class']
        same += s
        if d is not None:
            ddb.append(d)
        o_ok, o_diffs = outcome_agrees(ca, cb)
        r_ok, r_diffs = readings_agree(ca, cb)
        row = dict(case_id=c, class_engine=oa['class'], class_loop=ob['class'], same_class=s, e_engine_pct=ea,
                   e_loop_pct=eb, e_diff_db=d, plays_engine=oa.get('plays'), plays_loop=ob.get('plays'),
                   outcome_agrees=o_ok, outcome_diffs=o_diffs, readings_agree=r_ok, reading_diffs=r_diffs)
        if not o_ok:
            row['margin'] = margins(ra, rb, (ra.get('case') or {}).get('run', {}).get('guard', 'widened'))
        rows.append(row)
    share = 100.0 * same / len(both) if both else 0.0
    med_abs = median([abs(x) for x in ddb])
    inside = bool(both) and share >= OUTCOME_SHARE_MIN and med_abs is not None and med_abs <= ERROR_MEDIAN_DB_MAX
    return dict(lines=dict(outcome_share_min_pct=OUTCOME_SHARE_MIN, error_median_abs_db_max=ERROR_MEDIAN_DB_MAX),
                pairs=len(both), only_engine=sorted(set(eng) - set(loop)), only_loop=sorted(set(loop) - set(eng)),
                same_class=same, outcome_same_pct=share, error_median_abs_db=med_abs,
                error_median_signed_db=median(ddb), error_pairs=len(ddb), inside=inside,
                outcome_agree=sum(r['outcome_agrees'] for r in rows),
                readings_agree=sum(r['readings_agree'] for r in rows),
                both_agree=sum(r['outcome_agrees'] and r['readings_agree'] for r in rows), rows=rows)


def proof(eng_run, loop_run, rel=PROOF_REL):
    """The noise-0 proof pair: the same outcome, the same number of plays, and every play's per-control
    `rms_error_pct` within a relative `rel` of the engine's. Returns (holds, the largest relative difference, why)."""
    oa, ob = eng_run['outcome'], loop_run['outcome']
    why = []
    if oa['class'] != ob['class']:
        why.append(f"class {oa['class']} / {ob['class']}")
    pa, pb = eng_run.get('plays') or [], loop_run.get('plays') or []
    if len(pa) != len(pb):
        why.append(f'plays {len(pa)} / {len(pb)}')
    worst = 0.0
    for k, (x, y) in enumerate(zip(pa, pb)):
        a, b = x.get('rms_error_pct') or [], y.get('rms_error_pct') or []
        if len(a) != len(b):
            why.append(f'play {k + 1}: {len(a)} / {len(b)} controls')
            continue
        for u, v in zip(a, b):
            r = 0.0 if u == v else abs(v - u) / max(abs(u), abs(v))
            worst = max(worst, r)
    if worst > rel:
        why.append(f'largest relative difference {worst:.3g} over {rel:g}')
    return not why, worst, why


def same_ident(own_run, ideal_run, skip=('source', 'law_given')):
    """The fields of `identification` in which an `--ideal-frf` run differs from its `--write-model` run, leaving out
    `source` and `law_given` (empty when the two hold the same measured identification)."""
    a, b = own_run.get('identification') or {}, ideal_run.get('identification') or {}
    return sorted(k for k in set(a) | set(b) if k not in skip and a.get(k, _ABSENT) != b.get(k, _ABSENT))


def noise_sized(engine_class, loop_classes):
    """A (b) outcome difference is noise-sized when the loop's outcomes over its noise seeds include the engine's."""
    return engine_class in set(loop_classes)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--out', default=None)
    ap.add_argument('--name', default='')
    ap.add_argument('--proof', action='store_true')
    ap.add_argument('--same-ident', action='store_true')
    a = ap.parse_args(argv)
    A, B = runs_of(a.a), runs_of(a.b)
    both = sorted(set(A) & set(B))
    if a.proof:
        bad = 0
        for c in both:
            ok, w, why = proof(A[c][0], B[c][0])
            bad += not ok
            print(f"{c}: {'holds' if ok else 'FAILS'}, plays {len(A[c][0]['plays'])}, largest relative {w:.3g}"
                  + ('' if ok else ': ' + '; '.join(why)))
        print(f'PROOF: {len(both) - bad} of {len(both)} hold')
        return 1 if bad or not both else 0
    if a.same_ident:
        bad = 0
        for c in both:
            d = same_ident(A[c][0], B[c][0])
            if d:
                bad += 1
                print(f'{c}: identification differs in {", ".join(d)}')
        print(f'SAME IDENTIFICATION: {len(both) - bad} of {len(both)}')
        return 1 if bad or not both else 0
    rep = compare(A, B)
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(rep, fh, indent=1)
    med = rep['error_median_abs_db']
    print(f"AGREEMENT {a.name}: {rep['pairs']} pairs, {rep['same_class']} the same class "
          f"({rep['outcome_same_pct']:.1f} percent), error median {'none' if med is None else f'{med:.3f}'} dB "
          f"(signed {rep['error_median_signed_db']:.3f}), outcome agrees {rep['outcome_agree']}, readings agree "
          f"{rep['readings_agree']}, both {rep['both_agree']}: {'inside' if rep['inside'] else 'outside'}")
    return 0 if rep['inside'] else 1


if __name__ == '__main__':
    sys.exit(main())
