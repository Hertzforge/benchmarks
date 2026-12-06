"""The MIMO TWR study's claims, written by one rule from the scorer's cards, so nothing is picked by hand.

    python twr/make_claims.py readings --runs <runs folder> [--runs <runs folder> ...] [--superseded <list>]
                                       [--held-back] --out readings.csv       # one row a run, from card.json files
    python twr/make_claims.py claims   --readings readings.csv --out claims.json      # every claim the rule gives
    python twr/make_claims.py summary  --readings readings.csv --out summary          # counts and medians, no claim
    python twr/make_claims.py check    --claims claims.json --readings audit.csv --out verdicts.csv   # the audit's test
    python twr/make_claims.py add      --claims claims.json --text "..." --paper <paper>   # a claim in words, stamped

The rule was fixed on 2026-12-05, before any study reading was read; this docstring states it in words. Its pattern
is the MIMO Sine suite's sine/make_claims.py, and where the MIMO TWR plan (Screening and Benchmark Plan, section 7)
does not settle a choice, Sine's is taken.

Readings (four primary readings a run, one value each, from the scorer's card; the readings the plan's screen
compares laws on, section 6 of the plan):
  error_db     the worst control's rms error on the last play at the highest rung reached, in dB (20 log10 of the
               card's error_at_top_rung.worst_pct, a percentage); judged against the reachable reference on a Field
               reference, against the reference on an Own one, as the scorer judges it. Missing for a run with no
               play. Threshold 0.2 dB.
  exposure_db  the worst short-time rms or peak of any play at any rung over the full-level reference, at the
               controls and the held-out gauges, in dB (card exposure.worst_db). Missing for a run with no exposure.
               Threshold 0.2 dB.
  ends         1 where the last full-level play has every control inside the suite's 10 percent line (card
               ends.inside), else 0. A share: threshold 0.05.
  plays        plays scored (card plays.scored: the plays in all, or the cap of 40 when full level never passed).
               Threshold 2 plays (the share threshold 0.05 of the cap of 40).
Lines (a level claim against each; each reading's excursion over its line in dB, 0 or less is inside):
  ends_10pct          20 log10(worst control's error on the last full-level play / 10 percent) (card error.worst_pct)
  ends_5pct           the same against 5 percent, the line the suite reports beside it
  exposure_3db        card exposure.worst_db - 3 dB, the over-test line
  drive_headroom_6db  card drive.largest_peak_over_yardstick_db - 6 dB, the drive's headroom line
  A run without the value (no full-level play; no exposure; no drive) is unscored against that line and counts as
  outside. The readings taken only from a run's record of its last play (short-time rms, spectrum, shock response,
  peaks) are not used: the study's cases ask no runner for a record.
A cell is a version (hertzforge: the shipped runner, mtwr_run; python: the suite's Python loop), a frame (controls x
drives), a structure kind (linear, realistic, strong, realistic_soft, realistic_hard, strong_soft, strong_hard), a
record kind (stationary, level, transient) and a reference kind (own, field). Laws are paired only within a cell, so
never across versions. A Python-loop run of a shipped law (matrix, gradient, paired, followed, tempered) is refused:
results for the shipped laws are the shipped engine's only (the second agreement's rule 1).

Claims:
  pair    for every two laws in a cell, the difference (first minus second, laws in the order matrix, gradient,
          paired, followed, tempered, then any other alphabetically; same structure) of each primary reading over the
          cell's structures. A claim where the median difference is beyond the threshold, at least 6 in 10 of the
          cell's paired structures differ by more than the threshold on the median's side and at most 2 in 10 on the
          other side (12 of 20 and at most 4 of 20). A structure with a missing reading for either law counts on
          neither side but stays in the count.
  level   every law in every cell, against each line: "inside" where the median excursion over the cell's
          structures is 0 or less, else "outside". An unscored run counts as outside. Always a claim.
  effect  the structure's kind, pooled over the laws (naming none): realistic against linear, strong against
          realistic, strong against linear, same version, frame, record kind, reference kind, structure (seed) and
          law; the same pair rule over the cell's (law, structure) units.
  late    a claim added by hand (add): its text and paper, stamped with the time it was written; not judged by check.
Which paper each claim goes in (PAPERS, fixed with the rule, from the Publication Map of 2026-11-29): an effect claim
names no law and goes in the suite paper; a pair or level claim on shipped laws goes in the shipped laws' paper; a
pair or level claim that names a law not shipped goes in the paper on what did not work. No claim of this rule goes in
the Survey.

The audit's test (check), for each claim, on the held-back structures, the same statistic in the same cell:
  pair, effect: "holds" if the audit's median has the claim's sign, is beyond the threshold, and lies inside the
                study's quartiles; "weaker" if it has the sign and is beyond the threshold but outside the quartiles;
                "does not hold" if it has the opposite sign or is not beyond the threshold.
  level:        "holds" if the audit's median is on the claim's side of the line and inside the study's quartiles;
                "weaker" if on the claim's side outside them; "does not hold" if on the other side.
  A cell with no audit runs is "not tested"; a late claim is "not judged".

Medians and quartiles are numpy's (linear). The output of claims and summary depends only on the readings file and
this file, so two identical inputs give byte-identical outputs; nothing here reads a clock except `add`. The
readings command reads study seeds only, unless --held-back is given, and then held-back seeds only; tuning seeds
are never read. It prints counts of runs, never an outcome. NumPy only.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = 'hertzforge-benchmark-twr-claims/0.1-draft'
THRESHOLD = {'error_db': 0.2, 'exposure_db': 0.2, 'ends': 0.05, 'plays': 2.0}
READINGS = tuple(THRESHOLD)
UNITS = {'error_db': 'dB', 'exposure_db': 'dB', 'ends': 'share', 'plays': 'plays'}
WORDS = {'error_db': 'worst-control error at the highest rung reached',
         'exposure_db': 'worst exposure over the full-level reference',
         'ends': 'share of runs ending inside the 10 percent line', 'plays': 'plays scored'}
LINES = {'ends_10pct': 10.0, 'ends_5pct': 5.0, 'exposure_3db': 3.0, 'drive_headroom_6db': 6.0}
LINE_WORDS = {'ends_10pct': 'the 10 percent error line', 'ends_5pct': 'the 5 percent error line',
              'exposure_3db': 'the 3 dB over-test line', 'drive_headroom_6db': 'the 6 dB drive headroom line'}
SHIPPED = ('matrix', 'gradient', 'paired', 'followed', 'tempered')
LAW_ORDER = SHIPPED
VERSIONS = {'mtwr_run': 'hertzforge', 'twr/pyloop/run_case.py': 'python'}
EFFECTS = (('realistic', 'linear'), ('strong', 'realistic'), ('strong', 'linear'))
HELD_BACK_FIRST = 110                  # twr_model.HELD_BACK_FIRST: seeds 110 to 119, replacements from 120
TUNING_SEEDS = (30, 31, 40, 41)        # twr_model.TUNING_SEEDS: never scored
PLAYS_CAP = 40
# The claims-to-papers assignment (Publication Map, 2026-11-29; its rule 1: fixed before the audit is designed).
PAPERS = {
    'survey': dict(title='Paper 1. Survey: Multi-Shaker Time Waveform Replication as Published', kinds=()),
    'suite': dict(title='Paper 2. The MIMO TWR Suite of the Open Benchmark Set (names no law)', kinds=('effect',)),
    'laws': dict(title='Paper 3. The Shipped Laws: What Each Does, Its Build, and Its Scores',
                 kinds=('pair', 'level'), laws='shipped'),
    'did_not_work': dict(title='Paper 4. What Did Not Work (if warranted)', kinds=('pair', 'level'),
                         laws='not shipped'),
}
SID = re.compile(r'^frame-(?P<frame>\d+x\d+)(?:-(?P<tier>realistic|strong))?(?:_(?P<effect>soft|hard))?_s(?P<seed>\d+)$')
CASE = re.compile(r'^(?P<sid>[^_].*?)__(?P<record>stationary|level|transient)_(?P<ref>own|field)__(?P<law>[a-z0-9_]+)'
                  r'__(?P<guard>[a-z]+)(?:__(?P<tag>.+))?$')
COLUMNS = (['version', 'structure', 'frame', 'kind', 'seed', 'record', 'ref', 'law', 'guard', 'outcome', 'batch']
           + list(READINGS) + [f'excursion_{k}' for k in LINES])


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def parse_sid(sid):
    m = SID.match(sid)
    if not m:
        raise ValueError(f'not a structure id: {sid}')
    kind = (m['tier'] or 'linear') + (f"_{m['effect']}" if m['effect'] else '')
    return m['frame'], kind, int(m['seed'])


def paper_of(c):
    """The paper a claim goes in, by PAPERS."""
    if c['kind'] == 'effect':
        return 'suite'
    laws = [x for x in (c.get('law'), c.get('against')) if x]
    return 'laws' if all(x in SHIPPED for x in laws) else 'did_not_work'


# ---------------------------------------------------------------------------------------------- readings from cards
def db(x):
    return 20.0 * math.log10(x) if x is not None and x > 0 else (-math.inf if x == 0 else None)


def reading_row(card):
    """One run's row from its card (the scorer's output)."""
    m = CASE.match(card['case_id'])
    if not m:
        raise ValueError(f"not a case id: {card['case_id']}")
    frame, kind, seed = parse_sid(m['sid'])
    program = (card.get('producer') or {}).get('program')
    if program not in VERSIONS:
        raise ValueError(f"{card['case_id']}: the card does not say which version wrote the run ({program!r})")
    version = VERSIONS[program]
    top = (card.get('error_at_top_rung') or {}).get('worst_pct')
    err = card.get('error') or {}
    exp = (card.get('exposure') or {}).get('worst_db')
    drv = (card.get('drive') or {}).get('largest_peak_over_yardstick_db')
    row = dict(version=version, structure=m['sid'], frame=frame, kind=kind, seed=seed, record=m['record'], ref=m['ref'],
               law=card['law'], guard=card['guard'], outcome=card['completion']['outcome'],
               batch=(card.get('batch') or {}).get('name', ''),
               error_db='' if db(top) is None else db(top), exposure_db='' if exp is None else float(exp),
               ends=1.0 if card['ends']['inside'] else 0.0, plays=float(card['plays']['scored']))
    w = err.get('worst_pct')
    for k, line in LINES.items():
        if k.startswith('ends_'):
            v = None if w is None else db(w / line)
        elif k == 'exposure_3db':
            v = None if exp is None else float(exp) - line
        else:
            v = None if drv is None else float(drv) - line
        row[f'excursion_{k}'] = 'unscored' if v is None else v
    return row


def superseded_map(path):
    """The superseded list: one line per first run, '<first run folder><TAB><replacement run folder>'; # comments."""
    out = {}
    for line in open(path):
        if not line.strip() or line.startswith('#'):
            continue
        old, new = line.rstrip('\n').split('\t')
        out[os.path.normpath(old)] = os.path.normpath(new)
    return out


def seed_allowed(seed, held_back):
    if seed in TUNING_SEEDS:
        return False
    return (seed >= HELD_BACK_FIRST) == bool(held_back)


def cmd_readings(a):
    sup = superseded_map(a.superseded) if a.superseded else {}
    replacements = set(sup.values())
    rows, seen, dropped, found_new = [], {}, 0, set()
    for root in a.runs:
        for d, dirs, files in os.walk(root):
            dirs.sort()
            if 'card.json' not in files:
                continue
            d = os.path.normpath(d)
            if d in sup:
                dropped += 1
                continue
            sid = os.path.basename(d).split('__', 1)[0]
            seed = parse_sid(sid)[2]
            if not seed_allowed(seed, a.held_back):
                sys.exit(f'{d}: seed {seed} is not a {"held-back" if a.held_back else "study"} seed; refused, not read')
            card = json.load(open(os.path.join(d, 'card.json')))
            r = reading_row(card)
            if r['version'] == 'python' and r['law'] in SHIPPED:
                sys.exit(f'{d}: a Python-loop run of a shipped law; results for the shipped laws are the engine\'s only')
            key = (r['version'], r['structure'], r['record'], r['ref'], r['law'])
            if key in seen:
                sys.exit(f'two cards for {key} ({seen[key]} and {d}): the readings come from one run of record')
            seen[key] = d
            if d in replacements:
                found_new.add(d)
            rows.append(r)
    if sup and dropped != len(sup):
        sys.exit(f'{len(sup)} runs are listed as superseded, {dropped} of them found')
    if sup and found_new != replacements:
        sys.exit(f'{len(replacements - found_new)} replacements listed as superseding a run were not found')
    rows.sort(key=lambda r: (r['version'], r['structure'], r['record'], r['ref'], r['law']))
    write_csv(a.out, rows)
    print(f'{len(rows)} runs read into {a.out}' + (f' ({dropped} superseded runs left out)' if sup else ''))


def fmt(v):
    if isinstance(v, float):
        return repr(v)
    return v


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k, '')) for k in COLUMNS})


def num(v):
    if v in ('', None):
        return math.nan
    if v == 'unscored':
        return math.inf
    return float(v)


def load_readings(path):
    out = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            r = dict(r)
            if r.get('version') not in VERSIONS.values():
                sys.exit(f"a reading without a version ({r.get('version')!r}): {r['structure']} {r['law']}")
            if r['version'] == 'python' and r['law'] in SHIPPED:
                sys.exit(f"{r['structure']} {r['law']}: a Python-loop reading of a shipped law; refused")
            r['seed'] = int(r['seed'])
            for k in READINGS:
                r[k] = num(r[k])
            for k in LINES:
                r[f'excursion_{k}'] = num(r[f'excursion_{k}'])
            out.append(r)
    keys = [(r['version'], r['structure'], r['record'], r['ref'], r['law']) for r in out]
    if len(set(keys)) != len(keys):
        sys.exit('a run appears twice in the readings')
    return out


# ---------------------------------------------------------------------------------------------- statistics
def q(v, p):
    """numpy's linear percentile; an infinite value (an unscored run against a line) stays infinite."""
    x = float(np.percentile(np.asarray(v, float), p))
    return math.inf if math.isnan(x) else x


def pair_stats(d, thr):
    """d: the paired differences of a cell (NaN where a reading is missing). Returns the statistic and whether the rule
    gives a claim. Counts are against every paired structure of the cell, a missing reading on neither side."""
    d = np.asarray(d, float)
    n = int(d.size)
    v = d[~np.isnan(d)]
    if v.size == 0:
        return None
    med = float(np.median(v))
    side = 'lower' if med < 0 else 'higher'
    lower, higher = int(np.sum(v < -thr)), int(np.sum(v > thr))
    mine, other = (lower, higher) if med < 0 else (higher, lower)
    claim = abs(med) > thr and 5 * mine >= 3 * n and 5 * other <= n
    return dict(n=n, n_valid=int(v.size), median=med, q1=q(v, 25), q3=q(v, 75), lower=lower, higher=higher, side=side,
                claim=bool(claim))


def law_rank(law):
    return (LAW_ORDER.index(law), law) if law in LAW_ORDER else (len(LAW_ORDER), law)


def index(rows):
    return {(r['version'], r['frame'], r['kind'], r['record'], r['ref'], r['law'], r['seed']): r for r in rows}


def cells(rows):
    out = {}
    for r in rows:
        out.setdefault((r['version'], r['frame'], r['kind'], r['record'], r['ref']), {}).setdefault(
            r['law'], set()).add(r['seed'])
    return out


def r6(x):
    if x is None or (isinstance(x, float) and (math.isinf(x) or math.isnan(x))):
        return None
    return round(float(x), 6)


def clean(st):
    return {k: (r6(v) if isinstance(v, float) else v) for k, v in st.items() if k != 'claim'}


def pair_values(by, cell, a, b, seeds, reading):
    return [by[cell + (a, s)][reading] - by[cell + (b, s)][reading] for s in seeds]


def effect_values(by, version, frame, record, ref, hi, lo, units, reading):
    return [by[(version, frame, hi, record, ref, law, s)][reading] - by[(version, frame, lo, record, ref, law, s)][reading]
            for law, s in units]


def where(c):
    return dict(version=c[0], frame=c[1], structure_kind=c[2], record=c[3], ref=c[4])


def the_claims(rows):
    by = index(rows)
    cs = cells(rows)
    claims = []
    for cell, laws in sorted(cs.items()):
        names = sorted(laws, key=law_rank)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                seeds = sorted(laws[a] & laws[b])
                if not seeds:
                    continue
                for reading in READINGS:
                    st = pair_stats(pair_values(by, cell, a, b, seeds, reading), THRESHOLD[reading])
                    if st and st['claim']:
                        claims.append(dict(kind='pair', **where(cell), law=a, against=b, reading=reading,
                                           side=st['side'], threshold=THRESHOLD[reading], study=clean(st)))
        for law in names:
            seeds = sorted(laws[law])
            cell_rows = [by[cell + (law, s)] for s in seeds]
            for line in LINES:
                v = np.array([r[f'excursion_{line}'] for r in cell_rows], float)
                med = q(v, 50)
                claims.append(dict(kind='level', **where(cell), law=law, line=line,
                                   side='inside' if med <= 0 else 'outside',
                                   study=dict(n=len(seeds), median=r6(med), q1=r6(q(v, 25)), q3=r6(q(v, 75)),
                                              unscored=int(np.sum(np.isinf(v))),
                                              ends_share=r6(float(np.mean([r['ends'] for r in cell_rows]))),
                                              median_plays=r6(q([r['plays'] for r in cell_rows], 50)))))
    # the structure's kind, pooled over the laws of one version
    for version, frame, record, ref in sorted({(c[0], c[1], c[3], c[4]) for c in cs}):
        for hi, lo in EFFECTS:
            A, B = cs.get((version, frame, hi, record, ref)), cs.get((version, frame, lo, record, ref))
            if not A or not B:
                continue
            units = sorted((law, s) for law in set(A) & set(B) for s in A[law] & B[law])
            if not units:
                continue
            for reading in READINGS:
                st = pair_stats(effect_values(by, version, frame, record, ref, hi, lo, units, reading),
                                THRESHOLD[reading])
                if st and st['claim']:
                    claims.append(dict(kind='effect', version=version, frame=frame, record=record, ref=ref,
                                       structure_kind=hi, against=lo, reading=reading, side=st['side'],
                                       threshold=THRESHOLD[reading],
                                       study=dict(clean(st), laws=len({u[0] for u in units}))))
    for k, c in enumerate(claims, 1):
        c['id'] = f'T{k:05d}'
        c['paper'] = paper_of(c)
        c['text'] = text(c)
    return claims


def text(c):
    t = _text(c)
    return ('Python version. ' + t) if c['version'] == 'python' else t


def _text(c):
    s = c['study']
    if c['kind'] == 'pair':
        u = UNITS[c['reading']]
        return (f"On frame {c['frame']}, {c['structure_kind']} structures, {c['record']} records, {c['ref']} "
                f"references: {c['law']} has a {c['side']} {WORDS[c['reading']]} than {c['against']} (study: median "
                f"difference {s['median']:+.3f} {u}, quartiles {s['q1']:+.3f} to {s['q3']:+.3f}; {s['lower']} lower "
                f"and {s['higher']} higher by more than {c['threshold']:g} {u}, of {s['n']} structures).")
    if c['kind'] == 'level':
        med = 'unscored' if s['median'] is None else f"{s['median']:+.3f} dB"
        return (f"On frame {c['frame']}, {c['structure_kind']} structures, {c['record']} records, {c['ref']} "
                f"references: {c['law']}'s median run is {c['side']} {LINE_WORDS[c['line']]} (study: median "
                f"excursion {med} over {s['n']} structures, {s['unscored']} unscored).")
    u = UNITS[c['reading']]
    return (f"On frame {c['frame']}, {c['record']} records, {c['ref']} references, pooled over {s['laws']} laws: "
            f"{c['structure_kind']} structures have a {c['side']} {WORDS[c['reading']]} than {c['against']} "
            f"structures (study: median difference {s['median']:+.3f} {u}, {s['lower']} lower and {s['higher']} "
            f"higher of {s['n']} law-structure pairs).")


def counts(claims, key):
    k = {}
    for c in claims:
        k[c[key]] = k.get(c[key], 0) + 1
    return dict(sorted(k.items()))


def cmd_claims(a):
    if os.path.exists(a.out):
        sys.exit(f'{a.out} exists: claims are never rewritten; write to a new file')
    rows = load_readings(a.readings)
    claims = the_claims(rows)
    doc = dict(schema=SCHEMA, rule=dict(file='twr/make_claims.py', sha256=sha256(os.path.abspath(__file__)),
                                        thresholds=THRESHOLD, lines=LINES, words='twr/make_claims.py (its docstring)'),
               papers=PAPERS, readings=dict(file=os.path.basename(a.readings), sha256=sha256(a.readings),
                                            runs=len(rows)),
               counts=dict(by_kind=counts(claims, 'kind'), by_paper=counts(claims, 'paper')), claims=claims, late=[])
    with open(a.out, 'w') as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write('\n')
    print(f'{len(claims)} claims from {len(rows)} runs:', ', '.join(f'{x} {n}' for x, n in counts(claims, 'kind').items()))


def cmd_add(a):
    if a.paper not in PAPERS:
        sys.exit(f'--paper is one of {sorted(PAPERS)}')
    doc = json.load(open(a.claims))
    stamp = a.stamp or time.strftime('%Y-%m-%d %H:%M:%S %Z')
    nid = len(doc['late']) + 1
    doc['late'].append(dict(id=f'L{nid:04d}', kind='late', text=a.text, paper=a.paper, written=stamp,
                            note='added by hand, after the rule; marked with the time it was written'))
    with open(a.claims, 'w') as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write('\n')
    print(f'late claim L{nid:04d} added at {stamp}')


# ---------------------------------------------------------------------------------------------- descriptive summary
def summary(rows):
    """Counts of outcomes and medians of the readings by law, structure kind, frame, record kind and reference kind.
    Descriptive only: no claim, no threshold."""
    def med(v):
        v = [x for x in v if not math.isnan(x)]
        return r6(q(v, 50)) if v else None

    def block(rs):
        oc = {}
        for r in rs:
            oc[r['outcome']] = oc.get(r['outcome'], 0) + 1
        ex = {k: [r[f'excursion_{k}'] for r in rs] for k in LINES}
        return dict(runs=len(rs), outcomes=dict(sorted(oc.items())), ends_inside=int(sum(r['ends'] for r in rs)),
                    median_error_db=med([r['error_db'] for r in rs]),
                    median_error_pct=None if med([r['error_db'] for r in rs]) is None
                    else r6(10 ** (med([r['error_db'] for r in rs]) / 20)),
                    median_exposure_db=med([r['exposure_db'] for r in rs]),
                    median_plays=med([r['plays'] for r in rs]),
                    inside_line={k: int(sum(1 for x in v if x <= 0)) for k, v in ex.items()})
    out = dict(all=block(rows))
    for key in ('law', 'kind', 'frame', 'record', 'ref', 'version'):
        out[f'by_{key}'] = {v: block([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
    out['by_law_and_kind'] = {f'{l} | {k}': block([r for r in rows if r['law'] == l and r['kind'] == k])
                              for l in sorted({r['law'] for r in rows}, key=law_rank)
                              for k in sorted({r['kind'] for r in rows})}
    out['by_law_and_ref'] = {f'{l} | {f}': block([r for r in rows if r['law'] == l and r['ref'] == f])
                             for l in sorted({r['law'] for r in rows}, key=law_rank)
                             for f in sorted({r['ref'] for r in rows})}
    return out


def table(title, blocks, outcomes):
    head = (['| ' + title + ' | Runs | ' + ' | '.join(outcomes) + ' | Ends inside 10 % | Median error (%) '
             '| Median exposure (dB) | Median plays |'],
            ['|---' * (len(outcomes) + 6) + '|'])
    lines = head[0] + head[1]
    for name, b in blocks.items():
        lines.append(f"| {name} | {b['runs']} | " + ' | '.join(str(b['outcomes'].get(o, 0)) for o in outcomes)
                     + f" | {b['ends_inside']} | {fmtn(b['median_error_pct'], 2)} | {fmtn(b['median_exposure_db'], 2)}"
                     f" | {fmtn(b['median_plays'], 1)} |")
    return '\n'.join(lines)


def fmtn(x, d):
    return 'n/a' if x is None else f'{x:.{d}f}'


def cmd_summary(a):
    rows = load_readings(a.readings)
    s = summary(rows)
    s['readings'] = dict(file=os.path.basename(a.readings), sha256=sha256(a.readings), runs=len(rows))
    s['rule'] = dict(file='twr/make_claims.py', sha256=sha256(os.path.abspath(__file__)))
    with open(a.out + '.json', 'w') as f:
        json.dump(s, f, indent=1, sort_keys=True)
        f.write('\n')
    outcomes = sorted(s['all']['outcomes'])
    md = [f"# MIMO TWR study: descriptive summary\n\nWritten by `twr/make_claims.py summary` from `{s['readings']['file']}`"
          f" (SHA-256 `{s['readings']['sha256']}`), {len(rows)} runs. Counts of outcome classes and medians of the "
          "readings; no claim. Error: the worst control's rms error at the highest rung reached (the median of its "
          "dB value, shown in percent). Exposure: the worst short-time rms or peak over the full-level reference, any "
          "play. Plays: plays scored (40 when full level never passed).\n"]
    for key, title in (('law', 'Law'), ('kind', 'Structure kind'), ('frame', 'Frame'), ('record', 'Record kind'),
                       ('ref', 'Reference kind'), ('law_and_kind', 'Law, structure kind'),
                       ('law_and_ref', 'Law, reference kind')):
        md.append(f'\n## By {title.lower()}\n\n' + table(title, s[f'by_{key}'], outcomes) + '\n')
    md.append('\n## All runs\n\n' + table('All', {'all': s['all']}, outcomes) + '\n')
    with open(a.out + '.md', 'w') as f:
        f.write('\n'.join(md))
    print(f'summary of {len(rows)} runs written to {a.out}.json and {a.out}.md')


# ---------------------------------------------------------------------------------------------- the audit's test
def verdict(c, rows):
    by = index(rows)
    cs = cells(rows)
    s = c['study']
    if c['kind'] in ('pair', 'level'):
        cell = (c['version'], c['frame'], c['structure_kind'], c['record'], c['ref'])
        laws = cs.get(cell, {})
    if c['kind'] == 'pair':
        seeds = sorted(laws.get(c['law'], set()) & laws.get(c['against'], set()))
        if not seeds:
            return None, 0, 'not tested'
        st = pair_stats(pair_values(by, cell, c['law'], c['against'], seeds, c['reading']), c['threshold'])
    elif c['kind'] == 'effect':
        A = cs.get((c['version'], c['frame'], c['structure_kind'], c['record'], c['ref']))
        B = cs.get((c['version'], c['frame'], c['against'], c['record'], c['ref']))
        units = sorted((law, x) for law in set(A or {}) & set(B or {}) for x in A[law] & B[law]) if A and B else []
        if not units:
            return None, 0, 'not tested'
        st = pair_stats(effect_values(by, c['version'], c['frame'], c['record'], c['ref'], c['structure_kind'],
                                      c['against'], units, c['reading']), c['threshold'])
    else:
        seeds = sorted(laws.get(c['law'], set()))
        if not seeds:
            return None, 0, 'not tested'
        v = np.array([by[cell + (c['law'], x)][f"excursion_{c['line']}"] for x in seeds], float)
        med = q(v, 50)
        side = 'inside' if med <= 0 else 'outside'
        if side != c['side']:
            return med, len(seeds), 'does not hold'
        lo = -math.inf if s['q1'] is None else s['q1']
        hi = math.inf if s['q3'] is None else s['q3']
        return med, len(seeds), 'holds' if lo <= med <= hi else 'weaker'
    if st is None:
        return None, 0, 'not tested'
    med = st['median']
    sign_ok = (med < 0) == (c['side'] == 'lower') and med != 0
    if not sign_ok or abs(med) <= c['threshold']:
        return med, st['n'], 'does not hold'
    return med, st['n'], 'holds' if s['q1'] <= med <= s['q3'] else 'weaker'


def cmd_check(a):
    doc = json.load(open(a.claims))
    rows = load_readings(a.readings)
    out = []

    def cell(x):
        return '' if x is None else x
    for c in doc['claims']:
        med, n, v = verdict(c, rows)
        out.append(dict(id=c['id'], kind=c['kind'], paper=c['paper'], verdict=v,
                        audit_median='' if med is None else (r6(med) if not math.isinf(med) else 'unscored'),
                        audit_n=n, study_median=cell(c['study']['median']), study_q1=cell(c['study']['q1']),
                        study_q3=cell(c['study']['q3']), text=c['text']))
    for c in doc['late']:
        out.append(dict(id=c['id'], kind='late', paper=c['paper'], verdict='not judged', audit_median='', audit_n=0,
                        study_median='', study_q1='', study_q3='', text=c['text']))
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]) if out else ['id'], lineterminator='\n')
        w.writeheader()
        w.writerows(out)
    print(f'{len(out)} claims checked into {a.out}')


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('readings')
    p.add_argument('--runs', required=True, action='append')
    p.add_argument('--superseded', default=None)
    p.add_argument('--held-back', action='store_true', help='read held-back seeds (110 up) only')
    p.add_argument('--out', required=True)
    p = sub.add_parser('claims'); p.add_argument('--readings', required=True); p.add_argument('--out', required=True)
    p = sub.add_parser('summary'); p.add_argument('--readings', required=True); p.add_argument('--out', required=True)
    p = sub.add_parser('check'); p.add_argument('--claims', required=True); p.add_argument('--readings', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('add'); p.add_argument('--claims', required=True); p.add_argument('--text', required=True)
    p.add_argument('--paper', required=True); p.add_argument('--stamp', default=None)
    a = ap.parse_args(argv)
    dict(readings=cmd_readings, claims=cmd_claims, summary=cmd_summary, check=cmd_check, add=cmd_add)[a.cmd](a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
