"""Tests of twr/make_claims.py on synthetic cards and readings built to give known claims.

    python -m pytest twr/tests/test_twr_claims.py      (from the repository root)
"""
import csv
import filecmp
import json
import math
import os
import random
import shutil
import tempfile

import pytest

import make_claims as mc
import plan
import twr_model as tm
import twr_scorer as ts

BASE = dict(error_db=0.0, exposure_db=0.0, ends=0.0, plays=10.0)


def sid(frame, kind, seed):
    tier, _, eff = kind.partition('_')
    return f'frame-{frame}' + ('' if tier == 'linear' else f'-{tier}') + (f'_{eff}' if eff else '') + f'_s{seed:02d}'


def row(frame, kind, seed, record, ref, law, exc=-1.0, version='hertzforge', **vals):
    r = dict(version=version, structure=sid(frame, kind, seed), frame=frame, kind=kind, seed=seed, record=record,
             ref=ref, law=law, guard='widened', outcome='completed', batch='study')
    r.update(BASE)
    r.update(vals)
    for k in mc.LINES:
        r[f'excursion_{k}'] = exc
    return r


def pair_cell(a, b, diffs, reading='error_db', frame='12x6', kind='realistic', record='stationary', ref='own',
              seeds=None, version='hertzforge'):
    """Rows for two laws on one cell whose difference a - b of one reading is diffs (one value a structure)."""
    seeds = seeds or list(range(len(diffs)))
    out = []
    for s, d in zip(seeds, diffs):
        out.append(row(frame, kind, s, record, ref, b, version=version, **{reading: BASE[reading]}))
        out.append(row(frame, kind, s, record, ref, a, version=version,
                       **{reading: math.nan if d is None else BASE[reading] + d}))
    return out


class Box:
    def __init__(self, d):
        self.d = d

    def claims(self, rows, sub='x'):
        os.makedirs(os.path.join(self.d, sub), exist_ok=True)
        rp = os.path.join(self.d, sub, 'readings.csv')
        mc.write_csv(rp, rows)
        out = os.path.join(self.d, sub, 'claims.json')
        if os.path.exists(out):
            os.remove(out)
        mc.main(['claims', '--readings', rp, '--out', out])
        return json.load(open(out)), out

    @staticmethod
    def kinds(doc, kind, **match):
        return [c for c in doc['claims'] if c['kind'] == kind and all(c.get(k) == v for k, v in match.items())]


@pytest.fixture
def box():
    d = tempfile.mkdtemp()
    yield Box(d)
    shutil.rmtree(d)


# ---------------------------------------------------------------------------------------------- the pair rule
def test_clear_claim(box):
    diffs = [-1.0] * 13 + [1.0] * 3 + [0.0] * 4
    doc, _ = box.claims(pair_cell('matrix', 'paired', diffs))
    c = box.kinds(doc, 'pair', reading='error_db')
    assert len(c) == 1
    c = c[0]
    assert (c['law'], c['against'], c['side']) == ('matrix', 'paired', 'lower')
    assert (c['study']['lower'], c['study']['higher'], c['study']['n']) == (13, 3, 20)
    assert c['paper'] == 'laws'
    assert 'matrix has a lower worst-control error' in c['text']


def test_twelve_of_twenty_is_enough_and_eleven_is_not(box):
    doc, _ = box.claims(pair_cell('matrix', 'paired', [-1.0] * 12 + [0.0] * 8))
    assert len(box.kinds(doc, 'pair', reading='error_db')) == 1
    doc, _ = box.claims(pair_cell('matrix', 'paired', [-1.0] * 11 + [0.0] * 9))
    assert not box.kinds(doc, 'pair', reading='error_db')


def test_four_against_is_allowed_and_five_is_not(box):
    doc, _ = box.claims(pair_cell('matrix', 'paired', [-1.0] * 14 + [1.0] * 4 + [0.0] * 2))
    assert len(box.kinds(doc, 'pair', reading='error_db')) == 1
    doc, _ = box.claims(pair_cell('matrix', 'paired', [-1.0] * 14 + [1.0] * 5 + [0.0]))
    assert not box.kinds(doc, 'pair', reading='error_db')


@pytest.mark.parametrize('reading,at,over', [('error_db', 0.2, 0.2001), ('exposure_db', 0.2, 0.2001),
                                             ('plays', 2.0, 3.0), ('ends', 0.05, 0.051)])
def test_a_difference_at_the_threshold_is_not_beyond_it(box, reading, at, over):
    doc, _ = box.claims(pair_cell('matrix', 'paired', [at] * 20, reading=reading))
    assert not box.kinds(doc, 'pair', reading=reading)
    doc, _ = box.claims(pair_cell('matrix', 'paired', [over] * 20, reading=reading))
    c = box.kinds(doc, 'pair', reading=reading)
    assert len(c) == 1 and c[0]['side'] == 'higher' and c[0]['threshold'] == mc.THRESHOLD[reading]


def test_a_structure_at_the_threshold_counts_on_neither_side(box):
    """10 beyond and 4 exactly at -0.2 dB: 10 of 20 count, so no claim, though the median (-0.6 dB) is beyond."""
    doc, _ = box.claims(pair_cell('matrix', 'paired', [-1.0] * 10 + [-0.2] * 4 + [0.0] * 6))
    assert not box.kinds(doc, 'pair', reading='error_db')
    doc, _ = box.claims(pair_cell('matrix', 'paired', [-1.0] * 10 + [-0.2] * 4 + [0.0] * 4 + [0.2] * 2))
    assert not box.kinds(doc, 'pair', reading='error_db')
    doc, _ = box.claims(pair_cell('matrix', 'paired', [-1.0] * 12 + [0.2] * 8))     # 8 at +0.2: none against
    assert len(box.kinds(doc, 'pair', reading='error_db')) == 1


def test_ends_one_more_structure_ending_inside(box):
    """ends is 0 or 1: a difference of 1 is beyond the 0.05 share threshold."""
    rows = pair_cell('tempered', 'gradient', [1.0] * 12 + [0.0] * 8, reading='ends')
    for r in rows:
        if r['law'] == 'gradient':
            r['ends'] = 0.0
    for r in rows:
        if r['law'] == 'tempered':
            r['ends'] = 1.0 if r['seed'] < 12 else 0.0
    doc, _ = box.claims(rows)
    c = box.kinds(doc, 'pair', reading='ends')
    assert len(c) == 1
    assert (c[0]['law'], c[0]['against'], c[0]['side']) == ('gradient', 'tempered', 'lower')


def test_ten_structure_cell(box):
    doc, _ = box.claims(pair_cell('matrix', 'paired', [-1.0] * 6 + [1.0] * 2 + [0.0] * 2, kind='strong_soft'))
    assert len(box.kinds(doc, 'pair', reading='error_db')) == 1
    doc, _ = box.claims(pair_cell('matrix', 'paired', [-1.0] * 6 + [1.0] * 3 + [0.0], kind='strong_soft'))
    assert not box.kinds(doc, 'pair', reading='error_db')
    doc, _ = box.claims(pair_cell('matrix', 'paired', [-1.0] * 5 + [0.0] * 5, kind='strong_soft'))
    assert not box.kinds(doc, 'pair', reading='error_db')


def test_missing_readings_stay_in_the_count(box):
    doc, _ = box.claims(pair_cell('matrix', 'paired', [-1.0] * 11 + [None] * 4 + [0.0] * 5))
    assert not box.kinds(doc, 'pair', reading='error_db')       # 11 of 20, not 11 of 16
    doc, _ = box.claims(pair_cell('matrix', 'paired', [-1.0] * 12 + [None] * 4 + [0.0] * 4))
    c = box.kinds(doc, 'pair', reading='error_db')
    assert len(c) == 1 and c[0]['study']['n'] == 20 and c[0]['study']['n_valid'] == 16


def test_each_pair_once_in_law_order_and_only_within_a_cell(box):
    rows = []
    for law, v in (('tempered', -2.0), ('gradient', 0.0), ('followed', -1.0)):
        rows += [row('12x6', 'realistic', s, 'stationary', 'own', law, error_db=v) for s in range(20)]
    rows += [row('12x6', 'realistic', s, 'level', 'own', 'matrix', error_db=5.0) for s in range(20)]
    rows += [row('6x6', 'realistic', s, 'stationary', 'own', 'paired', error_db=5.0) for s in range(20)]
    doc, _ = box.claims(rows)
    got = [(c['law'], c['against']) for c in box.kinds(doc, 'pair', reading='error_db')]
    assert got == [('gradient', 'followed'), ('gradient', 'tempered'), ('followed', 'tempered')]
    assert all(c['record'] == 'stationary' and c['frame'] == '12x6' for c in box.kinds(doc, 'pair'))


def test_versions_are_never_paired(box):
    rows = [row('12x6', 'realistic', s, 'stationary', 'own', 'matrix', error_db=0.0) for s in range(20)]
    rows += [row('12x6', 'realistic', s, 'stationary', 'own', 'candidate', error_db=-3.0, version='python')
             for s in range(20)]
    doc, _ = box.claims(rows)
    assert not box.kinds(doc, 'pair')


# ---------------------------------------------------------------------------------------------- levels
def test_levels_inside_outside_and_unscored(box):
    rows = [row('12x6', 'realistic', s, 'stationary', 'own', 'matrix', exc=-0.5) for s in range(20)]
    rows += [row('12x6', 'realistic', s, 'stationary', 'own', 'paired', exc=0.5) for s in range(20)]
    rows += [row('12x6', 'realistic', s, 'stationary', 'own', 'gradient', exc=(-1.0 if s < 9 else 'unscored'))
             for s in range(20)]
    rows += [row('12x6', 'realistic', s, 'stationary', 'own', 'followed', exc=0.0) for s in range(20)]
    doc, _ = box.claims(rows)
    lv = {(c['law'], c['line']): c for c in box.kinds(doc, 'level')}
    assert len(lv) == 4 * len(mc.LINES)
    for line in mc.LINES:
        assert lv[('matrix', line)]['side'] == 'inside'
        assert lv[('paired', line)]['side'] == 'outside'
        assert lv[('gradient', line)]['side'] == 'outside'
        assert lv[('gradient', line)]['study']['unscored'] == 11
        assert lv[('followed', line)]['side'] == 'inside'          # 0 is inside
    assert all(c['paper'] == 'laws' for c in lv.values())


# ---------------------------------------------------------------------------------------------- effects
def test_effects_pooled_over_laws_name_no_law(box):
    rows = []
    for law in mc.SHIPPED:
        for s in range(20):
            rows.append(row('12x6', 'linear', s, 'level', 'field', law, error_db=0.0))
            rows.append(row('12x6', 'realistic', s, 'level', 'field', law, error_db=1.0))
            rows.append(row('12x6', 'strong', s, 'level', 'field', law, error_db=(1.0 if s < 10 else 3.0)))
    doc, _ = box.claims(rows)
    ef = {(c['structure_kind'], c['against']): c for c in box.kinds(doc, 'effect', reading='error_db')}
    assert set(ef) == {('realistic', 'linear'), ('strong', 'linear')}         # strong - realistic: 50 of 100, no claim
    c = ef[('realistic', 'linear')]
    assert c['study']['n'] == 100 and c['study']['laws'] == 5 and c['side'] == 'higher'
    assert c['paper'] == 'suite'
    assert 'law' not in c and not any(l in c['text'] for l in mc.SHIPPED)


def test_effect_sixty_of_a_hundred(box):
    rows = []
    for law in mc.SHIPPED:
        for s in range(20):
            rows.append(row('12x6', 'linear', s, 'level', 'field', law, exposure_db=0.0))
            rows.append(row('12x6', 'realistic', s, 'level', 'field', law, exposure_db=(1.0 if s < 12 else 0.0)))
    doc, _ = box.claims(rows)
    assert len(box.kinds(doc, 'effect', reading='exposure_db')) == 1          # 60 of 100
    rows = [r for r in rows if not (r['kind'] == 'realistic' and r['law'] == 'matrix' and r['seed'] == 0)]
    rows.append(row('12x6', 'realistic', 0, 'level', 'field', 'matrix', exposure_db=0.0))
    doc, _ = box.claims(rows)
    assert not box.kinds(doc, 'effect', reading='exposure_db')                # 59 of 100


# ---------------------------------------------------------------------------------------------- papers
def test_papers_assignment():
    assert mc.paper_of(dict(kind='effect')) == 'suite'
    assert mc.paper_of(dict(kind='pair', law='matrix', against='tempered')) == 'laws'
    assert mc.paper_of(dict(kind='level', law='followed')) == 'laws'
    assert mc.paper_of(dict(kind='pair', law='matrix', against='candidate')) == 'did_not_work'
    assert mc.paper_of(dict(kind='level', law='candidate')) == 'did_not_work'
    assert mc.PAPERS['survey']['kinds'] == ()
    assert mc.PAPERS['suite']['kinds'] == ('effect',)


def test_the_claims_file_counts_by_paper(box):
    rows = pair_cell('matrix', 'paired', [-1.0] * 20)
    doc, _ = box.claims(rows)
    assert doc['counts']['by_paper'] == {'laws': len(doc['claims'])}
    assert doc['counts']['by_kind'] == {'level': 2 * len(mc.LINES), 'pair': 1}
    assert set(doc['papers']) == {'survey', 'suite', 'laws', 'did_not_work'}


# ---------------------------------------------------------------------------------------------- the audit's test
def study_doc(box, diffs, exc=-1.0):
    rows = pair_cell('matrix', 'paired', diffs)
    for r in rows:
        for k in mc.LINES:
            r[f'excursion_{k}'] = exc
    return box.claims(rows, sub='study')


def audit_verdict(box, doc, diffs, exc=-1.0, seeds=None, **kw):
    seeds = seeds or list(range(110, 110 + len(diffs)))
    rows = pair_cell('matrix', 'paired', diffs, seeds=seeds, **kw)
    for r in rows:
        for k in mc.LINES:
            r[f'excursion_{k}'] = exc
    rp = os.path.join(box.d, 'audit.csv')
    mc.write_csv(rp, rows)
    cp = os.path.join(box.d, 'study', 'claims.json')
    vp = os.path.join(box.d, 'verdicts.csv')
    mc.main(['check', '--claims', cp, '--readings', rp, '--out', vp])
    return {r['id']: r for r in csv.DictReader(open(vp))}


def test_audit_verdicts_for_a_pair(box):
    study = [-1.0] * 10 + [-2.0] * 6 + [0.0] * 4          # median -1.0, quartiles -2.0 to -1.0
    doc, _ = study_doc(box, study)
    pid = box.kinds(doc, 'pair', reading='error_db')[0]['id']
    assert audit_verdict(box, doc, [-1.5] * 10)[pid]['verdict'] == 'holds'
    assert audit_verdict(box, doc, [-0.5] * 10)[pid]['verdict'] == 'weaker'
    assert audit_verdict(box, doc, [-0.1] * 10)[pid]['verdict'] == 'does not hold'
    assert audit_verdict(box, doc, [1.0] * 10)[pid]['verdict'] == 'does not hold'
    v = audit_verdict(box, doc, [-1.5] * 10, kind='strong')
    assert v[pid]['verdict'] == 'not tested'


def test_audit_verdicts_for_levels(box):
    doc, cp = study_doc(box, [-1.0] * 20, exc=-1.0)
    lid = [c['id'] for c in box.kinds(doc, 'level', law='matrix')]
    v = audit_verdict(box, doc, [-1.0] * 10, exc=-1.0)
    assert all(v[i]['verdict'] == 'holds' for i in lid)
    v = audit_verdict(box, doc, [-1.0] * 10, exc=-3.0)
    assert all(v[i]['verdict'] == 'weaker' for i in lid)
    v = audit_verdict(box, doc, [-1.0] * 10, exc=0.5)
    assert all(v[i]['verdict'] == 'does not hold' for i in lid)


def test_late_claims_are_not_judged(box):
    doc, cp = study_doc(box, [-1.0] * 20)
    mc.main(['add', '--claims', cp, '--text', 'a claim in words', '--paper', 'suite', '--stamp', '2026-12-05 12:00'])
    with pytest.raises(SystemExit):
        mc.main(['add', '--claims', cp, '--text', 'x', '--paper', 'nowhere'])
    v = audit_verdict(box, doc, [-1.0] * 10)
    assert v['L0001']['verdict'] == 'not judged' and v['L0001']['paper'] == 'suite'


# ---------------------------------------------------------------------------------------------- determinism
def test_identical_inputs_give_identical_files_and_order_does_not_matter(box):
    rows = []
    for law, v in (('matrix', 0.0), ('paired', 1.0), ('tempered', -1.0)):
        for kind in ('linear', 'realistic', 'strong'):
            rows += [row('6x6', kind, s, 'transient', 'field', law, error_db=v + (kind == 'strong') * 2 + s * 0.01,
                         exc=v) for s in range(20)]
    _, a = box.claims(rows, sub='a')
    _, b = box.claims(rows, sub='b')
    sh = list(rows)
    random.Random(4).shuffle(sh)
    _, c = box.claims(sh, sub='c')
    assert filecmp.cmp(a, b, shallow=False)
    da, dc = json.load(open(a)), json.load(open(c))
    assert da['claims'] == dc['claims']


def test_claims_are_never_rewritten(box):
    _, out = box.claims(pair_cell('matrix', 'paired', [-1.0] * 20))
    with pytest.raises(SystemExit):
        mc.main(['claims', '--readings', os.path.join(box.d, 'x', 'readings.csv'), '--out', out])


def test_summary_counts(box):
    rows = pair_cell('matrix', 'paired', [-1.0] * 20)
    for r in rows[:5]:
        r['outcome'] = 'diverged'
    rp = os.path.join(box.d, 'r.csv')
    mc.write_csv(rp, rows)
    mc.main(['summary', '--readings', rp, '--out', os.path.join(box.d, 's1')])
    mc.main(['summary', '--readings', rp, '--out', os.path.join(box.d, 's2')])
    s = json.load(open(os.path.join(box.d, 's1.json')))
    assert s['all']['runs'] == 40 and s['all']['outcomes'] == {'completed': 35, 'diverged': 5}
    assert s['by_law']['matrix']['median_error_db'] == -1.0
    assert filecmp.cmp(os.path.join(box.d, 's1.md'), os.path.join(box.d, 's2.md'), shallow=False)


# ---------------------------------------------------------------------------------------------- readings from cards
def card(structure, record='stationary', ref='own', law='matrix', program='mtwr_run', worst_full=8.0, top=8.0,
         exposure=2.0, drive=4.0, inside=True, scored=12, outcome='completed', batch='study'):
    return dict(case_id=f'{structure}__{record}_{ref}__{law}__widened', law=law, guard='widened',
                producer=dict(program=program), completion=dict(outcome=outcome),
                error=None if worst_full is None else dict(worst_pct=worst_full),
                error_at_top_rung=dict(worst_pct=top), exposure=dict(worst_db=exposure),
                drive=dict(largest_peak_over_yardstick_db=drive), ends=dict(inside=inside),
                plays=dict(scored=scored), batch=dict(name=batch))


def put(root, c):
    d = os.path.join(root, c['case_id'].split('__')[0], c['case_id'])
    os.makedirs(d, exist_ok=True)
    json.dump(c, open(os.path.join(d, 'card.json'), 'w'))
    return d


def read_rows(box, runs, *extra):
    out = os.path.join(box.d, 'readings.csv')
    if os.path.exists(out):
        os.remove(out)
    args = ['readings', '--out', out]
    for r in runs:
        args += ['--runs', r]
    mc.main(args + list(extra))
    return list(csv.DictReader(open(out)))


def test_a_row_from_a_card():
    r = mc.reading_row(card('frame-12x6-strong_soft_s03', 'transient', 'field', 'tempered', worst_full=20.0,
                            top=5.0, exposure=4.5, drive=7.0, inside=False, scored=40))
    assert (r['frame'], r['kind'], r['seed'], r['record'], r['ref'], r['law']) == (
        '12x6', 'strong_soft', 3, 'transient', 'field', 'tempered')
    assert r['version'] == 'hertzforge'
    assert r['error_db'] == pytest.approx(20 * math.log10(5.0))
    assert r['exposure_db'] == 4.5 and r['ends'] == 0.0 and r['plays'] == 40.0
    assert r['excursion_ends_10pct'] == pytest.approx(20 * math.log10(2.0))
    assert r['excursion_ends_5pct'] == pytest.approx(20 * math.log10(4.0))
    assert r['excursion_exposure_3db'] == pytest.approx(1.5)
    assert r['excursion_drive_headroom_6db'] == pytest.approx(1.0)


def test_a_run_without_full_level_is_unscored_against_the_error_lines():
    r = mc.reading_row(card('frame-6x6_s00', worst_full=None, top=None, exposure=None, drive=None, inside=False))
    assert r['error_db'] == '' and r['exposure_db'] == ''
    assert all(r[f'excursion_{k}'] == 'unscored' for k in mc.LINES)


def test_a_card_without_its_version_is_refused():
    with pytest.raises(ValueError):
        mc.reading_row(card('frame-6x6_s00', program='something'))


def test_python_runs_of_shipped_laws_are_refused(box):
    root = os.path.join(box.d, 'runs')
    put(root, card('frame-6x6_s00', law='matrix', program='twr/pyloop/run_case.py'))
    with pytest.raises(SystemExit):
        read_rows(box, [root])
    rows = [row('6x6', 'linear', s, 'level', 'own', 'paired', version='python') for s in range(3)]
    rp = os.path.join(box.d, 'p.csv')
    mc.write_csv(rp, rows)
    with pytest.raises(SystemExit):
        mc.load_readings(rp)


def test_a_python_run_of_a_law_not_shipped_is_read(box):
    root = os.path.join(box.d, 'runs')
    put(root, card('frame-6x6_s00', law='candidate', program='twr/pyloop/run_case.py'))
    rows = read_rows(box, [root])
    assert len(rows) == 1 and rows[0]['version'] == 'python'


def test_superseded_runs_are_replaced(box):
    first, second = os.path.join(box.d, 'study'), os.path.join(box.d, 'study_a1')
    old = put(first, card('frame-6x6_s00', top=50.0))
    put(first, card('frame-6x6-realistic_s00', top=30.0))
    new = put(second, card('frame-6x6_s00', top=9.0, batch='study_a1'))
    sup = os.path.join(box.d, 'superseded.txt')
    open(sup, 'w').write(f'# header\n{old}\t{new}\n')
    rows = read_rows(box, [first, second], '--superseded', sup)
    by = {r['structure']: r for r in rows}
    assert len(rows) == 2
    assert float(by['frame-6x6_s00']['error_db']) == pytest.approx(20 * math.log10(9.0))
    assert by['frame-6x6_s00']['batch'] == 'study_a1'
    with pytest.raises(SystemExit):                       # without the list, two cards for one run
        read_rows(box, [first, second])
    shutil.rmtree(new)
    with pytest.raises(SystemExit):                       # a replacement that is missing
        read_rows(box, [first, second], '--superseded', sup)


def test_held_back_and_tuning_seeds(box):
    root = os.path.join(box.d, 'runs')
    put(root, card('frame-6x6_s110'))
    with pytest.raises(SystemExit):
        read_rows(box, [root])
    assert len(read_rows(box, [root], '--held-back')) == 1
    put(root, card('frame-6x6_s00'))
    with pytest.raises(SystemExit):
        read_rows(box, [root], '--held-back')
    shutil.rmtree(os.path.join(root, 'frame-6x6_s110'))
    put(root, card('frame-6x6_s30'))
    with pytest.raises(SystemExit):
        read_rows(box, [root])


def test_constants_are_the_suites():
    assert mc.HELD_BACK_FIRST == tm.HELD_BACK_FIRST
    assert tuple(mc.TUNING_SEEDS) == tuple(tm.TUNING_SEEDS)
    assert tuple(mc.SHIPPED) == tuple(plan.LAWS)
    assert mc.LINES['ends_10pct'] == ts.GATE_PCT and mc.LINES['ends_5pct'] == ts.GATE_STRICT_PCT
    assert mc.LINES['exposure_3db'] == ts.OVERTEST_DB
    assert mc.LINES['drive_headroom_6db'] == tm.DRIVE_HEADROOM_DB
    assert mc.PLAYS_CAP == ts.PLAYS_CAP
    assert mc.THRESHOLD['plays'] == 0.05 * mc.PLAYS_CAP
