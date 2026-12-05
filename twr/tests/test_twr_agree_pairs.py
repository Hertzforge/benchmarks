"""The second agreement's comparison (twr/agree/pairs.py): the per-pair criteria, the margins, the proof pairs and the
identification check, against the tolerances its plan fixes."""
import copy

from agree import pairs


def card(**over):
    c = dict(
        completion=dict(outcome='completed', guard=None, top_rung_db=0.0, reached_full_level=True),
        plays=dict(total=20),
        error=dict(worst_pct=8.0, median_pct=6.0, global_pct=6.5, rms_error_pct=[8.0, 6.0, 5.0]),
        error_at_top_rung=dict(worst_pct=8.0, best_worst_pct=8.0),
        reachable=None,
        exposure=dict(worst_short_time_db_controls=0.5, worst_peak_db_controls=1.0, worst_short_time_db_held_out=2.0,
                      worst_peak_db_held_out=3.0, worst_db=3.0),
        drive=dict(largest_peak_over_yardstick_db=-1.0, last_full_level_norm_over_yardstick=0.9, over_headroom=False),
        ends=dict(inside=True, inside_strict=False, controls_inside=3, controls_inside_strict=1))
    for k, v in over.items():
        sec, key = k.split('__')
        c[sec] = dict(c[sec] or {}, **{key: v})
    return c


def db(x, d):
    return x * 10 ** (d / 20)


def test_outcome_plays_within_two_or_ten_percent():
    assert pairs.outcome_agrees(card(), card(plays__total=22))[0]
    assert not pairs.outcome_agrees(card(), card(plays__total=23))[0]
    a = card(plays__total=40)
    assert pairs.outcome_agrees(a, card(plays__total=36))[0]
    assert not pairs.outcome_agrees(a, card(plays__total=35))[0]


def test_outcome_guard_and_top_rung_must_be_equal():
    assert not pairs.outcome_agrees(card(), card(completion__guard='envelope'))[0]
    assert not pairs.outcome_agrees(card(), card(completion__top_rung_db=-3.0))[0]
    assert not pairs.outcome_agrees(card(), card(completion__outcome='not_passed'))[0]


def test_readings_half_a_db_and_one_db():
    assert pairs.readings_agree(card(), card(error__worst_pct=db(8.0, 0.49)))[0]
    assert not pairs.readings_agree(card(), card(error__worst_pct=db(8.0, 0.51)))[0]
    assert pairs.readings_agree(card(), card(error__rms_error_pct=[db(8.0, 0.99), 6.0, 5.0]))[0]
    assert not pairs.readings_agree(card(), card(error__rms_error_pct=[8.0, 6.0, db(5.0, -1.01)]))[0]
    assert pairs.readings_agree(card(), card(exposure__worst_short_time_db_held_out=2.9))[0]
    assert not pairs.readings_agree(card(), card(exposure__worst_short_time_db_held_out=3.1))[0]
    assert not pairs.readings_agree(card(), card(exposure__worst_peak_db_controls=1.6))[0]
    assert pairs.readings_agree(card(), card(drive__last_full_level_norm_over_yardstick=db(0.9, 0.45)))[0]
    assert not pairs.readings_agree(card(), card(drive__last_full_level_norm_over_yardstick=db(0.9, 0.55)))[0]


def test_readings_counts_points_and_presence():
    assert pairs.readings_agree(card(), card(ends__controls_inside=2))[0]
    assert not pairs.readings_agree(card(), card(ends__controls_inside=1))[0]
    r = dict(worst_against_reference_pct=9.0, rms_error_against_reference_pct=[9.0], unreachable_pct=[1.0])
    a, b = card(), card()
    a['reachable'], b['reachable'] = r, dict(r, unreachable_pct=[1.04])
    assert pairs.readings_agree(a, b)[0]
    b['reachable'] = dict(r, unreachable_pct=[1.06])
    assert not pairs.readings_agree(a, b)[0]
    b['reachable'] = None
    ok, d = pairs.readings_agree(a, b)
    assert not ok and any(x['diff'] == 'present in one card only' for x in d)


def test_a_boolean_agrees_when_its_number_does():
    a = card(error__worst_pct=9.95)
    b = card(error__worst_pct=10.05, ends__inside=False)
    assert pairs.readings_agree(a, b)[0]
    b = card(error__worst_pct=12.0, ends__inside=False)
    ok, d = pairs.readings_agree(a, b)
    assert not ok and any(x['item'] == 'ends.inside' for x in d)


def run(cls, errors, rung=0.0, fdr=None):
    plays = [dict(rung_db=rung, engine_rms_error_pct=[e, e / 2], rms_error_pct=[e, e / 2]) for e in errors]
    if plays and fdr is not None:
        plays[0]['first_drive_ratio'] = [fdr, fdr / 2]
    return dict(outcome=dict(class_=None, top_rung_db=rung, final_worst_rms_error_pct=errors[-1] if errors else None,
                             plays=len(plays), **{'class': cls}), plays=plays)


def test_margin_of_the_pass_line_and_near():
    m = pairs.margins(run('completed', [12.0, 9.6]), run('not_passed', [12.0, 10.4]))
    assert m['line'] == 'pass' and m['near']
    assert abs(m['producers'][0]['pass_margin_pp'] - 0.4) < 1e-9 and abs(m['producers'][1]['pass_margin_pp'] + 0.4) < 1e-9
    m = pairs.margins(run('completed', [12.0, 8.0]), run('not_passed', [12.0, 10.4]))
    assert not m['near']


def test_margin_of_the_rung_lines():
    m = pairs.margins(run('rung_not_left', [60.0, 50.5], rung=-12.0), run('completed', [60.0, 49.6], rung=-12.0))
    assert m['line'] == 'rung' and m['rung_db'] == -12.0
    assert abs(m['producers'][0]['bound_margin_pp'] + 0.5) < 1e-9 and m['near']


def test_margin_of_divergence_and_first_drive():
    m = pairs.margins(run('diverged', [10.0, 11.0, 12.2]), run('not_passed', [10.0, 10.4, 10.8]))
    assert m['line'] == 'divergence'
    assert abs(m['producers'][0]['rises_pct'][-1] - (100 * (12.2 / 11.0 - 1))) < 1e-9
    assert abs(m['producers'][0]['ratio_margin'] - (1.5 - 1.22)) < 1e-9
    m = pairs.margins(run('law_fault', [12.0], fdr=10.2), run('completed', [12.0], fdr=9.8))
    assert m['line'] == 'first_drive' and m['near']
    assert abs(m['producers'][0]['ratio_margin'] + 0.2) < 1e-9


def test_proof_pair_to_a_relative_1e_5():
    a = run('completed', [12.0, 9.0])
    b = copy.deepcopy(a)
    b['plays'][1]['rms_error_pct'] = [9.0 * (1 + 0.9e-5), 4.5]
    assert pairs.proof(a, b)[0]
    b['plays'][1]['rms_error_pct'] = [9.0 * (1 + 1.1e-5), 4.5]
    assert not pairs.proof(a, b)[0]
    assert not pairs.proof(a, run('completed', [12.0, 9.0, 9.0]))[0]
    assert not pairs.proof(a, run('not_passed', [12.0, 9.0]))[0]


def test_same_identification_but_for_source_and_law_given():
    own = dict(identification=dict(source='engine', law_given=dict(sha256='a'), lag_frames=7, control_level_db=[1.0]))
    ideal = dict(identification=dict(source='ideal_frf', law_given=dict(sha256='b'), lag_frames=7,
                                     control_level_db=[1.0]))
    assert pairs.same_ident(own, ideal) == []
    ideal['identification']['lag_frames'] = 8
    assert pairs.same_ident(own, ideal) == ['lag_frames']


def test_compare_carries_the_lines():
    e = {f'c{i}': (run('completed', [9.0]), card()) for i in range(20)}
    lp = {f'c{i}': (run('completed', [db(9.0, 0.4)]), card()) for i in range(20)}
    r = pairs.compare(e, lp)
    assert r['inside'] and r['same_class'] == 20 and abs(r['error_median_abs_db'] - 0.4) < 1e-9
    lp['c0'] = (run('not_passed', [12.0]), card(completion__outcome='not_passed'))
    lp['c1'] = (run('not_passed', [12.0]), card(completion__outcome='not_passed'))
    r = pairs.compare(e, lp)
    assert not r['inside'] and r['outcome_agree'] == 18 and 'margin' in r['rows'][0]


def test_outcome_plays_ten_percent_at_fifty():
    a = card(plays__total=50)
    assert pairs.outcome_agrees(a, card(plays__total=45))[0]
    assert not pairs.outcome_agrees(a, card(plays__total=44))[0]


def test_margins_read_the_last_play_and_the_best_play():
    m = pairs.margins(run('not_passed', [9.0, 10.4]), run('completed', [12.0, 9.8]))
    assert abs(m['producers'][0]['pass_margin_pp'] + 0.4) < 1e-9
    m = pairs.margins(run('rung_not_left', [50.5, 52.0], rung=-12.0), run('completed', [60.0, 49.6], rung=-12.0))
    assert abs(m['producers'][0]['bound_margin_pp'] + 0.5) < 1e-9
    assert abs(m['producers'][0]['change_pct'] - 100 * (52.0 / 50.5 - 1)) < 1e-9


def test_margins_at_the_lower_of_the_two_top_rungs():
    a = run('rung_not_left', [60.0, 50.5], rung=-12.0)
    b = run('completed', [60.0, 49.6], rung=-12.0)
    b['plays'] += [dict(rung_db=0.0, engine_rms_error_pct=[9.0, 4.5], rms_error_pct=[9.0, 4.5])]
    b['outcome']['top_rung_db'] = 0.0
    m = pairs.margins(a, b)
    assert m['rung_db'] == -12.0 and m['producers'][1]['errors'] == [60.0, 49.6]
