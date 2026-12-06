"""The scorer's readings on synthetic records whose answer is known, and its card from a run file alone."""
import json
import os

import numpy as np
import pytest

import twr_scorer as sc

FS = 8192.0
SEC = slice(512, 512 + 64512)
N = 65536 + 512 + 512


def records(rows=3, seed=1):
    rng = np.random.default_rng(seed)
    X = np.fft.rfft(rng.standard_normal((rows, N)), axis=1)
    f = np.fft.rfftfreq(N, 1 / FS)
    X[:, (f < 20) | (f > 2000)] = 0
    return np.fft.irfft(X, N, axis=1)


def test_short_time_inside_and_outside_its_line():
    r = records()
    assert sc.short_time(r, r, SEC)['pooled_share_inside_pct'] == 100.0
    a = sc.short_time(r * 10 ** (0.9 / 20), r, SEC)
    assert a['pooled_share_inside_pct'] == 100.0 and abs(max(a['worst_abs_db']) - 0.9) < 1e-9
    b = sc.short_time(r * 10 ** (1.1 / 20), r, SEC)
    assert b['pooled_share_inside_pct'] == 0.0


def test_short_time_counts_only_windows_over_the_floor():
    r = records(1)
    r[:, 512 + 30000:512 + 40000] *= 0.01                # a quiet stretch, under the floor
    x = r.copy()
    x[:, 512 + 30000:512 + 40000] *= 10                  # 20 dB over there: not counted
    assert sc.short_time(x, r, SEC)['pooled_share_inside_pct'] == 100.0


def test_spectrum_plain_and_normalized():
    r = records()
    assert sc.spectrum(r, r, SEC, FS, (20, 2000))['plain']['pooled_share_inside_pct'] == 100.0
    s = sc.spectrum(2 * r, r, SEC, FS, (20, 2000))           # +6 dB everywhere
    assert s['plain']['pooled_share_inside_pct'] == 0.0
    assert s['normalized']['pooled_share_inside_pct'] == 100.0


def test_peaks_within_twenty_percent():
    r = records()
    assert sc.peaks(r, r, SEC, FS)['pooled_share_inside_pct'] == 100.0
    p = sc.peaks(1.25 * r, r, SEC, FS)
    assert p['pooled_share_inside_pct'] == 0.0 and abs(p['worst_pct'][0] - 25.0) < 1e-9
    q = sc.peaks(1.15 * r, r, SEC, FS)
    assert q['pooled_share_inside_pct'] == 100.0


def test_peak_times_are_apart():
    r = records(1)[0]
    t = sc.peak_times(r[SEC], FS)
    assert t.size == sc.PEAKS and np.all(np.diff(t) >= sc.PEAK_GAP_S * FS)


def test_shock_response_line():
    r = records(2)[:, :16384]
    assert sc.shock_response(r, r, FS)['pooled_share_inside_pct'] == 100.0
    hi = sc.shock_response(10 ** (3.5 / 20) * r, r, FS)        # +3.5 dB: over the +3 dB line
    assert hi['pooled_share_inside_pct'] == 0.0
    lo = sc.shock_response(10 ** (-5.5 / 20) * r, r, FS)       # -5.5 dB: inside the -6 dB line
    assert lo['pooled_share_inside_pct'] == 100.0


def test_error_rms_is_about_the_mean_and_global_is_energy_weighted():
    r = records(2)
    x = r.copy()
    x[0] = 0.9 * r[0] + 5.0                                     # a mean does not count
    e = sc.error_rms(x, r)
    assert abs(e['rms_error_pct'][0] - 10.0) < 1e-9 and e['rms_error_pct'][1] == 0.0
    rr = sc.rms0(r)
    assert abs(e['global_pct'] - 100 * np.sqrt((0.1 * rr[0]) ** 2 / np.sum(rr ** 2))) < 1e-9


# ------------------------------------------------------------------------------------------------ the card
def play(i, rung, errs, ex=1.0, drive_pk=0.5):
    return dict(index=i, kind='play', rung_db=rung, full_level=rung == 0.0, rms_error_pct=errs,
                rms_error_full_pct=None, worst_control='c01', worst_rms_error_pct=max(errs),
                worst_rms_error_full_pct=None, global_rms_error_pct=float(np.mean(errs)),
                drive_rms_v=[0.2, 0.2], drive_peak_v=[drive_pk, 0.1],
                exposure=dict(short_time_db_controls=[ex, 0.0], peak_db_controls=[0.0, 0.0],
                              short_time_db_held_out=[0.0], peak_db_held_out=[0.0],
                              overtest_controls=['c01'] if ex > 3 else [], overtest_held_out=[], worst_db=ex))


def fake(tmp_path, plays, cls='completed'):
    root = tmp_path / 'problems'
    pd = root / 'p'
    (pd / 'scoring').mkdir(parents=True)
    n = 4096
    np.full((2, n), 0.5).tofile(pd / 'scoring' / 'yardstick_drive_stationary_own.f8')
    ys = sc.sha256(str(pd / 'scoring' / 'yardstick_drive_stationary_own.f8'))
    (pd / 'reference_stationary_own.json').write_text(json.dumps(dict(
        files=dict(yardstick_drive=dict(file='scoring/yardstick_drive_stationary_own.f8', sha256=ys)),
        yardstick='the ideal drive', info=dict(unreachable_pct=[0.0, 0.0]))))
    (pd / 'problem.json').write_text(json.dumps(dict(structure=dict(sha256='ab' * 32), references=dict(
        stationary_own=dict(file='reference_stationary_own.json')))))
    top = plays[-1]['rung_db']
    at = [p for p in plays if p['rung_db'] == top]
    run = dict(schema='mtwr-run/1', source='SIM', producer=dict(program='test'), case_id='c', law=dict(id='matrix'),
               structure=dict(file='p/structure.json', sha256='ab' * 32, controls=['c01', 'c02'], held_out=['h01'],
                              drives=['d01', 'd02']),
               grid=dict(fs_hz=FS, record_len=n, section=[0, n]),
               reference=dict(file='p/reference_stationary_own.ref.json', judged_against='reference',
                              judge_file=None),
               settings=dict(guard='widened', band_hz=[20, 2000], drive_gain=0.5),
               outcome={'class': cls, 'reached_end': cls in ('completed', 'not_passed'), 'guard': None,
                        'top_rung_db': top, 'rungs_passed': 1, 'plays': len(plays),
                        'final_worst_rms_error_pct': at[-1]['worst_rms_error_pct'],
                        'final_worst_rms_error_full_pct': at[-1]['worst_rms_error_pct'],
                        'best_worst_rms_error_pct': min(p['worst_rms_error_pct'] for p in at)},
               plays=plays)
    rd = tmp_path / 'run'
    rd.mkdir()
    (rd / 'run.json').write_text(json.dumps(run))
    return str(rd), str(root)


def test_card_ends_error_plays_from_the_run_file(tmp_path):
    rd, root = fake(tmp_path, [play(1, -3.0, [30.0, 20.0]), play(2, 0.0, [12.0, 4.0]), play(3, 0.0, [8.0, 4.0])])
    c = sc.score(rd, root)
    assert c['verdict'] is None
    assert c['ends']['inside'] is True and c['ends']['inside_strict'] is False
    assert c['ends']['controls_inside'] == 2 and c['ends']['controls_inside_strict'] == 1
    assert c['error']['worst_pct'] == 8.0 and c['error']['play'] == 3
    assert c['plays'] == dict(to_first_full_level_pass=3, total=3, full_level=2, scored=3, cap=40)
    assert c['from_record']['taken'] is False


def test_card_scores_forty_plays_when_full_level_never_passes(tmp_path):
    rd, root = fake(tmp_path, [play(1, 0.0, [30.0, 20.0]), play(2, 0.0, [12.0, 4.0])], 'not_passed')
    c = sc.score(rd, root)
    assert c['ends']['inside'] is False and c['plays']['scored'] == 40 and c['plays']['to_first_full_level_pass'] is None


def test_card_exposure_and_drive(tmp_path):
    rd, root = fake(tmp_path, [play(1, -6.0, [30.0, 20.0], ex=4.0, drive_pk=2.5), play(2, 0.0, [8.0, 4.0], ex=1.0)])
    c = sc.score(rd, root)
    assert c['exposure']['worst_db'] == 4.0 and c['exposure']['over_test_controls'] == ['c01']
    assert c['exposure']['short_time_db_controls'] == [4.0, 0.0]
    assert abs(c['drive']['yardstick_peak_v'] - 1.0) < 1e-12           # 0.5 V structure at a gain of 0.5
    assert abs(c['drive']['largest_peak_over_yardstick_db'] - 20 * np.log10(2.5)) < 1e-9
    assert c['drive']['over_headroom'] is True


def test_a_run_file_without_its_source_is_refused(tmp_path):
    rd, root = fake(tmp_path, [play(1, 0.0, [8.0, 4.0])])
    run = json.load(open(os.path.join(rd, 'run.json')))
    del run['source']
    json.dump(run, open(os.path.join(rd, 'run.json'), 'w'))
    with pytest.raises(ValueError, match='source'):
        sc.score(rd, root)


def test_a_play_cut_short_has_no_drive_and_the_card_still_reads(tmp_path):
    cut = play(2, -6.0, [80.0, 60.0])
    cut.update(drive_rms_v=None, drive_peak_v=None, exposure=None)
    rd, root = fake(tmp_path, [play(1, -6.0, [30.0, 20.0], drive_pk=0.7), cut], 'tripped')
    c = sc.score(rd, root)
    assert c['drive']['largest_peak_v'] == 0.7 and c['exposure']['plays'] == 1


def cut_short(rd, index, guard='envelope'):
    """The run file with play `index` cut short at full level by the guard, as the runner writes it: every reading of
    the play null and no exposure, and the run tripped by that guard."""
    run = json.load(open(os.path.join(rd, 'run.json')))
    p = next(p for p in run['plays'] if p['index'] == index)
    assert p['full_level']
    p.update(rms_error_pct=None, worst_control=None, worst_rms_error_pct=None, global_rms_error_pct=None,
             rms_error_full_pct=None, worst_rms_error_full_pct=None, drive_rms_v=None, drive_peak_v=None,
             exposure=None, trip=dict(kind=guard, channel='c02', value=2.0, bound=1.0))
    run['outcome'].update({'class': 'tripped', 'reached_end': False, 'guard': guard, 'channel': 'c02',
                           'final_worst_rms_error_pct': None, 'final_worst_rms_error_full_pct': None,
                           'best_worst_rms_error_pct': None})
    json.dump(run, open(os.path.join(rd, 'run.json'), 'w'))


def test_a_full_level_play_cut_short_leaves_the_last_play_with_readings_as_the_ends_play(tmp_path):
    rd, root = fake(tmp_path, [play(1, -3.0, [30.0, 20.0]), play(2, 0.0, [8.0, 4.0]), play(3, 0.0, [9.0, 4.0])])
    cut_short(rd, 3)
    c = sc.score(rd, root)
    assert c['ends']['inside'] is True and c['error']['play'] == 2 and c['error']['worst_pct'] == 8.0
    assert c['plays'] == dict(to_first_full_level_pass=2, total=3, full_level=2, scored=3, cap=40)
    assert c['completion']['outcome'] == 'tripped' and c['completion']['guard'] == 'envelope'
    assert c['exposure']['plays'] == 2 and c['drive']['last_full_level_norm_over_yardstick'] is not None


def test_a_run_whose_full_level_plays_all_lack_readings_has_no_ends_play(tmp_path):
    rd, root = fake(tmp_path, [play(1, -3.0, [30.0, 20.0]), play(2, 0.0, [9.0, 4.0])])
    cut_short(rd, 2)
    (tmp_path / 'run' / 'record').mkdir()
    (tmp_path / 'run' / 'record' / 'record.json').write_text(json.dumps(dict(
        play=dict(index=2, rung_db=0.0), frames=4096, files={})))
    c = sc.score(rd, root)
    assert c['ends']['inside'] is False and c['ends']['inside_strict'] is False
    assert 'controls_inside' not in c['ends']
    assert c['error'] is None and c['reachable'] is None
    assert c['plays'] == dict(to_first_full_level_pass=None, total=2, full_level=1, scored=40, cap=40)
    assert c['error_at_top_rung']['worst_pct'] is None
    assert c['drive']['last_full_level_norm_over_yardstick'] is None and c['drive']['largest_peak_v'] == 0.5
    assert c['exposure']['plays'] == 1
    assert c['from_record']['taken'] is False


def test_a_full_level_play_cut_short_before_a_pass_is_not_the_first_pass(tmp_path):
    rd, root = fake(tmp_path, [play(1, 0.0, [9.0, 4.0]), play(2, 0.0, [8.0, 4.0])])
    cut_short(rd, 1)
    c = sc.score(rd, root)
    assert c['plays']['to_first_full_level_pass'] == 2 and c['error']['play'] == 2
