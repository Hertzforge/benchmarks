"""The pilot's tables and its projection of a matrix, on synthetic runs."""
import pytest

import pilot


def test_frame_and_tier_from_the_problem_name():
    assert (pilot.frame_of('frame-6x6_s00'), pilot.tier_of('frame-6x6_s00')) == ('6x6', 'linear')
    assert pilot.tier_of('frame-6x6-realistic_soft_s00') == 'realistic_soft'
    assert (pilot.frame_of('frame-24x12-strong_s03'), pilot.tier_of('frame-24x12-strong_s03')) == ('24x12', 'strong')


def rows():
    r = []
    for f, tier, s in (('6x6', 'linear', 10.0), ('6x6', 'realistic', 20.0), ('24x12', 'strong', 60.0)):
        r.append(dict(frame=f, tier=tier, run_s=s, score_s=0.0, bytes=1000, started=0.0, law='matrix',
                      outcome='completed', over_budget=0))
    return r


def test_the_clock_and_the_busy_processes():
    c = pilot.batch_clock(rows())
    assert c['wall_s'] == 60.0 and c['busy_runner'] == pytest.approx(90.0 / 60.0)


def test_the_projection_takes_the_larger_bound_and_scales_a_missing_linear_mean():
    p = pilot.project(rows(), {'6x6': {'linear': 1, 'level': 1}, '24x12': {'linear': 1, 'level': 1}},
                      runs_per_structure=30, workers=9, big_at_once=3, busy_share=1.0,
                      pbytes={'6x6': 5.0, '24x12': 7.0})
    assert p['linear_over_level'] == 0.5
    assert p['parts']['24x12 linear']['job_s'] == 30.0                   # 60 s x the 6x6 ratio
    big = 30 * (60.0 + 30.0)
    assert p['big_job_s_total'] == big and p['job_s_total'] == 30 * (10 + 20) + big
    assert p['bound_wall_s'] == max(p['job_s_total'] / 9, big / 3) == big / 3
    assert p['runs'] == 120 and p['problem_folders_bytes'] == 24.0 and p['run_folders_bytes'] == 120 * 1000
