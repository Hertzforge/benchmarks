"""The case schema check (the runner's schema, read by the suite's own validator) and the case writer."""
import copy
import json
import os

import pytest

import case_schema

GOOD = {
    'schema': 'mtwr-case/1', 'case_id': 'x',
    'structure': {'file': 'p/structure.json', 'sha256': 'a' * 64},
    'controls': ['c01', 'c02'], 'held_out': ['h01'],
    'grid': {'fs_hz': 8192.0, 'record_len': 131072, 'section': [512, 129024]},
    'band_hz': [20.0, 2000.0], 'drive_gain': 0.7,
    'reference': {'file': 'p/reference_stationary_own.ref.json', 'sha256': 'b' * 64},
    'judge_reference': None,
    'held_out_reference': {'file': 'p/scoring/held_out_stationary_own.ref.json', 'sha256': 'c' * 64},
    'run': {'law': {'id': 'matrix', 'params': {}}, 'guard': 'widened', 'noise': {'rms': 1e-3, 'seed': 11}},
}


def changed(path, value):
    c = copy.deepcopy(GOOD)
    d = c
    for k in path[:-1]:
        d = d[k]
    if value is KeyError:
        del d[path[-1]]
    else:
        d[path[-1]] = value
    return c


def test_the_runners_schema_file_is_present_and_a_good_case_passes():
    assert json.load(open(case_schema.SCHEMA_FILE))['$id'] == 'mtwr-case/1'
    assert case_schema.check(GOOD) == []


@pytest.mark.parametrize('path,value,what', [
    (('extra',), 1, 'unknown key'),
    (('structure', 'file'), '/abs/structure.json', 'forbidden'),
    (('structure', 'file'), '../structure.json', 'forbidden'),
    (('structure', 'sha256'), 'ABC', 'does not match'),
    (('controls',), [], 'anyOf'),                       # minItems 1 beside the $ref
    (('controls',), ['c01', 'c01'], 'anyOf'),            # uniqueItems
    (('run', 'law', 'id'), 'k3', 'not one of'),
    (('run', 'guard'), 'off', 'not one of'),
    (('run', 'ladder'), {'max_plays_per_rung': 9}, 'over'),
    (('run', 'ladder'), {'rungs_db': [-6, 3]}, 'over'),
    (('run', 'noise'), {'rms': -1}, 'under'),
    (('drive_gain',), 0, 'not over'),
    (('run',), KeyError, 'run missing'),
])
def test_a_bad_case_is_refused(path, value, what):
    e = case_schema.check(changed(path, value))
    assert e and any(what in x for x in e), e


def test_the_case_writer_on_a_generated_problem(tiny_problem):
    import make_cases
    root, name = tiny_problem
    own = make_cases.make_case(root, name, 'stationary', 'own', 'paired')
    field = make_cases.make_case(root, name, 'stationary', 'field', 'tempered', guard='default')
    for c in (own, field):
        assert case_schema.check(c) == []
        for k in ('structure', 'reference', 'held_out_reference'):
            assert os.path.isfile(os.path.join(root, c[k]['file']))
    assert own['judge_reference'] is None and field['judge_reference']['file'].endswith('reachable_stationary_field.ref.json')
    assert field['run']['guard'] == 'default' and own['run']['noise']['seed'] == 11
    meta = json.load(open(os.path.join(root, name, 'problem.json')))
    assert own['drive_gain'] == meta['references']['stationary_own']['drive_gain']


def test_the_case_writer_refuses_a_held_back_problem(tiny_problem, monkeypatch):
    import make_cases
    import twr_model as tm
    root, name = tiny_problem
    p = os.path.join(root, name, 'problem.json')
    meta = json.load(open(p))
    meta['held_back'] = True
    json.dump(meta, open(p, 'w'))
    monkeypatch.delenv('TWR_HELD_BACK', raising=False)
    with pytest.raises(tm.Refused, match='held-back'):
        make_cases.make_case(root, name, 'stationary', 'own', 'matrix')
    meta['held_back'] = False
    json.dump(meta, open(p, 'w'))
