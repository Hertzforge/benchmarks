"""Tests of the audit's tooling (twr/heldout/): the seed rule, the job list and the launcher. Nothing is generated or
run: the generator is never called, and no held-back structure is made or read.

    python -m pytest twr/tests/test_twr_heldout.py
"""
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile

import pytest

import make_cases
import plan

HERE = os.path.dirname(os.path.abspath(__file__))
TWR = os.path.dirname(HERE)


def load():
    spec = importlib.util.spec_from_file_location('twr_gen_heldout', os.path.join(TWR, 'heldout', 'gen_heldout.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


gh = load()


def test_the_seed_rule():
    assert (gh.FIRST, gh.COUNT, gh.REPLACE_FROM) == (110, 10, 120)
    first = list(range(110, 120))
    chosen = {s: dict(chosen=None if s in (112, 115) else {'slot': 0}) for s in first}
    tried = []

    def again(s):
        tried.append(s)
        return dict(chosen=None if s == 120 else {'slot': 0})
    seeds, dropped = gh.replace_seeds(first, chosen, again)
    assert dropped == [112, 120, 115]
    assert tried == [120, 121, 122]
    assert seeds == [110, 111, 121, 113, 114, 122, 116, 117, 118, 119]


def test_study_and_tuning_seeds_are_refused():
    for s in (0, 19, 30, 35, 109):
        with pytest.raises(SystemExit):
            gh.check_seed(s)
    gh.check_seed(110)
    gh.check_seed(125)
    with pytest.raises(SystemExit):
        gh.audit_jobs([0, 110])


def test_the_audit_job_list_is_the_study_matrix_on_held_back_seeds():
    seeds = list(range(110, 120))
    sids, js, absent = gh.audit_jobs(seeds)
    assert len(sids) == 230 and len(js) == 230 * 30 and absent == []
    assert {j['law'] for j in js} == set(plan.LAWS)
    assert {j['guard'] for j in js} == {'widened'}
    assert all(int(j['problem'].rsplit('_s', 1)[1]) >= 110 for j in js)
    assert all(j['case_id'] == make_cases.case_id(j['problem'], j['kind'], j['ref'], j['law'], j['guard']) for j in js)
    study = plan.structures()
    shape = sorted(s.rsplit('_s', 1)[0] for s in study)
    held = sorted(s.rsplit('_s', 1)[0] for s in sids)
    assert sorted(set(shape)) == sorted(set(held))           # every frame, tier and variant of the study
    assert len(gh.export_jobs(seeds)) == 230


def test_a_structure_not_staged_is_left_out_with_its_dependents():
    seeds = list(range(110, 120))
    sids, _, _ = gh.audit_jobs(seeds)
    staged = set(sids) - {'frame-6x6-realistic_s110'}
    kept, js, absent = gh.audit_jobs(seeds, staged)
    assert 'frame-6x6-realistic_s110' in absent
    assert 'frame-6x6_s110' in absent                         # takes its scale from the realistic member
    assert 'frame-6x6-realistic_soft_s110' in absent          # its two-effect member
    assert len(js) == 30 * len(kept)


@pytest.fixture
def d():
    x = tempfile.mkdtemp()
    yield x
    shutil.rmtree(x)


def launcher(d, *batch_args, go=False):
    suite = os.path.join(d, 'suite')
    os.makedirs(os.path.join(suite, 'twr'), exist_ok=True)
    open(os.path.join(suite, 'twr', 'batch.py'), 'w').write('')
    fake = os.path.join(d, 'bin')                 # a launchctl that only records its calls: the test never starts
    os.makedirs(fake, exist_ok=True)              # an agent, even with the launcher's guard broken
    with open(os.path.join(fake, 'launchctl'), 'w') as fh:
        fh.write(f'#!/bin/sh\necho "$@" >> {os.path.join(d, "launchctl.calls")}\n')
    os.chmod(os.path.join(fake, 'launchctl'), 0o755)
    with open(os.path.join(fake, 'plutil'), 'w') as fh:   # macOS's plist check; a no-op where it is absent
        fh.write('#!/bin/sh\nexit 0\n')
    os.chmod(os.path.join(fake, 'plutil'), 0o755)
    env = dict(os.environ, PYTHON='python3', PATH=fake + os.pathsep + os.environ['PATH'])
    env.pop('TWR_AUDIT_GO', None)
    return subprocess.run(['sh', os.path.join(TWR, 'heldout', 'start_audit.sh'), suite, 'hf.test.audit_dry',
                           os.path.join(d, 'ld'), '--', *batch_args], capture_output=True, text=True, env=env)


def test_the_launcher_writes_the_held_back_flag_and_starts_nothing(d):
    p = launcher(d, '--name', 'audit', '--held-back')
    assert p.returncode == 0 and 'not started' in p.stdout
    script = open(os.path.join(d, 'ld', 'hf.test.audit_dry.sh')).read()
    assert 'export TWR_HELD_BACK=1' in script and "'--held-back'" in script
    assert not os.path.exists(os.path.join(d, 'launchctl.calls'))     # nothing was started


def test_the_launcher_refuses_a_batch_without_the_held_back_flag(d):
    p = launcher(d, '--name', 'audit')
    assert p.returncode == 2
    assert not os.path.exists(os.path.join(d, 'ld', 'hf.test.audit_dry.plist'))


def test_plan_writes_once(d, monkeypatch):
    root = os.path.join(d, 'h')
    os.makedirs(os.path.join(root, 'random_problems'))
    seeds = list(range(110, 120))
    json.dump(dict(seeds=seeds), open(os.path.join(root, 'heldout_seeds.json'), 'w'))
    for s in plan.heldout_structures(seeds):
        os.makedirs(os.path.join(root, 'random_problems', s))
        open(os.path.join(root, 'random_problems', s, 'problem.json'), 'w').write('{}')
    gh.main(['plan', '--root', root])
    js = json.load(open(os.path.join(root, 'jobs', 'jobs.json')))
    assert len(js) == 6900
    with pytest.raises(SystemExit):
        gh.main(['plan', '--root', root])
