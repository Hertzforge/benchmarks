import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TWR = os.path.dirname(HERE)
for p in (HERE, TWR, os.path.dirname(TWR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pytest  # noqa: E402


@pytest.fixture(scope='session')
def tiny_problem(tmp_path_factory):
    """A MIMO TWR problem generated on the tiny structure (tests/tiny.py), stationary record, Own and Field references:
    (problems folder, problem name)."""
    import make_twr_problem as mk
    import tiny
    base = tmp_path_factory.mktemp('twr')
    random = base / 'random'
    name = tiny.write_random_problem(str(random), 'realistic')
    out = base / 'problems'
    code = mk.main(['--random', str(random), '--out', str(out), '--structures', name, '--kinds', 'stationary',
                    '--refs', 'own,field', '--log', str(base / 'make.log')])
    assert code == 0, open(base / 'make.log').read()
    return str(out), name
