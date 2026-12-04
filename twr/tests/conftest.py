import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TWR = os.path.dirname(HERE)


def twr_first():
    """The suite's folders first on the path, and no module of another suite under one of the suite's names (batch,
    plan, ...): another suite's tests, collected earlier in one run, put their own folder first."""
    for p in (os.path.dirname(TWR), TWR, HERE):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    for name in [f[:-3] for f in os.listdir(TWR) if f.endswith('.py')]:
        mod = sys.modules.get(name)
        if mod is not None and os.path.dirname(os.path.abspath(getattr(mod, '__file__', None) or '')) != TWR:
            del sys.modules[name]


twr_first()


def pytest_collectstart(collector):
    path = str(getattr(collector, 'path', ''))
    if path.startswith(HERE + os.sep) and path.endswith('.py'):
        twr_first()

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
