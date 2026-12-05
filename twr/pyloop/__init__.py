"""The Python version of the MIMO TWR loop: the research testbed's ladder, guards and plays (`harness`), its
identification (`ident`), the laws' math as the Rust crate has it (`lawmath`), the five built-in laws (`laws`) and
the candidates (`candidates`), moved in unchanged except as their notes say. Plays are stepped as the runner's simulator
steps them (`stepper`): the linear tier by its fitted filters (the Sine suite's `fitted.py`), every other structure by
the repository's `reference_model.simulate_level` (`rm` here). `run_case` runs one `mtwr-case/1` case and writes `mtwr-run/1`."""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import reference_model as rm  # noqa: E402,F401
