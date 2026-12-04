"""The publication check: the avoided word, a local path, a listed name; and the suite's own files are clean."""
import os

import publication_check as pc

TWR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_it_finds_what_it_looks_for():
    home = os.path.expanduser('~')
    assert pc.check_text('a.md', 'the pl' + 'ant under test')
    assert pc.check_text('a.md', 'see ' + home + '/x')
    assert pc.check_text('a.md', 'see ~' + '/dev/x')
    assert pc.check_text('a.md', 'C:' + '\\data\\x')
    assert pc.check_text('a.md', 'the structure under test, 20 log10 of the ratio') == []


def test_the_suites_code_and_format_are_clean():
    n, found = pc.run([TWR])
    assert n > 20 and found == [], found
