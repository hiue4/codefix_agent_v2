from bsearch import bsearch


def test_bsearch():
    assert bsearch([1, 3, 5, 7, 9], 7) == 3
    assert bsearch([1, 3, 5], 4) == -1
