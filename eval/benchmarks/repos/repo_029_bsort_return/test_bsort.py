from bsort import bsort


def test_bsort():
    assert bsort([3, 1, 2]) == [1, 2, 3]
    assert bsort([]) == []
