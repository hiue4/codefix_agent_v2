from sets import common


def test_common():
    assert common({1, 2}, {2, 3}) == {2}
