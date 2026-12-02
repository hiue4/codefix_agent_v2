from swap import ordered_pair


def test_ordered_pair():
    assert ordered_pair(3, 1) == (1, 3)
    assert ordered_pair(1, 2) == (1, 2)
