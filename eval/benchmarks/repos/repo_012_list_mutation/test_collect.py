from collect import collect


def test_collect():
    assert collect([1, 2, 1, 3]) == [1, 2, 3]
