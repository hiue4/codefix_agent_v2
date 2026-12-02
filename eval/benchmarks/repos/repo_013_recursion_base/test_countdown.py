from countdown import countdown


def test_countdown():
    assert countdown(5) == [5, 4, 3, 2, 1]
