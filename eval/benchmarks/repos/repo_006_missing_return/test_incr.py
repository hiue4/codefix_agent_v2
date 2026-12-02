from incr import increment


def test_increment():
    assert increment(5) == 6
    assert increment(-1) == 0
