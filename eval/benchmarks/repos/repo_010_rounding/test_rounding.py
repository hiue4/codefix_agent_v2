from rounding import round_up


def test_round_up():
    assert round_up(2.3) == 3
    assert round_up(4.0) == 4
