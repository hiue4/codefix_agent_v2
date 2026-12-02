from convert import to_int


def test_to_int():
    assert to_int("42") == 42
    assert isinstance(to_int("7"), int)
