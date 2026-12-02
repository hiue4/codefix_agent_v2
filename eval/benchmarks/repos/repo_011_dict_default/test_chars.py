from chars import count_chars


def test_count_chars():
    assert count_chars("aab") == {"a": 2, "b": 1}
    assert count_chars("") == {}
