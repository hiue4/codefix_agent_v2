from ranges import sum_to


def test_sum_to():
    assert sum_to(5) == 15
    assert sum_to(1) == 1
