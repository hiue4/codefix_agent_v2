from mathops import multiply


def test_multiply():
    assert multiply(3, 4) == 12
    assert multiply(5, 0) == 0
