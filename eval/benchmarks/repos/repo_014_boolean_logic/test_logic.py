from logic import both


def test_both():
    assert both(True, True) is True
    assert both(True, False) is False
