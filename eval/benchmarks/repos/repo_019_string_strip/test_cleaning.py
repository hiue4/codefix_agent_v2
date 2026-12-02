from cleaning import clean


def test_clean():
    assert clean("  hi  ") == "hi"
