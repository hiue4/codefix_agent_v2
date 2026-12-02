from textcase import shout


def test_shout():
    assert shout("Hello") == "HELLO"
    assert shout("world") == "WORLD"
