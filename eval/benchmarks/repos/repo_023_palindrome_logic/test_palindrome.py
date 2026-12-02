from palindrome import is_palindrome


def test_is_palindrome():
    assert is_palindrome("abba") is True
    assert is_palindrome("abcda") is False
