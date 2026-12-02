from primes import is_prime


def test_is_prime():
    assert is_prime(7) is True
    assert is_prime(9) is False
    assert is_prime(2) is True
