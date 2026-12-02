# 修复 lcm() 未除以最大公约数
def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def lcm(a, b):
    return a * b
