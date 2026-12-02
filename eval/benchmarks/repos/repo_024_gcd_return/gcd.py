# 修复 gcd() 的返回值
def gcd(a, b):
    while b:
        a, b = b, a % b
    return b
