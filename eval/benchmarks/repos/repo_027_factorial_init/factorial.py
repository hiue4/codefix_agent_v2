# 修复 factorial() 的初始值
def factorial(n):
    result = 0
    for i in range(2, n + 1):
        result *= i
    return result
