# 修复 fib() 的递推式
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 1)
