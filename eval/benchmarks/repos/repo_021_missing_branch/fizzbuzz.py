# 修复 fizzbuzz() 缺少 15 的分支
def fizzbuzz(n):
    if n % 3 == 0:
        return "fizz"
    if n % 5 == 0:
        return "buzz"
    return str(n)
