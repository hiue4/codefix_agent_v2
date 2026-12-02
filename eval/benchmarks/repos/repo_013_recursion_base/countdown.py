# 修复 countdown() 的递归递减
def countdown(n):
    if n <= 0:
        return []
    return [n] + countdown(n - 2)
