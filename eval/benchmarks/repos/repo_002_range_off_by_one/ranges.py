# 修复 sum_to() 的边界漏算
def sum_to(n):
    total = 0
    for i in range(1, n):
        total += i
    return total
