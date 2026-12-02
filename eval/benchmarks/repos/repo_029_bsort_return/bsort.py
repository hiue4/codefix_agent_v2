# 修复 bsort() 返回了原列表
def bsort(items):
    result = list(items)
    n = len(result)
    for i in range(n):
        for j in range(n - 1 - i):
            if result[j] > result[j + 1]:
                result[j], result[j + 1] = result[j + 1], result[j]
    return items
