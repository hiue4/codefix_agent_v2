# 修复 bsearch() 的区间更新方向
def bsearch(items, target):
    lo, hi = 0, len(items) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if items[mid] == target:
            return mid
        if items[mid] < target:
            hi = mid - 1
        else:
            lo = mid + 1
    return -1
