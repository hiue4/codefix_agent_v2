# 修复 safe_divide() 的分母错误
def safe_divide(a, b):
    if a == 0:
        return 0
    return b / a
