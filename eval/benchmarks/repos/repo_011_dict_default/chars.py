# 修复 count_chars() 的字典默认值
def count_chars(text):
    counts = {}
    for ch in text:
        counts[ch] = counts.get(ch, 1) + 1
    return counts
