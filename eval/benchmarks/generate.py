"""确定性生成 CodeFix Agent 评估基准：30 个独立小仓库 + tasks.jsonl 任务清单。

架构位置：本模块属于 eval/ 评估层，是一个独立的「生成 / 校验」工具脚本；
上游是开发者或 CI 在命令行手动运行本脚本；下游产物有两件——repos/ 下的 30 个
仓库快照与 tasks.jsonl 任务清单，二者被 EvalHarness（§8.12）与 codefix run /
codefix eval 消费；本脚本自身不被任何运行时代码 import。

依赖边界：只允许依赖 Python 标准库（argparse / json / os / shutil / subprocess /
sys / collections.abc / dataclasses / pathlib / typing）；禁止依赖 codefix 包的
任何模块、禁止任何第三方依赖——本脚本必须能在依赖未安装的裸环境里独立重建全部基准。

关键概念：
    - 「确定性生成」：全部 30 条任务的 buggy / correct / test 三段源码以内嵌字符串
      常量（TASKS）形式写死在本脚本里，写入磁盘的过程不引入任何随机性或时间戳；
      重复运行产出逐字节一致的仓库快照（幂等），因此生成结果可随仓库提交、无需重建。
    - 「双向校验」：基准成立的前提是「测试永远正确、bug 只注入实现」（§11.2），
      所以校验必须双向——buggy 版跑测试必须恰好失败且失败原因是断言失败（不是
      import / 语法 / 收集错误），correct 版跑测试必须恰好通过；替换 buggy 模块为
      correct 版的过程必须用 try/finally 保证还原，绝不能把仓库留在 correct 状态。
    - 「统一测试命令」：所有仓库都用 python -m pytest -q . 在仓库根目录执行
      （§11.2），与 tasks.jsonl 里的 test_command 字段一一对应。

用法：
    python eval/benchmarks/generate.py            # 生成 30 个仓库 + tasks.jsonl
    python eval/benchmarks/generate.py --verify   # 生成后追加 30/30 双向校验
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# 本脚本所在目录 = eval/benchmarks/；repos 与 tasks.jsonl 都以它为基准落盘，
# 因此无论从哪个 cwd 运行本脚本，产物位置都不变（确定性的一部分）。
BASE_DIR = Path(__file__).resolve().parent

# 统一测试命令（§11.2），以列表形式传给 subprocess，避免 Windows shell 差异。
TEST_COMMAND = [sys.executable, "-m", "pytest", "-q", "."]

# 单仓库跑测试的墙钟超时上限，单位秒；基准任务都是玩具级规模，正常远小于 1 秒。
PYTEST_TIMEOUT_SECONDS = 120

# 判定「失败必须是纯断言失败」时扫描的坏信号：命中任意一个即说明失败原因
# 不是 AssertionError（例如 import 错误、语法错误、pytest 收集异常、递归爆栈）。
BAD_TOKENS: tuple[str, ...] = (
    "ImportError",
    "ModuleNotFoundError",
    "SyntaxError",
    "ERROR collecting",
    "INTERNALERROR",
    "RecursionError",
)


@dataclass(frozen=True)
class TaskSpec:
    """一条基准任务的完整定义：元数据 + buggy/correct/test 三段内嵌源码。

    关键属性：task_id 形如 "t001"；repo_dir 是 repos/ 下的目录名；module 是
    被注入 bug 的模块名（不含 .py）；buggy/correct/test 是三段完整源码文本
    （以换行结尾，UTF-8，写入磁盘时原样落盘）。correct 版只内嵌在本数据结构里
    供 --verify 对照，**绝不写进仓库目录**（仓库里只放 buggy 模块与正确测试）。

    生命周期：模块导入时随 TASKS 常量一次性构造，进程内只读（frozen）；
    每次运行 generate.py 都从同一常量重建，跨进程天然一致。

    并发与可变状态：全字段不可变，可安全地在任意线程间共享。
    """

    task_id: str
    repo_dir: str
    module: str
    bug_type: str
    description: str
    buggy: str
    correct: str
    test: str

    @property
    def module_file(self) -> str:
        """返回被注入 bug 的模块文件名（如 "calc.py"），写入仓库时使用。"""
        return f"{self.module}.py"

    @property
    def test_file(self) -> str:
        """返回测试文件名（如 "test_calc.py"），命名遵循 test_<模块>.py 约定。"""
        return f"test_{self.module}.py"

    @property
    def repo_relpath(self) -> str:
        """返回 tasks.jsonl 里 repo 字段的相对路径（相对项目根，§11.1 格式）。"""
        return f"eval/benchmarks/repos/{self.repo_dir}"


# ─────────────────────────────────────────────────────────────────────────────
# 30 条任务全表（§11.3）。每个条目内嵌 buggy / correct / test 三段完整源码：
#   - buggy 与 correct 仅差一两处（bug 注入点），其余逐行一致；
#   - test 永远断言正确行为，与 correct 版一一对应；
#   - correct 版仅内嵌于此供 --verify 对照，不写入仓库目录。
# ─────────────────────────────────────────────────────────────────────────────
TASKS: list[TaskSpec] = [
    TaskSpec(
        task_id="t001",
        repo_dir="repo_001_add_off_by_one",
        module="calc",
        bug_type="off_by_one",
        description="修复 add() 的运算符错误",
        buggy="""# 修复 add() 的运算符错误
def add(a, b):
    return a - b
""",
        correct="""# 修复 add() 的运算符错误
def add(a, b):
    return a + b
""",
        test="""from calc import add


def test_add():
    assert add(2, 3) == 5
    assert add(-1, 1) == 0
""",
    ),
    TaskSpec(
        task_id="t002",
        repo_dir="repo_002_range_off_by_one",
        module="ranges",
        bug_type="off_by_one",
        description="修复 sum_to() 的边界漏算",
        buggy="""# 修复 sum_to() 的边界漏算
def sum_to(n):
    total = 0
    for i in range(1, n):
        total += i
    return total
""",
        correct="""# 修复 sum_to() 的边界漏算
def sum_to(n):
    total = 0
    for i in range(1, n + 1):
        total += i
    return total
""",
        test="""from ranges import sum_to


def test_sum_to():
    assert sum_to(5) == 15
    assert sum_to(1) == 1
""",
    ),
    TaskSpec(
        task_id="t003",
        repo_dir="repo_003_multiply_operator",
        module="mathops",
        bug_type="wrong_operator",
        description="修复 multiply() 的运算符错误",
        buggy="""# 修复 multiply() 的运算符错误
def multiply(a, b):
    return a + b
""",
        correct="""# 修复 multiply() 的运算符错误
def multiply(a, b):
    return a * b
""",
        test="""from mathops import multiply


def test_multiply():
    assert multiply(3, 4) == 12
    assert multiply(5, 0) == 0
""",
    ),
    TaskSpec(
        task_id="t004",
        repo_dir="repo_004_comparison_operator",
        module="compare",
        bug_type="wrong_operator",
        description="修复 is_adult() 的边界比较",
        buggy="""# 修复 is_adult() 的边界比较
def is_adult(age):
    return age > 18
""",
        correct="""# 修复 is_adult() 的边界比较
def is_adult(age):
    return age >= 18
""",
        test="""from compare import is_adult


def test_is_adult():
    assert is_adult(18) is True
    assert is_adult(17) is False
    assert is_adult(25) is True
""",
    ),
    TaskSpec(
        task_id="t005",
        repo_dir="repo_005_swap_variables",
        module="swap",
        bug_type="wrong_variable",
        description="修复 ordered_pair() 的参数顺序",
        buggy="""# 修复 ordered_pair() 的参数顺序
def ordered_pair(a, b):
    if a <= b:
        return (a, b)
    return (a, b)
""",
        correct="""# 修复 ordered_pair() 的参数顺序
def ordered_pair(a, b):
    if a <= b:
        return (a, b)
    return (b, a)
""",
        test="""from swap import ordered_pair


def test_ordered_pair():
    assert ordered_pair(3, 1) == (1, 3)
    assert ordered_pair(1, 2) == (1, 2)
""",
    ),
    TaskSpec(
        task_id="t006",
        repo_dir="repo_006_missing_return",
        module="incr",
        bug_type="missing_return",
        description="修复 increment() 缺少 return",
        buggy="""# 修复 increment() 缺少 return
def increment(n):
    n + 1
""",
        correct="""# 修复 increment() 缺少 return
def increment(n):
    return n + 1
""",
        test="""from incr import increment


def test_increment():
    assert increment(5) == 6
    assert increment(-1) == 0
""",
    ),
    TaskSpec(
        task_id="t007",
        repo_dir="repo_007_index_off_by_one",
        module="access",
        bug_type="off_by_one",
        description="修复 second() 的索引错误",
        buggy="""# 修复 second() 的索引错误
def second(items):
    return items[2]
""",
        correct="""# 修复 second() 的索引错误
def second(items):
    return items[1]
""",
        test="""from access import second


def test_second():
    assert second([10, 20, 30]) == 20
""",
    ),
    TaskSpec(
        task_id="t008",
        repo_dir="repo_008_string_case",
        module="textcase",
        bug_type="string_case",
        description="修复 shout() 的大小写方向",
        buggy="""# 修复 shout() 的大小写方向
def shout(text):
    return text.lower()
""",
        correct="""# 修复 shout() 的大小写方向
def shout(text):
    return text.upper()
""",
        test="""from textcase import shout


def test_shout():
    assert shout("Hello") == "HELLO"
    assert shout("world") == "WORLD"
""",
    ),
    TaskSpec(
        task_id="t009",
        repo_dir="repo_009_division",
        module="divide",
        bug_type="division_zero",
        description="修复 safe_divide() 的分母错误",
        buggy="""# 修复 safe_divide() 的分母错误
def safe_divide(a, b):
    if a == 0:
        return 0
    return b / a
""",
        correct="""# 修复 safe_divide() 的分母错误
def safe_divide(a, b):
    if b == 0:
        return 0
    return a / b
""",
        test="""from divide import safe_divide


def test_safe_divide():
    assert safe_divide(10, 2) == 5.0
    assert safe_divide(10, 0) == 0
    assert safe_divide(7, 2) == 3.5
""",
    ),
    TaskSpec(
        task_id="t010",
        repo_dir="repo_010_rounding",
        module="rounding",
        bug_type="rounding",
        description="修复 round_up() 的取整方向",
        buggy="""# 修复 round_up() 的取整方向
import math


def round_up(n):
    return math.floor(n)
""",
        correct="""# 修复 round_up() 的取整方向
import math


def round_up(n):
    return math.ceil(n)
""",
        test="""from rounding import round_up


def test_round_up():
    assert round_up(2.3) == 3
    assert round_up(4.0) == 4
""",
    ),
    TaskSpec(
        task_id="t011",
        repo_dir="repo_011_dict_default",
        module="chars",
        bug_type="dict_key",
        description="修复 count_chars() 的字典默认值",
        buggy="""# 修复 count_chars() 的字典默认值
def count_chars(text):
    counts = {}
    for ch in text:
        counts[ch] = counts.get(ch, 1) + 1
    return counts
""",
        correct="""# 修复 count_chars() 的字典默认值
def count_chars(text):
    counts = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    return counts
""",
        test="""from chars import count_chars


def test_count_chars():
    assert count_chars("aab") == {"a": 2, "b": 1}
    assert count_chars("") == {}
""",
    ),
    TaskSpec(
        task_id="t012",
        repo_dir="repo_012_list_mutation",
        module="collect",
        bug_type="list_mutation",
        description="修复 collect() 的重复追加",
        buggy="""# 修复 collect() 的重复追加
def collect(items):
    result = []
    for item in items:
        result.append(item)
    return result
""",
        correct="""# 修复 collect() 的重复追加
def collect(items):
    result = []
    for item in items:
        if item not in result:
            result.append(item)
    return result
""",
        test="""from collect import collect


def test_collect():
    assert collect([1, 2, 1, 3]) == [1, 2, 3]
""",
    ),
    TaskSpec(
        task_id="t013",
        repo_dir="repo_013_recursion_base",
        module="countdown",
        bug_type="recursion_base",
        description="修复 countdown() 的递归递减",
        buggy="""# 修复 countdown() 的递归递减
def countdown(n):
    if n <= 0:
        return []
    return [n] + countdown(n - 2)
""",
        correct="""# 修复 countdown() 的递归递减
def countdown(n):
    if n <= 0:
        return []
    return [n] + countdown(n - 1)
""",
        test="""from countdown import countdown


def test_countdown():
    assert countdown(5) == [5, 4, 3, 2, 1]
""",
    ),
    TaskSpec(
        task_id="t014",
        repo_dir="repo_014_boolean_logic",
        module="logic",
        bug_type="boolean_logic",
        description="修复 both() 的逻辑运算",
        buggy="""# 修复 both() 的逻辑运算
def both(a, b):
    return a or b
""",
        correct="""# 修复 both() 的逻辑运算
def both(a, b):
    return a and b
""",
        test="""from logic import both


def test_both():
    assert both(True, True) is True
    assert both(True, False) is False
""",
    ),
    TaskSpec(
        task_id="t015",
        repo_dir="repo_015_type_conversion",
        module="convert",
        bug_type="type_conversion",
        description="修复 to_int() 的类型转换",
        buggy="""# 修复 to_int() 的类型转换
def to_int(s):
    return float(s)
""",
        correct="""# 修复 to_int() 的类型转换
def to_int(s):
    return int(s)
""",
        test="""from convert import to_int


def test_to_int():
    assert to_int("42") == 42
    assert isinstance(to_int("7"), int)
""",
    ),
    TaskSpec(
        task_id="t016",
        repo_dir="repo_016_sort_key",
        module="sorting",
        bug_type="sort_key",
        description="修复 sort_desc() 的排序方向",
        buggy="""# 修复 sort_desc() 的排序方向
def sort_desc(nums):
    return sorted(nums)
""",
        correct="""# 修复 sort_desc() 的排序方向
def sort_desc(nums):
    return sorted(nums, reverse=True)
""",
        test="""from sorting import sort_desc


def test_sort_desc():
    assert sort_desc([3, 1, 2]) == [3, 2, 1]
""",
    ),
    TaskSpec(
        task_id="t017",
        repo_dir="repo_017_slice_bounds",
        module="slicing",
        bug_type="slice_bounds",
        description="修复 first_three() 的切片边界",
        buggy="""# 修复 first_three() 的切片边界
def first_three(items):
    return items[:2]
""",
        correct="""# 修复 first_three() 的切片边界
def first_three(items):
    return items[:3]
""",
        test="""from slicing import first_three


def test_first_three():
    assert first_three([1, 2, 3, 4]) == [1, 2, 3]
    assert first_three([1, 2]) == [1, 2]
""",
    ),
    TaskSpec(
        task_id="t018",
        repo_dir="repo_018_max_min",
        module="extremum",
        bug_type="max_min",
        description="修复 largest() 使用了 min",
        buggy="""# 修复 largest() 使用了 min
def largest(nums):
    return min(nums)
""",
        correct="""# 修复 largest() 使用了 min
def largest(nums):
    return max(nums)
""",
        test="""from extremum import largest


def test_largest():
    assert largest([1, 5, 3]) == 5
""",
    ),
    TaskSpec(
        task_id="t019",
        repo_dir="repo_019_string_strip",
        module="cleaning",
        bug_type="string_strip",
        description="修复 clean() 只去除了右侧空白",
        buggy="""# 修复 clean() 只去除了右侧空白
def clean(text):
    return text.rstrip()
""",
        correct="""# 修复 clean() 只去除了右侧空白
def clean(text):
    return text.strip()
""",
        test="""from cleaning import clean


def test_clean():
    assert clean("  hi  ") == "hi"
""",
    ),
    TaskSpec(
        task_id="t020",
        repo_dir="repo_020_set_ops",
        module="sets",
        bug_type="set_ops",
        description="修复 common() 的交集运算",
        buggy="""# 修复 common() 的交集运算
def common(a, b):
    return a | b
""",
        correct="""# 修复 common() 的交集运算
def common(a, b):
    return a & b
""",
        test="""from sets import common


def test_common():
    assert common({1, 2}, {2, 3}) == {2}
""",
    ),
    TaskSpec(
        task_id="t021",
        repo_dir="repo_021_missing_branch",
        module="fizzbuzz",
        bug_type="missing_branch",
        description="修复 fizzbuzz() 缺少 15 的分支",
        buggy="""# 修复 fizzbuzz() 缺少 15 的分支
def fizzbuzz(n):
    if n % 3 == 0:
        return "fizz"
    if n % 5 == 0:
        return "buzz"
    return str(n)
""",
        correct="""# 修复 fizzbuzz() 缺少 15 的分支
def fizzbuzz(n):
    if n % 15 == 0:
        return "fizzbuzz"
    if n % 3 == 0:
        return "fizz"
    if n % 5 == 0:
        return "buzz"
    return str(n)
""",
        test="""from fizzbuzz import fizzbuzz


def test_fizzbuzz():
    assert fizzbuzz(15) == "fizzbuzz"
    assert fizzbuzz(9) == "fizz"
    assert fizzbuzz(10) == "buzz"
    assert fizzbuzz(7) == "7"
""",
    ),
    TaskSpec(
        task_id="t022",
        repo_dir="repo_022_fib_formula",
        module="fib",
        bug_type="wrong_formula",
        description="修复 fib() 的递推式",
        buggy="""# 修复 fib() 的递推式
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 1)
""",
        correct="""# 修复 fib() 的递推式
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)
""",
        test="""from fib import fib


def test_fib():
    assert fib(0) == 0
    assert fib(1) == 1
    assert fib(7) == 13
""",
    ),
    TaskSpec(
        task_id="t023",
        repo_dir="repo_023_palindrome_logic",
        module="palindrome",
        bug_type="wrong_formula",
        description="修复 is_palindrome() 的比较逻辑",
        buggy="""# 修复 is_palindrome() 的比较逻辑
def is_palindrome(s):
    return s[0] == s[-1]
""",
        correct="""# 修复 is_palindrome() 的比较逻辑
def is_palindrome(s):
    return s == s[::-1]
""",
        test="""from palindrome import is_palindrome


def test_is_palindrome():
    assert is_palindrome("abba") is True
    assert is_palindrome("abcda") is False
""",
    ),
    TaskSpec(
        task_id="t024",
        repo_dir="repo_024_gcd_return",
        module="gcd",
        bug_type="wrong_return",
        description="修复 gcd() 的返回值",
        buggy="""# 修复 gcd() 的返回值
def gcd(a, b):
    while b:
        a, b = b, a % b
    return b
""",
        correct="""# 修复 gcd() 的返回值
def gcd(a, b):
    while b:
        a, b = b, a % b
    return a
""",
        test="""from gcd import gcd


def test_gcd():
    assert gcd(12, 18) == 6
    assert gcd(7, 13) == 1
""",
    ),
    TaskSpec(
        task_id="t025",
        repo_dir="repo_025_lcm_formula",
        module="lcm",
        bug_type="wrong_formula",
        description="修复 lcm() 未除以最大公约数",
        buggy="""# 修复 lcm() 未除以最大公约数
def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def lcm(a, b):
    return a * b
""",
        correct="""# 修复 lcm() 未除以最大公约数
def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def lcm(a, b):
    return a * b // _gcd(a, b)
""",
        test="""from lcm import lcm


def test_lcm():
    assert lcm(4, 6) == 12
    assert lcm(3, 5) == 15
""",
    ),
    TaskSpec(
        task_id="t026",
        repo_dir="repo_026_prime_logic",
        module="primes",
        bug_type="boolean_logic",
        description="修复 is_prime() 的判断逻辑",
        buggy="""# 修复 is_prime() 的判断逻辑
def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n ** 0.5) + 1):
        if n % i == 0:
            return True
    return True
""",
        correct="""# 修复 is_prime() 的判断逻辑
def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n ** 0.5) + 1):
        if n % i == 0:
            return False
    return True
""",
        test="""from primes import is_prime


def test_is_prime():
    assert is_prime(7) is True
    assert is_prime(9) is False
    assert is_prime(2) is True
""",
    ),
    TaskSpec(
        task_id="t027",
        repo_dir="repo_027_factorial_init",
        module="factorial",
        bug_type="wrong_init",
        description="修复 factorial() 的初始值",
        buggy="""# 修复 factorial() 的初始值
def factorial(n):
    result = 0
    for i in range(2, n + 1):
        result *= i
    return result
""",
        correct="""# 修复 factorial() 的初始值
def factorial(n):
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result
""",
        test="""from factorial import factorial


def test_factorial():
    assert factorial(0) == 1
    assert factorial(5) == 120
""",
    ),
    TaskSpec(
        task_id="t028",
        repo_dir="repo_028_bsearch_bounds",
        module="bsearch",
        bug_type="wrong_branch",
        description="修复 bsearch() 的区间更新方向",
        buggy="""# 修复 bsearch() 的区间更新方向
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
""",
        correct="""# 修复 bsearch() 的区间更新方向
def bsearch(items, target):
    lo, hi = 0, len(items) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if items[mid] == target:
            return mid
        if items[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
""",
        test="""from bsearch import bsearch


def test_bsearch():
    assert bsearch([1, 3, 5, 7, 9], 7) == 3
    assert bsearch([1, 3, 5], 4) == -1
""",
    ),
    TaskSpec(
        task_id="t029",
        repo_dir="repo_029_bsort_return",
        module="bsort",
        bug_type="wrong_return",
        description="修复 bsort() 返回了原列表",
        buggy="""# 修复 bsort() 返回了原列表
def bsort(items):
    result = list(items)
    n = len(result)
    for i in range(n):
        for j in range(n - 1 - i):
            if result[j] > result[j + 1]:
                result[j], result[j + 1] = result[j + 1], result[j]
    return items
""",
        correct="""# 修复 bsort() 返回了原列表
def bsort(items):
    result = list(items)
    n = len(result)
    for i in range(n):
        for j in range(n - 1 - i):
            if result[j] > result[j + 1]:
                result[j], result[j + 1] = result[j + 1], result[j]
    return result
""",
        test="""from bsort import bsort


def test_bsort():
    assert bsort([3, 1, 2]) == [1, 2, 3]
    assert bsort([]) == []
""",
    ),
    TaskSpec(
        task_id="t030",
        repo_dir="repo_030_sum_total",
        module="total",
        bug_type="wrong_operator",
        description="修复 total() 未累加",
        buggy="""# 修复 total() 未累加
def total(nums):
    acc = 0
    for num in nums:
        acc = num
    return acc
""",
        correct="""# 修复 total() 未累加
def total(nums):
    acc = 0
    for num in nums:
        acc += num
    return acc
""",
        test="""from total import total


def test_total():
    assert total([1, 2, 3]) == 6
    assert total([]) == 0
""",
    ),
]


def task_json(spec: TaskSpec) -> dict[str, Any]:
    """把 TaskSpec 渲染为 §11.1 规定的单行 Task JSON 对象。

    Args:
        spec: 内嵌源码三元组所在的条目。

    Returns:
        键序固定为 task_id / repo / test_command / description / bug_type /
        expected_files 的 dict；键序即 tasks.jsonl 里的字段顺序，固定下来
        是为了让两次生成之间逐字节一致（确定性要求的一部分）。

    Side Effects:
        无——纯函数，只做字段映射。
    """
    return {
        "task_id": spec.task_id,
        "repo": spec.repo_relpath,
        "test_command": "python -m pytest -q .",
        "description": spec.description,
        "bug_type": spec.bug_type,
        "expected_files": [spec.module_file],
    }


def write_all(tasks: Sequence[TaskSpec], base_dir: Path) -> Path:
    """把 30 个仓库快照与 tasks.jsonl 确定性写入磁盘，返回 repos 根目录。

    Args:
        tasks: 全部任务定义（即 TASKS 常量）。
        base_dir: eval/benchmarks/ 目录；repos/ 与 tasks.jsonl 都落在它下面。

    Returns:
        repos 根目录路径（base_dir / "repos"），供 --verify 阶段复用，
        避免校验与生成对磁盘布局的理解出现两份事实。

    Side Effects:
        逐个创建/覆盖 repos/<目录名>/<模块>.py（buggy 版）与
        test_<模块>.py；覆盖写即幂等——目录已存在且内容一致时重写结果
        逐字节相同，绝不引入随机性或时间戳。correct 版不落盘。

    Example:
        >>> _ = write_all(TASKS, BASE_DIR)   # doctest: +SKIP
    """
    repos_root = base_dir / "repos"
    # 每条任务写一个独立目录；固定 30 条、每条两个文件，无并发必要。
    for spec in tasks:
        repo_dir = repos_root / spec.repo_dir
        # 幂等：目录已存在则直接复用，内容靠下面的覆盖写保证一致。
        repo_dir.mkdir(parents=True, exist_ok=True)
        (repo_dir / spec.module_file).write_text(spec.buggy, encoding="utf-8")
        (repo_dir / spec.test_file).write_text(spec.test, encoding="utf-8")

    # tasks.jsonl：每行一个 Task JSON（§11.1），ensure_ascii=False 保留中文可读性。
    lines = [json.dumps(task_json(spec), ensure_ascii=False) for spec in tasks]
    (base_dir / "tasks.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已生成 {len(tasks)} 个仓库 -> {repos_root}")
    print(f"已写入任务清单 {base_dir / 'tasks.jsonl'}（{len(lines)} 行）")
    return repos_root


def run_pytest(repo: Path) -> tuple[int, str]:
    """在指定仓库目录里运行统一测试命令 python -m pytest -q .。

    Args:
        repo: 仓库根目录（如 .../repos/repo_001_add_off_by_one），
            同时作为子进程 cwd——这保证 pytest 以「仓库视角」收集测试，
            与 Agent 评估时的执行方式完全一致。

    Returns:
        (退出码, 合并输出) 二元组：退出码 != 0 即测试未通过；输出为
        stdout + stderr 拼接后的全文，供断言失败判定扫描。
        超时时返回 (124, 超时说明文本)。

    Side Effects:
        子进程环境注入 PYTHONIOENCODING=utf-8（Windows 控制台编码差异兜底）
        与 PYTHONDONTWRITEBYTECODE=1（不在基准仓库里留 __pycache__ 垃圾）。
    """
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        proc = subprocess.run(
            TEST_COMMAND,
            cwd=str(repo),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=PYTEST_TIMEOUT_SECONDS,
            check=False,  # 测试失败是校验的预期输入，绝不能让非零退出码炸掉本进程
        )
    except subprocess.TimeoutExpired:
        # 吞掉超时并转成 (124, 说明文本)：对校验而言超时等价于「不可判定的失败」，
        # 由调用方按退出码 != 0 处理即可，不值得让一个仓库的超时中断整批校验。
        return 124, f"[TIMEOUT] pytest 超过 {PYTEST_TIMEOUT_SECONDS} 秒未结束"
    return proc.returncode, proc.stdout + "\n" + proc.stderr


def verify_task(spec: TaskSpec, repos_root: Path) -> list[str]:
    """对单个仓库执行三阶段双向校验，返回问题列表（空列表 = 校验通过）。

    三阶段分别是：
        1. buggy 版必须「恰好失败」，且失败原因是断言失败（非 import/语法错误）；
        2. 临时替换为 correct 版必须「恰好通过」——替换在 try 里、还原在
           finally 里，保证任何异常路径都不把仓库留在 correct 状态；
        3. 还原后复核——buggy 版应当依旧失败，用于兜底确认还原真的发生了。

    Args:
        spec: 任务定义（correct 版源码取自它，不落盘）。
        repos_root: repos/ 根目录。

    Returns:
        问题描述列表；空列表表示该仓库双向校验通过。

    Side Effects:
        会临时覆盖并还原 repos/<目录>/<模块>.py；正常路径下还原后磁盘
        内容与生成阶段逐字节一致。
    """
    problems: list[str] = []
    repo = repos_root / spec.repo_dir
    module_path = repo / spec.module_file

    # ── 阶段 1：buggy 版必须以纯断言失败收场 ──
    code, output = run_pytest(repo)
    if code == 0:
        # 测试通过说明 bug 没有被测试覆盖到，基准直接失效。
        problems.append("buggy 版测试意外通过（bug 未被测试覆盖）")
    if "failed" not in output:
        # 没有 FAILED 用例通常意味着收集异常或空测试，而非断言失败。
        problems.append("buggy 版没有任何 FAILED 用例（疑似收集异常或空测试）")
    if "AssertionError" not in output:
        # pytest 对纯断言失败的 traceback 末行必含 "AssertionError"；
        # 缺了它就说明失败来自 import/语法/收集等非断言原因。
        problems.append("失败不是断言失败（疑似 import/语法/收集错误）")
    for token in BAD_TOKENS:
        # 逐个扫描坏信号，命中即记问题，方便定位到底是哪类污染。
        if token in output:
            problems.append(f"失败输出含 {token}（要求纯断言失败）")

    # ── 阶段 2：临时替换 correct 版必须通过；finally 保证还原 ──
    # 从磁盘读回 buggy 原文（而非直接用 spec.buggy）来还原：保证即使磁盘上
    # 的内容与常量有出入，也能精确恢复校验开始前的状态。
    original = module_path.read_text(encoding="utf-8")
    try:
        module_path.write_text(spec.correct, encoding="utf-8")
        code_ok, output_ok = run_pytest(repo)
        if code_ok != 0:
            # correct 版都过不了，说明测试本身或 correct 版写错了，基准失效。
            problems.append(f"correct 版测试未通过（测试或 correct 版有误）：{output_ok[-200:]}")
    finally:
        # 还原是硬约束：即使跑测试超时/抛异常，也绝不能把仓库留在 correct 状态，
        # 否则后续 Agent 评估会拿到「已修好」的仓库，整个基准失去意义。
        module_path.write_text(original, encoding="utf-8")

    # ── 阶段 3：复核还原结果——buggy 版应当依旧失败 ──
    code_final, _ = run_pytest(repo)
    if code_final == 0:
        problems.append("还原失败：仓库被留在 correct 状态（基准已损坏，须重建）")

    return problems


def verify_all(tasks: Sequence[TaskSpec], repos_root: Path) -> int:
    """对全部仓库跑双向校验，逐条打印结果，返回未通过的仓库数。

    Args:
        tasks: 全部任务定义。
        repos_root: repos/ 根目录。

    Returns:
        校验未通过的仓库数；0 即 30/30 双向校验全过，main() 据此决定退出码。

    Side Effects:
        打印每条任务的 PASS/FAIL 与问题明细；结束时清理校验过程在
        各仓库留下的 .pytest_cache 缓存目录（基准快照要求仓库只含
        模块与测试两个文件）。
    """
    failed_tasks = 0
    # 串行遍历固定 30 条：每条内部的「替换→跑→还原」必须独占仓库状态，
    # 并行只会让还原逻辑互相踩踏，这里刻意不做并发。
    for spec in tasks:
        problems = verify_task(spec, repos_root)
        if problems:
            failed_tasks += 1
            print(f"[{spec.task_id}] {spec.repo_dir}: FAIL")
            for problem in problems:  # 逐条列出问题，方便定位需要重建哪一段
                print(f"    - {problem}")
        else:
            # PASS 行故意保持短：逐行打印 30 条时避免换行干扰对账。
            print(f"[{spec.task_id}] {spec.repo_dir}: PASS (buggy断言失败/correct通过/已还原)")
    print(f"双向校验完成：{len(tasks) - failed_tasks}/{len(tasks)} 通过")

    # pytest 运行时会在每个仓库根留 .pytest_cache；清理以保证快照纯净，
    # ignore_errors=True：缓存目录本就是可丢弃物，删不掉也不影响校验结论。
    for cache in repos_root.glob("*/.pytest_cache"):
        shutil.rmtree(cache, ignore_errors=True)
    return failed_tasks


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：默认只生成；--verify 追加 30/30 双向校验。

    Args:
        argv: 命令行参数；None 时读 sys.argv（argparse 默认行为）。

    Returns:
        进程退出码：生成失败或校验有问题返回 1，否则 0——CI 可直接消费。

    Side Effects:
        在 eval/benchmarks/ 下写 repos/ 目录树与 tasks.jsonl；
        --verify 时额外执行「替换-还原」双向校验（还原有 finally 保证）。

    Example:
        >>> main(["--verify"])   # doctest: +SKIP
        0
    """
    parser = argparse.ArgumentParser(
        description="确定性生成 CodeFix Agent 评估基准（30 个仓库 + tasks.jsonl）",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="生成后执行 30/30 双向校验（buggy 必败=断言 / correct 必过 / 必还原）",
    )
    args = parser.parse_args(argv)

    # 生成与校验分离：先落盘快照，再（可选）对落盘结果做双向校验。
    repos_root = write_all(TASKS, BASE_DIR)
    if not args.verify:
        return 0
    failed = verify_all(TASKS, repos_root)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
