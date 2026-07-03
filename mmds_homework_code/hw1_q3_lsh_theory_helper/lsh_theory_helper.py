# 作业一第 3 题辅助代码
# 这个文件主要是用来辅助检查理论题中的数值关系，不替代理论证明。
# 输入：可以通过命令行给出 n 和 m；输出：概率计算与循环排列反例

from pathlib import Path
import argparse
import math
import sys


def approx_k(n, m):
    """用 (1-k/n)^m 约等于 exp(-mk/n)，得到 k 约等于 10n/m。"""
    if n <= 0 or m <= 0:
        raise ValueError("n 和 m 必须是正数")
    return min(n, math.ceil(10 * n / m))


def dont_know_bound(n, m, k):
    """计算题目中的 ((n-k)/n)^m。"""
    if n <= 0 or m <= 0:
        raise ValueError("n 和 m 必须是正数")
    if not 0 <= k <= n:
        raise ValueError("k 应满足 0 <= k <= n")
    return ((n - k) / n) ** m


def first_in_cyclic_order(item_set, universe_size, start):
    """从 start 开始按循环顺序扫描，返回集合里最先遇到的元素。"""
    for step in range(universe_size):
        item = (start + step) % universe_size
        if item in item_set:
            return item
    return None


def cyclic_minhash_probability(set_1, set_2, universe_size):
    """枚举所有循环排列，计算两列 minhash 相同的比例。"""
    same_count = 0
    details = []
    for start in range(universe_size):
        min_1 = first_in_cyclic_order(set_1, universe_size, start)
        min_2 = first_in_cyclic_order(set_2, universe_size, start)
        is_same = min_1 == min_2
        same_count += int(is_same)
        details.append((start, min_1, min_2, is_same))
    return same_count / universe_size, details


def parse_args():
    parser = argparse.ArgumentParser(
        description="辅助检查 HW1 第 3 题中的概率关系"
    )
    parser.add_argument("--n", type=int, default=10000, help="全集大小")
    parser.add_argument("--m", type=int, default=100, help="独立试验次数")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        k = approx_k(args.n, args.m)
        bound = dont_know_bound(args.n, args.m, k)
    except ValueError as exc:
        print(f"参数错误：{exc}")
        return 1

    target = math.exp(-10)
    set_1 = {0, 1}
    set_2 = {1, 2}
    universe_size = 4
    jaccard = len(set_1 & set_2) / len(set_1 | set_2)
    cyclic_probability, details = cyclic_minhash_probability(
        set_1, set_2, universe_size
    )

    lines = [
        "HW1 第 3 题辅助计算",
        "",
        "3(b) 数值关系",
        f"n = {args.n}, m = {args.m}",
        f"由 exp(-mk/n) <= exp(-10) 得到 k ≈ 10n/m，取整后 k = {k}",
        f"代回 ((n-k)/n)^m = {bound:.12e}",
        f"目标 exp(-10) = {target:.12e}",
        f"是否不超过目标：{bound <= target}",
        "",
        "3(c) 只使用循环排列的反例",
        f"全集 U = {set(range(universe_size))}",
        f"S1 = {set_1}",
        f"S2 = {set_2}",
        f"Jaccard(S1, S2) = {jaccard:.6f}",
        f"循环排列下 minhash 相同概率 = {cyclic_probability:.6f}",
        "各循环起点的结果：",
    ]
    for start, min_1, min_2, is_same in details:
        lines.append(
            f"起点 {start}: h(S1)={min_1}, h(S2)={min_2}, 相同={is_same}"
        )
    lines.extend(
        [
            "",
            "两个概率不相等，说明只取循环排列不能保证标准 minhash 性质。",
            "这里的程序只是辅助枚举，报告中仍需要写理论解释。",
        ]
    )

    text = "\n".join(lines)
    print(text)

    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir / "output"
    report_dir = script_dir / "report_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    result_path = report_dir / "lsh_theory_helper_results.txt"
    result_path.write_text(text + "\n", encoding="utf-8")
    print(f"\n结果已保存到：{result_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
