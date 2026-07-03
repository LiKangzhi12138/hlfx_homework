# 作业一第 2 题：使用 Apriori 找频繁项集和关联规则
# 输入：browsing.txt，每行是一个浏览 session
# 输出：频繁 pair/triple 的规则 CSV，以及报告用 top 5 结果

from collections import Counter
from itertools import combinations
from pathlib import Path
import csv
import sys


MIN_SUPPORT = 100


def find_data_file():
    homework_root = Path(__file__).resolve().parents[2]
    usual_path = (
        homework_root
        / "hw1-bundle"
        / "hw1-bundle"
        / "q2"
        / "data"
        / "browsing.txt"
    )
    if usual_path.is_file():
        return usual_path

    matches = sorted((homework_root / "hw1-bundle").rglob("browsing.txt"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        "没有找到 browsing.txt。\n"
        f"预期它位于：{usual_path}"
    )


def load_baskets(data_path):
    baskets = []
    with data_path.open("r", encoding="utf-8") as file:
        for line in file:
            # 每个 basket 先去重再排序，后面组合时不会重复计数。
            items = sorted(set(line.split()))
            if items:
                baskets.append(items)
    return baskets


def count_frequent_items(baskets, min_support):
    item_count = Counter()
    for basket in baskets:
        item_count.update(basket)
    frequent_items = {
        item: count for item, count in item_count.items() if count >= min_support
    }
    return item_count, frequent_items


def count_frequent_pairs(baskets, frequent_item_set, min_support):
    pair_count = Counter()
    for basket in baskets:
        kept_items = [item for item in basket if item in frequent_item_set]
        pair_count.update(combinations(kept_items, 2))
    return {
        pair: count for pair, count in pair_count.items() if count >= min_support
    }


def count_frequent_triples(
    baskets, frequent_item_set, frequent_pair_set, min_support
):
    triple_count = Counter()
    for basket in baskets:
        kept_items = [item for item in basket if item in frequent_item_set]
        for triple in combinations(kept_items, 3):
            # Apriori 剪枝：三元组的 3 个二元子集都必须频繁。
            if all(pair in frequent_pair_set for pair in combinations(triple, 2)):
                triple_count[triple] += 1
    return {
        triple: count
        for triple, count in triple_count.items()
        if count >= min_support
    }


def make_pair_rules(frequent_pairs, item_count):
    rules = []
    for (item_a, item_b), support in frequent_pairs.items():
        rules.append(
            {
                "left": item_a,
                "right": item_b,
                "support": support,
                "left_support": item_count[item_a],
                "confidence": support / item_count[item_a],
            }
        )
        rules.append(
            {
                "left": item_b,
                "right": item_a,
                "support": support,
                "left_support": item_count[item_b],
                "confidence": support / item_count[item_b],
            }
        )
    return sorted(
        rules,
        key=lambda rule: (-rule["confidence"], rule["left"], rule["right"]),
    )


def make_triple_rules(frequent_triples, frequent_pairs):
    rules = []
    for triple, support in frequent_triples.items():
        for right in triple:
            left = tuple(item for item in triple if item != right)
            left_support = frequent_pairs[left]
            rules.append(
                {
                    "left_1": left[0],
                    "left_2": left[1],
                    "right": right,
                    "support": support,
                    "left_support": left_support,
                    "confidence": support / left_support,
                }
            )
    return sorted(
        rules,
        key=lambda rule: (
            -rule["confidence"],
            rule["left_1"],
            rule["left_2"],
            rule["right"],
        ),
    )


def save_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def pair_rule_text(rule):
    return (
        f"{rule['left']} => {rule['right']}, "
        f"confidence = {rule['confidence']:.8f}"
    )


def triple_rule_text(rule):
    return (
        f"({rule['left_1']}, {rule['left_2']}) => {rule['right']}, "
        f"confidence = {rule['confidence']:.8f}"
    )


def main():
    try:
        data_path = find_data_file()
    except FileNotFoundError as exc:
        print(f"数据文件查找失败：\n{exc}")
        return 1

    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir / "output"
    report_dir = script_dir / "report_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    print(f"读取浏览记录：{data_path}")
    baskets = load_baskets(data_path)
    print(f"共读取 {len(baskets)} 个 basket。")

    item_count, frequent_items = count_frequent_items(baskets, MIN_SUPPORT)
    frequent_item_set = set(frequent_items)
    print(f"L1 频繁 1 项集数量：{len(frequent_items)}（正确结果应为 647）")

    print("正在统计频繁 2 项集……")
    frequent_pairs = count_frequent_pairs(
        baskets, frequent_item_set, MIN_SUPPORT
    )
    print(f"频繁 2 项集数量：{len(frequent_pairs)}")

    print("正在用 Apriori 剪枝统计频繁 3 项集……")
    frequent_triples = count_frequent_triples(
        baskets, frequent_item_set, set(frequent_pairs), MIN_SUPPORT
    )
    print(f"频繁 3 项集数量：{len(frequent_triples)}")

    pair_rules = make_pair_rules(frequent_pairs, item_count)
    triple_rules = make_triple_rules(frequent_triples, frequent_pairs)

    print("\n2(d) confidence 最高的 5 条规则：")
    for rule in pair_rules[:5]:
        print(pair_rule_text(rule))

    print("\n2(e) confidence 最高的 5 条规则：")
    for rule in triple_rules[:5]:
        print(triple_rule_text(rule))

    pair_path = output_dir / "pair_rules.csv"
    triple_path = output_dir / "triple_rules.csv"
    save_csv(
        pair_path,
        pair_rules,
        ["left", "right", "support", "left_support", "confidence"],
    )
    save_csv(
        triple_path,
        triple_rules,
        [
            "left_1",
            "left_2",
            "right",
            "support",
            "left_support",
            "confidence",
        ],
    )

    top5_path = report_dir / "top5_rules.txt"
    with top5_path.open("w", encoding="utf-8", newline="\n") as file:
        file.write("2(d) 频繁商品对关联规则 top 5\n")
        for rule in pair_rules[:5]:
            file.write(pair_rule_text(rule) + "\n")
        file.write("\n2(e) 频繁商品三元组关联规则 top 5\n")
        for rule in triple_rules[:5]:
            file.write(triple_rule_text(rule) + "\n")

    print(f"\n完整 pair 规则已保存到：{pair_path}")
    print(f"完整 triple 规则已保存到：{triple_path}")
    print(f"报告用 top 5 已保存到：{top5_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
