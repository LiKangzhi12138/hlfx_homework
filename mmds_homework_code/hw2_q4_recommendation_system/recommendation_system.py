# 作业二第 4 题：用户-用户和物品-物品协同过滤
# 输入：user-shows.txt 和 shows.txt
# 输出：Alex 的 top 5 推荐，以及前 100 个候选节目的完整分数排序

from pathlib import Path
import csv
import sys

import numpy as np


ALEX_INDEX = 499
CANDIDATE_COUNT = 100


def find_data_files():
    homework_root = Path(__file__).resolve().parents[2]
    usual_dir = (
        homework_root
        / "hw2-bundle"
        / "hw2-bundle"
        / "q4"
        / "data"
    )
    matrix_path = usual_dir / "user-shows.txt"
    shows_path = usual_dir / "shows.txt"
    if matrix_path.is_file() and shows_path.is_file():
        return matrix_path, shows_path

    bundle_root = homework_root / "hw2-bundle"
    matrix_matches = sorted(bundle_root.rglob("user-shows.txt"))
    shows_matches = sorted(bundle_root.rglob("shows.txt"))
    if matrix_matches and shows_matches:
        return matrix_matches[0], shows_matches[0]
    raise FileNotFoundError(
        "没有同时找到 user-shows.txt 和 shows.txt。\n"
        f"预期它们位于：{usual_dir}"
    )


def load_show_names(path):
    show_names = []
    with path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.reader(file):
            if row:
                show_names.append(row[0])
    return show_names


def inverse_sqrt(degrees):
    """degree 为 0 时 inverse sqrt 按题意设成 0。"""
    result = np.zeros_like(degrees, dtype=np.float64)
    nonzero = degrees > 0
    result[nonzero] = 1.0 / np.sqrt(degrees[nonzero])
    return result


def rank_first_100(scores):
    """先按分数降序，再按节目索引升序。"""
    return sorted(
        range(CANDIDATE_COUNT),
        key=lambda index: (-float(scores[index]), index),
    )


def calculate_user_user_scores(watch_matrix, user_degree_inv_sqrt):
    # SU = P^(-1/2) R R^T P^(-1/2)。
    # 这里只需要 Alex 这一行，所以不生成 9985×9985 的完整 SU。
    normalized_users = watch_matrix * user_degree_inv_sqrt[:, None]
    alex_similarity = normalized_users[ALEX_INDEX] @ normalized_users.T
    scores = alex_similarity @ watch_matrix
    return scores


def calculate_item_item_scores(watch_matrix, item_degree_inv_sqrt):
    # SI = Q^(-1/2) R^T R Q^(-1/2)。
    # R 的每一列乘 Q^(-1/2)，就等价于 R Q^(-1/2)。
    normalized_items = watch_matrix * item_degree_inv_sqrt[None, :]
    item_similarity = normalized_items.T @ normalized_items

    # Gamma_item = R SI。这里只算 Alex 对应的一行。
    scores = watch_matrix[ALEX_INDEX] @ item_similarity
    return scores


def print_top5(title, ranking, scores, show_names):
    print(f"\n{title}")
    lines = []
    for rank, show_index in enumerate(ranking[:5], start=1):
        line = (
            f"{rank}. {show_names[show_index]} "
            f"(index={show_index}, score={scores[show_index]:.8f})"
        )
        print(line)
        lines.append(line)
    return lines


def main():
    try:
        matrix_path, shows_path = find_data_files()
    except FileNotFoundError as exc:
        print(f"数据文件查找失败：\n{exc}")
        return 1

    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir / "output"
    report_dir = script_dir / "report_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    print(f"正在读取用户-节目矩阵：{matrix_path}")
    watch_matrix = np.loadtxt(matrix_path, dtype=np.float64)
    show_names = load_show_names(shows_path)
    print(f"矩阵形状：{watch_matrix.shape}")
    print(f"节目名称数量：{len(show_names)}")

    if watch_matrix.ndim != 2:
        print("user-shows.txt 读取后不是二维矩阵，请检查数据格式。")
        return 1
    if ALEX_INDEX >= watch_matrix.shape[0]:
        print(f"矩阵用户数不足，找不到索引为 {ALEX_INDEX} 的 Alex。")
        return 1
    if watch_matrix.shape[1] != len(show_names):
        print(
            "节目名称数量与矩阵列数不同："
            f"{len(show_names)} != {watch_matrix.shape[1]}"
        )
        return 1
    if watch_matrix.shape[1] < CANDIDATE_COUNT:
        print("矩阵节目数不足 100，无法完成前 100 个节目的推荐。")
        return 1

    zero_count = int(np.count_nonzero(watch_matrix[ALEX_INDEX, :100] == 0))
    print(f"Alex 前 100 个条目中为 0 的数量：{zero_count}/100")

    user_degrees = watch_matrix.sum(axis=1)
    item_degrees = watch_matrix.sum(axis=0)

    # 这里没有真的生成很大的对角矩阵 P、Q，而是用 degree 向量做等价计算。
    user_degree_inv_sqrt = inverse_sqrt(user_degrees)
    item_degree_inv_sqrt = inverse_sqrt(item_degrees)

    print("正在计算 user-user collaborative filtering 分数……")
    user_scores = calculate_user_user_scores(
        watch_matrix, user_degree_inv_sqrt
    )
    print("正在计算 item-item collaborative filtering 分数……")
    item_scores = calculate_item_item_scores(
        watch_matrix, item_degree_inv_sqrt
    )

    user_ranking = rank_first_100(user_scores)
    item_ranking = rank_first_100(item_scores)
    user_lines = print_top5(
        "user-user 给 Alex 的 top 5 推荐：",
        user_ranking,
        user_scores,
        show_names,
    )
    item_lines = print_top5(
        "item-item 给 Alex 的 top 5 推荐：",
        item_ranking,
        item_scores,
        show_names,
    )

    highest_user_score = float(user_scores[user_ranking[0]])
    highest_item_score = float(item_scores[item_ranking[0]])
    print(
        f"\nuser-user 最高分：{highest_user_score:.8f}，"
        f"是否大于 900：{highest_user_score > 900}"
    )
    print(
        f"item-item 最高分：{highest_item_score:.8f}，"
        f"是否大于 31：{highest_item_score > 31}"
    )

    report_path = report_dir / "alex_recommendations.txt"
    with report_path.open("w", encoding="utf-8", newline="\n") as file:
        file.write("user-user 给 Alex 的 top 5 推荐\n")
        file.write("\n".join(user_lines))
        file.write("\n\nitem-item 给 Alex 的 top 5 推荐\n")
        file.write("\n".join(item_lines))
        file.write("\n")

    scores_path = output_dir / "alex_top100_scores.csv"
    with scores_path.open("w", encoding="utf-8-sig", newline="") as file:
        fieldnames = ["method", "rank", "show_index", "show_name", "score"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for method, ranking, scores in [
            ("user-user", user_ranking, user_scores),
            ("item-item", item_ranking, item_scores),
        ]:
            for rank, show_index in enumerate(ranking, start=1):
                writer.writerow(
                    {
                        "method": method,
                        "rank": rank,
                        "show_index": show_index,
                        "show_name": show_names[show_index],
                        "score": f"{scores[show_index]:.10f}",
                    }
                )

    print(f"\n推荐结果已保存到：{report_path}")
    print(f"前 100 个候选分数已保存到：{scores_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
