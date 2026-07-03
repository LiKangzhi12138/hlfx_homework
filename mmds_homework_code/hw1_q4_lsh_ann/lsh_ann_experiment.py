# 作业一第 4 题：在 400 维图像 patch 上比较 LSH 和线性搜索
# 输入：patches.csv，以及题目给出的 lsh.py
# 输出：搜索时间、error 曲线、近邻图和关键数值 CSV

from pathlib import Path
import csv
import sys
import time

import numpy as np


QUERY_INDICES = list(range(99, 1000, 100))
L_VALUES = [10, 12, 14, 16, 18, 20]
K_VALUES = [16, 18, 20, 22, 24]
BASE_K = 24
BASE_L = 10
RANDOM_SEED = 2026


def find_data_file():
    homework_root = Path(__file__).resolve().parents[2]
    usual_path = (
        homework_root
        / "hw1-bundle"
        / "hw1-bundle"
        / "q4"
        / "data"
        / "patches.csv"
    )
    if usual_path.is_file():
        return usual_path

    matches = sorted((homework_root / "hw1-bundle").rglob("patches.csv"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        "没有找到 patches.csv。\n"
        f"预期它位于：{usual_path}"
    )


def import_starter_lsh(data_path):
    """从数据所在的 q4 目录导入 starter code。"""
    starter_dir = data_path.parent.parent
    starter_path = starter_dir / "lsh.py"
    if not starter_path.is_file():
        raise FileNotFoundError(
            "找到 patches.csv，但同级 q4 目录中没有 lsh.py。\n"
            f"预期它位于：{starter_path}"
        )
    sys.path.insert(0, str(starter_dir))
    import lsh

    return lsh, starter_path


def setup_lsh_with_retry(lsh, patches, query_indices):
    """基准参数至少要给每个查询找到 3 个候选，否则换随机种子重建。"""
    for attempt in range(6):
        seed = RANDOM_SEED + attempt
        print(f"正在建立 LSH（第 {attempt + 1} 次，随机种子 {seed}）……")
        np.random.seed(seed)
        functions, hashed_data = lsh.lsh_setup(
            patches, k=max(K_VALUES), L=max(L_VALUES)
        )

        baseline_hash = hashed_data[:, :BASE_L]
        baseline_functions = functions[:BASE_L]
        candidate_counts = []
        for query_index in query_indices:
            query_hash = lsh.hash_vector(
                baseline_functions, patches[query_index]
            )
            count = len(
                lsh.get_candidates(
                    baseline_hash, query_hash, query_index
                )
            )
            candidate_counts.append(count)

        print(
            "基准参数下各查询的候选数量："
            + ", ".join(map(str, candidate_counts))
        )
        if min(candidate_counts) >= 3:
            return functions, hashed_data, seed

    raise RuntimeError(
        "连续 6 次建立 LSH 后仍有查询不足 3 个候选。"
        "可以换一个随机种子后再运行。"
    )


def make_prefix_functions(lsh, functions, k):
    """使用同一组随机哈希的前 k 位，使不同 k 的比较更公平。"""
    return [
        lsh.create_function(f.dimensions[:k], f.thresholds[:k])
        for f in functions
    ]


def run_lsh_queries(
    lsh, patches, hashed_data, functions, query_indices, num_neighbors
):
    return [
        lsh.lsh_search(
            patches,
            hashed_data,
            functions,
            query_index,
            num_neighbors,
        )
        for query_index in query_indices
    ]


def save_curve_plot(x_values, errors, xlabel, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x_values, errors, marker="o", linewidth=1.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("平均 error")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.set_xticks(x_values)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_neighbor_figure(
    patches, query_index, linear_neighbors, lsh_neighbors, path, lsh_module
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(3, 10, figsize=(17, 5.8))
    for ax in axes.ravel():
        ax.axis("off")

    axes[0, 0].imshow(patches[query_index].reshape(20, 20), cmap="gray")
    axes[0, 0].set_title(f"查询图像\n第 {query_index + 1} 行")

    for rank, row_index in enumerate(linear_neighbors):
        distance = lsh_module.l1(patches[row_index], patches[query_index])
        axes[1, rank].imshow(patches[row_index].reshape(20, 20), cmap="gray")
        axes[1, rank].set_title(
            f"第 {rank + 1} 名\n行 {row_index + 1}, d={distance:.0f}",
            fontsize=9,
        )

    for rank, row_index in enumerate(lsh_neighbors):
        distance = lsh_module.l1(patches[row_index], patches[query_index])
        axes[2, rank].imshow(patches[row_index].reshape(20, 20), cmap="gray")
        axes[2, rank].set_title(
            f"第 {rank + 1} 名\n行 {row_index + 1}, d={distance:.0f}",
            fontsize=9,
        )

    fig.text(0.008, 0.76, "原始图像", rotation=90, va="center", fontsize=11)
    fig.text(0.008, 0.44, "Linear top 10", rotation=90, va="center", fontsize=11)
    fig.text(0.008, 0.13, "LSH top 10", rotation=90, va="center", fontsize=11)
    fig.suptitle("第 100 行图像 patch 的最近邻比较", fontsize=14)
    fig.tight_layout(rect=(0.02, 0, 1, 0.94))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    try:
        data_path = find_data_file()
        lsh, starter_path = import_starter_lsh(data_path)
    except FileNotFoundError as exc:
        print(f"数据或 starter code 查找失败：\n{exc}")
        return 1

    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir / "output"
    report_dir = script_dir / "report_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    print(f"使用 starter code：{starter_path}")
    print(f"正在读取图像数据：{data_path}")
    print("文件较大（约 595 MB），第一次读取需要一些时间。")
    patches = lsh.load_data(data_path)
    print(f"数据形状：{patches.shape}")

    if patches.ndim != 2 or patches.shape[1] != 400:
        print(f"数据维度不符合预期：应为 n×400，实际为 {patches.shape}")
        return 1
    if max(QUERY_INDICES) >= len(patches):
        print(
            f"数据只有 {len(patches)} 行，无法查询 index {max(QUERY_INDICES)}。"
        )
        return 1

    print("\n正在计算 10 个查询的真实近邻……")
    linear_top10 = []
    linear_times = []
    for query_index in QUERY_INDICES:
        start = time.perf_counter()
        neighbors = lsh.linear_search(patches, query_index, 10)
        linear_times.append(time.perf_counter() - start)
        linear_top10.append(neighbors)
        print(f"第 {query_index + 1} 行的 linear top 3：{neighbors[:3]}")
    average_linear_time = float(np.mean(linear_times))
    exact_top3 = [rows[:3] for rows in linear_top10]

    try:
        functions_24, hashed_24, used_seed = setup_lsh_with_retry(
            lsh, patches, QUERY_INDICES
        )
    except RuntimeError as exc:
        print(f"LSH 建立失败：{exc}")
        return 1

    baseline_functions = functions_24[:BASE_L]
    baseline_hash = hashed_24[:, :BASE_L]
    lsh_top3 = []
    lsh_times = []
    for query_index in QUERY_INDICES:
        start = time.perf_counter()
        neighbors = lsh.lsh_search(
            patches,
            baseline_hash,
            baseline_functions,
            query_index,
            3,
        )
        lsh_times.append(time.perf_counter() - start)
        lsh_top3.append(neighbors)
        print(f"第 {query_index + 1} 行的 LSH top 3：{neighbors}")
    average_lsh_time = float(np.mean(lsh_times))
    baseline_error = lsh.compute_error(
        patches, QUERY_INDICES, lsh_top3, exact_top3
    )

    print(f"\nLSH 平均搜索时间：{average_lsh_time:.6f} 秒")
    print(f"Linear search 平均搜索时间：{average_linear_time:.6f} 秒")
    print(f"基准参数 L={BASE_L}, k={BASE_K} 的 error：{baseline_error:.6f}")

    result_rows = [
        {
            "experiment": "baseline",
            "parameter_value": "",
            "L": BASE_L,
            "k": BASE_K,
            "error": baseline_error,
            "average_lsh_search_seconds": average_lsh_time,
            "average_linear_search_seconds": average_linear_time,
            "random_seed": used_seed,
        }
    ]

    print("\n开始测试 error 随 L 的变化（固定 k=24）")
    errors_by_l = []
    for value_l in L_VALUES:
        print(f"正在测试 L={value_l}, k={BASE_K}")
        current_neighbors = run_lsh_queries(
            lsh,
            patches,
            hashed_24[:, :value_l],
            functions_24[:value_l],
            QUERY_INDICES,
            3,
        )
        current_error = lsh.compute_error(
            patches, QUERY_INDICES, current_neighbors, exact_top3
        )
        errors_by_l.append(current_error)
        print(f"error = {current_error:.6f}")
        result_rows.append(
            {
                "experiment": "error_vs_L",
                "parameter_value": value_l,
                "L": value_l,
                "k": BASE_K,
                "error": current_error,
                "average_lsh_search_seconds": "",
                "average_linear_search_seconds": "",
                "random_seed": used_seed,
            }
        )

    print("\n开始测试 error 随 k 的变化（固定 L=10）")
    errors_by_k = []
    for value_k in K_VALUES:
        print(f"正在测试 L={BASE_L}, k={value_k}")
        if value_k == BASE_K:
            current_hash = baseline_hash
            current_functions = baseline_functions
        else:
            bit_mask = np.uint64((1 << value_k) - 1)
            current_hash = np.bitwise_and(baseline_hash, bit_mask)
            current_functions = make_prefix_functions(
                lsh, baseline_functions, value_k
            )

        current_neighbors = run_lsh_queries(
            lsh,
            patches,
            current_hash,
            current_functions,
            QUERY_INDICES,
            3,
        )
        current_error = lsh.compute_error(
            patches, QUERY_INDICES, current_neighbors, exact_top3
        )
        errors_by_k.append(current_error)
        print(f"error = {current_error:.6f}")
        result_rows.append(
            {
                "experiment": "error_vs_k",
                "parameter_value": value_k,
                "L": BASE_L,
                "k": value_k,
                "error": current_error,
                "average_lsh_search_seconds": "",
                "average_linear_search_seconds": "",
                "random_seed": used_seed,
            }
        )

    result_path = output_dir / "lsh_ann_results.csv"
    with result_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=result_rows[0].keys())
        writer.writeheader()
        writer.writerows(result_rows)

    time_path = report_dir / "search_time.txt"
    time_text = (
        f"参数：L={BASE_L}, k={BASE_K}, 随机种子={used_seed}\n"
        f"LSH 平均搜索时间：{average_lsh_time:.9f} 秒\n"
        f"Linear search 平均搜索时间：{average_linear_time:.9f} 秒\n"
        f"error：{baseline_error:.9f}\n"
        "说明：搜索时间不包括读取数据和建立哈希表的时间。\n"
    )
    time_path.write_text(time_text, encoding="utf-8")

    error_l_path = report_dir / "error_vs_L.png"
    error_k_path = report_dir / "error_vs_k.png"
    save_curve_plot(
        L_VALUES,
        errors_by_l,
        "哈希表数量 L",
        "固定 k=24 时 error 随 L 的变化",
        error_l_path,
    )
    save_curve_plot(
        K_VALUES,
        errors_by_k,
        "每个哈希函数的位数 k",
        "固定 L=10 时 error 随 k 的变化",
        error_k_path,
    )

    query_index = 99
    lsh_top10 = lsh.lsh_search(
        patches,
        baseline_hash,
        baseline_functions,
        query_index,
        10,
    )
    if len(lsh_top10) < 10:
        print(
            f"提示：LSH 只返回 {len(lsh_top10)} 个近邻，"
            "可视化中用真实近邻补足空位。"
        )
        for row_index in linear_top10[0]:
            if row_index not in lsh_top10:
                lsh_top10.append(row_index)
            if len(lsh_top10) == 10:
                break

    neighbor_path = report_dir / "neighbor_compare.png"
    save_neighbor_figure(
        patches,
        query_index,
        linear_top10[0],
        lsh_top10,
        neighbor_path,
        lsh,
    )

    print("\n实验完成，主要结果：")
    print(f"数值 CSV：{result_path}")
    print(f"搜索时间：{time_path}")
    print(f"error-L 图：{error_l_path}")
    print(f"error-k 图：{error_k_path}")
    print(f"近邻比较图：{neighbor_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
