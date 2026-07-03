# 作业一第 1 题：用 PySpark 做好友推荐
# 输入：soc-LiveJournal1Adj.txt
# 输出：全部用户推荐结果，以及题目指定用户的推荐结果

from itertools import combinations
from pathlib import Path
import sys


SELECTED_USERS = [924, 8941, 8942, 9019, 9020, 9021, 9022, 9990, 9992, 9993]


def find_data_file():
    """从作业目录中查找数据，避免依赖固定的重复文件夹层数。"""
    homework_root = Path(__file__).resolve().parents[2]
    usual_path = (
        homework_root
        / "hw1-bundle"
        / "hw1-bundle"
        / "q1"
        / "data"
        / "soc-LiveJournal1Adj.txt"
    )
    if usual_path.is_file():
        return usual_path

    matches = sorted((homework_root / "hw1-bundle").rglob("soc-LiveJournal1Adj.txt"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        "没有找到 soc-LiveJournal1Adj.txt。\n"
        f"预期它位于：{usual_path}"
    )


def parse_line(line):
    """把一行转成 (用户, 好友列表)。空好友列表也可以正常处理。"""
    parts = line.strip().split("\t", 1)
    if not parts or not parts[0]:
        return None

    user = int(parts[0])
    friends = []
    if len(parts) == 2 and parts[1].strip():
        friends = [int(x) for x in parts[1].split(",") if x.strip()]
    return user, friends


def make_candidate_pairs(user_and_friends):
    """同一个人的任意两个好友互为候选推荐，并贡献 1 个共同好友。"""
    _, friends = user_and_friends
    clean_friends = sorted(set(friends))
    # 用 yield 流式产生结果，避免在好友较多时一次建立很大的 Python 列表。
    for a, b in combinations(clean_friends, 2):
        yield (a, b), 1


def main():
    try:
        data_path = find_data_file()
    except FileNotFoundError as exc:
        print(f"数据文件查找失败：\n{exc}")
        return 1

    try:
        import findspark

        findspark.init()
    except ImportError:
        # 已经能直接导入 pyspark 时，不装 findspark 也可以运行。
        pass

    try:
        from pyspark import SparkConf, SparkContext
    except ImportError:
        print("没有找到 pyspark，请先进入 mmds-hw 环境并安装 pyspark==3.5.3。")
        return 1

    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir / "output"
    report_dir = script_dir / "report_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    print(f"读取好友数据：{data_path}")
    conf = (
        SparkConf()
        .setAppName("HW1-Q1-Friend-Recommendation")
        # 本地开太多 Python worker 反而容易在 Windows 上争抢磁盘和 socket。
        .setMaster("local[4]")
    )
    sc = SparkContext.getOrCreate(conf=conf)
    sc.setLogLevel("WARN")
    partition_count = max(16, sc.defaultParallelism * 4)

    try:
        parsed = (
            sc.textFile(str(data_path), minPartitions=partition_count)
            .map(parse_line)
            .filter(lambda row: row is not None)
            .cache()
        )

        # 原数据的每一行就是这个用户的完整好友列表，候选 pair 可直接从这里产生。
        directed_edges = parsed.flatMap(
            lambda row: ((row[0], friend) for friend in row[1] if friend != row[0])
        )

        input_users = parsed.keys()
        all_users = (
            input_users
            .union(directed_edges.flatMap(lambda edge: edge))
            .distinct(numPartitions=partition_count)
            .cache()
        )

        print("正在统计共同好友数量……")
        candidate_count = (
            parsed
            .flatMap(make_candidate_pairs)
            .reduceByKey(lambda a, b: a + b, numPartitions=partition_count)
        )

        # 用无序 pair 记录已有好友，因此输入写在哪个方向都按无向关系处理。
        existing_pairs = (
            directed_edges
            .map(lambda edge: ((min(edge), max(edge)), True))
            .distinct(numPartitions=partition_count)
        )
        valid_pairs = (
            candidate_count
            .leftOuterJoin(existing_pairs)
            .filter(lambda row: row[1][1] is None)
            .mapValues(lambda row: row[0])
        )

        # 一个无序候选 pair 要分别变成 a 推荐 b、b 推荐 a。
        recommendations = (
            valid_pairs
            .flatMap(
                lambda row: (
                    (row[0][0], (row[0][1], row[1])),
                    (row[0][1], (row[0][0], row[1])),
                )
            )
            .groupByKey()
            .mapValues(
                lambda values: [
                    user
                    for user, _ in sorted(
                        values, key=lambda item: (-item[1], item[0])
                    )[:10]
                ]
            )
        )

        # leftOuterJoin 可以保证没有推荐结果的用户也出现在最终文件中。
        all_results = (
            all_users
            .map(lambda user: (user, None))
            .leftOuterJoin(recommendations)
            .mapValues(lambda value: value[1] if value[1] is not None else [])
            .collect()
        )
        # 只有约 5 万个用户，收集后在本地排序可避免 Spark 为 sortByKey 多跑一次作业。
        all_results.sort(key=lambda row: row[0])

        result_dict = dict(all_results)
        output_path = output_dir / "recommendations.txt"
        with output_path.open("w", encoding="utf-8", newline="\n") as file:
            for user, recs in all_results:
                file.write(f"{user}\t{','.join(map(str, recs))}\n")

        selected_path = report_dir / "selected_user_recommendations.txt"
        with selected_path.open("w", encoding="utf-8", newline="\n") as file:
            for user in SELECTED_USERS:
                recs = result_dict.get(user, [])
                line = f"{user}\t{','.join(map(str, recs))}"
                print(line)
                file.write(line + "\n")

        user_11 = ",".join(map(str, result_dict.get(11, [])))
        print(f"\n用户 11 的前 10 个推荐：{user_11}")
        expected = "27552,7785,27573,27574,27589,27590,27600,27617,27620,27667"
        print(f"与题目检查结果一致：{user_11 == expected}")
        print(f"全部结果已保存到：{output_path}")
        print(f"指定用户结果已保存到：{selected_path}")
    finally:
        sc.stop()

    return 0


if __name__ == "__main__":
    sys.exit(main())
