# 海量数据分析（MMDS）课程作业

本项目包含 HW1 的四道编程题，以及 HW2 Q4 推荐系统的实现。五个主脚本均可独立运行，并使用 `pathlib` 从项目根目录自动查找输入数据，不依赖本机绝对路径。

运行脚本后，每道题会按需创建两类目录：

- `output/`：保存完整的 CSV/TXT 结果，可由程序重新生成，已在 `.gitignore` 中忽略。
- `report_results/`：保存适合放入实验报告的关键数值和图片，默认保留在版本控制中。

## 项目结构

```text
homework/
├─ .gitignore
├─ hw1-bundle/
│  └─ hw1-bundle/
│     ├─ q1/data/soc-LiveJournal1Adj.txt
│     ├─ q2/data/browsing.txt
│     └─ q4/
│        ├─ data/patches.csv
│        └─ lsh.py
├─ hw2-bundle/
│  └─ hw2-bundle/q4/data/
│     ├─ user-shows.txt
│     └─ shows.txt
└─ mmds_homework_code/
   ├─ hw1_q1_spark_friend_recommendation/
   ├─ hw1_q2_association_rules/
   ├─ hw1_q3_lsh_theory_helper/
   ├─ hw1_q4_lsh_ann/
   └─ hw2_q4_recommendation_system/
```

其中 `hw1-bundle` 和 `hw2-bundle` 来自课程作业压缩包。原始数据不提交到 Git，尤其是约 595 MB 的 `patches.csv`；在本地运行前，请确认数据文件位于上面的目录结构中。Q4 使用的 `lsh.py` 是已补全的 starter code，不属于被忽略的数据文件。

## 环境配置

推荐环境：

- Python 3.10
- NumPy
- Matplotlib
- PySpark 3.5.3
- findspark
- 可供 PySpark 使用的 JDK，并正确设置 `JAVA_HOME`

使用 Conda 创建环境：

```bash
conda create -n mmds-hw python=3.10 -y
conda activate mmds-hw
python -m pip install numpy matplotlib pyspark==3.5.3 findspark
```

随后进入项目根目录，即同时包含 `mmds_homework_code`、`hw1-bundle` 和 `hw2-bundle` 的目录。本文后续命令均从该目录执行。

## 快速运行

```bash
# HW1 Q1：Spark 好友推荐
python mmds_homework_code/hw1_q1_spark_friend_recommendation/friend_recommendation.py

# HW1 Q2：Apriori 关联规则
python mmds_homework_code/hw1_q2_association_rules/apriori_rules.py

# HW1 Q3：LSH 理论题辅助验证
python mmds_homework_code/hw1_q3_lsh_theory_helper/lsh_theory_helper.py

# HW1 Q4：LSH 近似最近邻实验
python mmds_homework_code/hw1_q4_lsh_ann/lsh_ann_experiment.py

# HW2 Q4：协同过滤推荐系统
python mmds_homework_code/hw2_q4_recommendation_system/recommendation_system.py
```

## HW1 Q1：Spark 好友推荐

入口文件：

```text
mmds_homework_code/hw1_q1_spark_friend_recommendation/friend_recommendation.py
```

脚本使用 PySpark RDD 统计共同好友，过滤用户本人和已有好友，再按“共同好友数降序、用户 ID 升序”为每位用户选取最多 10 个推荐。好友关系按无序 pair 处理，没有候选好友的用户也会输出空列表。

输入：

```text
hw1-bundle/hw1-bundle/q1/data/soc-LiveJournal1Adj.txt
```

主要结果：

- `output/recommendations.txt`：所有用户的推荐结果。
- `report_results/selected_user_recommendations.txt`：题目指定的 10 位用户的结果。

终端还会打印 user 11 的结果，并与题目给出的参考答案比较。完整计算可能需要几分钟，Spark 长时间停留在某个 stage 时通常仍在进行 shuffle。

## HW1 Q2：Apriori 关联规则

入口文件：

```text
mmds_homework_code/hw1_q2_association_rules/apriori_rules.py
```

程序对每个 basket 去重并排序，在支持度阈值 100 下统计频繁 1、2、3 项集。统计三元组前会检查其三个二元子集是否均为频繁项集，最后输出 pair 和 triple 关联规则的 confidence top 5。

输入：

```text
hw1-bundle/hw1-bundle/q2/data/browsing.txt
```

主要结果：

- `output/pair_rules.csv`：频繁二元项集产生的双向规则。
- `output/triple_rules.csv`：频繁三元项集产生的三条规则。
- `report_results/top5_rules.txt`：两类规则各自的 top 5。

当前数据集的频繁 1 项集数量 `|L1|` 应为 647。

## HW1 Q3：LSH 理论题辅助验证

入口文件：

```text
mmds_homework_code/hw1_q3_lsh_theory_helper/lsh_theory_helper.py
```

默认运行：

```bash
python mmds_homework_code/hw1_q3_lsh_theory_helper/lsh_theory_helper.py
```

自定义参数：

```bash
python mmds_homework_code/hw1_q3_lsh_theory_helper/lsh_theory_helper.py --n 10000 --m 100
```

脚本计算近似关系 `k ≈ 10n/m` 和 `((n-k)/n)^m`，并枚举一个反例，说明只使用循环排列时 minhash 碰撞概率不一定等于 Jaccard 相似度。该脚本用于检查数值和构造反例，不能替代报告中的理论证明。

结果写入：

```text
mmds_homework_code/hw1_q3_lsh_theory_helper/report_results/lsh_theory_helper_results.txt
```

## HW1 Q4：LSH 近似最近邻

主实验：

```text
mmds_homework_code/hw1_q4_lsh_ann/lsh_ann_experiment.py
```

依赖的 starter code 与数据：

```text
hw1-bundle/hw1-bundle/q4/lsh.py
hw1-bundle/hw1-bundle/q4/data/patches.csv
```

`lsh.py` 中的 `l1`、`linear_search` 和 error 计算等 TODO 已补全。主实验保留题目给出的“随机维度 + 随机阈值”哈希规则，并使用 NumPy 批量计算，以减少在 400 维图像 patch 上逐像素运行的开销。

实验查询第 100、200、……、1000 行，排除查询点本身；默认随机种子为 2026。改变 `L` 或 `k` 时会复用同一组随机哈希的对应前缀，使参数比较更稳定。记录的搜索时间不包括 CSV 读取和哈希表构建。

主要结果：

- `output/lsh_ann_results.csv`：基准时间和两组 error 曲线的数值。
- `report_results/search_time.txt`：平均搜索时间和基准 error。
- `report_results/error_vs_L.png`：固定 `k=24` 时的误差曲线。
- `report_results/error_vs_k.png`：固定 `L=10` 时的误差曲线。
- `report_results/neighbor_compare.png`：查询图像、线性搜索 top 10 与 LSH top 10 对比。

只检查 starter code 的基础函数时，可以运行：

```bash
python -m unittest discover -s hw1-bundle/hw1-bundle/q4 -p lsh.py -v
```

`patches.csv` 约 595 MB，读取阶段短时间没有进度输出属于正常现象。

## HW2 Q4：协同过滤推荐系统

入口文件：

```text
mmds_homework_code/hw2_q4_recommendation_system/recommendation_system.py
```

输入：

```text
hw2-bundle/hw2-bundle/q4/data/user-shows.txt
hw2-bundle/hw2-bundle/q4/data/shows.txt
```

脚本实现两种协同过滤：

- user-user：`S_U = P^(-1/2) R R^T P^(-1/2)`，`Γ_user = S_U R`。
- item-item：`S_I = Q^(-1/2) R^T R Q^(-1/2)`，`Γ_item = R S_I`。

实现中使用 degree 向量完成等价的行列缩放，不显式构造大型对角矩阵；同时只计算 Alex（index 499）所需的分数，避免生成完整推荐矩阵。候选范围为前 100 个节目，分数相同时优先选择索引较小的节目。

主要结果：

- `output/alex_top100_scores.csv`：两种方法各自的前 100 个候选排名和分数。
- `report_results/alex_recommendations.txt`：两种方法的 top 5 节目名称。

正确运行时，user-user 的最高分应大于 900，item-item 的最高分应大于 31，脚本会在终端自动检查。

## 常见问题

### 提示找不到输入文件

确认命令是从项目根目录执行，并检查数据目录是否与“项目结构”一节一致。脚本也会在相应的 bundle 目录内递归查找文件，因此压缩包多保留一层同名目录通常不会影响运行。

### Windows 下出现 `winutils.exe` 或 Hadoop native library 警告

如果 Spark 能启动、显示 stage 进度并写出结果，这类警告通常不影响本作业。退出时偶尔出现临时目录清理的 `Access denied`，若结果文件已生成，一般也不影响计算结果。

### Git 中看不到 `output` 或原始数据

这是预期行为：完整输出可以通过脚本复现，课程数据体积较大，因此二者已被 `.gitignore` 排除；`report_results` 中的报告素材不会被忽略。

## 结果自检

- HW1 Q1：user 11 的推荐结果与题目参考答案一致。
- HW1 Q2：频繁 1 项集数量为 647。
- HW1 Q4：starter code 单元测试通过，完整实验可生成三张图和数值文件。
- HW2 Q4：两种方法的最高分均通过题目给出的阈值检查。
