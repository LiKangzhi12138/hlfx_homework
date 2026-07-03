# Authors: Jessica Su, Wanzi Zhou, Pratyaksh Sharma, Dylan Liu, Ansh Shukla
#Modified: Alex Porter
import numpy as np
import time
import unittest

# Finds the L1 distance between two vectors
# u and v are 1-dimensional np.array objects
def l1(u, v):
    return float(np.sum(np.abs(u - v)))

# Loads the data into a np array, where each row corresponds to
# an image patch -- this step is sort of slow.
# Each row in the data is an image, and there are 400 columns.
def load_data(filename):
    # float32 对 0~255 的像素足够，而且读取这份大文件时能省一半内存。
    return np.loadtxt(filename, delimiter=',', dtype=np.float32)

# Creates a hash function from a list of dimensions and thresholds.
def create_function(dimensions, thresholds):
    dimensions = np.asarray(dimensions, dtype=np.int64)
    thresholds = np.asarray(thresholds)
    bit_values = np.left_shift(
        np.uint64(1), np.arange(len(dimensions), dtype=np.uint64)
    )

    def f(v):
        bits = v[dimensions] >= thresholds
        return np.sum(bits.astype(np.uint64) * bit_values, dtype=np.uint64)

    # 把参数保留下来，hash_data 可以据此进行批量计算。
    f.dimensions = dimensions
    f.thresholds = thresholds
    f.bit_values = bit_values
    return f

# Creates the LSH functions (functions that compute L K-bit hash keys).
# Each function selects k dimensions (i.e. column indices of the image matrix)
# at random, and then chooses a random threshold for each dimension, between 0 and
# 255.  For any image, if its value on a given dimension is greater than or equal to
# the randomly chosen threshold, we set that bit to 1.  Each hash function returns
# a length-k bit string of the form "0101010001101001...", and the L hash functions 
# will produce L such bit strings for each image.
def create_functions(k, L, num_dimensions=400, min_threshold=0, max_threshold=255):
    functions = []
    for i in range(L):
        dimensions = np.random.randint(low = 0, 
                                   high = num_dimensions,
                                   size = k)
        thresholds = np.random.randint(low = min_threshold, 
                                   high = max_threshold + 1, 
                                   size = k)

        functions.append(create_function(dimensions, thresholds))
    return functions

# Hashes an individual vector (i.e. image).  This produces an array with L
# entries, where each entry is a string of k bits.
def hash_vector(functions, v):
    return np.array([f(v) for f in functions])

# Hashes the data in A, where each row is a datapoint, using the L
# functions in "functions."
def hash_data(functions, A):
    if all(hasattr(f, "dimensions") for f in functions):
        hashed = np.empty((len(A), len(functions)), dtype=np.uint64)
        for column, f in enumerate(functions):
            bits = A[:, f.dimensions] >= f.thresholds
            hashed[:, column] = np.sum(
                bits.astype(np.uint64) * f.bit_values,
                axis=1,
                dtype=np.uint64,
            )
        return hashed

    # 保留这个普通写法，使原 starter code 中使用 lambda 的测试仍能运行。
    return np.array([[f(v) for f in functions] for v in A])

# Retrieve all of the points that hash to one of the same buckets 
# as the query point.  Do not do any random sampling (unlike what the first
# part of this problem prescribes).
# Don't retrieve a point if it is the same point as the query point.
def get_candidates(hashed_A, hashed_point, query_index):
    candidate_mask = np.any(hashed_A == hashed_point, axis=1)
    candidate_mask[query_index] = False
    return np.flatnonzero(candidate_mask)

# Sets up the LSH.  You should try to call this function as few times as 
# possible, since it is expensive.
# A: The dataset in which each row is an image patch.
# Return the LSH functions and hashed data structure.
def lsh_setup(A, k = 24, L = 10):
    functions = create_functions(k = k, L = L)
    hashed_A = hash_data(functions, A)
    return (functions, hashed_A)

# Run the entire LSH algorithm
def lsh_search(A, hashed_A, functions, query_index, num_neighbors = 10):
    hashed_point = hash_vector(functions, A[query_index, :])
    candidate_row_nums = get_candidates(hashed_A, hashed_point, query_index)
    
    distances = map(lambda r: (r, l1(A[r], A[query_index])), candidate_row_nums)
    best_neighbors = sorted(distances, key=lambda t: t[1])[:num_neighbors]

    return [int(t[0]) for t in best_neighbors]

# Plots images at the specified rows and saves them each to files.
def plot(A, row_nums, base_filename):
    import matplotlib.pyplot as plt

    for row_num in row_nums:
        patch = np.reshape(A[row_num, :], [20, 20])
        plt.imsave(
            base_filename + "-" + str(row_num) + ".png",
            patch,
            cmap="gray",
            vmin=0,
            vmax=255,
        )

# Finds the nearest neighbors to a given vector, using linear search.
def linear_search(A, query_index, num_neighbors):
    distances = np.sum(
        np.abs(A - A[query_index]), axis=1, dtype=np.float64
    )
    distances[query_index] = np.inf
    row_nums = np.arange(len(A))
    order = np.lexsort((row_nums, distances))
    return order[:num_neighbors].tolist()

# 计算题目给出的平均 error。
def compute_error(A, query_indices, approximate_neighbors, exact_neighbors):
    ratios = []
    for query_index, approx_rows, exact_rows in zip(
        query_indices, approximate_neighbors, exact_neighbors
    ):
        approx_distance = sum(l1(A[row], A[query_index]) for row in approx_rows)
        exact_distance = sum(l1(A[row], A[query_index]) for row in exact_rows)
        if exact_distance == 0:
            ratios.append(1.0 if approx_distance == 0 else float("inf"))
        else:
            ratios.append(approx_distance / exact_distance)
    return float(np.mean(ratios))

# 直接运行 starter code 时，做一次最基本的第 4 题检查。
# 完整的参数曲线和图片由 mmds_homework_code 中的实验脚本完成。
def problem4():
    data_path = __import__("pathlib").Path(__file__).parent / "data" / "patches.csv"
    if not data_path.is_file():
        print("没有找到 patches.csv，预期路径：", data_path)
        return

    print("正在读取 patches.csv……")
    A = load_data(data_path)
    query_indices = [i for i in range(99, 1000, 100) if i < len(A)]

    start = time.perf_counter()
    exact = [linear_search(A, query, 3) for query in query_indices]
    linear_time = (time.perf_counter() - start) / len(query_indices)

    np.random.seed(2026)
    functions, hashed_A = lsh_setup(A, k=24, L=10)
    start = time.perf_counter()
    approximate = [
        lsh_search(A, hashed_A, functions, query, 3)
        for query in query_indices
    ]
    lsh_time = (time.perf_counter() - start) / len(query_indices)

    if all(len(rows) == 3 for rows in approximate):
        error = compute_error(A, query_indices, approximate, exact)
        print(f"LSH 平均搜索时间：{lsh_time:.6f} 秒")
        print(f"线性搜索平均时间：{linear_time:.6f} 秒")
        print(f"error：{error:.6f}")
    else:
        print("这次随机哈希返回的候选不足 3 个，请重新运行一次。")

#### TESTS #####

class TestLSH(unittest.TestCase):
    def test_l1(self):
        u = np.array([1, 2, 3, 4])
        v = np.array([2, 3, 2, 3])
        self.assertEqual(l1(u, v), 4)

    def test_hash_data(self):
        f1 = lambda v: sum(v)
        f2 = lambda v: sum([x * x for x in v])
        A = np.array([[1, 2, 3], [4, 5, 6]])
        self.assertEqual(f1(A[0,:]), 6)
        self.assertEqual(f2(A[0,:]), 14)

        functions = [f1, f2]
        self.assertTrue(np.array_equal(hash_vector(functions, A[0, :]), np.array([6, 14])))
        self.assertTrue(np.array_equal(hash_data(functions, A), np.array([[6, 14], [15, 77]])))

    ### TODO: Write your tests here (they won't be graded, 
    ### but you may find them helpful)

    def test_linear_search(self):
        A = np.array([[0, 0], [1, 0], [3, 0], [2, 0]])
        self.assertEqual(linear_search(A, 0, 2), [1, 3])


if __name__ == '__main__':
#    unittest.main() ### TODO: Uncomment this to run tests
    problem4()
