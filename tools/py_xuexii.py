import numpy as np
data = np.random.randn(1000)  # 生成随机数据
hist, bin_edges = np.histogram(data, bins=10)
print(hist)  # 每个区间的数据频数
print(bin_edges)  # 区间边界
