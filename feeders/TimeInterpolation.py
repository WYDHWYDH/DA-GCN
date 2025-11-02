import numpy as np
import random


def random_TimeInterpolation(ske_data):
    # 获取数据的形状 (T, 22, 3)
    T, J, C = ske_data.shape

    if T == 150:
        # 处理 T 等于 150 时的情况，避免除零
        inter = 1  # 或者根据实际需求做其他处理
    else:
        inter = max(1, T // (150 - T))

    # T = 150 - T
    # 创建一个新的空数组，用于存储插值后的数据
    interpolated_ske_data = []
    Pinter = inter
    # 遍历所有时间步 (t) ，对每对连续帧 (t, t+1) 进行插值
    for t in range(T - 1):
        # 计算 t 和 t+1 之间的位移向量
        if Pinter == inter:
            M = ske_data[t + 1] - ske_data[t]  # (22, 3)

            # 生成一个在 [0, 1] 范围内均匀分布的随机数 r
            r = np.random.uniform(0, 1, size=(1, J, C))  # (1, 22, 3)

            # 计算插值结果
            interpolated_data = ske_data[t] + r * M

            # 将插值结果加入到最终的列表中
            interpolated_ske_data.append(ske_data[t])  # 保留原始的第 t 帧
            interpolated_ske_data.append(interpolated_data[0])  # 加入插值后的数据
            Pinter = 1
        else:
            interpolated_ske_data.append(ske_data[t])
            Pinter += 1
            # 加入最后一个时间步的原始数据
        if len(interpolated_ske_data) >= 145:
            break
    interpolated_ske_data.append(ske_data[-1])  # 保留原始的最后一帧

    # 将插值后的数据转换为 NumPy 数组
    return np.array(interpolated_ske_data)
ske_data = np.random.rand(100,22, 3)  # 假设有 5 帧数据，22 个关节，每个关节 3 个坐标11
interpolated_data = random_TimeInterpolation(ske_data)

print(interpolated_data.shape)  # 输出插值后的数据形状
