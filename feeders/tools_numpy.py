import random
import matplotlib.pyplot as plt
import numpy as np
import pdb

import torch
import torch.nn.functional as F

def random_move(data_numpy, # T,N,C
                angle_candidate=[-10., -5., 0., 5., 10.],
                scale_candidate=[0.9, 1.0, 1.1],
                transform_candidate=[-0.2, -0.1, 0.0, 0.1, 0.2],
                move_time_candidate=[1],**kwargs):
    # input: C,T,V,M
    T,V,C = data_numpy.shape
    M = 1
    data_numpy = data_numpy.transpose(2,0,1)
    data_numpy = np.expand_dims(data_numpy, axis=-1)
    move_time = random.choice(move_time_candidate)
    node = np.arange(0, T, T * 1.0 / move_time).round().astype(int)
    node = np.append(node, T)
    num_node = len(node)

    A = np.random.choice(angle_candidate, num_node)
    S = np.random.choice(scale_candidate, num_node)
    T_x = np.random.choice(transform_candidate, num_node)
    T_y = np.random.choice(transform_candidate, num_node)

    a = np.zeros(T)
    s = np.zeros(T)
    t_x = np.zeros(T)
    t_y = np.zeros(T)

    # linspace
    for i in range(num_node - 1):
        a[node[i]:node[i + 1]] = np.linspace(
            A[i], A[i + 1], node[i + 1] - node[i]) * np.pi / 180
        s[node[i]:node[i + 1]] = np.linspace(S[i], S[i + 1],
                                             node[i + 1] - node[i])
        t_x[node[i]:node[i + 1]] = np.linspace(T_x[i], T_x[i + 1],
                                               node[i + 1] - node[i])
        t_y[node[i]:node[i + 1]] = np.linspace(T_y[i], T_y[i + 1],
                                               node[i + 1] - node[i])

    theta = np.array([[np.cos(a) * s, -np.sin(a) * s],
                      [np.sin(a) * s, np.cos(a) * s]])

    # perform transformation
    for i_frame in range(T):
        xy = data_numpy[0:2, i_frame, :, :]
        new_xy = np.dot(theta[:, :, i_frame], xy.reshape(2, -1))
        new_xy[0] += t_x[i_frame]
        new_xy[1] += t_y[i_frame]
        data_numpy[0:2, i_frame, :, :] = new_xy.reshape(2, V, M)
    data_numpy = np.squeeze(data_numpy)
    return data_numpy.transpose(1,2,0)

#平移时间轴
def random_shift(data_numpy,**kwargs):
    data_numpy = data_numpy.transpose(2,0,1)
    data_numpy = np.expand_dims(data_numpy, axis=-1)
    C, T, V, M = data_numpy.shape
    data_shift = np.zeros(data_numpy.shape)
    valid_frame = (data_numpy != 0).sum(axis=3).sum(axis=2).sum(axis=0) > 0
    begin = valid_frame.argmax()
    end = len(valid_frame) - valid_frame[::-1].argmax()

    size = end - begin
    bias = random.randint(0, T - size)
    data_shift[:, bias:bias + size, :, :] = data_numpy[:, begin:end, :, :]

    data_numpy = np.squeeze(data_numpy)
    return data_numpy.transpose(1, 2, 0)

def _rot_numpy(rot):
    """
    rot: T,3 的欧拉角 (弧度制)
    返回: T,3,3 的旋转矩阵 (Rx->Ry->Rz组合顺序)
    """
    cos_r = np.cos(rot)  # T,3
    sin_r = np.sin(rot)  # T,3
    T = rot.shape[0]

    # 构建 Rx 矩阵 (绕X轴旋转)
    rx = np.zeros((T, 3, 3))
    rx[:, 0, 0] = 1
    rx[:, 1, 1] = cos_r[:, 0]
    rx[:, 1, 2] = sin_r[:, 0]
    rx[:, 2, 1] = -sin_r[:, 0]
    rx[:, 2, 2] = cos_r[:, 0]

    # 构建 Ry 矩阵 (绕Y轴旋转)
    ry = np.zeros((T, 3, 3))
    ry[:, 0, 0] = cos_r[:, 1]
    ry[:, 0, 2] = -sin_r[:, 1]
    ry[:, 1, 1] = 1
    ry[:, 2, 0] = sin_r[:, 1]
    ry[:, 2, 2] = cos_r[:, 1]

    # 构建 Rz 矩阵 (绕Z轴旋转)
    rz = np.zeros((T, 3, 3))
    rz[:, 0, 0] = cos_r[:, 2]
    rz[:, 0, 1] = sin_r[:, 2]
    rz[:, 1, 0] = -sin_r[:, 2]
    rz[:, 1, 1] = cos_r[:, 2]
    rz[:, 2, 2] = 1

    # 组合旋转顺序: Rz @ Ry @ Rx
    return np.einsum('tij,tjk->tik', rz, np.einsum('tij,tjk->tik', ry, rx))

#选择角度
def random_rot_numpy(data_numpy, theta=0.3,**kwargs):
    """
    输入: data_numpy 形状为 [C, T, V, M] 的骨骼数据 (通道、时间、关节点、人数)
    返回: 应用随机旋转后的同形状数据
    """
    # C, T, V, M = data_numpy.shape
    #
    # # 重组数据为 [T, C, V*M] 并转换为三维坐标点
    # data_reshaped = data_numpy.transpose(1, 0, 2, 3).reshape(T, C, V * M)

    data_reshaped = data_numpy.transpose(0,2,1)
    T, C , V = data_reshaped.shape
    M = 1
    # 生成随机旋转角度 (统一角度应用于所有时间步)
    rot_angles = np.random.uniform(-theta, theta, size=(3,))
    rot_angles = np.tile(rot_angles, (T, 1))  # 复制到 T 个时间步

    # 计算旋转矩阵
    rot_matrix = _rot_numpy(rot_angles)  # T,3,3

    # 应用旋转 (批量矩阵乘法)
    rotated_data = np.einsum('tij,tjp->tip', rot_matrix, data_reshaped)

    # 恢复原始形状
    return rotated_data.transpose(0,2,1)
#好像没用
def random_translation(ske_data,**kwargs):
    translate = np.eye(3)
    random.random()
    t_x = random.uniform(-0.1, 0.1)
    t_y = random.uniform(-0.1, 0.1)
    t_z = random.uniform(-0.1, 0.1)

    translate[0, 0] = translate[0, 0] + t_x
    translate[1, 1] = translate[1, 1] + t_y
    translate[2, 2] = translate[2, 2] + t_z

    data = np.dot(ske_data, translate)
    return data

def random_Scale(ske_data,**kwargs):
    # ske_data的形状是 (T, 22, 3)，即 T 帧，22 个关节，每个关节有 3 个坐标值
    # ske_data的形状是 (T, 22, 3)，即 T 帧，22 个关节，每个关节有 3 个坐标值
    T, J, C = ske_data.shape  # 解析 T, J, C

    # 随机生成缩放因子 f，范围是 [0.7, 1.3] 之间
    f = np.random.uniform(0.8, 1.2, size=(T, 1, 1))  # 在 [0.5, 1.5] 范围内均匀分布

    # 将缩放因子应用到ske_data
    scaled_ske_data = ske_data * f  # 逐元素相乘

    return scaled_ske_data

def random_TimeInterpolation(ske_data,windowsize=150,**kwargs):
    # 获取数据的形状 (T, 22, 3)
    T, J, C = ske_data.shape

    if T == windowsize:
        # 处理 T 等于 150 时的情况，避免除零
        inter = 1  # 或者根据实际需求做其他处理
    else:
        inter = max(1, T // (windowsize - T))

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
        if len(interpolated_ske_data)>=145:
            break
    interpolated_ske_data.append(ske_data[-1])  # 保留原始的最后一帧

    # 将插值后的数据转换为 NumPy 数组
    return np.array(interpolated_ske_data)

if __name__ == '__main__':
    C, T, V= 100, 22, 3  # 例如3个通道，10个时间步，5个关键点，2个样本
    data_numpy = np.random.randn(C, T, V)

    # 调用 random_rot
    rotated_data = random_shift(data_numpy,windowsize=130)

    print(data_numpy.shape)  # 输出新的数据维度