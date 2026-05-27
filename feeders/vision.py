import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import json
from matplotlib.animation import FuncAnimation

def plot_3d_skeleton(data, title="3D Skeleton"):
    """
    动态可视化3D骨架数据
    :param data: 数据，形状为 (T, N, C)，T是帧数，N是关键点数，C=3是坐标（x, y, z）
    :param title: 图表的标题
    """
    T, N, C = data.shape
    # 假设以下是骨架连接的索引列表（可以根据实际数据进行修改）
    # 这里的连接关系是手部骨架的假设连接，你可以根据实际数据调整
    skeleton_connections = [(1, 2), (3, 1), (4, 3), (5, 4), (6, 5), (7, 2), (8, 7), (9, 8), (10, 9), (11, 2),
                            (12, 11), (13, 12), (14, 13), (15, 2), (16, 15), (17, 16), (18, 17), (19, 2),
                            (20, 19), (21, 20), (22, 21), (2, 2)]

    # 创建3D图
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 初始化散点和连线对象
    scatter = ax.scatter([], [], [], c='b', marker='o')
    lines = []

    # 绘制骨架连接线，初始化空的线条对象
    for (start, end) in skeleton_connections:
        start -= 1  # 由于数据索引是从0开始
        end -= 1
        line, = ax.plot([], [], [], c='r', linewidth=2)  # 初始化每一条连接线
        lines.append(line)

    # 设置图形的标题和轴标签
    ax.set_title(title)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.view_init(elev=30., azim=60)  # 设置视角

    # 更新函数：每一帧都会调用这个函数，更新骨架数据
    def update(frame):
        skeleton = data[frame]  # 获取当前帧的骨架数据 (N, C)

        # 更新散点（关键点的位置）
        scatter._offsets3d = (skeleton[:, 0], skeleton[:, 1], skeleton[:, 2])

        # 更新每一条骨架连接线
        for i, (start, end) in enumerate(skeleton_connections):
            start -= 1
            end -= 1
            # 更新线的坐标
            lines[i].set_data([skeleton[start, 0], skeleton[end, 0]],
                              [skeleton[start, 1], skeleton[end, 1]])
            lines[i].set_3d_properties([skeleton[start, 2], skeleton[end, 2]])

        return scatter, *lines

    # 创建动画
    ani = FuncAnimation(fig, update, frames=T, interval=100, blit=True)
    ani.save("pratice1.1.gif", writer='yy')
    # 显示动画
    plt.show()


with open("/home/wyd/TDGCN/data/DHG14-28/DHG14-28_sample_json/1/1val_samples.json", 'r') as f1:
    data_dict = json.load(f1)
nw_DHG14_28_root = '/home/wyd/TDGCN/data/DHG14-28/DHG14-28_sample_json/'
flag = str(1) + '/val/'
data = []  # data: T N C
for item in data_dict:
    file_name = item['file_name']
    with open(nw_DHG14_28_root + flag + file_name + '.json', 'r') as f:
        json_file = json.load(f)
    skeletons = json_file['skeletons']
    value = np.array(skeletons)
    data.append(value)

plot_3d_skeleton(data[2], title="3D Skeleton Visualization (Frame 0)")
