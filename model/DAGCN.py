import torch.nn.functional as F
import math
import numpy as np
import torch
import torch.nn as nn


def import_class(name):
    components = name.split('.')
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod


def conv_branch_init(conv, branches):
    weight = conv.weight
    n = weight.size(0)
    k1 = weight.size(1)
    k2 = weight.size(2)
    nn.init.normal_(weight, 0, math.sqrt(2. / (n * k1 * k2 * branches)))
    nn.init.constant_(conv.bias, 0)


def conv_init(conv):
    nn.init.kaiming_normal_(conv.weight, mode='fan_out')
    nn.init.constant_(conv.bias, 0)


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)


class unit_tcn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=9, stride=1):
        super(unit_tcn, self).__init__()
        pad = int((kernel_size - 1) / 2)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, 1), padding=(pad, 0),
                              stride=(stride, 1))

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        conv_init(self.conv)
        bn_init(self.bn, 1)

    def forward(self, x):
        x = self.bn(self.conv(x))
        return x


class DAGC(nn.Module):
    def __init__(self, in_channels, out_channels, num_T, rel_reduction=8, mid_reduction=1):  # r = 4 r = 16
        super(DAGC, self).__init__()
        self.in_channels = in_channels  # 3
        self.out_channels = out_channels  # 128
        self.num_T = num_T
        if in_channels == 3 or in_channels == 9:
            self.rel_channels = 8
            self.mid_channels = 16
        else:
            self.rel_channels = in_channels // rel_reduction
            self.mid_channels = in_channels // mid_reduction
        self.convck = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1)  # 3，8
        self.convcq = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1)  # 3，8
        self.conv2 = nn.Conv2d(self.num_T, self.num_T // 2, kernel_size=1)  # 3，8
        self.conv22 = nn.Conv2d(self.num_T, self.num_T // 2, kernel_size=1)  # 3，8

        self.convcv = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1)  # 3，128
        self.conv4 = nn.Conv2d(self.out_channels, self.out_channels, kernel_size=1)  # 8，128
        self.conv5 = nn.Conv2d(self.num_T // 2, self.num_T, kernel_size=1)

        self.tanh = nn.GELU()
        self.scale_T = self.num_T ** 0.5
        self.scale_C = self.out_channels ** 0.5

        self.alpha_t1 = nn.Parameter(torch.tensor(0.1))  # No I
        self.alpha_t2 = nn.Parameter(torch.tensor(0.1))  # No I
        self.alpha_c1 = nn.Parameter(torch.tensor(0.1))  # No I
        self.alpha_c2 = nn.Parameter(torch.tensor(0.1))  # No I
        self.beta = nn.Parameter(torch.tensor(0.5))  # 1.0 1.4 2.0
        self.gamma = nn.Parameter(torch.tensor(0.5))
        self.drop_out = nn.Dropout(0.1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)

    def forward(self, x, A=None):  # 32,3,150,22

        xc, xq, xv = self.convck(x), self.convcq(x), self.convcv(x)
        AC1 = torch.matmul(xc.transpose(-1, -2), xq) / self.scale_T
        AC1 = F.softmax(AC1, dim=-1)
        AC2 = self.tanh(xc.mean(-2).unsqueeze(-1) - xc.mean(-2).unsqueeze(-2))
        xc = AC1 * self.alpha_c1 + AC2 * self.alpha_c2 + (A.unsqueeze(0).unsqueeze(0) if A is not None else 0)
        xc = self.tanh(self.conv4(xc))
        xc = torch.matmul(xv, xc.transpose(-1, -2))

        xv = xv.permute(0, 2, 3, 1)
        xt, xq = self.conv2(xv), self.conv22(xv)
        AT1 = torch.matmul(xt, xq.transpose(-1, -2)) / self.scale_C
        AT1 = F.softmax(AT1, dim=-1)
        AT2 = self.tanh(xt.mean(-1).unsqueeze(-1) - xt.mean(-1).unsqueeze(-2))
        xt = AT1 * self.alpha_t1 + AT2 * self.alpha_t2 + (A.unsqueeze(0).unsqueeze(0) if A is not None else 0)
        xt = self.tanh(self.conv5(xt))
        xt = torch.matmul(xt, xv).permute(0, 3, 1, 2)
        x = xc * self.beta + xt * self.gamma

        return x


class unit_gcn(nn.Module):
    def __init__(self, in_channels, out_channels, A, coff_embedding=4, num_subset=3, adaptive=True):
        super(unit_gcn, self).__init__()
        inter_channels = out_channels // coff_embedding
        self.inter_c = inter_channels
        self.out_c = out_channels
        self.in_c = in_channels
        self.num_subset = num_subset
        self.PA = nn.Parameter(A.clone())
        self.adaptive = adaptive

        if in_channels != out_channels:
            self.down = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.down = lambda x: x

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.convs = nn.ModuleList()
        for i in range(self.num_subset):
            self.convs.append(DAGC(in_channels, out_channels, 100))


        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        nn.init.constant_(self.bn.weight, 1e-6)


    def forward(self, x):
        y = None
        A = self.PA
        for i in range(self.num_subset):
            z = self.convs[i](x, A[i])
            y = z + y if y is not None else z
        y = self.bn(y)
        y += self.down(x)
        y = self.relu(y)
        return y


class TCN_GCN_unit(nn.Module):
    def __init__(self, in_channels, out_channels, A, stride=1, residual=True, adaptive=True, attention=True):
        super(TCN_GCN_unit, self).__init__()
        self.gcn1 = unit_gcn(in_channels, out_channels, A, adaptive=adaptive)
        self.tcn1 = unit_tcn(out_channels, out_channels, stride=stride)
        self.relu = nn.ReLU(inplace=True)

        if not residual:
            self.residual = lambda x: 0

        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x

        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        y = self.relu(self.tcn1(self.gcn1(x)) + self.residual(x))
        return y


class Model(nn.Module):
    def __init__(self, num_class=14, num_point=22, num_frame=100, num_person=1, graph=None, graph_args=dict(),
                 in_channels=3,
                 drop_out=0, adaptive=True, attention=True,
                 # Added Params
                 cl_mode=None, multi_cl_weights=[1, 1, 1, 1], cl_version='V0', **kwargs
                 ):
        super(Model, self).__init__()

        if graph is None:
            raise ValueError()
        else:
            Graph = import_class(graph)
            self.graph = Graph(**graph_args)

        A = torch.tensor(self.graph.A, dtype=torch.float32)
        base_channel = 64
        self.num_class = num_class
        self.num_point = num_point
        self.num_frame = num_frame
        self.num_person = num_person
        self.base_channel = base_channel

        self.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)

        self.l1 = TCN_GCN_unit(3, 64, A, residual=False, adaptive=adaptive, attention=attention)
        self.l2 = TCN_GCN_unit(64, 64, A, adaptive=adaptive, attention=attention)
        self.l3 = TCN_GCN_unit(64, 64, A, adaptive=adaptive, attention=attention)
        self.l4 = TCN_GCN_unit(64, 128, A, adaptive=adaptive, attention=attention)


        self.fc = nn.Linear(128, num_class)
        nn.init.normal_(self.fc.weight, 0, math.sqrt(2. / num_class))
        bn_init(self.data_bn, 1)
        if drop_out:
            self.drop_out = nn.Dropout(drop_out)
        else:
            self.drop_out = lambda x: x

    def forward(self, x):
        N, C, T, V, M = x.size()
        x = x.permute(0, 4, 3, 1, 2).contiguous().view(N, M * V * C, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M, C, T, V)
        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.l4(x)
        c_new = x.size(1)
        x = x.view(N, M, c_new, -1)
        x = x.mean(3).mean(1)
        x = self.drop_out(x)

        return self.fc(x)



