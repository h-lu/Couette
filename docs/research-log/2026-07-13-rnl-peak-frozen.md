# 2026-07-13：total-target RNL peak streak 冻结筛选

## 决策

猜想继续，但当前 **total-target、peak-streak snapshot、wave-only** 候选分支退出优先队列。
在本轮有限参数族中，没有发现可用于 \(O(\nu)\) 上界构造的冻结 wave 侧正信号：谱通道因
特征向量尾项未过门而仍是 raw candidate；通过离散门的 exact
\(H^2\to L^2\) 传播子则从 \(t=0\) 起严格下降，且 streak/roll 相对零 mean 的影响低于
预先声明的 \(10^{-5}\) materiality 门。

完整产物见
[`results/rnl_frozen_analysis/45d0d0da69a4/`](../../results/rnl_frozen_analysis/45d0d0da69a4/)。
这是一项有限维、有限参数的数值筛选，不是无限维谱定理，也不是对主猜想的反例。

## 对象与离散合同

冻结对象来自 total-target RNL scout 在配置采样时刻中的最大 streak snapshot，固定
\(C=30\)、\(\nu\in\{0.02,0.01,0.005\}\) 和首个非零流向模。每个 snapshot 比较三类
生成元：零 mean、只含 streak 的 pure mean，以及同时含 streak 和 roll 的 full mean。
base/refined 目标截断分别为 \(N=32,F=4\) 与 \(N=48,F=6\)，均使用
Hermite scale \(0.5\)；传播子输入采用离散实现中的精确非齐次 \(H^2\) 度量，输出为物理
\(L^2\)。

## 谱筛选

full mean 的有限矩阵谱界为：

| \(\nu\) | base | refined | 证据状态 |
|---:|---:|---:|---|
| 0.02 | \(-1.123336\) | \(-1.177395\) | raw spectrum |
| 0.01 | \(-0.563714\) | \(-0.592636\) | raw spectrum |
| 0.005 | \(-0.282122\) | \(-0.296840\) | raw spectrum |

三个黏性下的 base/refined 谱界都为负，但所有 zero/pure/full 谱计算都因 leading
eigenvector tail 超过 \(0.05\) 门而未收敛；因此不能把这些负数升级为 PDE 谱稳定结论。
相应的 full--zero 谱差也只能标为 `unresolved_participant_screen`，不能用约
\(10^{-9}\) 的有限矩阵差值宣称 streak 谱效应已经消失。

## exact \(H^2\to L^2\) 非模态筛选

对每个 \(\nu\) 和 zero/pure/full 生成元，base/refined 增益曲线在

\[
t/t_{ED}=0,\ 0.001,\ 0.003,\ 0.01,\ 0.03,\ 0.1,\ 0.25,\ 0.5,\ 0.75,
1,\ 1.5,\ 2,\ 2.5
\]

上均严格递减。峰值全部在 \(t=0\)，base/refined 的增益分别为
\(0.0246091\) 与 \(0.0246407\)。这两个非单位初值值来自 exact-\(H^2\) 输入到
\(L^2\) 输出的嵌入常数，不应解释为正时间动力学放大。

通过 participant 离散门后，full--zero 的整条采样曲线最大相对效应不超过
\(3.81\times10^{-8}\)，远低于预先声明的 \(10^{-5}\) materiality 门。因此该候选族的
**瞬态通道是 screen-negative**。谱通道则因 participant 的 eigenvector tail 失败仍未决；
两种状态不能混写。

## 能量机制与界的含义

只有 \(\nu=0.005\) 的 numerical abscissa 为正。其 base full 最速瞬时方向的预算约为

\[
P_C=0.460,\qquad D=0.287,\qquad
P_y=-1.45\times10^{-8}.
\]

正值来自 base Couette 剪切生产 \(P_C-D\)，不是 peak streak 驱动；streak 的
wall-normal shear 项 \(P_y\) 反而是极弱稳定化，spanwise push-over 与 roll remainder
也只在 \(10^{-11}\) 量级。这个正 numerical abscissa 与从 \(t=0\) 起下降的
exact-\(H^2\to L^2\) 曲线并不矛盾：两者使用不同的瞬时输入几何。

事后 Duhamel 连续公式的 collocation 代入值对 pure mean 约为
\(6\times10^{-5}\)--\(8\times10^{-5}\)，对 full mean 的条件公式代入值约为
\(4\times10^{-4}\)--\(1.3\times10^{-3}\)。collocation 最大值尚不是连续
\(L^\infty\) 证书，因而这些数只作数量级诊断，**不是**观测到的 \(10^{-8}\) gain 差异的
证明。后者来自当前有限矩阵上的直接 weighted-SVD 对照。公式、复算口径与尚缺的
domain/尾项见[冻结 streak 的 Duhamel 小扰动界](../theory/frozen-streak-duhamel.md)。

## 适用边界与下一步

本轮只排除了所列 \(\nu\)、\(C=30\)、首个流向模、peak-streak 选时和当前对称/截断下的
wave-only 冻结候选。它没有排除沿同一 RNL 轨道更大的局部剪切、拐点或
streak--wave product snapshot，也没有排除其他流向/展向扇区及非自治增长。

下一步按两道门推进：

1. 先沿轨道扫描由 \(\|S_y\|_\infty\)、\(\|S_z\|_\infty\)、拐点和
   streak--wave product 标记的 dangerous snapshots，而不再只取最大 streak 能量时刻；
2. 若冻结筛选仍无 material wave 信号，直接优化 \(O(\nu)\) roll+wave 联合初值，并在
   full RNL orbit 上计算 time-ordered regrowth 与非线性闭合量。

最可能推翻当前解释的检查，是某个非 peak-streak 的可达 snapshot 在 base/refined 转移后
给出 material 的正时间 exact-\(H^2\to L^2\) 增益；在此之前，不再继续加密当前
peak-streak wave-only 分支。

**证据标签：数值证据（finite-dimensional sampled-RNL-peak screen）。**
