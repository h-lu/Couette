# 2026-07-13：共形 (H^2) 与 whole-path time-ordered 筛选

## 结论先行

阶段 1 的 (O(\nu)) 下界及 weak-excursion 匹配定理不受本轮影响。

本轮修正并否定了一个数值假象：旧 Stage 2 projector 每个展向模多保留了一个连续意义下非无散
方向；旧的低黏性正谱点和部分大增益因此只保留为审计历史。改用共形无散空间、精确
\(H^2\to L^2\) 范数和 full reachable-orbit time ordering 后，所扫描的单 Gaussian roll family
有固定常数量级 wave 放大，但没有接近 \(\nu^{-1}\) 的增益。因此它不能把
\(O(\nu)\) 的 wave (H^2) 成本线性送到固定 (L^2) 尺度。

这不是对完整猜想的反证；它淘汰的是当前显式 roll--streak--wave 上界候选族。

## 离散兼容性修正

仓库固定

\[
\|q\|_{H^2}=\|(I-\Delta)q\|_2.
\]

旧实现用 \(N\times N\) Hermite 导数矩阵同时定义 projector 和范数。精确导数会产生截断外溢：

\[
\partial_y:\mathcal H_N\to\mathcal H_{N+1},
\qquad
\partial_y^2:\mathcal H_N\to\mathcal H_{N+2}.
\]

因此新实现使用

\[
\mathcal D_{\alpha,\beta}
=\left[i\alpha J_1,D^{(1)}_{N+1,N},i\beta J_1\right]
\]

定义共形无散空间。每个展向模的 reduced 维数由 \(2N\) 改为 \(2N-1\)。

对 (H^2) 输入构造

\[
B_{\alpha,\beta}
=\left(1+\alpha^2+\beta^2\right)J_2-D^{(2)}_{N+2,N}.
\]

若 \(K=B_{\rm full}Q=ZR\)，则

\[
G_{H^2\to L^2}(U)=\|UR^{-1}\|_2.
\]

代码用 QR 和三角求解实现，不形成 (H^{-1}) 或 (U^*U)。最优输入满足精确离散
\(H^2\)-unit 归一化，输出为 (L^2)-unit。

reachable roll 自身也改用矩形散度 projector，其 `initial_roll_h2` 改为保留 (N+2) 外溢的
精确 Bessel norm。

## 冻结 (H^2\to L^2) 结果

对 `A=40, tau_snap=0.015, k=1`，最高截断 (12/5\to14/6) 给出：

| \(\nu\) | frozen (G_{H^2\to L^2}) | \(\nu G\) | peak time | 结论 |
|---:|---:|---:|---:|---|
| 0.0100 | 0.02468 | (2.47\times10^{-4}) | 0 | 无 regrowth |
| 0.0050 | 0.02920 | (1.46\times10^{-4}) | 0.912 | screened |
| 0.0025 | 0.03392 | (8.48\times10^{-5}) | 1.082 | screened |

冻结增益增长指数约为 0.23，远低于最直接匹配所需的 1。

## 局部 time ordering 与 roll 项

pure-streak time ordering 只把 (S(\tau)) 的变化纳入；它对冻结结果的修正不到百分之一。

完整 reachable 基流为

\[
U_{\rm base}(\tau)=(y+S(\tau),\nu V(\tau),\nu W(\tau)).
\]

慢时间 wave 生成元是

\[
B_\nu(\tau)=\nu^{-1}A_{\nu,S(\tau)}-C_{V(\tau),W(\tau)}.
\]

物理 roll 虽为 (O(\nu))，在慢时间生成元中是 (O(1))。加入 roll 后局部增益明显提高，
但最高层仍是次临界标度。

对 `A=60, tau_snap=0.025` 的异常分支，低分辨率曾给出表面
\(\beta>1\)。升到 (12/5\to14/6) 后得到：

\[
G=(0.04075,0.04452,0.05565),
\qquad
\beta=0.2248,
\qquad R^2=0.9412,
\]

对应

\[
\nu G=(4.08,2.23,1.39)\times10^{-4}.
\]

因此原来的 \(\beta>1\) 是高幅度 profile 欠分辨和时间边界峰共同产生的假象。

## 从初始时刻开始的 whole-path 传播

为了避免把快照后的局部失败误写成完整路线失败，新增绝对慢时间 checkpoint 模式，直接计算

\[
U(\tau,0):H^2\to L^2,
\qquad 0\le\tau\le0.04.
\]

对 `A=40, k=1`，在统一 (12/5\to14/6) 层得到：

| \(\nu\) | peak (G_{H^2\to L^2}) | peak \(\tau\) | \(\nu G\) | refinement log drift | 状态 |
|---:|---:|---:|---:|---:|---|
| 0.0100 | 0.08617 | 0.020 | (8.62\times10^{-4}) | 0.04275 | screened |
| 0.0050 | 0.09727 | 0.015 | (4.86\times10^{-4}) | 0.01097 | screened |
| 0.0025 | 0.09006 | 0.010 | (2.25\times10^{-4}) | 0.01746 | raw，仅末方向 overlap 0.727 |

最小黏性点的 gain、时间步和 profile 均已稳定；raw 状态来自方向 overlap 门槛，而非 gain 漂移。
三点拟合为

\[
\beta_{H^2\to L^2}=0.03183,
\qquad R^2=0.1294.
\]

即 gain 在可信范围内基本为常数，而不是 \(\nu^{-1}\)。

## 参数网格

低层 full-orbit 网格扫描了

\[
A\in\{20,40,60\},\quad
\tau_{\rm snap}\in\{0.015,0.025,0.04\},\quad
\nu\in\{0.01,0.005,0.0025\}.
\]

27 点全部运行成功。所有表面接近或超过 \(\beta=1\) 的分支都伴随时间上边界峰、profile
漂移或低 transfer；唯一最强的 `A=60, tau=0.025` 分支已由上述四层检查降回
\(\beta=0.2248\)。未发现通过数值门槛的 (H^2) matching 分支。

## HPC 与校验

- WSL Python 3.12.12，NumPy 2.5.1，SciPy 1.18.0；
- v3 共形 (H^2) 快照：
  `c61a81daeb0ed14d268e1817c69544af307241cc6496fe1af8c206f80bab3dde`；
- v5 full-orbit 网格快照：
  `3d0fd59404ba0370567a1436d28ea2893fb13e08b5348a8f88ab7f57cc82602b`；
- v6 whole-path 快照：
  `59dada180904d7bb4e50238681aef8f64a1926f5086b62ad1dd78239e3cd3702`；
- v3 结果归档：
  `ea8cfe5b628164b597d8dcea9cc112d424f5a683594a98e2849cb891eed5f30e`；
- v5 结果归档：
  `7d12b0c07438a5b75fa3cc72e5d24688c33410f022939f871ce5068761c44781`；
- v6 主要结果归档：
  `dfd489fa8897dd6b5dc09669e4628104279c8b4aa5b853eee2f71a01c063e707`；
- v6 补充 \(\nu=.01\) 归档：
  `78e7cc1f2d3d76533b3415b883cd69144a94b16d0a8feaedcae51da79d400c62`。

v3--v6 共 49 个 batch records、420 个列出产物哈希在回传后全部复核一致。远端和本地最终
质量门均为 Ruff 通过、pytest `45 passed`、非隔离 build 成功。

## 对猜想的影响

可以继续研究完整猜想，但不应继续把当前单 Gaussian roll family 当作候选上界。下一步应改变
优化变量，而不是继续只加密同一轨道：

1. 联合优化初始 roll 的 wall-normal/spanwise 形状，而非只扫幅度和快照时间；
2. 直接最大化 whole-path \(H^2\to L^2\) gain，并把 roll 的 (H^2) 成本计入同一预算；
3. 优化早期 wave 与 roll 的联合初值，而不是在快照处重新选择最优 wave；
4. 若所有线性联合优化仍给 \(\beta<1\)，再转向真正非线性 minimal-seed/反馈机制。

当前严格结论只能表述为：阶段 1 下界继续成立；当前显式可达轨道族的线性 full-orbit
放大不足以闭合 (r_{\rm br}^{H^2}(\nu)\lesssim\nu\)。
