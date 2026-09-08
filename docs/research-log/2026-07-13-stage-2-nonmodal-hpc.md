# 2026-07-13：可达 streak 非模态 HPC 筛选

> **审计更新：** 本日志中的 Stage 2 数值使用了方阵截断散度 projector 和
> (L^2\to L^2) 主增益。后续共形 (N\to N+1) 无散修正及精确
> (H^2\to L^2) whole-path 结果已取代其结论；见
> [Stage 3 日志](2026-07-13-stage-3-h2-time-ordered.md)。本页保留为发现与修正过程的审计记录。

## 决策

阶段 1 的命题、常数和区域兼容性核查已经完成；本轮只推进阶段 2。当前证据支持继续研究
“稳定冻结谱上的非模态放大”，不支持宣布存在已收敛的冻结谱不稳定，更不支持宣布已经构造出
非线性 breakdown。

默认点和全部批量产物仍强制写
`strict_pde_resolvent_validated=false`、`validated_dynamic_regrowth=false`。

## 数值合同修正

HPC 前对非模态接口作了以下审计修正：

1. resolvent 同时记录实移位和频率边界，并在粗峰附近加密频率网格；
2. propagator 在粗时间峰附近加密，拒绝时间端点峰；
3. 将 \(e^{T\alpha(A)}\) 改称 modal baseline，而不是错误的上界；
4. 检查 \(t_{\rm early}\le \tau_{\rm snap}/\nu\)，否则净代理写 `null`；
5. 早期 shearing wave 取给定区间上最乐观的
   \(\eta=\alpha t_{\rm early}/2\)；
6. 状态从 `converged` 降为 `screened`，并保存 full Galerkin 最优向量；
7. 批处理按参数去重，强制每个 worker 单线程 BLAS，保存源码/配置/产物哈希。

该阶段默认点 `A=40, tau=0.025, nu=0.01` 的历史 (L^2\to L^2) 产物保存在
[`archive/results/hpc-import/20260713T0241Z-nonmodal-grid-v1/scan-results/nonmodal_streak/aa8dee6acd4f/`](../../archive/results/hpc-import/20260713T0241Z-nonmodal-grid-v1/scan-results/nonmodal_streak/aa8dee6acd4f/)。
顶层 `results/nonmodal_streak/aa8dee6acd4f/` 已由后来的共形
(H^2\to L^2) 运行重算，两者配置摘要相同但源码哈希和数值合同不同，不应混用。
历史运行加密后的振幅峰为
\(G=2.13023\)，峰时 \(T=1.19276=0.875t_{ED}\)，零 streak 控制比为
\(3.31545\)，乐观早期净代理为 \(1.14424\)。但是 generator lift defect 为
\(0.54532\)，所以仍是 `raw_transient_candidate`。resolvent 也仍是 raw：峰落在最小实移位，
且截断、scale 漂移不受控。

## HPC 环境和可追溯性

- 入口：`xqwan@192.168.1.114`，WSL `Ubuntu-22.04` 用户 `hblu`；
- 32 CPU threads；本轮只用 CPU dense LAPACK，没有使用 RTX 5090；
- Python 3.12.12，NumPy 2.5.1，SciPy 1.18.0；
- 远端 Ruff 通过，pytest `39 passed`；
- v1 源码快照 SHA-256：
  `c3388c76b5f2f625afec39cb47be4ec2f13b978bcc220106b228603abd6d0a65`；
- v2 谱界记录快照 SHA-256：
  `d5c1345d16dc44a6a8d84b5907e871a51f1f2c1b466d0c886aac8c248f66dfa0`；
- v1 48 点结果归档 SHA-256：
  `47a08cd3f696b8b3358d36d15fb222590d5b489c7dc865802bdf0e03c56f2eae`；
- v1 加密结果归档 SHA-256：
  `52c11b18a3d624e50a4c73ad9fba9249c9165c59afa71f92a619416341231e01`；
- v2 高分辨率结果归档 SHA-256：
  `6fa71be1ede436ec2fd0d730536260dd7a620ae3265999b6ff6dad1bae795684`。

所有 manifest 中的 816 个列出产物哈希均已在回传后重新计算并通过。

## 48 点初筛

网格为

\[
A\in\{20,40,60,80\},\quad
\tau\in\{0.015,0.025,0.04\},\quad
\nu\in\{0.02,0.01,0.005,0.0025\},\quad k=1.
\]

48 点全部成功。状态统计为：47 个 raw transient、1 个 screened transient、48 个 raw
resolvent；17 个 base 截断出现正谱界，19 个峰落在时间边界。

`A>=60` 的巨大增益（最高达到 \(2.0\times10^6\)）与正谱界和时间上边界同时出现，且
profile/refinement、scale 和 transfer 检查均失败。这些点只能列为
`raw_spectral_instability_branch`，不能用来支持谱不稳定猜想。

在 base 截断保持负谱界的 `A=20,40` 分支，粗网格拟合给出
\(\beta_G\approx0.67\)--\(0.74\)，其中
\(G(\nu)\sim\nu^{-\beta_G}\)。但低 \(\nu\) 的 transfer efficiency 下降到
0.14--0.32，说明这段斜率已受到欠分辨影响。

## 三层/四层截断复核

选择 profile 最稳定的 `A=40, tau=0.015`。表中 \(N/M\) 表示 Hermite/Fourier 截断，
`ref alpha` 是下一层截断的谱界。

| \(N/M\) | \(\nu\) | base alpha | ref alpha | base \(G\) | fixed-time log drift | transfer | time boundary |
|---|---:|---:|---:|---:|---:|---:|:---:|
| 10/4 | 0.0100 | -0.40534 | -0.40664 | 2.15111 | 0.01158 | 0.953 | no |
| 10/4 | 0.0050 | -0.19845 | -0.20060 | 3.84800 | 0.01360 | 0.944 | no |
| 10/4 | 0.0025 | -0.03516 | -0.09117 | 6.21610 | 0.00876 | 0.675 | no |
| 10/4 | 0.00125 | +0.10967 | +0.04247 | 20.4985 | 0.69912 | 0.224 | yes |

在 \(\nu=0.0025\) 时，base 谱界随截断曾出现

\[
-0.0743\ (6/2),\quad +0.0670\ (8/3),\quad -0.0352\ (10/4),
\]

最高两层则都为负。因此中等幅度下目前没有可信的正谱不稳定；先前的正谱点是截断敏感的。
与此同时，最高两层的 fixed-time gain 漂移只有 0.00876，说明放大幅度比特征值符号稳定，
支持把下一步放在非模态传播而不是单个特征值追踪上。

只用三个仍处于负谱界且峰在内部的最高分辨率点
\(\nu=0.01,0.005,0.0025\)，得到

\[
\beta_G=0.7655,\qquad R^2=0.9969.
\]

但

\[
\nu G=0.02151,\ 0.01924,\ 0.01554
\]

随 \(\nu\downarrow0\) 仍在下降。对于初始 \(H^2\) 规模 \(O(\nu)\) 到固定 \(L^2\) 大小的
最直接线性匹配，理想上需要接近 \(G\gtrsim\nu^{-1}\)。当前 \(\beta_G<1\)，且只有三个
可信点，所以尚不能闭合上界构造。

## 下一步门槛

可以继续，但下一阶段不应扩大低分辨率参数网格。优先事项是：

1. 对 `A=40, tau=0.015` 建立更高截断或 matrix-free propagator，延伸负谱、内峰区间；
2. 直接计算 \(H^2\to L^2\) 奇异值，而不是只算 \(L^2\to L^2\)；
3. 用 slow-time ordered propagator 代替冻结生成元，检查最优方向在可达 streak 轨道上的迁移；
4. 显式匹配早期 shearing-wave 输出与冻结最优输入；
5. 只有在上述步骤给出接近 \(\nu^{-1}\) 的稳定增益后，才进入非线性闭合。

因此当前回答是：猜想可以继续，且已经找到一个比冻结特征值更可信的数值方向；但现有结果仍是
有限维筛选，不能称为定理证据或动态 regrowth 验证。
