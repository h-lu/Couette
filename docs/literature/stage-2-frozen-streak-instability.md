# 阶段 2 文献核查：冻结 streak 的谱与非模态失稳

## 结论

截至 2026-07-13，没有找到可直接移植到
\(\mathbb T_x\times\mathbb R_y\times\mathbb T_z\)、单位周期、非齐次 \(H^2\) 输入的冻结
streak 谱失稳定理。有壁 Couette/channel 文献充分支持 sinuous/varicose 二次失稳与强非模态
增长，但其中的 13%--25% streak 阈值使用壁面速度和半峰峰值归一化，不能换算成本仓库的
streak-\(L^2\) 或初值-\(H^2\) 常数。

对当前区域最接近的是 Oxley--Kerswell (2025) 的无界常剪切
\(U=y+\beta\cos(k_z z)\)。其简化无粘模型揭示 streak--Orr 与 push-over 的反馈；加入持续
shearing 和黏性后，长期行为可以只有瞬态增长而没有普通冻结谱失稳。因此本轮必须把传播子与
能量生产分解放在与谱同等、且实际更优先的位置。Li--Ren--Wang--Zhang (2026) 还表明二维
neutral embedded eigenvalue 即使没有正实部谱点，也能以存在性方式实现任意预先指定的有限
非正规增长；这不能移植为三维定理，但要求数值筛选保留 near-neutral、defective 和
resolvent 诊断。跨理论与数值主线的完整核查见
[2026-07-13 理论与数值文献更新](2026-07-13-theory-numerics-update.md)。

## 关键来源与可迁移边界

| 来源 | 论文中的对象与结论 | 当前可复用内容 | 不能移植的内容 |
|---|---|---|---|
| [Reddy et al. (1998)](https://doi.org/10.1017/S0022112098001323) | 有壁 Couette/Poiseuille；对最优 roll 生成的冻结 streak 做 Floquet 特征值分析 | 真实可达 profile、侧带和流向波数联合扫描 | 有壁临界 roll 幅值及其 \(Re^{-1}\) 常数 |
| [Cossu et al. (2011)](https://doi.org/10.1063/1.3614480) | 有壁 Couette；谱稳定 streak 也可由有限 wave 的二次瞬态增长触发 breakdown | streak 与 wave 必须联合筛选，不能只最大化 streak | 25%、13%、4% 的速度幅值阈值 |
| [Park et al. (2011)](https://doi.org/10.1016/j.crme.2010.10.012) | 有壁/eddy-viscosity Couette；fundamental sinuous 分支最先失稳 | 优先检查 sinuous 和有限 \(k_x\) 带 | 壁距、摩擦速度与 eddy viscosity 标度 |
| [Karp--Cohen (2017)](https://doi.org/10.1017/jfm.2016.874) | 缓慢演化 Couette streak 的二次稳定性与 DNS | snapshot 应同时按最大剪切和 inflection 位置筛选 | 最大 streak 能量等同于最危险 profile 的推断 |
| [Schoppa--Hussain (2002)](https://doi.org/10.1017/S002211200100667X) | 近壁冻结 streak；多数谱稳定 profile 仍有强瞬态增长 | 负谱界不能淘汰非模态 breakdown 路线 | 近壁统计比例与经验强度阈值 |
| [Hœpffner et al. (2005)](https://doi.org/10.1017/S0022112005005203) | 冻结边界层 streak 上的 propagator/SVD | sinuous/varicose 传播子与能量预算 | 边界层 profile 和 \(10^3\) 量级增益 |
| [Markeviciute--Kerswell (2024)](https://doi.org/10.1017/jfm.2024.671) | 两阶段“先造 streak、再冻结传播”；push-over 是主要增益通道 | 分离 push-over 与 lift-up 的诊断 | 湍流 channel 的经验增益门槛 |
| [Oxley--Kerswell (2025)](https://doi.org/10.1017/jfm.2025.10571) | 无界 \(U=y+\beta\cos(k_z z)\)；限制 \(k_x,k_z=O(1)\) 时能量增益 \(G\sim e^{C\sqrt{Re}}\)，持续 shearing 下为瞬态机制 | 当前区域最接近的方法；优先计算 \(k_x=1\) 与 \(m\leftrightarrow m\pm2\) | streak 外加，且在目标无界 \(y\) 域非 \(H^2\)；无约束最优为 \(k_x,k_z=O(Re)\)、\(G\sim e^{CRe}\)、\(T=O(1)\)，不是当前固定尺度 |
| [Li--Ren--Wang--Zhang (2026)](https://arxiv.org/abs/2602.07807) | 对任意预先指定的有限 \(M\)，存在归一化数据和时间使二维 Euler 涡量增益 \(\ge M\)；多重情形对某些数据线性随时间增长 | 正谱点之外检查近中性、特征向量条件和 resolvent；负谱界不能排除增长 | 存在性结论、固定二维背景与涡量范数；无三维可达性、统一 \(M(\nu)\) 或非线性闭合 |

这里的方法复用置信度为 C3：已经核对论文对象、主要数值结论和适用边界，但没有形成可直接
复用的定理或常数链。

## dangerous-snapshot selectors 的证据等级

下一轮沿可达 RNL 轨道做多样化选时，而不是宣称已经定义了“最危险 streak”。四个 selector
的证据等级不同：

| selector | 文献依据 | 本仓库中的严格名称与边界 |
|---|---|---|
| \(\max\lvert S_y\rvert\) | [Karp--Cohen (2017)](https://doi.org/10.1017/jfm.2016.874) 报告最危险二级扰动更对应强 wall-normal shear/inflection，而非最大 streak 能量；[Hœpffner et al. (2005)](https://doi.org/10.1017/S0022112005005203) 的二级最优也局域于高剪切区 | `literature-motivated shear selector`；有壁定性依据，不迁移阈值 |
| \(\max\lvert S_z\rvert\) | [Oxley--Kerswell (2025)](https://doi.org/10.1017/jfm.2025.10571) 的无界 streaky shear 把 push-over 与 spanwise shear、spanwise inflection 联系起来 | 当前区域最接近的机制依据；其 profile 无 \(y\) 局域结构，不能覆盖一般 \(S(y,z)\) |
| 同轴曲率变号强度 | [Ricco--Luo--Wu (2011)](https://doi.org/10.1017/jfm.2011.41) 把瞬时 inflection 作为非定常 streak 失稳的 precursor，同时强调稳态一维判据不能直接套用 | `same-axis curvature-sign-change proxy`；\(\sqrt{[\max K]_+[-\min K]_+}\) 是本仓库排序代理，不是 Rayleigh/Fjørtoft 判据，也不证明连续符号变化 |
| \(\|S\|_2\|q\|_2\) | [Cossu et al. (2011)](https://doi.org/10.1063/1.3614480) 支持在 streak 与二级扰动的二维幅值平面联合筛选；[Rabin--Caulfield--Kerswell (2012)](https://doi.org/10.1017/jfm.2012.417) 支持用完整非线性状态和目标时间筛选 | `coexistence/diversity heuristic`；没有文献支持特定乘积形式，不能称 instability score 或 threshold |

[Wang--Mao--Zaki (2019)](https://doi.org/10.1017/jfm.2019.91) 中 streak 幅值峰与下游增强的
失稳并不重合，直接支持扫描 profile 形状而非只取能量峰。反过来，这些结果也不证明最大能量
时刻必然不危险；因此保留 peak-streak 作为对照，而不是预设排序答案。

冻结解释还必须比较波增长时间与 profile 演化时间。[Vaughan--Zaki
(2011)](https://doi.org/10.1017/jfm.2011.177) 和 [Cossu--Chevalier--Henningson
(2007)](https://doi.org/10.1063/1.2736678) 都说明非定常性可改变二级增长/临界行为。工件应记录
\(t_{\rm gain}/t_{\rm profile}\)；若该比值不够小，只能升级到 time-ordered propagator，不能
把冻结结果当作准稳态轨道结论。

## 对当前 total-target RNL profile 的直接含义

total-target seed 的首个 Reynolds-stress streak 位于 spanwise mode \(2\)，而首个待检 wave
取 streamwise mode \(1\)。单位周期下

\[
\frac{k_z}{k_x}=\frac{4\pi}{2\pi}=2,
\]

落在 Oxley--Kerswell 简化机制的 push-over 主导波数区。这个比值只决定优先检查的耦合扇区；
当前 profile 在 \(y\) 上局域且幅值很小，不能由此推出正特征值或特定增益。

除 \(\|S\|_2\) 外，snapshot artifact 应记录
\(\|S\|_\infty,\|S_y\|_\infty,\|S_z\|_\infty\) 和 roll 大小。对特征向量或传播子最优向量
还应分解

\[
P_y=-\operatorname{Re}\int \bar u v(1+S_y),\qquad
P_z=-\operatorname{Re}\int \bar u wS_z,\qquad
D=-\nu\|\nabla q\|_2^2.
\]

其中 \(P_z\) 是 push-over/spanwise-shear 通道的直接诊断。第一轮固定 \(k_x=1\)，保留足够的
spanwise 侧带使 \(m\leftrightarrow m\pm2\) 不在截断边界；随后才扩展到其他流向模态和对称
扇区。

## 验收纪律

1. 正实部有限矩阵特征值仍须通过 Hermite/Fourier、scale、提升 residual 和尾项检查；无界
   Couette 的 \(-i\alpha y\) 使单个右端特征值特别容易受截断影响。
2. 负谱界不能结束该分支；必须计算 finite-time \(L^2\to L^2\) 与 exact
   \(H^2\to L^2\) propagator，并与零 streak 控制组比较；同时记录最靠近虚轴的谱点、
   左右特征向量条件、最小奇异值和 resolvent 峰，避免漏掉 near-neutral/defective 通道。
3. 即使冻结传播有增益，还要核查增益时间短于 snapshot 的显著演化时间；否则必须升级为
   time-ordered/full-orbit propagator。
4. 文献的百分比幅值和有壁经验增益只作机制提示，不进入本猜想的常数链。

## total-target peak-streak artifact 的解释

RNL peak-streak 冻结产物
[`45d0d0da69a4`](../../results/rnl_frozen_analysis/45d0d0da69a4/) 对
\(\nu=0.02,0.01,0.005\) 得到 full 谱界 base/refined 分别为
\((-1.123,-1.177)\)、\((-0.5637,-0.5926)\)、\((-0.2821,-0.2968)\)。但所有谱项都因
eigenvector tail 未过门而只能保留为 raw；特别是 full--zero 谱通道仍是
`unresolved_participant_screen`，不能用其极小有限矩阵差值作谱稳定结论。

更可靠的 exact \(H^2\to L^2\) 曲线在
\(t/t_{ED}=0,0.001,0.003,0.01,0.03,0.1,0.25,\ldots,2.5\) 上严格递减，峰值均在
\(t=0\)，base/refined 增益为 \(0.024609/0.024641\)。full--zero 最大相对瞬态效应不超过
\(3.81\times10^{-8}\)，低于 \(10^{-5}\) materiality 门。只有 \(\nu=0.005\) 的 numerical
abscissa 为正；预算显示这是 base Couette 的 \(P_C\approx0.460\) 超过
\(D\approx0.287\)，而 streak \(P_y\approx-1.45\times10^{-8}\) 略微稳定化。

pure/full 的事后 Duhamel 连续/条件公式 collocation 代入值约为
\(6\times10^{-5}\)--\(8\times10^{-5}\) 与
\(4\times10^{-4}\)--\(1.3\times10^{-3}\)；它们尚不是连续 \(L^\infty\) 证书，只作量级
诊断，不能证明直接 SVD 对照中的
\(10^{-8}\) 差异。这个结果与文献中“最大 streak 未必是最危险 profile”一致：当前
peak-streak wave-only 分支可以退出，但应继续扫描最大局部剪切、拐点和
streak--wave product snapshots，随后进入 \(O(\nu)\) roll+wave 联合 full-orbit 路线。
