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
能量生产分解放在与谱同等、且实际更优先的位置。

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
| [Oxley--Kerswell (2025)](https://doi.org/10.1017/jfm.2025.10571) | 无界 \(U=y+\beta\cos(k_z z)\)；streak--Orr/push-over 协同，持续 shearing 下为瞬态机制 | 当前区域最接近的方法；优先计算 \(k_x=1\) 与 \(m\leftrightarrow m\pm2\) | 纯余弦、无 \(y\) 局域 profile 的闭式简化阈值 |

这里的方法复用置信度为 C3：已经核对论文对象、主要数值结论和适用边界，但没有形成可直接
复用的定理或常数链。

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
   \(H^2\to L^2\) propagator，并与零 streak 控制组比较。
3. 即使冻结传播有增益，还要核查增益时间短于 snapshot 的显著演化时间；否则必须升级为
   time-ordered/full-orbit propagator。
4. 文献的百分比幅值和有壁经验增益只作机制提示，不进入本猜想的常数链。
