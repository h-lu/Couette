# 2026-07-13 理论与数值文献更新

> **量词审计后勘误。** 本文的论文检索、来源等级、机制比较和数值结论仍然有效；下文原先未版本化
> 的 breakdown 阈值现统一写作修复后的版本 2 阈值
> \(r_{\mathrm{br},\theta}^{H^2}(\nu;a_0,\delta_0)\)。历史版本 1 已由独立的
> [零序列量词审计](../research-log/2026-07-13-conjecture-quantifier-audit.md)证否，不能与版本 2 的
> 开放匹配上界混用。

## 检索对象与证据纪律

本轮只追踪与下列命题接口直接相关的理论、渐近、数值和实验研究：

\[
\Omega=\mathbb T_x\times\mathbb R_y\times\mathbb T_z,
\qquad
\|u_0\|_{H^2}=O(\nu),
\]

其中非零流向 wave 必须先变小，随后在由同一初值动态生成的强 streak 上重新增长到固定
\(L^2\) 尺度。有限通道、能量范数、外力维持、固定 streak、二维剪切和湍流统计结果只作
机制或方法证据，不进入本仓库的常数链。

证据等级沿用 PaperAssetPack 约定：C1 表示来源和版本已确认，C2 表示定理或数值陈述已归一化，
C3 表示证明或算法依赖已理解到模块层，C4 表示目标复用所需的关键假设已经局部核查。这里没有
C5 独立重构或 C6 形式化验证。

## 结论

**可直接推论（C4）。** Wei--Zhang 的 Theorem 1.1、Remark 1 和 Proposition 2.1 已经在
完全相同的单位周期无壁区域与非齐次 \(H^2\) 约定下闭合稳定端，因此

\[
r_{\mathrm{br},\theta}^{H^2}(\nu;a_0,\delta_0)\ge c\nu.
\]

论文摘要中“确认 transition threshold conjecture”的表述采用的是物理文献中的稳定阈值
语义，不能自动升级为本仓库要求 wave regrowth 的上界。

**文献核查结论。** 截至 2026-07-13，本轮没有找到在同一区域、同一非齐次 \(H^2\) 输入和
同一 breakdown 事件下构造 \(O(\nu)\) 初值并证明

\[
r_{\mathrm{br},\theta}^{H^2}(\nu;a_0,\delta_0)\le C\nu
\]

的论文。这个“没有找到”是对下列主来源和引用链的检索结论，不是对全部数学文献的形式完备性
证明。

**版本 2 工作猜想。** 当前证据没有判定匹配尺度
\(r_{\mathrm{br},\theta}^{H^2}(\nu;a_0,\delta_0)\asymp\nu\)，但也不足以宣布 sharpness。严格
缺口已经缩小为：可达且非自治的 streak 必须把增强耗散后的同一残余 wave 对齐到后期增长子空间，
并在非线性误差失控前恢复固定 \(L^2\) 大小。

## 严格理论主线

| 来源 | 论文明确给出的结果 | 可复用部分 | 不能迁移的部分 | 等级 |
|---|---|---|---|---|
| [Wei--Zhang (2021)](https://doi.org/10.1002/cpa.21948), Theorem 1.1、Remark 1、Proposition 2.1 | \(\mathbb T\times\mathbb R\times\mathbb T\) 上非齐次 \(H^2\) 的 \(O(\nu)\) 全局稳定、增强耗散和 lift-up 控制 | 本仓库版本 2 的 \(r_{\mathrm{br},\theta}^{H^2}\gtrsim\nu\) 常数链 | 不构造 wave 再增长或 basin 上界 | C4：目标假设已核 |
| [BGM II](https://arxiv.org/abs/1506.03721), Theorem 1 | 在精确区域中把充分光滑/Gevrey 数据追踪到 \(T_F\sim\epsilon^{-1}\)，非零模先减弱，lift-up 对适当数据可产生与 \(\nu\) 无关的固定小幅 \(O(c_0)\) streak | “早期 wave 衰减 + 可达固定小幅 streak”的严格背景；\(\epsilon=C\nu\) 落在其参数范围 | 不能继续跟踪到与 Couette 同阶的 streak；二次失稳只被列为预期阶段 | C3：定理块与边界已核 |
| [Li--Masmoudi--Zhao (2024)](https://doi.org/10.1002/cpa.22183), Theorem 1.1 | 二维临界 \(H_x^1L_y^2\) 中证明尖锐 \(\nu^{1/2}\) 失稳和瞬态指数增长，不依赖特征值或伪谱 | 动态背景上的传播子下界与非线性 bootstrap 模板 | 二维、临界涡度拓扑；没有三维 lift-up/streak 回路 | C3：方法依赖已理解 |
| [Li--Zhao (2025)](https://doi.org/10.1016/j.matpur.2025.103724), Theorem 1.1、Remarks 1.4--1.5 | 构造二维无边界热演化 shear，在 \(t\asymp\nu^{-1}\) 从 Rayleigh 谱稳定经过 embedded mode 进入谱不稳定 | “背景先演化、随后失稳”的无壁构造模板；临界波数 continuation 可用于 shape design | 背景不是三维 lift-up 可达 streak；无外力非线性增长仍被列为未来工作 | C3：定理与构造主线已核 |
| [Li--Ren--Wang--Zhang (2026)](https://arxiv.org/abs/2602.07807), Theorems 1.2--1.3、Corollary 1.6 | 对任意预先指定的有限 \(M\)，存在归一化数据和时间使二维 Euler 的 \(L^\infty/L^2\) 涡量增益 \(\ge M\)；多重情形对某些数据线性随时间增长；固定增益在充分小黏性下保留 | 说明“无正实部特征值”不能排除强非正规增长；应检查近中性、近缺陷和 resolvent 条件 | 存在性结论、固定二维 shear 与涡量范数；没有统一的 \(M(\nu)\)、三维可达性或非线性闭合 | C2：主陈述已核，未审计全证明 |

BGM II 因而只闭合下图的前半段：

\[
O(\nu)\text{ 光滑初值}
\longrightarrow
\text{早期非零模减弱}
\longrightarrow
\text{可达与 }\nu\text{ 无关的固定小幅 streak}
\quad\not\Longrightarrow\quad
\text{固定尺度 wave regrowth}.
\]

## 冻结谱、非模态与动态 streak

| 来源 | 论文中的机制 | 对当前计算的含义 | 关键边界 | 等级 |
|---|---|---|---|---|
| [Chapman (2002)](https://doi.org/10.1017/S0022112001006255) | 有壁 Couette 的形式渐近给出 \(O(Re^{-1})\) roll、\(t=O(Re)\) lift-up 和后续二次失稳路线 | 支持 \(O(\nu)\) 候选尺度及慢变 streak 窗口 | 形式分析；没有跟踪同一初始 wave 的长期存活与投影 | C3 |
| [Cossu et al. (2011)](https://doi.org/10.1063/1.3614480) 与 [Karp--Cohen (2017)](https://doi.org/10.1017/jfm.2016.874) | 先生成 transient streak，再研究二次扰动；最大 streak 不必是最危险 snapshot | 沿实际 roll 轨道选时，并比较 frozen、time-ordered 与 DNS/RNL 二次 wave | 有壁、有限 \(Re\)；Cossu 在 streak 形成后重新注入 wave | C2--C3 |
| [Lozano-Durán et al. (2021)](https://doi.org/10.1017/jfm.2020.902) | 受控 DNS 中抑制瞬时模态失稳后，Orr--push-over 非模态能量提取仍可维持湍流 | 正冻结特征值不是唯一筛选器；需要 finite-time SVD、能量通道消融和 time ordering | 湍流最小通道和修改后的方程，不是层流 onset 定理 | C3 |
| [Oxley--Kerswell (2025)](https://doi.org/10.1017/jfm.2025.10571) | 对 \(U=y+\beta\cos(k_z z)\)，限制 \(k_x,k_z=O(1)\) 时，Orr 与 push-over 协同给出能量增益 \(G=E(T)/E(0)\sim e^{C\sqrt{Re}}\)，作用时间 \(O(\sqrt{Re})\) | 当前 frozen/nonmodal 最直接的无界基准；应分解 wall-normal Orr 与 spanwise push-over 生产项 | streak 从初始时刻外加，且在目标无界 \(y\) 域非 \(H^2\)；无约束最优为 \(k_x,k_z=O(Re)\)、\(G\sim e^{CRe}\)、\(T=O(1)\)，不是当前固定尺度 | C3 |
| [Song--Deguchi--Kawahara--Hwang (2026)](https://doi.org/10.1017/jfm.2026.11500) | Couette 的两波周期 QL--VWI 与已知 full-NS 轨道吻合；Poiseuille 的两/三波准周期支由降阶模型与多重临界层构造 | 单流向模 RNL 阴性后，应检查反向传播和多 wave 扇区 | Poiseuille 准周期支没有对应 full-NS 解的直接验证；也不是最小初值或 breakdown 上界 | C2 |

因此，冻结谱仍有价值：若可达 streak 在足够长窗口内存在统一正增长率，它可能提供最强的后期
放大。但负冻结谱界不能结束分支；neutral/defective 非正规增长和真正的 time-ordered 演化必须
同时检查。反过来，冻结或非模态增益本身也不等于动态上界，因为它没有验证早期末态是否落入其
最优输入子空间。

## 数值阈值和自维持证据

- [Wang--Gibson--Waleffe (2007)](https://doi.org/10.1103/PhysRevLett.98.204501) 的
  lower branch 在高 \(Re\) 下具有 \(O(1)\) streak、\(O(Re^{-1})=O(\nu)\) roll 和临界层
  弱 wave。这支持 vortex--wave 渐近目标，但相干结构本身并不是距 Couette 为 \(O(\nu)\) 的
  \(H^2\) 初值。
- [Duguet et al. (2013)](https://doi.org/10.1063/1.4817328) 在有壁有限盒和
  \(Re\le3000\) 中报告经验动能阈值 \(E_c\sim125Re^{-2.7}\)；路径依次出现 Orr、oblique
  interaction、lift-up 和 streak breakdown。其速度 \(L^2\) 幅值形式约为 \(Re^{-1.35}\)，
  不能直接与本仓库的非齐次 \(H^2\) 指数比较。
- [Alizard et al. (2021)](https://doi.org/10.1016/j.euromechflu.2020.10.004) 的单流向模
  RNL 优化得到 restricted-optimal 的有限-\(Re\) 能量拟合
  \(e_c\sim148Re^{-2.654}\)，并复现同一机制顺序，但阈值约为 full Navier--Stokes
  minimal seed 的两倍。它支持 RNL 作为候选生成器，不支持把 RNL 阈值当作原方程上界。
- [Liu et al. (2024)](https://doi.org/10.1103/PhysRevFluids.9.033901) 的实验和
  [Etchevest et al. (2026)](https://doi.org/10.1103/xcbx-h1kc) 的 Couette--Poiseuille DNS
  定量支持 lift-up、streak waviness 与 roll 反馈；后者在 \(Re=500\)--940 报告足够大时
  waviness 与 roll 的二次关系。这些结果验证 SSP 机制，但区域、基流、判据和渐近范围均不同。

有限盒能量拟合不与版本 2 下界 \(r_{\mathrm{br},\theta}^{H^2}\gtrsim\nu\) 矛盾。随 \(Re\)
局域化的 minimal seed 可以具有增长的 \(H^2/L^2\) 比；要比较指数，必须在同一物理域上直接记录
非齐次 \(H^2\) 成本、局域尺度和 wave/streak 输出。

## 决定性的净增益接口

令 \(\mathcal U_\nu(t,s)\) 是沿同一可达 roll--streak 轨道的线性 wave 传播子，\(t_*\) 是
streak 开始具备后期增长能力的时刻，\(\Pi_{\mathrm{grow}}(t_*)\) 是数值识别出的增长输入子空间。
对单位 \(H^2\) 初始 wave \(q_0\)，定义交接系数

\[
A_\nu(q_0,t_*)
=\left\|\Pi_{\mathrm{grow}}(t_*)\mathcal U_\nu(t_*,0)q_0\right\|_{L^2},
\]

令

\[
v_*(q_0)=\Pi_{\mathrm{grow}}(t_*)\mathcal U_\nu(t_*,0)q_0.
\]

对 \(v_*(q_0)\ne0\)，定义与该实际交接方向匹配的后期增益

\[
L_\nu(q_0;t_2,t_*)
=\frac{\left\|\mathcal U_\nu(t_2,t_*)v_*(q_0)\right\|_{L^2}}
{\left\|v_*(q_0)\right\|_{L^2}}.
\]

若初始 wave 只分到 \(O(\nu)\) 的 \(H^2\) 预算，并计划经这一增长子空间达到固定
\(\delta_0\)，线性候选至少需要

\[
\nu\,A_\nu(q_0,t_*)L_\nu(q_0;t_2,t_*)\gtrsim\delta_0,
\]

但这只是投影分支的必要诊断量，不是完整终态下界。事实上

\[
\begin{aligned}
\mathcal U_\nu(t_2,0)q_0
={}&\mathcal U_\nu(t_2,t_*)\Pi_{\mathrm{grow}}(t_*)
     \mathcal U_\nu(t_*,0)q_0\\
&+\mathcal U_\nu(t_2,t_*)\bigl(I-\Pi_{\mathrm{grow}}(t_*)\bigr)
     \mathcal U_\nu(t_*,0)q_0,
\end{aligned}
\]

第二项可能与第一项抵消。因此可用证书必须直接控制
\(\nu\|\mathcal U_\nu(t_2,0)q_0\|_2\)，或者用投影贡献减去一个严格更小的
complement/leakage 上界。随后还要证明非线性轨道保持这一完整下界。文献中的 frozen streak、
峰值时刻重新注波和已建立的 RNL 湍流都没有核查这个条件。算子范数
\(\|\mathcal U_\nu(t_2,t_*)\Pi_{\mathrm{grow}}(t_*)\|_{L^2\to L^2}\) 只能作为后期增益的
上包络，不能替代同一实际初值方向的完整终态。

还有一个条件性量级压力测试：若某个候选 wave 从增强耗散阶段到 \(t\sim\nu^{-1}\) 确实承受
\(e^{-c\nu^{1/3}t}\) 量级的持续损失，则其交接量可小至 \(e^{-c\nu^{-2/3}}\)。在这种前提下，
Oxley--Kerswell 的受限波数能量增益换算成速度范数后仍只有
\(e^{C\nu^{-1/2}}\) 量级，单独不足以补回损失。这个比较不是对一般
可达 streak 的定理，因为 streak 形成后 Couette 附近的统一增强耗散估计可能不再适用；它说明
必须实测或证明交接系数，而不能把两个阶段的最优增益分别计算后直接相乘。

## 对仓库路线的决定

1. 保留冻结谱筛选，但与 near-neutral/defective 指标、resolvent 和 exact \(H^2\to L^2\)
   finite-time SVD 并列，不把正特征值作为唯一判据。
2. 对同一条可达轨道比较 frozen 与 time-ordered propagator，并分别记录 Couette--Orr、
   streak wall-normal shear 和 spanwise push-over 能量生产。
3. \(A_\nu L_\nu\) 只保留为诊断分解；候选 gate 必须使用同一初值的完整终态
   \(\nu\|\mathcal U_\nu(t_2,0)q_0\|_2\)，或投影贡献减严格 complement/leakage 界。
4. peak-streak wave-only 分支保持退出；只有解析条件给出 profile、模态、相位或时间窗后，
   才定向复核 dangerous snapshots 或 roll+wave full-orbit regrowth。
5. 单流向模筛选阴性后扩展到两个或三个反向传播 wave 扇区；多 wave 只作为候选生成机制，
   仍须回到 full Navier--Stokes 与非齐次 \(H^2\) 判据验证。
6. 若扩展候选族的净增益仍不能形成随 \(\nu\) 增长的下界，应重新检验
   \(\nu|\log\nu|^p\) 或 \(\nu^\beta\)、\(\beta<1\) 等替代尺度。

## 尚未解决

- 没有可达 streak 的统一谱失稳或 time-ordered 增长下界。
- 没有早期残余 wave 到后期增长子空间的统一投影下界。
- 没有把线性净增益闭合成原 Navier--Stokes 的固定尺度非线性退出。
- 数值证据仍未覆盖无壁 \(H^2\)、多 \(\nu\)、多 wave 与 full-orbit 的联合极限。
- **版本 1 问题：**原条件只写 \(\eta_\nu\to0\)，因而允许零序列并使事件为空；这已由
  [量词审计](../research-log/2026-07-13-conjecture-quantifier-audit.md)证否。版本 2 改用固定
  \(0<\theta<1\) 的相对衰减事件，不再把 \(\eta_\nu\) 作为外部数据。
