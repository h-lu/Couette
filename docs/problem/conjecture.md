# 匹配条带破裂猜想

## 方程与分解

对平面 Couette 基流 $U_C=(y,0,0)$，令 $v=U_C+u$。扰动满足

$$
\partial_tu+y\partial_xu+u^2e_1+u\cdot\nabla u+\nabla p
=\nu\Delta u,
\qquad \nabla\cdot u=0.
$$

令 $P_0$ 为 $x$ 平均、$P_{\ne0}=I-P_0$。$P_0(u^2,u^3)$ 是 rolls，$P_0u^1$
是 streak，$P_{\ne0}u$ 是 waves。流向无关流形记为

$$
\mathcal M_{\mathrm{streak}}=\{u:P_{\ne0}u=0\}.
$$

## 三种阈值不可混用

给定输出空间 $Y$ 和固定 $\delta>0$，偏离阈值为

$$
r_{\mathrm{exc}}(\nu,\delta)
=\inf\left\{\|u_0\|_{H^2}:\sup_{t\ge0}\|u(t)\|_Y\ge\delta\right\}.
$$

它允许解始终位于 $\mathcal M_{\mathrm{streak}}$，因此不能代表三维 breakdown。

记 $T_*(u_0,\nu)$ 为 $H^2$ 强解的最大存在时间。对固定 $a_0,\delta_0>0$ 和满足
$\eta_\nu\to0$ 的序列，定义 $r_{\mathrm{br}}^{H^2}(\nu)$ 为所有以下初值范数的下确界：
存在 $0<t_1<t_2<T_*(u_0,\nu)$ 使

$$
\|P_{\ne0}u(t_1)\|_{L^2}\le\eta_\nu,
$$

而

$$
\|P_0u^1(t_2)\|_{L^2}\ge a_0,
\qquad
\|P_{\ne0}u(t_2)\|_{L^2}\ge\delta_0.
$$

这里把整条 $\eta_\nu$ 序列视为定义的一部分并在 $\nu\to0$ 前固定；本页的 $c,C$ 可以依赖
$a_0,\delta_0$ 和这条固定序列，但不依赖 $\nu$。若要对一类 $\eta_\nu$ 一致断言，必须另行
写明量词和常数依赖。

上述宽松定义保留用于与已有讨论对照。主线构造采用参数化的非退化事件
\(\mathcal B_{\rho,\mathbf c,\mathbf C}(\nu;a_0,\delta_0)\)：取固定
\(0<\rho<1\)、\(0<c_1<C_1\) 和 \(0<c_2<C_2\)，要求

\[
c_1\nu^{-1/3}\le t_1\le C_1\nu^{-1/3},\qquad
c_2\nu^{-1}\le t_2\le C_2\nu^{-1},
\]

并将第一条衰减条件改写为相对初始波的条件
\[
\|P_{\ne0}u(t_1)\|_{L^2}
\le \rho\,\|P_{\ne0}u_0\|_{L^2}.
\]
这样不会因选择一个比初始波幅大得多的 \(\eta_\nu\) 而使“先衰减”在 \(t_1\approx0\)
处退化。除非另行说明，\(a_0,\delta_0\) 只取阶段 1 可兼容的充分小固定常数。

当前事件严格说是“波—条带共存”事件；它本身不证明波由 streak 触发，也不证明非线性退出。
需要机制结论时，另加 roll\(\to\)streak 的生产积分、波相对 \(t_1\) 的增长比，或
mean--wave 反馈条件，而不把这些条件默认为上述定义的推论。

持续湍流阈值还要求长时间非层流动力学；它依赖计算区域、观察时长和湍流判据，不属于首个目标。

## 猜想

**工作猜想。** 对固定区域、固定 $H^2$ 范数和上述破裂判据，存在与 $\nu$ 无关的
$c,C>0$，使

$$
c\nu\le r_{\mathrm{br}}^{H^2}(\nu)\le C\nu.
$$

预期时间尺度是 $t_1\sim\nu^{-1/3}$ 和 $t_2\sim\nu^{-1}$。

## 已知端与缺失端

**可直接推论（本仓库复用链 C4；原论文全证明仅 C2）。** Wei--Zhang 的 Theorem 1.1、
Remark 1 与局部适定性命题
已经在同一单位周期无壁区域、同一非齐次 $H^2$ 范数和 streak-$L^2$ 输出下完成兼容性核查，
因此 $r_{\mathrm{br}}^{H^2}(\nu)\ge c\nu$。完整常数链见
[弱偏离阈值定理](../theory/weak-excursion-threshold.md)。Chen--Wei--Zhang 的有限 no-slip
通道结果属于另一区域，不参与这里的常数链。

**数值证据。** Lower-branch 相干结构、edge tracking 和 minimal-seed 计算支持 roll–streak–wave
机制，但常用能量范数和有限计算盒不能直接确定本定义中的 $H^2$ 指数。

**文献核查结论（截至 2026-07-13）。** 没有找到在同一区域、同一非齐次 $H^2$ 输入和上述
breakdown 事件下证明 $r_{\mathrm{br}}^{H^2}(\nu)\lesssim\nu$ 的论文。BGM above-threshold
严格到达与 $\nu$ 无关的固定小幅 $O(c_0)$ streak，但把二次失稳留作预期步骤；二维动态失稳、
neutral embedded mode、无界 Orr--push-over 和多 wave QL--VWI 结果提供方法与候选机制，
均不满足本命题的完整接口。
逐篇假设、数值范数与可迁移边界见
[理论与数值文献更新](../literature/2026-07-13-theory-numerics-update.md)。

**有限维候选族筛选。** 对 total-target RNL 的 \(C=30\) peak-streak snapshot、
\(\nu\in\{0.02,0.01,0.005\}\)、首个非零流向 wave 和当前对称截断，冻结计算的
exact \(H^2\to L^2\) 曲线从 \(t=0\) 起严格下降，full--zero 最大相对瞬态效应不超过
\(3.81\times10^{-8}\)，低于预设 \(10^{-5}\) materiality 门；谱结果则因 eigenvector
tail 未过门而仍是 raw。完整有限维产物见
[`45d0d0da69a4`](../../results/rnl_frozen_analysis/45d0d0da69a4/)。因此只退出当前
peak-streak wave-only 候选分支；这不排除其他可达 snapshot、模态或 roll+wave 联合
full-orbit 机制，也不改变上述下界或工作猜想。

**工作猜想。** 缺失的是同一 $H^2$ 框架中的上界构造：waves 必须先受到增强耗散，随后由动态
streak 重新增长到固定尺度。决定性数值量不是后期最优增益本身，而是“早期残余 wave 到后期
增长子空间的交接系数”与 time-ordered 增益的净乘积；冻结正特征值、resolvent 或有限时 SVD
都只能提供其中一部分。

## 可能的反例形态

核心尺度也可能带对数损失 $\nu|\log\nu|^p$，或变为 $\nu^\beta$、$\beta<1$。固定周期流向的
最小波数与无限流向区域的长波自由度还可能产生不同指数。任何证明必须明确区域尺度是否随 $\nu$
变化。
