# 匹配条带破裂猜想

## 方程与分解

对平面 Couette 基流 $U_C=(y,0,0)$，令 $v=U_C+u$。扰动满足

$$
\partial_tu+y\partial_xu+u^2e_1+u\cdot\nabla u+\nabla p
=\nu\Delta u,
\qquad \nabla\cdot u=0.
$$

令 $P_0$ 为 $x$ 平均、$P_{\ne0}=I-P_0$，并记

$$
q(t)=P_{\ne0}u(t).
$$

$P_0(u^2,u^3)$ 是 rolls，$P_0u^1$ 是 streak，$q$ 是 waves。流向无关流形记为

$$
\mathcal M_{\mathrm{streak}}=\{u:P_{\ne0}u=0\}.
$$

## 阈值与版本不可混用

对散度为零的初值 $u_0\in H^2$，记 $T_*(u_0,\nu)$ 为 $H^2$ 强解的最大存在时间。本页
所有阈值均取值于扩展非负实数 $[0,+\infty]$，并统一约定
$\inf\varnothing:=+\infty$。

给定输出空间 $Y$ 和固定 $\delta>0$，偏离阈值为

$$
r_{\mathrm{exc}}(\nu,\delta)
=\inf\left\{\|u_0\|_{H^2}:u_0\in H^2,\ \nabla\cdot u_0=0,\quad
\sup_{0\le t<T_*(u_0,\nu)}\|u(t)\|_Y\ge\delta\right\}.
$$

它允许解始终位于 $\mathcal M_{\mathrm{streak}}$，因此不能代表三维 breakdown。持续湍流阈值
还要求长时间非层流动力学；它依赖计算区域、观察时长和湍流判据，也不属于这里的定义。

## 历史版本 1：原条件与证否状态

固定 $a_0,\delta_0>0$，并固定一条只满足 $\eta_\nu\to0$ 的序列。历史版本 1 的可行集由
所有散度为零的 $u_0\in H^2$ 组成，并要求存在 $0<t_1<t_2<T_*(u_0,\nu)$ 使

$$
\|q(t_1)\|_{L^2}\le\eta_\nu,
\qquad
\|P_0u^1(t_2)\|_{L^2}\ge a_0,
\qquad
\|q(t_2)\|_{L^2}\ge\delta_0.
$$

把原来被压掉的速率依赖恢复出来，历史阈值记为

$$
r_{\mathrm{br},1}^{H^2}(\nu;a_0,\delta_0,\eta)
=\inf\left\{\|u_0\|_{H^2}:u_0\text{ 满足上述版本 1 条件}\right\}.
$$

原先的双边断言不能再列为未解决工作猜想。不闭合原文首先需区分以下两个主要读法：

- 若断言对每条固定的 $\eta_\nu\to0$ 都成立，则它是假的。允许取
  $\eta_\nu\equiv0$；早期条件迫使 $q(t_1)=0$，流向无关流形的前向不变性又迫使
  $q(t_2)=0$，所以可行集为空且
  $r_{\mathrm{br},1}^{H^2}(\nu;a_0,\delta_0,\eta=0)=+\infty$，不可能满足任何有限的
  $C\nu$ 上界。
- 若 $\eta_\nu$ 代表一条预先选定却未写出的正速率，则原展示式压掉了一个既未命名也未量化的
  自由参数，因此不是闭合命题。另加正性条件会定义新问题，不能改变零序列对原文字面的证否。

还可以另行断言“存在一条 $\eta_\nu\to0$ 使双边估计成立”，或者对某个最终严格为正的速率类写出
一致量词与常数依赖；这些选择都会改变参数域或量词次序，因而是其他新命题，不是历史版本 1
原文的隐含结论。

完整的平移差能量估计、Grönwall 链和边界压力测试见
[版本 1 零序列 C4 审计](../research-log/2026-07-13-conjecture-quantifier-audit.md)。该逻辑反例不使用
任何数值计算。

## 修复版本 2：相对衰减事件

在令 $\nu\to0$ 之前，彼此独立地固定

$$
a_0>0,\qquad \delta_0>0,\qquad 0<\theta<1.
$$

定义闭合事件

$$
\begin{aligned}
\mathcal B_\theta(\nu;a_0,\delta_0)=\{u_0\in H^2:\;&\nabla\cdot u_0=0,\quad q(0)\ne0,\\
&\exists\ 0<t_1<t_2<T_*(u_0,\nu)\ \text{使}\\
&\|q(t_1)\|_{L^2}
  \le\theta\min\{\|q(0)\|_{L^2},\delta_0\},\\
&\|P_0u^1(t_2)\|_{L^2}\ge a_0,\quad
  \|q(t_2)\|_{L^2}\ge\delta_0\}.
\end{aligned}
$$

修复后的阈值为

$$
r_{\mathrm{br},\theta}^{H^2}(\nu;a_0,\delta_0)
=\inf_{u_0\in\mathcal B_\theta(\nu;a_0,\delta_0)}\|u_0\|_{H^2}.
$$

每条可行轨道在端点比较意义下都具有从 $0$ 到 $t_1$ 的严格净衰减，以及从 $t_1$ 到 $t_2$
的严格净再增长；这里不声称 $[0,t_1]$ 或 $[t_1,t_2]$ 上的范数单调。事实上，
$q(0)\ne0$ 与 $\theta<1$ 给出

$$
\|q(t_1)\|_2\le\theta\|q(0)\|_2<\|q(0)\|_2,
\qquad
\|q(t_1)\|_2\le\theta\delta_0<\delta_0\le\|q(t_2)\|_2.
$$

此外 $q(t_1)$ 不可能精确为零：否则版本 1 审计中的同一前向不变性论证给出
$q(t_2)=0$，与后期条件矛盾。因此每个见证实际满足
$0<\|q(t_1)\|_2<\min\{\|q(0)\|_2,\|q(t_2)\|_2\}$。

## 版本 2 工作猜想与精确量词

**修复后的版本 2 工作猜想（未解决）。** 对上述固定区域、固定非齐次 $H^2$ 范数及预先固定的
$a_0,\delta_0,\theta$，有

$$
\exists\ \nu_0\in(0,1],\quad
\exists\ 0<c\le C<\infty,\quad
\forall\ \nu\in(0,\nu_0):\qquad
c\nu\le r_{\mathrm{br},\theta}^{H^2}(\nu;a_0,\delta_0)\le C\nu.
$$

$c,C,\nu_0$ 只能依赖固定区域、固定范数和 $a_0,\delta_0,\theta$，不能依赖 $\nu$。初值见证
$u_0$ 及其 $t_1,t_2$ 可以依赖 $\nu$；这里也不声称 $\theta\to0$ 时的一致性。预期尺度
$t_1\sim\nu^{-1/3}$、$t_2\sim\nu^{-1}$ 仅是机制启发，不是事件定义、量词或已经证明的时间界。

## 已知端与缺失端

**已知下界（本仓库复用链 C4；原论文全证明仅 C2）。** Wei--Zhang 的 Theorem 1.1、
Remark 1 与局部适定性命题已经在同一单位周期无壁区域、同一非齐次 $H^2$ 范数下完成兼容性
核查。版本 2 在 $t_2$ 的两个输出还给出正交分解

$$
\begin{aligned}
\|u(t_2)\|_2^2
&=\|P_0u(t_2)\|_2^2+\|P_{\ne0}u(t_2)\|_2^2\\
&\ge\|P_0u^1(t_2)\|_2^2+\|q(t_2)\|_2^2
\ge a_0^2+\delta_0^2.
\end{aligned}
$$

所以 [弱偏离阈值定理](../theory/weak-excursion-threshold.md) 直接推出

$$
r_{\mathrm{br},\theta}^{H^2}(\nu;a_0,\delta_0)
\ge c_{\mathrm{exc}}\!\left(\sqrt{a_0^2+\delta_0^2}\right)\nu.
$$

Chen--Wei--Zhang 的有限 no-slip 通道结果属于另一区域，不参与这里的常数链。修复后的版本 2
只缺同一 $H^2$ 框架中的匹配上界构造。

**数值机制线索。** Lower-branch 相干结构、edge tracking 和 minimal-seed 计算支持
roll--streak--wave 图景，但常用能量范数和有限计算盒不能直接确定修复后的版本 2 工作猜想中的
$H^2$ 指数。这些结果不参与版本 1 的逻辑证否。

**文献核查结论（截至 2026-07-13）。** 没有找到在同一区域、同一非齐次 $H^2$ 输入和版本 2
事件下证明 $r_{\mathrm{br},\theta}^{H^2}(\nu;a_0,\delta_0)\lesssim\nu$ 的论文。BGM
above-threshold 严格到达与 $\nu$ 无关的固定小幅 $O(c_0)$ streak，但把二次失稳留作预期步骤；
二维动态失稳、neutral embedded mode、无界 Orr--push-over 和多 wave QL--VWI 结果提供方法与
候选机制，均不满足版本 2 的完整接口。逐篇假设、数值范数与可迁移边界见
[理论与数值文献更新](../literature/2026-07-13-theory-numerics-update.md)。

**有限维候选族筛选。** 对 total-target RNL 的 $C=30$ peak-streak snapshot、
$\nu\in\{0.02,0.01,0.005\}$、首个非零流向 wave 和当前对称截断，冻结计算的 exact
$H^2\to L^2$ 曲线从 $t=0$ 起严格下降，full--zero 最大相对瞬态效应不超过
$3.81\times10^{-8}$，低于预设 $10^{-5}$ materiality 门；谱结果则因 eigenvector tail
未过门而仍是 raw。完整有限维产物见
[`45d0d0da69a4`](../../results/rnl_frozen_analysis/45d0d0da69a4/)。因此只退出当前
peak-streak wave-only 候选分支；该计算只是修复后的版本 2 工作猜想的机制筛选，既不排除其他
可达 snapshot、模态或 roll+wave 联合 full-orbit 机制，也不构成版本 1 逻辑反例的证据。

**未解决的匹配端。** 修复后的版本 2 工作猜想需要构造 $O(\nu)$ 初值，使 waves 先受到增强
耗散，随后由动态 streak 重新增长到固定尺度。决定性数值量不是后期最优增益本身，而是“早期
残余 wave 到后期增长子空间的交接系数”与 time-ordered 增益的净乘积；冻结正特征值、
resolvent 或有限时 SVD 都只能提供其中一部分。

## 版本 2 可能的证否形态

修复后的尺度也可能带对数损失 $\nu|\log\nu|^p$，或变为 $\nu^\beta$、$\beta<1$。固定周期
流向的最小波数与无限流向区域的长波自由度还可能产生不同指数。任何证明或反例都必须明确区域
尺度是否随 $\nu$ 变化。
