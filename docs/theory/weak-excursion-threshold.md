# 弱偏离阈值：完整命题与兼容性核查

## 固定设定

本节固定

\[
\mathbb T=\mathbb R/\mathbb Z,
\qquad
\Omega=\mathbb T_x\times\mathbb R_y\times\mathbb T_z,
\]

所有积分使用未归一化 Lebesgue 测度，输入范数是 Wei--Zhang 使用的非齐次范数

\[
\|f\|_{H^2}=\|(I-\Delta)f\|_{L^2}.
\]

对散度为零的初值 \(u_0\in H^2(\Omega)\)，记 \(T_*(u_0,\nu)\) 为相对
Couette 流的强解最大存在时间。对 \(\delta>0\) 定义

\[
r_{\rm exc}^{\rm tot}(\nu,\delta)
=\inf\left\{\|u_0\|_{H^2}:
\sup_{0\le t<T_*}\|u(t)\|_{L^2}\ge\delta\right\},
\]

\[
r_{\rm exc}^{\rm str}(\nu,\delta)
=\inf\left\{\|u_0\|_{H^2}:
\sup_{0\le t<T_*}\|P_0u^1(t)\|_{L^2}\ge\delta\right\}.
\]

这里没有假定一般三维大数据强解全局存在；下界范围内的全局性来自稳定性定理，上界轨道的
全局性来自二维 Navier--Stokes。

## 阶段 1 定理

**可直接推论（本仓库复用链 C4；Wei--Zhang 全证明仅 C2）。** 对每个固定
\(\delta>0\)，存在与 \(\nu\) 无关的 \(c_{\rm exc}(\delta)>0\)，使

\[
r_{\rm exc}^{\rm tot}(\nu,\delta),
r_{\rm exc}^{\rm str}(\nu,\delta)
\ge c_{\rm exc}(\delta)\nu.
\]

另外存在与 \(\nu\) 无关的 \(\delta_*,C_{\rm exc}>0\)，使对每个
\(0<\delta\le\delta_*\) 及所有 \(0<\nu<1\)，

\[
c_{\rm exc}(\delta)\nu
\le r_{\rm exc}^{\rm tot}(\nu,\delta)
\le r_{\rm exc}^{\rm str}(\nu,\delta)
\le C_{\rm exc}\nu.
\]

所有常数只依赖于固定输出阈值、下面固定的二维初值和单位周期，不依赖于 \(\nu\)。该结论是
弱偏离阈值，不是三维 breakdown 阈值。

## 上界：无外力精确轨道

取非零 \(\phi\in\mathcal S(\mathbb R)\)，令

\[
\psi_0(y,z)=\phi(y)\sin(2\pi z),
\qquad
R_0=(V_0,W_0)=(\partial_z\psi_0,-\partial_y\psi_0).
\]

于是

\[
V_0=2\pi\phi(y)\cos(2\pi z),
\qquad
W_0=-\phi'(y)\sin(2\pi z),
\qquad
\partial_yV_0+\partial_zW_0=0.
\]

令 \((R,\Pi)\) 解 \(D=\mathbb R_y\times\mathbb T_z\) 上单位黏性的二维
Navier--Stokes，并令 \(S\) 解

\[
\partial_\tau R+R\cdot\nabla R+\nabla\Pi=\Delta R,
\qquad \nabla\cdot R=0,
\qquad R(0)=R_0,
\]

\[
\partial_\tau S+R\cdot\nabla S=\Delta S-V,
\qquad S(0)=0.
\]

二维全局正则性及抛物方程估计给出全局光滑 \((R,S)\)。记

\[
a=\|V_0\|_{L^2(D)}>0,
\qquad
M=\sup_{0\le\tau\le1}\|\partial_\tau^2S(\tau)\|_{L^2(D)}<\infty,
\]

\[
\tau_*={a\over\max\{a,M\}},
\qquad
\delta_*={\tau_*a\over2},
\qquad
C_{\rm exc}=\|R_0\|_{H^2(D)}.
\]

因为 \(S_\tau(0)=-V_0\)，Banach 空间中的 Taylor 公式给出

\[
\|S(\tau)+\tau V_0\|_{L^2}\le {M\tau^2\over2},
\qquad
\|S(\tau_*)\|_{L^2}\ge{\tau_*a\over2}=\delta_*.
\]

对每个 \(\nu>0\)，定义

\[
u^\nu(t,x,y,z)=
\bigl(S(\nu t,y,z),\nu V(\nu t,y,z),\nu W(\nu t,y,z)\bigr),
\]

\[
p^\nu(t,x,y,z)=\nu^2\Pi(\nu t,y,z).
\]

逐项代入可知这是原三维 Couette 扰动方程的无外力、流向无关、全局光滑精确解，并且

\[
\|u_0^\nu\|_{H^2(\Omega)}=C_{\rm exc}\nu,
\qquad
\|P_0(u^\nu)^1(\tau_*/\nu)\|_{L^2(\Omega)}\ge\delta_*.
\]

这证明两个阈值的 \(O(\nu)\) 上界。若选择
\(\phi(y)=\pi^{-1/4}e^{-y^2/2}\)，同一轨道还能直接接入阶段 2 的 Hermite 离散。

## 下界：Wei--Zhang 定量估计

**已证明事实。** Wei--Zhang, Theorem 1.1 在完全相同的
\(\mathbb T\times\mathbb R\times\mathbb T\) 和非齐次 \(H^2\) 约定下断言：存在
\(c_0>0\)，若 \(0<\nu<1\)、\(\nabla\cdot u_0=0\) 且
\(\|u_0\|_{H^2}\le c_0\nu\)，则解全局存在。其定理后的 Remark 1 给出

\[
\sup_{t\ge1}\|u(t)\|_{H^3}
\le C_\infty\nu^{-1}\|u_0\|_{H^2}.
\]

该文第 2 节局部适定性命题还给出常数 \(c_{00},C_0>0\)，使

\[
\sup_{0\le t\le2}\|u(t)\|_{H^2}\le C_0\|u_0\|_{H^2}
\]

在 \(\|u_0\|_{H^2}\le c_{00}\nu\) 时成立。设

\[
C_{\rm stab}=\max\{C_0,C_\infty\},
\qquad
c_{\rm exc}(\delta)
=\min\left\{c_0,c_{00},{\delta\over2C_{\rm stab}}\right\}.
\]

若 \(\|u_0\|_{H^2}<c_{\rm exc}(\delta)\nu\)，则在 \(0\le t\le1\) 使用局部估计，
在 \(t\ge1\) 使用全局估计，并利用 \(\nu<1\)，得到

\[
\sup_{t\ge0}\|u(t)\|_{L^2}<\delta.
\]

又因 \(P_0\) 是 \(L^2\) 正交投影，
\(\|P_0u^1\|_{L^2}\le\|u\|_{L^2}\)，故同一下界同时适用于 total 和 streak 输出。

**通用晚期输出推论。** 上述证明只使用轨道是否到达一个固定的晚期输出，不依赖阈值定义中的
任何早期条件。因此，每个要求某时刻满足
\(\|P_0u^1\|_{L^2}\ge a_0\) 的事件，其阈值都至少为
\(c_{\rm exc}(a_0)\nu\)：该事件的可行初值集合包含在 streak excursion 的可行集合中，
而对较小集合取下确界只能增大阈值。

特别地，对[修复后的版本 2 相对衰减事件](../problem/conjecture.md)，晚期 streak 与 wave
属于正交的流向 Fourier 子空间，故每个可行轨道还满足

\[
\begin{aligned}
\|u(t_2)\|_{L^2}^2
&=\|P_0u(t_2)\|_{L^2}^2+\|P_{\ne0}u(t_2)\|_{L^2}^2\\
&\ge\|P_0u^1(t_2)\|_{L^2}^2+\|P_{\ne0}u(t_2)\|_{L^2}^2\\
&\ge a_0^2+\delta_0^2.
\end{aligned}
\]

把阶段 1 的 total-output 下界用于固定阈值
\(\sqrt{a_0^2+\delta_0^2}\)，得到

\[
r_{\mathrm{br},\theta}^{H^2}(\nu;a_0,\delta_0)
\ge c_{\mathrm{exc}}\!\left(\sqrt{a_0^2+\delta_0^2}\right)\nu.
\]

历史版本 1 的下界方向同样不受其零序列反例影响；被反例否定的是有限上界。当前只缺修复后的
版本 2 匹配上界
\(r_{\mathrm{br},\theta}^{H^2}(\nu;a_0,\delta_0)\lesssim\nu\)。

## 兼容性结论

| 项目 | 本仓库 | Wei--Zhang | 判断 |
|---|---|---|---|
| 区域 | \(\mathbb T_x\times\mathbb R_y\times\mathbb T_z\) | 相同 | 匹配 |
| 周期 | \(\mathbb T=\mathbb R/\mathbb Z\) | Fourier 相位为 \(2\pi(kx+\eta y+lz)\) | 匹配 |
| 边界 | \(y\) 无界，无物理边界 | 相同 | 匹配 |
| 输入范数 | \(\|(I-\Delta)u_0\|_2\) | 相同 | 匹配 |
| 初值条件 | 散度为零的 \(H^2\) 扰动 | 只要求散度为零 | 匹配；无额外均值条件 |
| 黏性范围 | \(0<\nu<1\) | 相同 | 匹配 |
| 早期输出控制 | total/streak \(L^2\) | \([0,2]\) 上 \(H^2\) | Sobolev 嵌入不需要；直接包含 \(L^2\) |
| 晚期输出控制 | total/streak \(L^2\) | \(t\ge1\) 上 \(H^3\) | 直接包含 \(L^2\) |
| 常数 | 周期与 \(\delta\) 固定 | 独立于 \(\nu,t\) | 匹配 |

完整来源审计资产位于
[`assets/math_papers/wei_zhang_2021/`](../../assets/math_papers/wei_zhang_2021/)。公开
arXiv v1 是唯一公开预印本；出版信息为 *Communications on Pure and Applied Mathematics* 74
(2021), 2398--2479, DOI `10.1002/cpa.21948`。本仓库核对了 arXiv v1 的完整 TeX，未把出版方
摘要当作定理正文。

## 结论边界与阶段 2 接口

- 该定理只证明 \(r_{\rm exc}\asymp\nu\)，不证明修复后的版本 2 上界
  \(r_{\mathrm{br},\theta}^{H^2}\lesssim\nu\)，因为整条上界轨道满足
  \(P_{\ne0}u^\nu=0\)，不属于相对衰减 breakdown 事件。
- 结论只覆盖固定的小阈值 \(0<\delta\le\delta_*\)，没有外推到任意大输出。
- 周期不能随 \(\nu\) 改变，否则 \(c_{\rm exc},C_{\rm exc},\delta_*\) 会隐藏新的尺度。
- 若用于修复后的版本 2 机制筛选，阶段 2 必须生成精确轨道在独立筛选时间
  \(\tau_{\rm snap}\) 的 Galerkin 数值近似，
  不能自由指定任意 \(A\phi(y)\cos(2\pi z)\)。短时间展开
  \(S(\tau)=-2\pi\tau\phi(y)\cos(2\pi z)+O(\tau^2)\) 只用于诊断。
- 修复后的版本 2 有限维筛选若冻结纯 streak，就会省略精确轨道中的
  \(\nu R(\tau_{\rm snap})\)。这是作用在
  \(H^1\to L^2\) 上的 \(O(\nu)\) 微分算子误差，必须单独记录，不能伪装成严格谱结论。
