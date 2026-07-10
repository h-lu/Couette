# 弱偏离阈值的证明路线

## 流向无关缩放

在 $\partial_xu=0$ 的不变子空间中，令 $u_\perp=(u^2,u^3)$，并取

$$
\tau=\nu t,\qquad u_\perp(t)=\nu R(\tau),\qquad u^1(t)=S(\tau).
$$

形式代入得到与 $\nu$ 无关的横截面系统

$$
\partial_\tau R+R\cdot\nabla R+\nabla\Pi=\Delta R,
\qquad \nabla\cdot R=0,
$$

以及

$$
\partial_\tau S+R\cdot\nabla S=\Delta S-R^2.
$$

若 $R(0)=R_0$、$S(0)=0$，原始初值为 $O(\nu)$，而固定慢时间上的 $S$ 可以与 $\nu$ 无关。

## 证明义务

要把该观察写成 $r_{\mathrm{exc}}(\nu,\delta)\asymp\nu$ 的定理，需要：

1. 固定允许的 $R_0$、区域、均值和正则性；
2. 证明某个固定 $\tau_*$ 上 $\|S(\tau_*)\|_Y\ge\delta$；
3. 给出 $\|u_0^\nu\|_{H^2}\le C_\delta\nu$；
4. 从 Wei–Zhang 稳定定理提取同一区域、同一输出判据的下界；
5. 对常数依赖和周期长度保持一致。

**可直接推论。** 完成上述兼容性核查后，流向无关构造给出偏离阈值上界。

**已证明事实。** 现有 $H^2$ 稳定结果提供 $O(\nu)$ 稳定尺度；引用时必须使用原定理的完整假设。

**工作猜想。** 这一弱阈值不蕴含 $r_{\mathrm{br}}^{H^2}$ 的上界，因为整个构造满足
$P_{\ne0}u(t)=0$。
