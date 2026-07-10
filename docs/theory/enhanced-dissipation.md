# Shearing wave 与增强耗散

考虑

$$
\partial_tf+y\partial_xf=\nu\Delta f.
$$

流向波数 $k\ne0$ 的 shearing wave 具有频率 $(k,\eta-kt,\ell)$。其对数衰减为

$$
\log D(t)=-\nu I(t),
$$

其中

$$
I(t)=\int_0^t\left[k^2+(\eta-ks)^2+\ell^2\right]ds
=(k^2+\eta^2+\ell^2)t-\eta kt^2+\frac{k^2t^3}{3}.
$$

固定 $k\ne0$ 时，三次项在长时间主导，固定衰减阈值满足

$$
t_{\mathrm{ED}}\asymp(\nu k^2)^{-1/3}.
$$

**已证明事实。** 上述标量模型的闭式积分可由直接积分严格得到。

**数值证据。** 仓库同时调用 SciPy 求积并比较闭式值；默认基准的最大相对误差记录在
`summary.json`。代码保存 `log_decay`，即使 $D(t)$ 浮点下溢仍保留有限诊断量。

**工作猜想。** 完整三维问题的决定性量不是早期衰减本身，而是动态 streak 上演化算子的净增益。
固定 $k$ 的早期损失可能比后期 $O(1)$ 增长率更强，因此“从初始时刻放入一个 wave 并等待”不是
自动可行的构造。
