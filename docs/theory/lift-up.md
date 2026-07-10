# Lift-up 基准

对流向平均的线性化方程，横向 roll 满足黏性衰减，而 streak 受到 $-u^2$ 强迫。若 roll 是
$-\Delta_\perp$ 的特征模态，特征值为 $\lambda>0$，则振幅模型为

$$
R(t)=\varepsilon e^{-\nu\lambda t},\qquad
S(t)=\varepsilon t e^{-\nu\lambda t}.
$$

求导得到

$$
S'(t)=\varepsilon e^{-\nu\lambda t}(1-\nu\lambda t),
$$

故唯一正峰值满足

$$
t_{\max}=\frac1{\nu\lambda},\qquad
S_{\max}=\frac{\varepsilon}{e\nu\lambda}.
$$

**可直接推论。** 若 $\varepsilon=C\nu$ 且 $C,\lambda$ 与 $\nu$ 无关，则 $S_{\max}=C/(e\lambda)$
保持固定尺度。

**数值证据。** `configs/lift_up.yaml` 只是在离散参数集上复核上述闭式公式；拟合指数不构成新的
PDE 定理。

**边界。** 该模型始终可取 $P_{\ne0}u=0$，所以它只能解释大 streak 的可达性，不能证明
wave regrowth 或 streak breakdown。
