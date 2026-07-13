# 区域、投影与符号

## 主区域

首版固定单位环面

$$
\mathbb T=\mathbb R/\mathbb Z,
\qquad
\Omega_\infty=\mathbb T_x\times\mathbb R_y\times\mathbb T_z.
$$

有限通道 $\mathbb T_x\times[-1,1]_y\times\mathbb T_z$ 仅作为后续扩展，不与主线定理混写。

## 基本量

| 符号 | 含义 |
|---|---|
| $\nu$ | 运动黏性，$\nu=\mathrm{Re}^{-1}$ |
| $U_C$ | Couette 基流 $(y,0,0)$ |
| $u$ | 相对 $U_C$ 的速度扰动 |
| $P_0$ | 流向 $x$ 平均投影 |
| $P_{\ne0}$ | $I-P_0$ |
| $R=P_0(u^2,u^3)$ | streamwise rolls |
| $S=P_0u^1$ | streak |
| $q=P_{\ne0}u$ | streamwise-dependent waves |
| $t_{\mathrm{ED}}$ | 增强耗散时间，预期 $O(\nu^{-1/3})$ |
| $t_{\mathrm{visc}}$ | roll 黏性寿命，预期 $O(\nu^{-1})$ |

## 范数约定

阈值的输入范数固定为 Wei--Zhang 的非齐次范数
$\|f\|_{H^2}=\|(I-\Delta)f\|_{L^2}$。周期变量使用未归一化 Lebesgue 测度；单位周期因此
没有额外体积因子。输出使用 $L^2$ 时必须写明作用于总扰动、streak 还是 waves。隐藏的
$\nu$ 依赖域、各向异性权重或随 $\nu$ 变化的周期长度都必须单独声明。

## 证据约定

文档中的四个标签是“已证明事实、可直接推论、数值证据、工作猜想”。引用摘要只支持摘要明确写出的
结论；更精细的边界条件、正规性和常数依赖必须回到定理正文核查。
