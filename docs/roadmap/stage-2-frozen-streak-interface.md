# 阶段 2：可达 streak 的冻结谱计算与验证接口

## 候选可达性合同

谱程序不能自由输入任意 \(A\phi(y)\cos(\beta z)\)。主输入必须是阶段 1 精确慢轨道

\[
u^\nu(t)=\bigl(S(\nu t),\nu R^2(\nu t),\nu R^3(\nu t)\bigr)
\]

在独立固定慢时间 \(\tau_{\rm snap}\) 的 Galerkin 数值近似。当前筛选参数取
\(\tau_{\rm snap}=0.025\)，它与阶段 1 Taylor 下界中定义的 \(\tau_*\) 无关。当前实现取

\[
\psi_0(y,z)=h_0(y/\ell)\sin(2\pi z),
\]

在 Hermite\((y)\)--Fourier\((z)\) Galerkin 空间中积分单位黏性的二维
Navier--Stokes/被迫平流扩散系统，并把 profile、roll、离散参数、误差诊断和 SHA-256 哈希一起
保存。只有 profile 的无限维误差闭合后才能把该 artifact 称为严格可达快照；当前称为
“候选可达 profile”。理想单余弦 profile 只允许作为 \(\tau\to0\) 的切向诊断。

## 冻结算子

对固定非零流向波数 \(\alpha=2\pi k\) 和候选快照
\(S=S_N(\tau_{\rm snap})\)，冻结纯 streak
背景 \((y+S)e_1\)。令

\[
\Delta_\alpha=\partial_y^2+\partial_z^2-\alpha^2,
\qquad
\operatorname{div}_\alpha q=i\alpha q^1+\partial_yq^2+\partial_zq^3.
\]

作用在 \(\ker\operatorname{div}_\alpha\) 上的算子为

\[
L_{\nu,S}^{(k)}q=P_\alpha Fq,
\]

\[
Fq=\nu\Delta_\alpha q-i\alpha(y+S)q
-\bigl((1+\partial_yS)q^2+(\partial_zS)q^3\bigr)e_1,
\]

其中 \(P_\alpha\) 是该流向模态的 Leray 投影。当前离散使用
Hermite\((y)\) 与 Fourier\((z)\)，保持主区域 \(\mathbb R_y\)；禁止把 \(y\) 周期化后仍称为
主域计算。

## 离散与过分辨检查

Hermite 基取

\[
\psi_n^\ell(y)=\ell^{-1/2}h_n(y/\ell),
\]

\(y\)、\(\partial_y\) 和 \(\partial_y^2\) 使用 ladder 关系的显式带状矩阵。乘法投影把
Gauss--Hermite 节点缩放到三重 Hermite 权 \(e^{-3(y/\ell)^2/2}\)，因此对保留的三重积
达到多项式精确；Fourier 方向使用去混叠网格。每个 spanwise 模态的离散散度矩阵是

\[
B_m=[i\alpha I,\ D_y,\ i(2\pi m)I],
\qquad
P_m=I-B_m^*(B_mB_m^*)^{-1}B_m.
\]

候选特征值在 \(\ker B_m\) 的正交基上求解。除离散 residual 外，工作流还必须记录：

1. 离散散度缺陷；
2. 把低阶特征向量零填充到更高 Hermite/Fourier 截断后的 residual；
3. residual 落在原截断外的能量比例；
4. 邻近截断下的特征值漂移；
5. 左右特征向量条件数和有限维最近谱间隙；
6. \(\lambda(-k)=\overline{\lambda(k)}\) 的共轭对称误差；
7. profile 自身的截断漂移和尾部比例。
8. 改变 Hermite scale 后，右端特征值漂移以及把特征向量重投影到新基后的物理空间重叠。

## 产物合同

```text
profile.json              可达轨道、误差、哈希与慢时间
profile.npz               base/refined 的 S 与 R 系数
discretization.json       基、截断、scale、求积和区域
eigenpair.npz             候选特征值及左右特征向量
residual.json             离散与过分辨 residual/散度
convergence.csv           截断漂移、对称性与证据状态
scale_scan.csv            Hermite scale 改变下的候选谱漂移
spectral_isolation.json   有限维间隙与条件数
tail_bound.json           经验尾部及严格尾界是否闭合
uniformity.json           ν 扫描与省略 roll 的误差代理
summary.json              最高证据等级和明确否定项
metadata.json             Git、dirty 状态、源码哈希、Python、包版本和命令
```

配置摘要仍使用规范化 JSON 的 SHA-256 前 12 位，不同配置不会静默覆盖。

## 三个证据等级

1. `raw_candidate`：有限维特征对，至少有可复现配置和离散 residual；
2. `converged_discrete_candidate`：同时通过过分辨 residual、散度、截断漂移和对称性检查；
3. `validated_pde_eigenvalue`：还需闭合无限维尾项、resolvent/Riesz 投影、profile 可达误差与
   \(\nu\)-一致常数。

当前 NumPy/SciPy 工作流最多自动给出前两级。`tail_bound.json` 中
`analytic_infinite_dimensional_bound_closed=false` 时，任何正实部特征值都只能称为候选谱点。

## 尚未闭合的严格误差

- Hermite 尾部的 Couette 乘子 \(-i\alpha y\) 以 \(\sqrt N\) 增长，低黏性下不能仅靠双精度
  refinement 推出无限维 resolvent 界。
- 真实精确轨道在快照时仍含 \(\nu R(\tau_{\rm snap})\)。省略它产生
  \(-\nu R\cdot\nabla q-\nu q\cdot\nabla R\)，是相对于算子 graph norm 的微分扰动，
  不是简单的 \(L^2\) 有界矩阵误差。
- 即使冻结谱结论最终严格成立，阶段 3 仍需证明慢变、非自治演化算子的 wave regrowth 下界；
  冻结特征值不能替代动态证明。

## 运行

```bash
couette frozen-streak --config configs/frozen_streak.yaml
```

**数值证据。** 当前工作流是严格谱验证的筛选器和接口，不是谱失稳定理。
