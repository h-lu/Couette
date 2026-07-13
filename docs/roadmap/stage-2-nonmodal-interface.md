# 阶段 2：可达 streak 的非模态增长接口

## 目标与对象

冻结特征值不收敛并不排除非正规增长。对阶段 1 精确轨道在筛选慢时间
\(\tau_{\rm snap}\) 的候选 Galerkin 快照，令 \(A_N\) 是离散无散空间上的冻结生成元。
本工作流计算两个有限维对象：

\[
R_N(\zeta)=(\zeta I-A_N)^{-1},
\qquad
G_N(T)=\|e^{TA_N}\|_{L^2\to L^2}.
\]

Hermite--Fourier 基与离散无散基均正交，所以 reduced coefficient 的 Euclidean 范数就是离散
wave \(L^2\) 振幅；动能放大为 \(G_N(T)^2\)。

当前接口还直接计算猜想相关的

\[
G_N^{H^2\to L^2}(T)
=\sup_{q\ne0}{\|e^{TA_N}q\|_2\over\|(I-\Delta)q\|_2}.
\]

Hermite 一、二阶导分别使用 \(N\to N+1\)、\(N\to N+2\) 的矩形算子；前者定义共形
无散空间，后者保留 \(H^2\) 范数的导数外溢。旧的方阵截断 projector 结果只保留为审计历史。

## Resolvent 合同

只扫描 \(\operatorname{Re}\zeta>0\)，记录

\[
\sigma_{\min}(\zeta I-A_N),
\qquad
\|R_N(\zeta)\|={1\over\sigma_{\min}},
\qquad
\operatorname{Re}\zeta\,\|R_N(\zeta)\|.
\]

每个峰必须同时通过：

1. 最小奇异值高于浮点分辨率地板；
2. 最小奇异方向与下一方向有明确分离；
3. 峰不在频率或实移位网格边界，且频率局部加密后 gain 稳定；
4. base/refined 在同一固定 shift 上的 gain 漂移受控；
5. forcing/response 提升并投影后的重叠受控；
6. 改变 Hermite scale 后同一固定 shift 的 gain 和向量方向稳定；
7. \((k,\zeta)\leftrightarrow(-k,\overline\zeta)\) 对称性成立。

## 有限时间传播合同

对固定时间网格计算 \(e^{TA_N}\) 的最大奇异值及最优初末方向。除了 base/refined 增益漂移，
还记录：

- 粗网格峰附近局部加密后的 gain 漂移，并拒绝时间端点峰；
- 把 base 最优输入提升到 refined 空间后的 transfer efficiency；
- 提升输入沿 refined 传播后的末方向与提升 base 末方向的重叠；
- \(A_{N_+}I q-I A_Nq\) 的生成元提升缺陷；
- Hermite scale 改变后的 gain 漂移和最优输入迁移效率；
- 慢时间变化 \(\nu T\) 是否仍落在配置的冻结窗口内。

## 早期增强耗散预算

冻结传播已经包含其自身时间区间的黏性与 Couette 混合，不能重复乘耗散因子。工作流只对一个
不相交的早期区间计算 shearing-wave 衰减，并输出乐观代理

\[
A_{\rm net}^{\rm proxy}=D_{\rm early}\,G_N(T).
\]

该量没有检查早期末态能否对齐冻结最优输入，因此即使大于 1 也不是动态 regrowth 证明。
代码先检查 \(t_{\rm early}\leq t_{\rm snap}=\tau_{\rm snap}/\nu\)；不满足时代理写成
`null`。满足时取给定区间上使积分耗散最小的
\(\eta=\alpha t_{\rm early}/2\)，所以这里只是对早期单个 shearing wave 的乐观标量预算。

## 产物与证据等级

```text
profile.json / profile.npz
discretization.json
matrix_diagnostics.csv
resolvent_scan.csv
transient_gain.csv
scale_validation.csv
validation.json
optimal_vectors.npz
summary.json
metadata.json
```

状态只允许：

- `raw_resolvent_candidate` / `screened_discrete_resolvent_candidate`；
- `raw_transient_candidate` / `screened_discrete_transient_candidate`。

`screened` 只表示当前两个截断层级、Hermite scale 和局部网格检查一致，不能解释为
Galerkin 收敛，更不能解释为 PDE 收敛。

无论有限维状态如何，当前始终写
`strict_pde_resolvent_validated=false` 和 `validated_dynamic_regrowth=false`。
还需要无限维尾界、真实非自治 time-ordered propagator、\(\nu R\) 扰动、早期输出与最优输入的
兼容性以及非线性闭合，才能进入阶段 3。

## 运行

```bash
couette nonmodal-streak --config configs/nonmodal_streak.yaml
```
