# 阶段 3：可达轨道的 time-ordered 传播接口

## 范数与无散空间

猜想固定输入范数

\[
\|q\|_{H^2}=\|(I-\Delta)q\|_{L^2}.
\]

固定流向波数 \(\alpha=2\pi k\) 和展向波数 \(\beta\)，对前 \(N\) 个 Hermite 模构造
矩形二阶导数 \(D^{(2)}_{N+2,N}\)，令

\[
B_{\alpha,\beta}
=\bigl(1+\alpha^2+\beta^2\bigr)J-D^{(2)}_{N+2,N}.
\]

这样 \(H^2\) factor 保留最高输入模产生的两个导数外溢模。无散约束同样使用矩形一阶导
\(D^{(1)}_{N+1,N}\)：

\[
\mathcal D_{\alpha,\beta}
=\left[i\alpha J_1,\ D^{(1)}_{N+1,N},\ i\beta J_1\right].
\]

离散空间取 \(\ker\mathcal D_{\alpha,\beta}\)，每个展向模的维数为 \(2N-1\)。这排除了旧
截断 projector 中每个展向模残留的一个非共形散度方向。

若 \(Q\) 是该空间的 \(L^2\)-正交基，\(K=B_{\rm full}Q=ZR\) 是经济 QR，则任意传播子
\(U\) 的目标增益为

\[
G_{H^2\to L^2}(U)=\|UR^{-1}\|_2.
\]

代码用三角求解实现该式，不显式形成 \(H^{-1}\) 或 \(U^*U\)。

## 慢时间生成元

reachable 轨道写成

\[
U_{\rm base}(\tau)
=\bigl(y+S(\tau),\ \nu V(\tau),\ \nu W(\tau)\bigr),
\qquad \tau=\nu t.
\]

wave 的慢时间传播满足

\[
\partial_\tau\mathcal U=B_\nu(\tau)\mathcal U,
\qquad
B_\nu(\tau)=\nu^{-1}A_{\nu,S(\tau)}-C_{V(\tau),W(\tau)}.
\]

这里 \(A_{\nu,S}\) 是 frozen streak 生成元，\(C_{V,W}\) 包含 roll 对 wave 的输运和
roll 梯度耦合。虽然物理 roll 是 \(O(\nu)\)，它在慢时间生成元中是 \(O(1)\)，因此
pure-streak time ordering 只能作为对照。

reachable 轨道只积分一次并保留 DOP853 dense output；所有 Magnus 节点从同一条轨道评估，
不逐节点从零重算 profile。

## 积分与交叉检查

主积分器是两节点四阶 Gauss--Magnus：

\[
\Omega_n
=\frac h2(B_1+B_2)-\frac{\sqrt3h^2}{12}[B_1,B_2],
\qquad
U_{n+1}=e^{\Omega_n}U_n.
\]

每个端点同时计算：

1. 一步网格和两倍步数的 Gauss--Magnus gain/传播子漂移；
2. 两倍步数 exponential midpoint 对照；
3. base/refined 的固定端点 gain、输入迁移效率和末方向 overlap；
4. full-orbit、pure-streak、起点冻结和中点冻结传播；
5. 零 streak 控制组；
6. \(\nu G_{H^2\to L^2}\)。

## 状态边界

允许状态为：

- `raw_time_ordered_candidate`；
- `screened_discrete_pure_streak_candidate`；
- `screened_discrete_full_orbit_candidate`。

即使 full-orbit 通过当前离散门槛，也固定写

```text
validated_full_orbit_linear_regrowth=false
validated_linear_dynamic_pde_regrowth=false
validated_nonlinear_breakdown=false
```

因为尚缺无限维尾界、\(\nu\)-一致的轨道误差和非线性余项闭合。

## 运行

```bash
couette time-ordered-streak --config configs/time_ordered_streak.yaml
```
