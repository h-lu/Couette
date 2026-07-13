# 2026-07-13：breakdown 猜想量词审计与零序列反例

## 结论

本日志审计的是 v1 原文快照
[`docs/problem/conjecture.md:31-60`](../problem/conjecture.md)，稳定锚点为提交
`e55159ddc37e8e5acf52a9c4dab9a6e0870a744e`。结论分成四层：

1. 若“固定任意满足 \(\eta_\nu\to0\) 的序列”按通常的任意固定参数理解，则 v1 猜想为假；
   允许取 \(\eta_\nu\equiv0\)，此时破裂事件为空。
2. 若原文实际意指某一条未写出的正速率，则展示式含有被压掉的自由参数，因而是不闭合命题；
   这不能挽救已经写出的零序列实例。
3. 已有下界方向不受此反例影响；在零序列实例上它甚至由
   \(+\infty\ge c\nu\) 平凡成立。
4. 另行定义的相对衰减版本可以闭合量词，但其 \(O(\nu)\) 上界仍然开放。

下面只证否 v1 的 \(\eta\equiv0\) 实例；不声称任何处处为正的指定速率也失败。

## 原命题的闭合性分岔

把 v1 历史阈值的全部参数恢复出来，记为

\[
r_{\mathrm{br},1}^{H^2}(\nu;a_0,\delta_0,\eta).
\]

原文固定 \(a_0,\delta_0>0\)，对 \(\eta\) 只要求 \(\eta_\nu\to0\)，并说常数
\(c,C\) 可以依赖整条固定序列。这里有且只有两个自然读法：

- **任意固定读法。** 对每条满足收敛条件的固定序列断言相应上下界。零序列属于参数域，所以上界
  被下面的反例直接否定。
- **压掉参数读法。** 只想讨论某一条预先选定但未命名的序列。此时命题没有给出这条序列，也没有
  对它施加量词，故不是可以判真的闭合命题。

特别地，“本意是 \(\eta_\nu>0\)”是一个可能的修订，而不是原文字面的逻辑后果。

## C4 反例命题

**命题（`couette_breakdown_v1.Prop.zero_sequence_counterexample`，C4）。** 在固定区域
\(\mathbb T_x\times\mathbb R_y\times\mathbb T_z\) 上，固定任意 \(a_0,\delta_0>0\)。按
\(\inf\varnothing:=+\infty\) 的扩展实数约定，对固定速率 \(\eta_\nu\equiv0\) 及每个
\(\nu>0\)，有

\[
r_{\mathrm{br},1}^{H^2}(\nu;a_0,\delta_0,\eta=0)=+\infty.
\]

因此不存在有限常数 \(C\) 使该实例在所有充分小 \(\nu\) 上满足
\(r_{\mathrm{br},1}^{H^2}\le C\nu\)。若拒绝约定 \(\inf\varnothing=+\infty\)，则 v1
定义在这个允许的实例上没有取值，原猜想仍不是闭合真命题。

这里的 C4 表示关键局部证明链已经展开核查；它不表示证明助理形式化。

## 证明步骤账本

记 \(q=P_{\ne0}u\)。零序列显然满足 \(\eta_\nu\to0\)。若某个初值属于 v1
事件，则存在 \(0<t_1<t_2<T_*(u_0,\nu)\) 且

\[
\|q(t_1)\|_2\le0.
\]

范数非负，故 \(q(t_1)=0\)；也就是说 \(u(t_1)\) 流向无关。

以下在已经存在的、大小任意的 \(H^2\) 强解上直接证明这一流形向前不变。固定任意流向位移
\(h\in\mathbb T\)，令

\[
u_h(t,x,y,z)=u(t,x+h,y,z),\qquad
p_h(t,x,y,z)=p(t,x+h,y,z),
\]

并置 \(w=u_h-u\)、\(\pi=p_h-p\)。区域和方程对流向平移协变，因此 \(u_h\)
是同一存在区间上的强解。因为 \(q(t_1)=0\)，有 \(w(t_1)=0\)。把非线性差写成

\[
u_h\cdot\nabla u_h-u\cdot\nabla u
=u_h\cdot\nabla w+w\cdot\nabla u,
\]

得到

\[
\partial_t w+y\partial_xw+w^2e_1
+u_h\cdot\nabla w+w\cdot\nabla u+\nabla\pi
=\nu\Delta w,
\qquad \nabla\cdot w=0.
\]

与 \(w\) 作 \(L^2\) 内积时，各项逐一如下。

- **shear：**
  \(\langle y\partial_xw,w\rangle=\frac12\int y\partial_x|w|^2=0\)，因为 \(x\)
  周期，且 \(y\) 与 \(x\) 无关。
- **transport：**
  \(\langle u_h\cdot\nabla w,w\rangle
  =\frac12\int u_h\cdot\nabla|w|^2=0\)，因为 \(\nabla\cdot u_h=0\)。
- **pressure：**
  \(\langle\nabla\pi,w\rangle=-\langle\pi,\nabla\cdot w\rangle=0\)。因此压力平移
  不会改变速度唯一性结论。
- **lift-up：**
  \(|\langle w^2e_1,w\rangle|=|\int w^2w^1|
  \le\frac12(\|w^1\|_2^2+\|w^2\|_2^2)\le\frac12\|w\|_2^2\)。
- **nonlinear remainder：** Hölder 给出
  \(|\langle w\cdot\nabla u,w\rangle|
  \le\|\nabla u\|_3\|w\|_2\|w\|_6\)。注意
  \(P_0w=P_0u_h-P_0u=0\)，故流向 Poincaré 与波导上的非齐次
  \(H^1\hookrightarrow L^6\) 合起来给出
  \(\|w\|_6\le C\|\nabla w\|_2\)。Young 不等式遂给出
  \(\|\nabla u\|_3\|w\|_2\|w\|_6
  \le\frac\nu2\|\nabla w\|_2^2
  +C\nu^{-1}\|\nabla u\|_3^2\|w\|_2^2\)。
- **viscosity：**
  \(\nu\langle\Delta w,w\rangle=-\nu\|\nabla w\|_2^2\)。

因而完整的平移差能量估计是

\[
\begin{aligned}
\frac12\frac{d}{dt}\|w\|_2^2+\nu\|\nabla w\|_2^2
&\le \frac12\|w\|_2^2
 +\|\nabla u\|_3\|w\|_2\|w\|_6\\
&\le \frac\nu2\|\nabla w\|_2^2
 +\left(\frac12+C\nu^{-1}\|\nabla u\|_3^2\right)\|w\|_2^2,
\end{aligned}
\]

于是（重命名绝对常数 \(C\)）

\[
\frac{d}{dt}\|w\|_2^2
\le\left(1+C\nu^{-1}\|\nabla u\|_3^2\right)\|w\|_2^2.
\]

这个估计不要求解小。事实上，对任意紧子区间 \(I=[t_1,T]\subset[t_1,T_*)\)，
\(H^2\) 强解满足 \(\sup_{t\in I}\|u(t)\|_{H^2}<\infty\)，并且

\[
\|\nabla u\|_3
\le \|\nabla u\|_2^{1/2}\|\nabla u\|_6^{1/2}
\le C\|u\|_{H^2}.
\]

所以 \(1+C\nu^{-1}\|\nabla u\|_3^2\in L^1(I)\)。强解正规性也保证差方程的能量恒等式
可由标准密度逼近严格化。由 \(w(t_1)=0\) 和 Grönwall，\(w=0\) 于每个这样的
\(I\)；\(T<T_*\) 任意，故对每个 \(h\) 都有 \(u_h(t)=u(t)\)，
\(t_1\le t<T_*\)。这等价于 \(q(t)=0\)。特别地 \(q(t_2)=0\)，与
\(\|q(t_2)\|_2\ge\delta_0>0\) 矛盾。因此可行集为空。

## 依赖 DAG 与隐藏假设

```text
eta_nu = 0 admissible
        |
        v
q(t1) = 0 ----> x-translation invariance at t1
                         |
                         v
          translation-difference L2 estimate
                         |
                         v
                     Gronwall
                         |
                         v
                 q(t2) = 0
                         |
                         v
        contradiction with delta_0 > 0
                         |
                         v
             feasible set is empty
```

隐藏输入已经全部显式化：

- \(x\)-平移保持区域、Couette 剪切项、散度约束和方程；
- 平移差自动具有零 \(x\)-均值，因而流向 Poincaré 可用；
- 既有 \(H^2\) 强解正规性足以严格化能量恒等式，并使 Grönwall 系数局部可积；
- \(\nu>0\) 在每次能量估计中固定，不需要关于解大小的微扰条件；
- 阈值取扩展实数值，并明确采用 \(\inf\varnothing=+\infty\)。

证明不调用小数据局部估计，也不调用任何数值或谱不稳定性结论。

## 反方压力测试

1. **“非线性会从 streak 重新生成 waves。”** 对精确流向无关的数据，所有乘积仍流向无关；
   上面的平移差估计在任意大小强解上排除了自发生成非零流向模态。
2. **“\(\eta_\nu\) 本来应当严格为正。”** 这是一条缺失的假设。它可能定义另一命题，但不能
   从“\(\eta_\nu\to0\)”推出，也不能删除零序列这个已写参数域中的实例。
3. **“只在 \(t_1\) 精确为零并不排除随后恢复。”** 强解的前向唯一性正是平移差
   Grönwall 估计的结论；无需反向唯一性。
4. **“无界 \(y\) 方向使分部积分或 Sobolev 失效。”** 强解的 \(H^2\) 可积性允许用
   紧支撑逼近处理 \(y\) 端；\(H^1\hookrightarrow L^6\) 使用波导版本，缺失的
   \(L^2\) 项由 \(P_0w=0\) 的流向 Poincaré 控制。
5. **“一个零序列实例不能否定所有正速率。”** 正确；本反例只否定任意固定序列的普遍读法，
   不判定另行指定的正速率版本。

负值序列会让早期范数不等式立即不可行；趋于零的序列若在趋向 \(0\) 的黏性子列上取零，
也会使“所有充分小 \(\nu\)”的有限上界失败。这些只是附加边界检查，主反例不依赖它们。

## 对已有结果的影响

v1 的下界链只使用后期固定尺度输出，因此不因零序列反例失效；对空事件集，下界更是平凡的。
被证否的是有限 \(C\nu\) 上界以及把它与下界合并后的字面双边猜想。已有 RNL、冻结谱和
其他有限维机制计算既不是这个逻辑反例的输入，也不能证明修复后无限维命题的上界。

本日志不回写或重新解释任何历史数值日志；它只为后续活动文档提供稳定的 v1 证明资产。

## 修复接口

历史对象保留参数化名称
\(r_{\mathrm{br},1}^{H^2}(\nu;a_0,\delta_0,\eta)\)，以便零序列结论保持可审计。
另行修复时应使用不同符号，并把全部量词闭合。已审查设计选择固定
\(0<\theta<1\)，要求 \(q(0)\ne0\) 且

\[
\|q(t_1)\|_2
\le\theta\min\{\|q(0)\|_2,\delta_0\},
\]

再要求同一轨道于较晚时间达到固定 streak 与 wave 阈值。这个相对衰减接口排除精确零 wave，
并同时编码早期严格衰减和后期严格再增长。它是一个新的 v2 开放问题，不是对 v1 的同义改写；
其匹配 \(O(\nu)\) 上界尚无证明。
