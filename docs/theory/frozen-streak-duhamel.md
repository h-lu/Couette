# 冻结 streak 的 Duhamel 小扰动界

## 固定流向模态

固定非零流向波数 \(\alpha=2\pi k\)，并把三维场写成
\(e^{i\alpha x}q(y,z)\)。令 \(H_\alpha\) 为满足

\[
i\alpha q^1+\partial_yq^2+\partial_zq^3=0
\]

的 \(L^2(\mathbb R_y\times\mathbb T_z)^3\) 闭子空间，\(P_\alpha\) 为其
\(L^2\) 正交投影。该模态上的非齐次范数为

\[
\|q\|_{H^2_\alpha}=\|(I-\Delta_\alpha)q\|_2,
\qquad
\Delta_\alpha=\partial_y^2+\partial_z^2-\alpha^2.
\]

谱定理直接给出固定模态嵌入

\[
\|q\|_2\le c_\alpha\|q\|_{H^2_\alpha},
\qquad c_\alpha=(1+\alpha^2)^{-1}.
\]

这与代码中的 exact Bessel \(H^2\) factor 使用同一约定。

## 纯 streak 的有界扰动

对实值冻结 profile \(S(y,z)\)，定义

\[
A_Sq=P_\alpha\left[
\nu\Delta_\alpha q-i\alpha(y+S)q
-\bigl((1+S_y)q^2+S_zq^3\bigr)e_1
\right],
\]

并令 \(A_0=A_S|_{S=0}\)。两者之差是 \(L^2\) 上的有界乘子

\[
E_Sq=(A_S-A_0)q
=P_\alpha\left[-i\alpha Sq-(S_yq^2+S_zq^3)e_1\right].
\]

若

\[
m_S=|\alpha|\|S\|_\infty
+\|(S_y,S_z)\|_{L^\infty;\ell^2},
\qquad
g_S=\|(1+S_y,S_z)\|_{L^\infty;\ell^2},
\]

则 Leray 投影的收缩性和乘子估计严格给出

\[
\|E_S\|_{L^2\to L^2}\le m_S.
\]

对光滑无散场，能量恒等式还给出

\[
\operatorname{Re}\langle q,A_0q\rangle\le\frac12\|q\|_2^2,
\qquad
\operatorname{Re}\langle q,A_Sq\rangle\le\frac{g_S}{2}\|q\|_2^2.
\]

因此，一旦补上 \(A_0\) 在其自然 domain 上生成 \(C_0\) 半群的标准 lemma，
bounded-perturbation theorem 同时给出 \(A_S\) 的半群和 Duhamel 公式

\[
T_S(t)-T_0(t)
=\int_0^tT_S(t-s)E_ST_0(s)\,ds.
\]

记

\[
J(a,b;t)=
\begin{cases}
\dfrac{e^{at}-e^{bt}}{a-b},&a\ne b,\\[6pt]
te^{at},&a=b.
\end{cases}
\]

则得到显式估计

\[
\boxed{
\|T_S(t)-T_0(t)\|_{H^2_\alpha\to L^2}
\le c_\alpha m_S J(g_S/2,1/2;t).
}
\]

这里没有使用冻结特征值，也没有把有壁经验阈值迁入当前区域。尚需写入仓库的严格环节是
自然 domain、生成元闭性和从光滑场到 domain 的密度延拓；在这些标准泛函分析环节补齐前，
本节把无限维公式标为“待闭合的可直接推论”，而不是完整定理。

## 物理 roll 为什么需要另一条估计

对 full mean \((y+S,V,W)\)，相对纯 streak 还出现

\[
-P_\alpha\bigl[(V\partial_y+W\partial_z)q+(q\cdot\nabla)(V,W)\bigr].
\]

第一项从 \(H^1\) 映到 \(L^2\)，不是 \(L^2\) 有界扰动。若记

\[
r_0=\|(V,W)\|_\infty,
\qquad r_1=\|\nabla(V,W)\|_{L^\infty;\mathrm{op}},
\]

并已有 full-mean 半群界 \(\|T_{S,r}(t)\|_{2\to2}\le e^{\Gamma_Ut}\)，则共同
domain 上的 Duhamel 公式只给出条件式

\[
\|T_{S,r}(t)-T_0(t)\|_{H^2_\alpha\to L^2}
\le\int_0^t e^{\Gamma_U(t-s)}
\left[(m_S+r_1)K_{00}(s)+r_0K_{01}(s)\right]ds,
\]

其中

\[
K_{00}(s)=\|T_0(s)\|_{H^2_\alpha\to L^2},
\qquad
K_{01}(s)=\|\nabla_{y,z}T_0(s)\|_{H^2_\alpha\to L^2}.
\]

因此 full-mean 严格界还需要一个带一阶导数的 Couette 半群估计。当前 RNL snapshot 中
\((V,W)\) 已是物理 roll；这里不能再额外乘一次 \(\nu\)。

下面数值表的 full 粗界额外采用尚待写成 domain lemma 的 commutator 能量估计

\[
K_{01}(s)\le c_1e^{C_\alpha s},
\qquad
c_1=\frac1{2\sqrt{1+\alpha^2}},
\qquad
C_\alpha=1+\frac{|\alpha|}{\sqrt{1+\alpha^2}},
\]

以及 \(\Gamma_U\le g_S/2+r_1\)。因此该列只用于判断最坏情形数量级，不是已闭合的
full-mean PDE 证书。

## 有限维矩阵版本

有限维结论完全是线性代数。令 \(A_1,A_0\) 是同一 \(L^2\)-正交无散基中的 reduced
matrices，\(E=A_1-A_0\)。若满列秩 exact \(H^2\) factor 的经济 QR 分解为 \(F=QR\)，则
\(\|Rx\|_2\) 是输入范数，且

\[
(e^{tA_1}-e^{tA_0})R^{-1}
=\int_0^t e^{(t-s)A_1}Ee^{sA_0}R^{-1}\,ds.
\]

写

\[
\mu_2(A)=\lambda_{\max}\left(\frac{A+A^*}{2}\right),
\]

便有可直接计算的闭式上界

\[
\|(e^{tA_1}-e^{tA_0})R^{-1}\|_2
\le \|E\|_2\|R^{-1}\|_2
J(\mu_2(A_1),\mu_2(A_0);t).
\]

这条界验证的是矩阵扰动规模，不会把未收敛的离散谱点升级为 PDE 谱结论。

## 当前 RNL peak profile 的数量级

把主工件
[`45d0d0da69a4`](../../results/rnl_frozen_analysis/45d0d0da69a4/)
的 refined 系数事后重评估并代入上式，只能得到诊断性数值；collocation 最大值尚不是连续
\(L^\infty\) 证书。连续列统一使用 \(Q=196,Z=65\) 的诊断网格，并保留
\(S_y\) 的 \(N+1\) Hermite overflow；矩阵列的 exact \(H^2\) factor 则保留二阶导数的
\(N+2\) overflow。这里的 high-grid 数不是 `profiles.json` 中已有的 profile 诊断，而是从
`profiles.npz` 重评估得到。

| \(\nu\) | \(m_S\) | 纯 streak 连续公式的 collocation 代入值，\(t\le2.5t_{ED}\) | full 条件公式的 collocation 代入值 | base 矩阵 pure--zero / full--zero 界 |
|---:|---:|---:|---:|---:|
| 0.02 | \(2.59\times10^{-4}\) | \(6.70\times10^{-5}\) | \(4.22\times10^{-4}\) | \(1.42\times10^{-6}\) / \(3.43\times10^{-6}\) |
| 0.01 | \(1.38\times10^{-4}\) | \(6.37\times10^{-5}\) | \(7.27\times10^{-4}\) | \(3.25\times10^{-6}\) / \(7.77\times10^{-6}\) |
| 0.005 | \(8.59\times10^{-5}\) | \(7.80\times10^{-5}\) | \(1.28\times10^{-3}\) | \(7.48\times10^{-6}\) / \(1.17\times10^{-5}\) |

上述 15 个显示值已从主工件系数逐项重算，三位有效数字下最大舍入相对误差为
\(0.321\%\)。但该工件尚非单目录完全自描述：\(k=1\) 需要沿 metadata 链接回两个 scout
配置核对，high-grid 中间量也未单独持久化；严格复算还依赖绑定的源码 commit。

实际 full--zero 的 leading \(H^2\to L^2\) gain 差约为 \(10^{-10}\)，远小于这些公式的
collocation 代入值。这只说明当前 top singular value 对 mean 不敏感；两个算子范数之差小
不能推出传播子差算子范数小，因而尚不能声称存在 operator-level 结构性抵消，更不能用
\(W^{1,\infty}\) 公式解释 \(10^{-8}\) 量级的相对 gain 差异。

## 还缺什么

1. 用系数估计或区间算术把 collocation 最大值升级为连续 \(L^\infty\) 上界；
2. 闭合 Hermite/Fourier profile 尾项；
3. 写出 \(A_0\) 与 \(A_S\) 的自然 domain 和生成元 lemma；
4. 对 full mean 证明 \(K_{01}\) 的 \(\nu\)-一致控制；
5. 用增强耗散替代粗糙的 \(e^{t/2}\) 能量界，控制 Duhamel 卷积。

对纯 streak，若增强耗散估计能以统一于 \(\nu\) 的常数把长度为 \(O(t_{ED})\) 的相关半群
卷积控制为 \(O(t_{ED})\)，则一个自然的充分小量是 \(m_St_{ED}=o(1)\)，亦即
\(m_S=o(\nu^{1/3})\)（固定 \(\alpha\)）。full mean 还需分别控制含 \(r_1K_{00}\) 与
\(r_0K_{01}\) 的卷积。当前三个数值点只提示这一方向，既不是
\(\nu\to0\) 渐近证明，也不能单独排除其他可达 profile。
