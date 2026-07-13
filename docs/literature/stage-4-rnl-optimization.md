# 阶段 4 文献核查：从固定 streak 转向单模 RNL 优化

## 结论

截至 2026-07-13，没有找到能直接给出本仓库修复版本 2 上界的论文：区域必须是
\(\mathbb T_x\times\mathbb R_y\times\mathbb T_z\)，输入必须用非齐次 \(H^2\)，演化必须
无外力，并且要从 \(O(\nu)\) 初值构造固定 \(L^2\) wave regrowth。Wei--Zhang 只闭合稳定
下界；BGM above-threshold 只把解跟踪到与 \(\nu\) 无关的固定小幅 streak；二维动态失稳和
有壁 minimal-seed 结果只能提供方法。

当前单 Gaussian roll 的共形 whole-path 计算又表明
\(\|U_\nu(\tau,0)\|_{H^2\to L^2}=O(1)\)，所以继续细化同一固定轨道不能得到所需
\(\nu^{-1}\) 增益。文献支持的下一模型不是“只优化 roll 后再线性优化 wave”，而是保留
wave 对 mean roll--streak 的 Reynolds-stress 反馈。

## 关键来源与复用状态

| 来源 | 原文结果 | 对当前问题的作用 | 复用置信度 |
|---|---|---|---|
| Wei--Zhang (2021), Thm. 1.1, Remark 1, Prop. 2.1 | 同域、非齐次 \(H^2\) 的 \(O(\nu)\) 全局稳定 | 给出版本 2 的 \(r_{\mathrm{br},\theta}^{H^2}\gtrsim\nu\) | C4：本仓库已完成假设匹配 |
| BGM II (2022), Thm. 1 | Gevrey 数据在 \(T_F\sim\epsilon^{-1}\) 前产生与 \(\nu\) 无关的固定小幅 \(O(c_0)\) streak；二次失稳仍是预期步骤 | 可达固定小幅 streak 的严格背景，不是 breakdown | C3：定理块和边界已核 |
| Li--Masmoudi--Zhao (2024), Thm. 1.1 | 二维临界涡度空间中，在动态 Couette 邻域构造非线性瞬态增长 | 提供 time-dependent propagator 下界与 bootstrap 模板 | C3：模型不同，不能直接复用结论 |
| Li--Zhao (2025), Thm. 1.1 | 二维无边界热演化 shear 穿过 embedded mode 并进入 Rayleigh 不稳定 | 两尺度 profile 与临界波数 continuation 可用于 shape design | C3：论文没有所需 nonlinear wave growth |
| Rabin--Caulfield--Kerswell (2012) | 有壁 Couette 的全 Navier--Stokes direct--adjoint minimal seed | 说明 nonlinear optimal 不等于线性 optimal | C2：数值方法可信，范数与区域不匹配 |
| Duguet--Brandt--Larsson (2010), §§III--IV | 有壁 Couette 中 \((1,\pm1)\) 等幅 oblique pair 是二模子空间局部最优，差频生成 \((0,2)\) roll；加入第三模只改善约 \(2\%\) | 支持 \(\beta=\pm1\) reflection 子空间和多启动搜索 | C3：对称与选择律已核；有限盒 \(L^2\) 阈值不能迁移 |
| Duguet et al. (2013) | 有壁有限盒中得到经验 \(E_c\sim125\,{\rm Re}^{-2.7}\) | 给出 Orr→oblique interaction→roll→streak→breakdown 路线 | C2：有限 \(Re\) 数值标度，不是定理 |
| Alizard (2020) | 单流向模 RNL 能近似有壁 Couette 的 oblique-wave 与 streamwise-vortex 两条数值路径 | 支持先用单模闭合筛选 wave→mean 反馈 | C3：RNL 方程已核；仍是有壁动能阈值 |
| Alizard et al. (2021), §§2--4, App. A | 单个非零流向模的 RNL direct--adjoint 优化，经验 \(e_c\sim148\,{\rm Re}^{-2.654}\) | 与本仓库固定 \(\alpha\) 离散几乎同构，保留缺失的 wave→mean 反馈 | C3：方程和优化合同已核；阈值仍是有壁能量数值 |
| Božić--Dwivedi--Jovanović (2026), §III, App. C | 单位 \(L^2\) 谐波 forcing 下，oblique response 的二次作用生成 steady streak；用主 resolvent 输入初始化四次非凸优化 | 与当前瞬时 Reynolds-forcing 目标最接近的优化蓝图 | C3：目标结构已核；Poiseuille、外力、resolvent 和范数均不同 |
| Reddy et al. (1998) | 有壁 streak 的 modal/nonmodal 二次增长计算 | 表明最大 streak 能量不等于最危险的 breakdown profile | C2：物理筛选原则，不是无壁 PDE 上界 |

这里的 C3 表示已经理解到方程/定理块和依赖层级；不表示形式验证。

## Oblique-pair 对称与当前四次目标

Duguet--Brandt--Larsson 的 pure oblique-wave 路径从 \((1,1)\) 与
\((1,-1)\) 等幅模出发，其差频

\[
(1,1)-(1,-1)=(0,2)
\]

生成 streamwise-independent roll。对固定 \(+\alpha\) 的复 wave envelope，纯
spanwise reflection 正确写成

\[
q_{-\beta}=\operatorname{diag}(1,1,-1)q_{+\beta},
\]

不取复共轭；完整实值条件联系的是
\((-\alpha,-\beta)\) 与 \((+\alpha,+\beta)\)。这说明当前 \(\beta=\pm1\)
约束是有文献依据的自然搜索子空间，但不证明全局最大值属于该子空间；后续仍需 unrestricted
spanwise 搜索作对照。

当前有限维目标为

\[
\max_{q^*M_{H^2}q=1}
\left\|P_{\rm roll}\left[-\nabla\cdot
\langle u'(q)\otimes u'(q)\rangle_x\right]\right\|_2^2.
\]

Reynolds forcing 对 \(q\) 二次，所以目标四次且非凸。Božić--Dwivedi--Jovanović
在有壁 Poiseuille 中处理了相邻结构：一阶 oblique response 二次生成 steady streak，并以
principal resolvent input 初始化梯度迭代。当前实现因此采用 exact-\(H^2\) 白化球面上的
Gaussian、跨分辨率 transfer 与随机多启动 L-BFGS；所得数值只能称为已达到的有限维下界，
不能称为全局最优。

还可从对偶范数推导一个后续交叉验证算法。令 \(F(q)\) 为 projected roll forcing，则固定
单位 roll test field \(\psi\) 时，
\(\operatorname{Re}\langle\psi,F(q)\rangle=q^*A(\psi)q\) 是 Hermitian
二次型。交替更新

\[
\psi=\frac{F(q)}{\|F(q)\|_2},
\qquad
A(\psi)q=\lambda M_{H^2}q
\]

会在每个子问题精确求最大值时使目标不下降。这个交替结构是针对当前目标的推导，不是上述论文
已经证明的本问题定理；即使迭代收敛，也至多得到坐标驻点，不保证全局最优。

## Alizard 等人的最小 RNL 合同

写

\[
u(x,y,z,t)=U(y,z,t)+\widehat q(y,z,t)e^{i\alpha x}
                 +\widehat q(y,z,t)^*e^{-i\alpha x}.
\]

RNL 保留：

1. \(k_x=0\) mean 的完整二维非线性；
2. \(\widehat q\) 关于瞬时 mean 的线性演化；
3. \(\widehat q\) 的 Reynolds stress 对 mean 的反馈；

并丢弃 wave--wave 产生的 \(\pm2\alpha\) 谐波。论文把 mean 初始能量固定为
\(E_0=0\)，只在 fluctuation 能量球 \(e(0)=e_0\) 上优化，以

\[
J(\widehat q_0)=E_{\rm mean}(T)+e_{\rm wave}(T)
\]

为目标，交替积分 direct 与 adjoint 系统。其 \(Re=750,1500,2000,3000\) 计算给出
\(e_c\approx148\,Re^{-2.654}\)，而同盒 full Navier--Stokes 参考拟合为
\(125\,Re^{-2.7}\)。这些是有限参数数值证据，不是渐近定理。

## 为什么不能直接搬用能量指数

- 论文区域是 \(y\in[-1,1]\) 的 no-slip 通道；本仓库是 \(y\in\mathbb R\)。
- 论文约束是动能 \(L^2\)，本仓库阈值输入是
  \(\|q_0\|_{H^2}=\|(I-\Delta)q_0\|_2\)。随 \(Re\) 局域化的 seed 可能有增长的
  \(H^2/L^2\) 比，因此 \(E_c\sim Re^{-2.654}\) 不能换算成版本 2 工作猜想的指数。
- 论文的 transition 判据是有壁有限盒中的湍流/不再层流；本仓库要求先出现
  \(P_{\ne0}\) 小窗口，再出现固定 streak 和 fixed-\(L^2\) wave。
- 单模 RNL 是 Galerkin 模型；即使成功，也还需补 \(\pm2\alpha\) 及更高谐波误差和无限维尾界。

## 阶段 4 数值目标

第一步实现无壁单-\(\alpha\) RNL 前向系统。代码固定使用等距实模对

\[
u'=\frac{\widehat q e^{i\alpha x}
            +\widehat q^*e^{-i\alpha x}}{\sqrt2},
\]

所以真实 wave-pair 的 \(H^2\) 成本恰好等于当前单个复包络的 factor 范数，Reynolds forcing
也不再带额外因子 \(2\)。这等价于把论文无 \(1/\sqrt2\) 约定下的复振幅乘以 \(\sqrt2\)。
联合预算固定为

\[
\|U_0\|_{H^2}^2+\|\widehat q_0\|_{H^2_\alpha}^2=C^2\nu^2.
\]

首个优化取 \(U_0=0\)，这会直接检验 wave 的 Reynolds stress 能否生成 roll/streak，而不再把
Gaussian roll 当作外生设计变量。

RNL 主离散使用守恒 stress-divergence 和斜对称 cross-plane transport。直接复用阶段 3 的
强式乘积 \(\operatorname{mult}(V,D_yq)\) 会在乘法前丢掉 Hermite 导数外溢；随机无散场检查中
mean--wave 能量交换出现约 \(2.7\%\) 相对缺陷。阶段 3 的 legacy 算子保留用于审计回归，阶段 4
不把它用作非线性反馈核心。

前向实现进一步采用 BGM 的 sheared coordinate
\(q=e^{-i\alpha ty}a\)，使线性 Couette mixing 不再表现为 Hermite 系数不断向高阶平移。
时变不可压约束必须包含 affine connection，物理 \(H^2\) 诊断也必须使用
\(\partial_y-i\alpha t\)。实现、能量恒等式和首轮收敛 scout 见
[阶段 4 研究日志](../research-log/2026-07-13-stage-4-rnl.md)。

对每个 \(\nu\) 同时记录

\[
\min_{0<t<T}\|P_{\ne0}u(t)\|_2,\qquad
\max_{0<t<T}\|P_0u^1(t)\|_2,\qquad
\max_{t_1<t<T}\|P_{\ne0}u(t)\|_2,
\]

并设置 base/refined、步长、Hermite scale、H2 归一化与 mean--wave 能量交换检查。只有先在
离散模型中得到稳定的 \(\nu^{-1}\) 级净振幅匹配，才值得进入 direct--adjoint 和非线性余项闭合。

## 来源入口

- [Alizard et al., HAL 全文](https://hal.science/hal-02972434)
- [Alizard et al., published DOI](https://doi.org/10.1016/j.euromechflu.2020.10.004)
- [Alizard 2020 RNL article](https://comptes-rendus.academie-sciences.fr/mecanique/articles/10.5802/crmeca.55/)
- [Božić--Dwivedi--Jovanović, arXiv](https://arxiv.org/abs/2602.09137)
- [Božić--Dwivedi--Jovanović, APS](https://doi.org/10.1103/sgrw-g148)
- [Duguet--Brandt--Larsson, author PDF](https://perso.limsi.fr/duguet/publis/LUCA.pdf)
- [Duguet et al., published DOI](https://doi.org/10.1063/1.4817328)
- [Rabin et al., arXiv](https://arxiv.org/abs/1111.6654)
- [BGM I, arXiv](https://arxiv.org/abs/1506.03720)
- [BGM II, arXiv](https://arxiv.org/abs/1506.03721)
- [Li--Masmoudi--Zhao, arXiv](https://arxiv.org/abs/2203.10894)
- [Li--Zhao, arXiv](https://arxiv.org/abs/2410.23798)
