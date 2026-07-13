# 文献证据矩阵

下表只记录与本仓库主线直接相关的结论。这里的工作猜想统一指固定相对衰减的版本 2；历史版本 1
已由[零序列量词审计](../research-log/2026-07-13-conjecture-quantifier-audit.md)证否。书目字段已对照
出版方或 arXiv 页面；更细定理假设仍需阅读原文。

| 文献 | 区域/框架 | 论文明确给出的结果 | 对版本 2 工作猜想的作用 | 限制 |
|---|---|---|---|---|
| Romanov (1973) | 有壁 plane Couette 线性理论 | 任意 Reynolds 数的经典线性稳定结果 | 排除普通谱线性不稳定作为转捩解释 | 不给有限扰动阈值 |
| Trefethen et al. (1993) | 非正规线性算子 | 强调无不稳定特征值仍可有大瞬态增长 | 非模态机制背景 | 非线性匹配阈值未证明 |
| Chapman (2002) | 通道流形式渐近 | Couette 的 streamwise/oblique 路径给出 $\mathrm{Re}^{-1}$ 尺度 | 候选指数来源 | 形式分析，不是 PDE 失稳定理 |
| Waleffe (1997) | 低阶模型与剪切流机制 | roll 造 streak、streak waviness 维持 roll | 自维持过程物理闭环 | 不给 $H^2$ 小初值构造 |
| Lozano-Durán et al. (2021) | 湍流最小通道、受控 DNS | 抑制瞬时模态失稳后，Orr--push-over 非模态能量提取仍可维持湍流 | 说明正冻结特征值不是唯一后期机制 | 修改方程、有限 $Re$；不是层流 onset 定理 |
| Oxley–Kerswell (2025) | 无界常剪切加固定 spanwise streak | 限制 $k_x,k_z=O(1)$ 时，Orr--push-over 协同给出能量增益 $G\sim e^{C\sqrt{Re}}$、$t=O(\sqrt{Re})$ | 最接近当前区域的 frozen/nonmodal 基准 | streak 外加且在目标无界 $y$ 域非 $H^2$；没有早期 wave 交接 |
| Bedrossian–Germain–Masmoudi (2017) | 周期三维 Couette，$H^\sigma$ | $\mathrm{Re}^{-3/2}$ 数据全局、$t\gtrsim\mathrm{Re}^{1/3}$ 后趋于 streak | 严格控制混合、lift-up 与增强耗散 | 指数未到 $\mathrm{Re}^{-1}$ |
| BGM Below threshold (arXiv 2015；Memoirs 2020) | 高正则/Gevrey | $O(\mathrm{Re}^{-1})$ 数据全局并最终返回 Couette | 展示大瞬态增长仍可稳定 | 不是 breakdown 构造 |
| BGM Above threshold (arXiv 2015；Memoirs 2022) | 高正则 | 跟踪较大数据至与 $\nu$ 无关的固定小幅 $O(c_0)$ streak；论文将二次失稳称为预期阶段 | 最接近严格“到达 streak” | 没有穿过 breakdown |
| Wei--Zhang (2021) | 单位周期无壁三维 Couette，非齐次 $H^2$ | Theorem 1.1、Remark 1 与 Proposition 2.1 给出 $O(\nu)$ 全局稳定及全时段定量控制 | 已推出 $r_{\mathrm{exc}},r_{\mathrm{br},\theta}^{H^2}\gtrsim\nu$ | 不提供同范数失稳上界；公式核对基于 arXiv v1 |
| Chen–Wei–Zhang (2024) | 有限 no-slip 通道，$H^2$ | 同尺度全局稳定并在 $t\gg\mathrm{Re}^{1/3}$ 趋于 streak | 有壁稳定端 | 边界使失稳端更困难 |
| Li–Masmoudi–Zhao (arXiv 2022；CPAM 2024) | 二维临界空间 | 构造动态背景上的瞬态指数增长并得尖锐 $\nu^{1/2}$ 阈值 | 非自治动态失稳方法类比 | 维数、范数和机制不同 |
| Li–Zhao (2025) | 二维无边界热演化 shear | 在 $t\asymp\nu^{-1}$ 从 Rayleigh 谱稳定经过 embedded mode 进入谱不稳定 | 动态背景先形成、再失稳的严格模板 | 非三维可达 streak；论文未证明无外力非线性增长 |
| Li–Ren–Wang–Zhang (2026) | 二维单调 shear、neutral embedded eigenvalue | 对任意预先指定的有限 $M$，存在归一化数据和时间实现涡量增益 $\ge M$；多重 embedded mode 对某些数据给出线性时间增长；固定增益在充分小黏性下保留 | 增加 near-neutral、defective 与 resolvent 筛选 | 存在性结论、固定二维背景和涡量范数；无统一 $M(\nu)$ 或非线性闭合 |
| Bian–Grenier–Masmoudi–Zhao (2025) | 有边界、高正则 | 动态 Prandtl 层的边界驱动二次失稳 | 展示“动态层形成→二次失稳”可组织 | 不是无壁三维 $H^2$ 问题 |
| Wang–Gibson–Waleffe (2007) | 数值相干结构 | lower branch 呈现强 streak、弱 roll 与临界层 wave | 支持 vortex–wave 图景 | 相干结构距 Couette 并非 $O(\nu)$ |
| Song–Deguchi–Kawahara–Hwang (2026) | 有壁高 $Re$、多 wave QL--VWI | Couette 两波周期模型与 full-NS 轨道吻合；Poiseuille 两/三波准周期支由降阶模型构造 | 单模筛选后扩展多 wave 的依据 | 后者未作对应 full-NS 准周期解验证；不是最小初值或上界 |
| Schneider et al. (2008) | 数值 edge tracking | 层流–湍流边界与 edge state | 状态空间组织证据 | 有限 Reynolds 数与有限计算盒 |
| Rabin–Caulfield–Kerswell (2012) | 非线性优化 | minimal seed 与线性最优扰动不同 | 初值优化路线 | 常用能量范数，不能直接比较 $H^2$ 指数 |
| Duguet–Brandt–Larsson (2010) | 有壁有限盒、低维 nonlinear optimization | 等幅 $(1,\pm1)$ oblique pair 在二模子空间局部最优，并以差频生成 $(0,2)$ roll | 固定当前 reflection 子空间与多启动纪律 | $Re=400$ 的 $L^2$ 数值局部最优，不是全局或无壁结论 |
| Duguet et al. (2013) | 有壁有限盒、full NS 非线性优化 | 经验能量阈值 $E_c\sim125Re^{-2.7}$，路线包含 Orr、oblique interaction、lift-up 与 streak breakdown | 给出联合 wave--mean 优化的机制顺序 | 有限 $Re$ 的 $L^2$ 数值拟合，不是无壁 $H^2$ 上界 |
| Alizard (2020) | 有壁有限盒、单流向模 RNL | RNL 近似 oblique-wave 与 streamwise-vortex 两条 Couette 路径 | 单模 wave→mean 前向模型依据 | 阈值、区域与范数不匹配 |
| Alizard et al. (2021) | 有壁有限盒、单流向模 RNL | wave Reynolds stress 生成 mean roll/streak；restricted-optimal 的有限-$Re$ 能量拟合 $e_c\sim148Re^{-2.654}$ | 与当前固定流向模架构最接近的非线性下一模型 | 丢弃高谐波，且区域、范数与判据均不同 |
| Božić–Dwivedi–Jovanović (2026) | 有壁 Poiseuille、弱非线性 resolvent | oblique waves 二次生成 steady streak，并用奇异输入初始化四次优化 | 当前瞬时 roll-forcing 四次目标的最近方法先例 | 外加谐波 forcing、$L^2$ 与 steady resolvent，不能迁移常数 |

## 证据结论

**可直接推论（本仓库复用链 C4；原论文全证明仅 C2）。** Wei--Zhang 的同域、同范数估计已经闭合本仓库
$O(\nu)$ 稳定端；定理复用资产见
[`assets/math_papers/wei_zhang_2021/`](../../assets/math_papers/wei_zhang_2021/)。

**版本 2 工作猜想。** 尚缺从 $O(\nu)$ 的三维 $H^2$ 初值出发，经过早期 wave 严格相对衰减后，
在动态 streak 上重新产生固定大小 wave 的无外力构造。

截至 2026-07-13 的理论、机制与数值检索仍未找到同域、同范数、同 breakdown 事件的
$r_{\mathrm{br},\theta}^{H^2}(\nu;a_0,\delta_0)\lesssim\nu$ 定理。新增结果把决定性接口进一步
缩小为：早期残余
wave 到后期增长子空间的交接系数，乘以动态 streak 上的 time-ordered 增益，必须足以克服
$O(\nu)$ 初值成本。完整核查见
[2026-07-13 理论与数值文献更新](2026-07-13-theory-numerics-update.md)。

阶段 3 已排除当前单 Gaussian roll 家族作为直接线性匹配候选。阶段 4 的文献决策与 RNL
兼容性核查见 [单模 RNL 优化笔记](stage-4-rnl-optimization.md)；冻结谱与非模态机制的直接
文献边界见 [冻结 streak 失稳核查](stage-2-frozen-streak-instability.md)。

## 核验入口

- [Wei–Zhang arXiv](https://arxiv.org/abs/1803.01359)
- [BGM Sobolev, Annals of Mathematics](https://annals.math.princeton.edu/2017/185-2/p04)
- [BGM Below threshold](https://arxiv.org/abs/1506.03720)
- [BGM Above threshold](https://arxiv.org/abs/1506.03721)
- [Chen–Wei–Zhang](https://arxiv.org/abs/2006.00721)
- [Li–Masmoudi–Zhao](https://arxiv.org/abs/2203.10894)
- [Li–Zhao](https://arxiv.org/abs/2410.23798)
- [Li–Ren–Wang–Zhang](https://arxiv.org/abs/2602.07807)
- [Bian–Grenier–Masmoudi–Zhao](https://arxiv.org/abs/2409.00307)
- [Chapman, JFM](https://doi.org/10.1017/S0022112001006255)
- [Waleffe, Physics of Fluids](https://doi.org/10.1063/1.869185)
- [Lozano-Durán et al., JFM](https://doi.org/10.1017/jfm.2020.902)
- [Oxley–Kerswell, JFM](https://doi.org/10.1017/jfm.2025.10571)
- [Song–Deguchi–Kawahara–Hwang, JFM](https://doi.org/10.1017/jfm.2026.11500)
- [Božić–Dwivedi–Jovanović, arXiv](https://arxiv.org/abs/2602.09137)
- [Duguet–Brandt–Larsson, author PDF](https://perso.limsi.fr/duguet/publis/LUCA.pdf)
- [Alizard 2020 RNL article](https://doi.org/10.5802/crmeca.55)
