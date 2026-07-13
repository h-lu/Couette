# 三维 Couette 流的 $H^2$ 匹配条带破裂猜想

这是一个面向严格 PDE 研究的可复现工作仓库。核心问题是：在三维平面 Couette 流附近，真正产生
`roll → streak → wave regrowth → streak breakdown` 的最小 $H^2$ 初值是否恰为
$O(\nu)=O(\mathrm{Re}^{-1})$。

首版聚焦

$$
\Omega_\infty=\mathbb T_x\times\mathbb R_y\times\mathbb T_z,
$$

完成问题定义、证据分级、研究路线以及 lift-up/增强耗散的解析基准。历史字面版本 1 已因
$\eta_\nu\equiv0$ 使 breakdown 事件为空而被证否；完整论证见
[量词审计](docs/research-log/2026-07-13-conjecture-quantifier-audit.md)。当前研究目标是另行闭合
量词的固定相对衰减版本 2；其下界已知，匹配上界仍开放。本仓库不是完整三维
Navier–Stokes DNS，也没有宣称解决版本 2 条带破裂猜想。

## 版本 2 核心猜想

记 $P_0$ 为流向平均，$P_{\ne0}=I-P_0$。对固定的破裂判据，定义
$r_{\mathrm{br},\theta}^{H^2}(\nu;a_0,\delta_0)$ 为能够使非零流向部分先严格相对衰减、随后在
动态生成的强 streak 上重新增长到固定尺度的初值 $H^2$ 范数下确界。对预先固定的
$a_0,\delta_0>0$ 与 $0<\theta<1$，版本 2 的目标是证明

$$
c\nu\le r_{\mathrm{br},\theta}^{H^2}(\nu;a_0,\delta_0)\le C\nu,
\qquad \nu\to0.
$$

版本 1 的证否状态和版本 2 的精确量词见 [问题定义](docs/problem/conjecture.md)。
下一解析里程碑由 [GitHub issue #1](https://github.com/h-lu/Couette/issues/1) 跟踪：先证明
同一初始 wave 的非自治净交接可以通过 Duhamel/bootstrap 闭合成 full Navier--Stokes
版本 2 见证，再分别寻找满足假设的可达 profile 或统一 no-go 界。当前
[设计](docs/superpowers/specs/2026-07-13-v2-conditional-closure-design.md)与
[执行计划](docs/superpowers/plans/2026-07-13-v2-conditional-closure.md)不声称该条件引理或匹配上界
已经证明。

## 证据标签

- **已证明事实**：有可定位的定理或仓库内完整证明。
- **可直接推论**：依赖项和推导链均已写明。
- **数值证据**：记录离散、参数、误差和复现命令。
- **工作猜想**：明确未证明环节与可能失败方式。

计算图像、拟合指数或冻结算子的候选特征值都不能自动升级为定理。

## 快速开始

需要 Python 3.11 或更高版本：

```bash
python -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

运行两个基准：

```bash
.venv/bin/couette lift-up --config configs/lift_up.yaml
.venv/bin/couette enhanced-dissipation --config configs/enhanced_dissipation.yaml
.venv/bin/couette frozen-streak --config configs/frozen_streak.yaml
.venv/bin/couette nonmodal-streak --config configs/nonmodal_streak.yaml
.venv/bin/couette time-ordered-streak --config configs/time_ordered_streak.yaml
.venv/bin/couette rnl-seed-optimize --config configs/rnl_seed_optimization.yaml
.venv/bin/couette rnl-scout --config configs/rnl_scout.yaml
.venv/bin/couette reproduce --all
```

高分辨率定点复核可使用 `configs/nonmodal_streak_refined.yaml` 和
`configs/nonmodal_streak_highres.yaml`；参数并行入口是
`scripts/run_nonmodal_scan.py`，聚合入口是 `scripts/summarize_nonmodal_scan.py`。

验证仓库：

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python -m build
```

## 首版可运行内容

### Lift-up

对横截面 Laplace 特征模态，代码计算

$$
R(t)=\varepsilon e^{-\nu\lambda t},\qquad
S(t)=\varepsilon t e^{-\nu\lambda t},
$$

并复核

$$
t_{\max}=(\nu\lambda)^{-1},\qquad
S_{\max}=\frac{\varepsilon}{e\nu\lambda}.
$$

默认扫描取 $\varepsilon=0.2\nu$，拟合得到 $t_{\max}\propto\nu^{-1}$、
$S_{\max}\propto\nu^0$。

### 增强耗散

对 shearing wave，代码计算

$$
\log D(t)=-\nu\left[(k^2+\eta^2+\ell^2)t-\eta kt^2+\frac{k^2t^3}{3}\right],
$$

使用独立数值求积交叉验证，并检验 $t_{\mathrm{ED}}\sim\nu^{-1/3}$。

### 可达 streak 的冻结谱筛选

阶段 1 已在单位周期无壁区域中闭合 $r_{\mathrm{exc}}(\nu,\delta)\asymp\nu$，并构造
无外力、流向无关的精确 roll--streak 轨道。阶段 2 工作流生成该精确轨道快照的 Galerkin
数值近似（候选可达 profile），使用
Hermite$(y)$--Fourier$(z)$ 离散筛选冻结三维谱点，并输出过分辨 residual、散度缺陷、左右
特征向量条件数和截断漂移。没有无限维尾项闭合时，结果只标为候选谱点。

### 可达 streak 的非模态增长

冻结谱点不收敛时，`nonmodal-streak` 直接计算 resolvent 最小奇异值和冻结传播算子
\(e^{TA_N}\) 的最大奇异值，并与零 streak、refined 截断及多个 Hermite scale 比较。
有限维增益即使收敛，也不等于真实慢变轨道上的动态 wave regrowth。

### 可达轨道的 time-ordered 增长

`time-ordered-streak` 在慢时间上用 Gauss--Magnus 传播子同时比较 pure-streak 与包含
reachable roll 的完整线性化轨道。输入范数直接使用
\(\|(I-\Delta)q\|_2\)，并保留 Hermite 导数外溢模和连续无散约束；输出使用 \(L^2\)。
该工作流仍是有限维线性筛选，不包含非线性反馈或无限维尾界。

### 单流向模 RNL 与 oblique seed 优化

阶段 4 保留一个非零流向模、流向平均 mean 及两者之间的 Reynolds-stress 反馈。
RNL seed optimizer 在精确 \(H^2\) 球和
\(q_{-\beta}=\operatorname{diag}(1,1,-1)q_{+\beta}\) 对称类中，以初始 mean-roll
forcing 的 \(L^2\) 范数为四次目标，执行 Gaussian、跨分辨率 transfer 和确定性随机
多启动 L-BFGS 搜索。该目标只是有限时间优化的初始化器，不等于 wave regrowth 或猜想上界。

## 结果格式

每组配置对应

```text
results/<experiment>/<config-digest>/
├── config.json
├── metadata.json
├── summary.json
└── <experiment-specific artifacts>
```

解析基准写入 `series.csv`、`scaling.csv` 和同名 PNG/PDF；冻结谱工作流写入 profile、
eigenpair、residual、convergence、tail-bound 和 uniformity 产物。

配置摘要使用规范化 JSON 的 SHA-256 前 12 位。不同配置不会写入同一目录。

## 研究地图

- [符号与区域](docs/problem/notation.md)
- [严格猜想与诊断量](docs/problem/conjecture.md)
- [Lift-up 推导](docs/theory/lift-up.md)
- [增强耗散推导](docs/theory/enhanced-dissipation.md)
- [阶段 1 完整定理与兼容性核查](docs/theory/weak-excursion-threshold.md)
- [版本 2 条件闭合设计](docs/superpowers/specs/2026-07-13-v2-conditional-closure-design.md)
- [版本 2 条件闭合执行计划](docs/superpowers/plans/2026-07-13-v2-conditional-closure.md)
- [阶段 0–9 路线图](docs/roadmap/research-stages.md)
- [阶段 2 冻结谱接口](docs/roadmap/stage-2-frozen-streak-interface.md)
- [阶段 2 非模态增长接口](docs/roadmap/stage-2-nonmodal-interface.md)
- [阶段 3 time-ordered 接口](docs/roadmap/stage-3-time-ordered-interface.md)
- [阶段 2 非模态 HPC 筛选日志](docs/research-log/2026-07-13-stage-2-nonmodal-hpc.md)
- [阶段 3 共形 H2 与 whole-path 日志](docs/research-log/2026-07-13-stage-3-h2-time-ordered.md)
- [阶段 4 RNL 与 sheared-coordinate 日志](docs/research-log/2026-07-13-stage-4-rnl.md)
- [文献证据矩阵](docs/literature/evidence-matrix.md)
- [2026-07-13 理论与数值文献更新](docs/literature/2026-07-13-theory-numerics-update.md)
- [阶段 2 冻结 streak 文献核查](docs/literature/stage-2-frozen-streak-instability.md)
- [阶段 4 单模 RNL 文献核查](docs/literature/stage-4-rnl-optimization.md)
- [研究日志规范](docs/research-log/README.md)

## 当前没有证明什么

本仓库目前没有证明：可达 streak 的三维谱失稳、慢变非自治 wave regrowth、非线性退出、
$r_{\mathrm{br},\theta}^{H^2}(\nu;a_0,\delta_0)\lesssim\nu$、有限 no-slip 通道中的匹配阈值，
或完整自维持循环。
这些边界是研究结果的一部分，不应在汇报中省略。

## 引用与许可证

书目信息见 [CITATION.cff](CITATION.cff)；论文数据库见
[references.bib](references/references.bib)。代码与仓库原创文本采用 MIT 许可证；外部论文仍受各自许可约束。
