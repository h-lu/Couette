# 三维 Couette 流的 $H^2$ 匹配条带破裂猜想

这是一个面向严格 PDE 研究的可复现工作仓库。核心问题是：在三维平面 Couette 流附近，真正产生
`roll → streak → wave regrowth → streak breakdown` 的最小 $H^2$ 初值是否恰为
$O(\nu)=O(\mathrm{Re}^{-1})$。

首版聚焦

$$
\Omega_\infty=\mathbb T_x\times\mathbb R_y\times\mathbb T_z,
$$

完成问题定义、证据分级、研究路线以及 lift-up/增强耗散的解析基准。它不是完整三维
Navier–Stokes DNS，也没有宣称解决条带破裂猜想。

## 核心猜想

记 $P_0$ 为流向平均，$P_{\ne0}=I-P_0$。对固定的破裂判据，定义
$r_{\mathrm{br}}^{H^2}(\nu)$ 为能够使非零流向部分先衰减、随后在动态生成的强 streak 上重新增长到
固定尺度的初值 $H^2$ 范数下确界。目标是证明

$$
c\nu\le r_{\mathrm{br}}^{H^2}(\nu)\le C\nu,
\qquad \nu\to0.
$$

严格版本见 [问题定义](docs/problem/conjecture.md)。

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
.venv/bin/couette reproduce --all
```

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

## 结果格式

每组配置对应

```text
results/<experiment>/<config-digest>/
├── config.json
├── metadata.json
├── series.csv
├── scaling.csv
├── summary.json
├── figure.png
└── figure.pdf
```

配置摘要使用规范化 JSON 的 SHA-256 前 12 位。不同配置不会写入同一目录。

## 研究地图

- [符号与区域](docs/problem/notation.md)
- [严格猜想与诊断量](docs/problem/conjecture.md)
- [Lift-up 推导](docs/theory/lift-up.md)
- [增强耗散推导](docs/theory/enhanced-dissipation.md)
- [弱偏离阈值证明路线](docs/theory/weak-excursion-threshold.md)
- [阶段 0–9 路线图](docs/roadmap/research-stages.md)
- [阶段 2 冻结谱接口](docs/roadmap/stage-2-frozen-streak-interface.md)
- [文献证据矩阵](docs/literature/evidence-matrix.md)
- [研究日志规范](docs/research-log/README.md)

## 当前没有证明什么

本仓库目前没有证明：可达 streak 的三维谱失稳、慢变非自治 wave regrowth、非线性退出、
$r_{\mathrm{br}}^{H^2}(\nu)\lesssim\nu$、有限 no-slip 通道中的匹配阈值，或完整自维持循环。
这些边界是研究结果的一部分，不应在汇报中省略。

## 引用与许可证

书目信息见 [CITATION.cff](CITATION.cff)；论文数据库见
[references.bib](references/references.bib)。代码与仓库原创文本采用 MIT 许可证；外部论文仍受各自许可约束。
