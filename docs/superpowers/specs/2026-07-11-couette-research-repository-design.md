# 三维 Couette 流研究仓库设计

日期：2026-07-11  
状态：已批准并进入实施

## 1. 目标

本仓库为“三维 Couette 流的 $H^2$ 匹配条带破裂猜想”建立一个文档驱动、可复现、可审计的理论研究工作台。首版聚焦无壁区域

$$
\Omega_\infty=\mathbb T_x\times\mathbb R_y\times\mathbb T_z,
$$

并服务于研究纲要中的阶段 0–2：

1. 固定问题、符号、阈值与 breakdown 判据；
2. 整理弱偏离阈值 $r_{\rm exc}(\nu,\delta)\asymp\nu$ 的严格证明路线；
3. 为显式可达 streak 的冻结谱失稳研究定义计算接口和验证标准。

首版实现 lift-up 与增强耗散的可运行基准，但不实现完整三维 Navier–Stokes DNS，也不声称证明条带破裂猜想。

## 2. 研究纪律

每项陈述必须归入以下证据等级之一：

- **已证明事实**：有可定位的定理、命题或自包含证明；
- **可直接推论**：给出依赖结果和推导链；
- **数值证据**：记录离散、误差、参数和复现命令；
- **工作猜想**：明确未证明环节与可能失败模式。

生成图和参数拟合不能作为定理证明。冻结算子的数值特征值也不能自动推出慢变非自治系统的增长。

## 3. 仓库架构

```text
Couette/
├── README.md
├── pyproject.toml
├── CITATION.cff
├── LICENSE
├── Makefile
├── configs/
├── docs/
│   ├── problem/
│   ├── theory/
│   ├── roadmap/
│   ├── literature/
│   ├── research-log/
│   └── superpowers/
├── src/couette/
│   ├── models/
│   ├── diagnostics/
│   ├── numerics/
│   ├── plotting/
│   └── cli.py
├── experiments/
│   ├── lift_up/
│   └── enhanced_dissipation/
├── notebooks/
├── references/references.bib
├── results/
└── tests/
```

边界约定：

- `src/couette/` 是稳定、可测试的计算库；
- `experiments/` 是可复现实验入口，不复制核心公式；
- `notebooks/` 只作为薄探索层，不承载唯一实现；
- `docs/` 保存问题定义、证明依赖、研究路线和失败记录；
- `results/` 仅提交小型基准结果，大规模输出默认忽略。

## 4. 数学组件

### 4.1 Lift-up 基准

对横截面 Laplace 特征值 $\lambda>0$，实现

$$
R(t)=\varepsilon e^{-\nu\lambda t},\qquad
S(t)=\varepsilon t e^{-\nu\lambda t}.
$$

解析诊断为

$$
t_{\max}=\frac{1}{\nu\lambda},\qquad
S_{\max}=\frac{\varepsilon}{e\nu\lambda}.
$$

参数扫描取 $\varepsilon=C\nu$，检验最大 streak 在 $\nu\to0$ 时保持 $O(1)$。

### 4.2 增强耗散基准

对 shearing wave $(k,\eta,\ell)$，实现精确衰减因子

$$
D(t)=\exp\left[-\nu I(t)\right],
$$

其中

$$
I(t)=(k^2+\eta^2+\ell^2)t-\eta k t^2+\frac{k^2t^3}{3}.
$$

同时以数值求积交叉验证 $I(t)$，并用固定衰减阈值定义 $t_{\rm ED}$，检验

$$
t_{\rm ED}\sim\nu^{-1/3}.
$$

### 4.3 阶段 2 接口

冻结 streak 研究以

$$
U_A(y,z)=y+A\phi(y)\cos(\beta z)
$$

为目标背景。首版只写清 profile、线性算子、离散输出、残差、谱隔离和无限维尾项控制所需接口，不提供未经验证的“稳定/不稳定”结论。

## 5. 数据流与可复现性

```text
YAML 配置
  -> 类型与物理约束校验
  -> 模型求值
  -> 诊断量和标度拟合
  -> CSV/JSON 数值数据
  -> PNG/PDF 图形
  -> metadata.json
```

`metadata.json` 至少记录配置、执行命令、包版本、Python 版本、Git 提交和 UTC 时间。相同配置必须产生数值一致的结构化数据；带时间戳的元数据除外。

## 6. CLI 与配置

统一入口为：

```bash
couette lift-up --config configs/lift_up.yaml
couette enhanced-dissipation --config configs/enhanced_dissipation.yaml
couette reproduce --all
```

配置错误应在计算前失败，并给出具体字段名。物理约束至少包括：

- $\nu>0$；
- $\lambda>0$；
- lift-up 的 $\varepsilon\ge0$；
- 增强耗散要求 $k\ne0$；
- 时间网格严格递增且非负；
- 衰减阈值位于 $(0,1)$。

## 7. 错误处理

- 配置或参数错误抛出 `ValueError`，CLI 转成简洁的非零退出；
- 输出目录不得静默覆盖不同配置生成的结果；
- 浮点下溢通过保存 `log_decay` 处理，图形层再按需指数化；
- 标度拟合若数据点不足或退化，应明确失败而非返回误导性指数；
- Git 信息不可用时记录 `unknown`，不阻塞数学计算。

## 8. 测试与验收

单元测试覆盖：

1. lift-up 解析峰值公式；
2. shearing-wave 积分的解析式与数值积分一致；
3. 参数约束与失败路径；
4. 对数域计算在小 $\nu$、长时间下保持有限；
5. 标度拟合恢复 $-1$ 和 $-1/3$ 指数；
6. CLI 冒烟测试和输出 schema；
7. 两个默认实验可从干净环境复现。

首版验收标准：

- `pytest` 全部通过；
- 两个默认实验成功生成结构化数据与图；
- README 中的快速开始命令可执行；
- 文档明确区分已知定理、推论、数值证据和猜想；
- 不含未完成占位符或伪造引用；
- 研究纲要的核心定义、路线和开放障碍可在仓库中定位。

## 9. 非目标

首版明确不包含：

- 完整三维 Navier–Stokes DNS；
- no-slip 有限通道；
- 经验证的冻结 streak 谱不稳定定理；
- 慢变非自治演化算子增长下界；
- 非线性 wave regrowth 或自维持循环的证明；
- 大规模 GPU 参数扫描。

这些内容保留在路线图中，只有在对应数学接口与验证准则完成后进入实施。

## 10. 技术选择

- Python 3.11 及以上；
- NumPy、SciPy、Matplotlib、PyYAML；
- pytest、Ruff；
- `src/` 布局与 `pyproject.toml`；
- MIT 许可证；
- 中文为主要研究文档语言，代码标识符和公共 API 使用英文。
