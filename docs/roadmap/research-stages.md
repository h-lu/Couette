# 阶段 0–9 研究路线

| 阶段 | 可验收目标 | 当前判断 |
|---|---|---|
| 0 | 固定区域、范数、投影和 breakdown 判据 | [版本 1](../problem/conjecture.md#历史版本-1原条件与证否状态) 被量词边界反例证否；[版本 2](../problem/conjecture.md#修复版本-2相对衰减事件) 定义已固定 |
| 1 | 严格写出 $r_{\mathrm{exc}}\asymp\nu$ | 已完成；同域、同范数、同输出已核查 |
| 2 | 显式可达 streak 的冻结三维谱失稳 | total-target peak-streak 的瞬态通道 screen-negative；谱因 eigen tail 仍 raw，转向 dangerous snapshots |
| 3 | 慢变动态 streak 上的线性 wave regrowth | 共形 whole-path 已完成；单 Gaussian 家族只有 $O(1)$ 增益 |
| 4 | wave--mean 联合优化与非线性 breakdown | peak-streak wave-only 分支退出；下一候选是 $O(\nu)$ roll+wave 联合初值与 full-orbit regrowth |
| 5 | 无壁区域中的尖锐 $H^2$ 匹配 | 版本 2 核心猜想完整解决 |
| 6 | 有限 no-slip 通道中的尖锐匹配 | 需边界层与临界层理论 |
| 7 | 一轮 roll–streak–wave–roll 自维持过程 | 更强开放问题 |
| 8 | 长期非层流不变集或统一长时间退出 | 远期目标 |
| 9 | 局部湍流斑点与统计转捩 | 远期目标 |

## 当前优先级

1. 沿 total-target RNL 轨道扫描由最大 \(\|S_y\|_\infty\)、
   \(\|S_z\|_\infty\)、拐点和 streak--wave product 标记的 dangerous snapshots；
   peak-streak wave-only 分支不再继续加密。当前冻结产物见
   [`45d0d0da69a4`](../../results/rnl_frozen_analysis/45d0d0da69a4/)。
2. 若 dangerous-snapshot 筛选仍无 material wave 信号，以 total-target seed 为初始化，
   优化 \(O(\nu)\) roll+wave 联合初值并在 full RNL orbit 上检查 time-ordered regrowth。
3. 做 unrestricted spanwise 对照，检验 \(\beta=\pm1\) reflection 子空间的充分性，并扩展
   首个非零流向模以外的候选。
4. 对所有新候选做 base/refined 转移，检查 moving divergence、物理 \(H^2\) overflow、
   mean--wave 交换和目标值漂移。
5. 只把给出 wave 侧正信号的候选送入相对/对数振幅的 \(O(\nu^{-1})\) 长窗，并在
   \(\nu\) 网格检查早期 wave、后期 regrowth 和固定 streak 三项判据。
6. 只有离散净匹配达到 \(\nu^{-1}\) 后，才闭合高谐波、无限维尾项和 nonlinear remainder。

当前数值结论只淘汰 total-target peak-streak 的 wave-only 有限候选族，不改变阶段 1 下界，
也不能判定[版本 2 工作猜想](../problem/conjecture.md#版本-2-工作猜想与精确量词)。版本 1 已由独立于
这些计算的[零序列量词审计](../research-log/2026-07-13-conjecture-quantifier-audit.md)证否。

直接从有限通道的尖锐 $H^2$ 定理开始，会同时引入物理边界层、内部临界层和非自治非自伴增长，
不作为首个里程碑。
