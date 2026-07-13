# 阶段 0–9 研究路线

| 阶段 | 可验收目标 | 当前判断 |
|---|---|---|
| 0 | 固定区域、范数、投影和 breakdown 判据 | [版本 1](../problem/conjecture.md#历史版本-1原条件与证否状态) 被量词边界反例证否；[版本 2](../problem/conjecture.md#修复版本-2相对衰减事件) 定义已固定 |
| 1 | 严格写出 $r_{\mathrm{exc}}\asymp\nu$ | 已完成；同域、同范数、同输出已核查 |
| 2 | 显式可达 streak 的冻结三维谱失稳 | total-target peak-streak 的瞬态通道 screen-negative；谱因 eigen tail 仍 raw，转向 dangerous snapshots |
| 3 | 慢变动态 streak 上的线性 wave regrowth | 共形 whole-path 已完成；单 Gaussian 家族只有 $O(1)$ 增益，转向同一 seed 的非自治交接估计 |
| 4 | wave--mean 联合优化与非线性 breakdown | peak-streak wave-only 分支退出；先闭合条件式 nonlinear theorem，再按理论 gate 定向计算 |
| 5 | 无壁区域中的尖锐 $H^2$ 匹配 | 版本 2 核心猜想完整解决 |
| 6 | 有限 no-slip 通道中的尖锐匹配 | 需边界层与临界层理论 |
| 7 | 一轮 roll–streak–wave–roll 自维持过程 | 更强开放问题 |
| 8 | 长期非层流不变集或统一长时间退出 | 远期目标 |
| 9 | 局部湍流斑点与统计转捩 | 远期目标 |

## 当前优先级

1. 以 [GitHub issue #1](https://github.com/h-lu/Couette/issues/1) 为理论主线，先建立“同一
   wave 的早期衰减与后期 \(\nu^{-1}\) 净增益 \(\Rightarrow\) full Navier--Stokes
   版本 2 见证”的 conditional nonlinear closure。精确接口见
   [设计](../superpowers/specs/2026-07-13-v2-conditional-closure-design.md)，执行批次见
   [计划](../superpowers/plans/2026-07-13-v2-conditional-closure.md)。
2. 正向和证否路线共用同一可达 2D3C 基轨道与传播子接口：正向寻找完整终态下界，证否则对
   所有 \(O(\nu)\)-可达 mean 路径控制 early-survival/late-amplification 净乘积。
3. 优先攻克 \(t_2\asymp\nu^{-1}\) 上包含无限 streamwise 谐波尾的 viscosity-uniform
   mode-weighted Duhamel 双线性界；若不能闭合，必须把第一条失败估计及所需 \(\nu\) 次数写明。
4. 只有理论给出 profile statistic、模态、相位、符号或时间窗的 theorem-derived targeted
   gate 时，才调用现有 8 个 base/refined 配对 RNL 候选。peak-streak wave-only 分支不再加密；
   其冻结产物见 [`45d0d0da69a4`](../../results/rnl_frozen_analysis/45d0d0da69a4/)。
5. 定向候选只有在出现内部正时间峰、相对零 mean 效应超过预设门槛并通过 base/refined 转移后，
   才升级到 full-orbit；只有净增益接近 \(\nu^{-1}\)，才启动 \(O(\nu^{-1})\) 长窗与具体
   nonlinear closure。

当前数值结论只淘汰 total-target peak-streak 的 wave-only 有限候选族，不改变阶段 1 下界，
也不能判定[版本 2 工作猜想](../problem/conjecture.md#版本-2-工作猜想与精确量词)。版本 1 已由独立于
这些计算的[零序列量词审计](../research-log/2026-07-13-conjecture-quantifier-audit.md)证否。

直接从有限通道的尖锐 $H^2$ 定理开始，会同时引入物理边界层、内部临界层和非自治非自伴增长，
不作为首个里程碑。
