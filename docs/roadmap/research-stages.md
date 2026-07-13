# 阶段 0–9 研究路线

| 阶段 | 可验收目标 | 当前判断 |
|---|---|---|
| 0 | 固定区域、范数、投影和 breakdown 判据 | 本仓库首版完成 |
| 1 | 严格写出 $r_{\mathrm{exc}}\asymp\nu$ | 已完成；同域、同范数、同输出已核查 |
| 2 | 显式可达 streak 的冻结三维谱失稳 | 单 Gaussian 家族未得到收敛谱点 |
| 3 | 慢变动态 streak 上的线性 wave regrowth | 共形 whole-path 已完成；单 Gaussian 家族只有 $O(1)$ 增益 |
| 4 | wave--mean 联合优化与非线性 breakdown | total finite-time seed 的 peak streak 为 Gaussian 的 $2.29$--$3.16$ 倍；仍无 wave regrowth |
| 5 | 无壁区域中的尖锐 $H^2$ 匹配 | 核心猜想完整解决 |
| 6 | 有限 no-slip 通道中的尖锐匹配 | 需边界层与临界层理论 |
| 7 | 一轮 roll–streak–wave–roll 自维持过程 | 更强开放问题 |
| 8 | 长期非层流不变集或统一长时间退出 | 远期目标 |
| 9 | 局部湍流斑点与统计转捩 | 远期目标 |

## 当前优先级

1. 冻结 total-target RNL 的 peak-streak snapshot，重做 base/refined 三维谱与 finite-time
   nonmodal 核查，判断这条真实可达 streak 是否给出 wave 侧正信号。
2. 以 total-target seed 为初始化，建立 sampled peak streak 或同一时刻 streak--wave
   product 的优化；瞬时 roll forcing 不再作为唯一筛选量。
3. 做 unrestricted spanwise 对照，检验 \(\beta=\pm1\) reflection 子空间的充分性。
4. 对所有新候选做 base/refined 转移，检查 moving divergence、物理 \(H^2\) overflow、
   mean--wave 交换和目标值漂移。
5. 只把给出 wave 侧正信号的候选送入相对/对数振幅的 \(O(\nu^{-1})\) 长窗，并在
   \(\nu\) 网格检查早期 wave、后期 regrowth 和固定 streak 三项判据。
6. 只有离散净匹配达到 \(\nu^{-1}\) 后，才闭合高谐波、无限维尾项和 nonlinear remainder。

直接从有限通道的尖锐 $H^2$ 定理开始，会同时引入物理边界层、内部临界层和非自治非自伴增长，
不作为首个里程碑。
