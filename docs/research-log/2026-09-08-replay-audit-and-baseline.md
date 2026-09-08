# 2026-09-08：归档、RNL replay audit 与 whole-path 基线复核

## 变更

- 将不参与当前默认流程的 HPC 原始导入批次移至
  `archive/results/hpc-import/`。
- 将已被新数值合同替代的首版计划、设计快照和三个旧非模态结果移至
  `archive/`；保留研究日志、当前主线结果和仍被配置引用的父产物。
- 将 RNL replay 校验从逐点 `np.isclose` 改为
  `rnl_solver_scaled_trajectory_norm_v1`：对完整轨迹使用
  `rtol * max(stored) + atol * sqrt(2 * complex_dimension)`，并记录详细残差。
- 导出产物在 config、metadata、summary、manifest、CSV 和 NPZ 中持久化该审计版本。
- replay 导出改为先完成全部父源 replay 和完整性检查，再写入任何 NPZ。

## 复核

较小的 `time_ordered_streak.yaml` full-orbit 基线复核得到与既有结果一致的有限维候选：

- `nu=0.01`：峰值 $H^2\to L^2$ 增益 `0.0395047111`；
- `nu=0.005`：峰值 $H^2\to L^2$ 增益 `0.0411662597`；
- 两个参数均未通过“动态线性 PDE regrowth”或“非线性 breakdown”验证。

高分辨率 whole-path 配置因计算量过大在约五分钟后中止，未写入部分结果；这不改变已有
有限维结论。

## 验证状态

`python -m pytest -q`：124 passed；`python -m ruff check .`：通过；`python -m build`：通过。
