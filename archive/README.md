# 归档资料

本目录保存不参与当前默认实验流程的历史原始产物。它们保留用于审计、复核和追溯，当前代码与配置不依赖这些路径。

- `results/hpc-import/`：2026-07-13 从 HPC 导入的非模态、共形 H²、full-orbit 和 whole-path 扫描原始结果。

归档资料不应被当作当前主线的最新结论；主线结果仍位于 `results/<experiment>/`，并由 `configs/` 中的配置复现。

- `docs/superpowers/plans/2026-07-11-couette-research-baseline.md`：已完成的首版实施计划。
- `docs/superpowers/specs/2026-07-11-couette-research-repository-design.md`：首版仓库设计快照；目录结构和功能范围已被当前 README 与源码替代。
- `results/nonmodal_streak/{829e359ad4aa,beeca941de14,c69767a67bd0}/`：旧离散 L² 非模态合同的结果；已由主线共形无散、精确 H² 诊断替代，且不再被当前配置或文档消费。

旧非模态结果的归档说明：

| digest | 旧合同 | 当前替代 |
| --- | --- | --- |
| `829e359ad4aa` | 方阵投影、离散 L² | `aa8dee6acd4f` 的共形无散 H²→L² |
| `beeca941de14` | 方阵投影、离散 L² | `aa8dee6acd4f` 的共形无散 H²→L² |
| `c69767a67bd0` | 方阵投影、离散 L² | `aa8dee6acd4f` 的共形无散 H²→L² |
- `results/time_ordered_streak/43fbcfbc460d/`：2026-09-08 高分辨率 whole-path 复核的中止性部分产物，仅保留用于说明计算中止，不能作为结果使用。
