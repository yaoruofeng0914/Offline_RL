# 当前任务

目前没有待执行任务。

## TRAIN-010 · Hopper 动作与奖励污染单卡短测

**状态** `VERIFIED`。2026-12-19 研究端已验收[学校端回执 436dd66](https://github.com/yaoruofeng0914/Offline_RL/commit/436dd6687689e7656572bb9123bd9d15ca0813cf)，对应 [dev a10ae29](https://github.com/yaoruofeng0914/Offline_RL/commit/a10ae297f702d38ae7cc985d485288327adf95d2)。本任务已结束，无需再次执行。

- 学校端 CPU 专项 15/15、完整回归 91/91。预览和 RTX 3090 短测均退出 0。研究端独立复跑合成 CPU 专项 15/15。
- 随机动作、对抗动作、随机奖励、对抗奖励四组各 9/9。固定训练种子 2、污染种子 13、污染概率 0.3。各组在 Hopper 既有 10% 子集上选中并实际改变 9,865 行。四组受扰位置完全一致，缓存各自独立。未选中行和非目标字段保持不变。
- 仅对抗动作加载一次 IQL 双 Q 权重并完成 1,000 次扰动优化。36 项短测各更新 10 次，共 360 份编号检查点通过哈希核对和严格加载。CSV 与 JSONL 各保留同一批 520 条分数。
- 未覆盖 UDT、RDT 第 50 轮后的异常值校正。未选分，未启动正式训练或独立评估。调试产物留在学校主机。

[原任务与验收要求](https://github.com/yaoruofeng0914/Offline_RL/blob/2f0ede72345c18dbefd6df2e4d923e056547eca0/collab/TASKS.md) · [项目进展](PROJECT.md) · [反馈日志](LOG.md)
