# 当前任务

目前没有待执行任务。

## TRAIN-009 · Hopper 对抗观测污染与单卡小测试

**状态** `VERIFIED`。2026-12-19 研究端已验收[学校端回执 b262cd6](https://github.com/yaoruofeng0914/Offline_RL/commit/b262cd6f9cf2bc7f6f8231de51a3db1b93fad8d2)，对应 [dev ec9b965](https://github.com/yaoruofeng0914/Offline_RL/commit/ec9b965bc227e6797d91542c977accd315d893b8)。本次任务已结束，无需再次执行。

- 学校端 CPU 专项 11/11、完整回归 87/87，单卡 RTX 3090 短测退出 0。研究端复跑 CPU 专项 11/11 和 DT、RDT 周期评估对照通过。
- 仅用 Hopper 既有 10% 子集，训练种子 2、污染种子 13、对抗观测污染概率 0.3。独立重算索引一致，9,865 行被选中且发生变化，幅度符合要求。未选观测、动作、奖励及其他字段保持不变。
- IQL 双 Q 权重核对与加载通过。1,000 次优化只更新扰动变量，独立创建一份缓存，九个算法全部命中。各算法完成 10 次训练更新，记录的损失和受检梯度均有限。
- 90 份编号检查点通过哈希比对及严格加载。CSV 与 JSONL 各保留同一批 130 条分数。未选分，未启动正式训练或独立评估。数据、模型、缓存和分数明细保留在学校主机。

[原任务与验收要求](https://github.com/yaoruofeng0914/Offline_RL/blob/38d72050abfcfac04b6d852839c9d258d02332fa/collab/TASKS.md) · [项目进展](PROJECT.md) · [反馈日志](LOG.md)
