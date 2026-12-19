# 当前任务

目前没有待执行任务。

## TRAIN-008 · Hopper 真实数据与单卡小测试

**状态** `VERIFIED`。2026-12-19 研究端已验收[学校端回执 65d8e42](https://github.com/yaoruofeng0914/Offline_RL/commit/65d8e423a50fc350f9008f547b9fd9082d2feadb)，对应 [dev dd2f8a2](https://github.com/yaoruofeng0914/Offline_RL/commit/dd2f8a2eb58deb9acdd5452ca510e1dc20aaa049)。本次任务已结束，无需再次执行。

- 学校端 CPU 专项 7/7、完整回归 83/83，通过单卡 RTX 3090 短测。研究端独立复跑 CPU 专项 7/7。
- 九个算法使用 Hopper 既有 10% 子集，随机观测污染概率 0.3，训练种子 2、污染种子 13。UDT 创建缓存，其余八项命中同一键，受扰行数均为 9,865。
- 每个算法 10 次训练更新，已记录损失及受检梯度均有限。90 份编号检查点通过哈希比对及严格加载。CSV 与 JSONL 各保留同一批 130 条分数。
- 仅验证上述短测范围，未选择最终分数，未启动完整 benchmark 或独立评估。所有调试产物仅保留在学校主机。

[原任务与验收要求](https://github.com/yaoruofeng0914/Offline_RL/blob/2424346ae405b14738769f89ed8a5e5a87be7686/collab/TASKS.md) · [项目进展](PROJECT.md) · [反馈日志](LOG.md)
