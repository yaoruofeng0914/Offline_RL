# 当前任务

## TRAIN-014-VERIFY · 学校端核对 Clean 与关闭训练期评估

**状态** `VERIFIED` · 2026-12-20 已验收。学校端已停止，无待执行任务。不要重跑短测或 BENCH-001。

[项目进展](PROJECT.md) · [验收日志](LOG.md) · [协作约定](AGENTS.md) · [执行时的验收要求](https://github.com/yaoruofeng0914/Offline_RL/blob/9024894cc66b3f262102a2e05ed317547ce0749b/collab/TASKS.md) · [学校端回执 b996aa2](https://github.com/yaoruofeng0914/Offline_RL/commit/b996aa29536d2e9f6daa2685b572c0c1a60196eb)

- [train-014 cfa3ac7](https://github.com/yaoruofeng0914/Offline_RL/commit/cfa3ac7cf9ba7b4535800d5a226ef50e73638781)，含 CLEAN-001。学校端 CPU 测试通过 23/23，研究端独立复跑通过 23/23。学校端在单张 RTX 3090 上串行完成 Hopper 10% 子集的 16 项短测，Clean 和 Random-Obs 各 8 项，耗时 56.33 秒。
- 每项训练更新 10 次，保留 10 个编号模型。学校端报告 160 份模型均严格回读并匹配索引和 SHA-256，策略参数有限，训练期评估、环境步进和训练期分数均为 0。
- 诊断种子对 (2, 13) 仅用于验证。正式进度仍为 1/2,520。这次未评估策略表现、完整日程或并行效率，未启动 PBC、批量训练或下一项任务。
