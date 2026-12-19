# 当前任务

## BENCH-001 · DT 在 Hopper 随机观测污染下的单种子试跑

**状态** `VERIFIED` · 2026-12-20 已验收，已计入正式计划。学校端已停止，无待执行任务。不要重跑或自动启动后续种子。

[项目进展](PROJECT.md) · [验收日志](LOG.md) · [协作约定](AGENTS.md) · [执行时的单种子任务](https://github.com/yaoruofeng0914/Offline_RL/blob/e752ff86059ce5f39b49e38ab550b37051724ce8/collab/TASKS.md) · [学校端回执 df250b8](https://github.com/yaoruofeng0914/Offline_RL/commit/df250b8e20ce5207fb65f254b36b49ffb786e57a)

- 已完成作业 `DT_hopper-medium-replay-v2_random_obs_s0_c1000`。[dev 7c38104](https://github.com/yaoruofeng0914/Offline_RL/commit/7c381049f803d6ba1edf22cd56fd1da35398967c)，Hopper 10% 子集，污染概率 0.3，训练种子 0，污染种子 1000。后续生成计划时排除此项。
- 学校端报告一次成功，100 轮、100,000 次更新，命令耗时 587.547 秒。第 10 至 100 轮每隔 10 轮各保留一份编号检查点，10 份均通过严格回读和哈希核验。
- 目标回报 3600、1800 各 10 条分数，每条 10 回合，共 20 条训练期分数和 200 条回合明细。完整产物留在学校端。分数为训练期 NSAOP 记录，未选分，未开展独立评估或 PBC。
- 原执行任务文件对象为 `755cd4331416c77e688e27c4707bc43aa9017af4`。本页仅记录验收结果。旧三组指令及单种子执行指令均已结束。
