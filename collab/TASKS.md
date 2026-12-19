# 当前任务

## BENCH-002 · RTX 3090 单卡并行吞吐量测试

**状态** `VERIFIED` · 2026-12-20 已验收。学校端已停止，无待执行任务。不要重跑测速或 BENCH-001。

[项目进展](PROJECT.md) · [验收日志](LOG.md) · [协作约定](AGENTS.md) · [执行时的任务](https://github.com/yaoruofeng0914/Offline_RL/blob/094f082ac14e9b0b2f2b1e4b6d747079276ba780/collab/TASKS.md) · [学校端回执 454d39e](https://github.com/yaoruofeng0914/Offline_RL/commit/454d39e3f3fbcb09d1584fb04ba66948ba33aadc) · [bench-002 e39c2b2](https://github.com/yaoruofeng0914/Offline_RL/commit/e39c2b267ee8e3fa7af2fc0accb96eb3d71c6dc9)

- 单张 RTX 3090，DT、Hopper 10% 子集、Random-Obs，关闭训练期评估。每组相同 4 项训练，每项更新 5,000 次，每档轮换顺序测 3 轮。9/9 组、36/36 项完成，360 份计时检查点通过校验，训练期分数 0 条。预热另计。
- 双并行三轮均最快。总耗时中位数为 89.382 秒，比串行的 114.890 秒缩短 22.2%，比四并行的 90.920 秒少 1.538 秒。稳态吞吐量分别为串行 198.02、双并行 243.56、四并行 229.38 次更新/秒。
- 本次仅验证上述短程负载，不推断其他 baseline 或完整训练日程的最佳并行度。所有诊断模型排除在正式训练和 PBC 之外。
- 正式进度为首组 1/504，五组合计 1/2,520。继续按 1 + 4 计划，第一组全部验收通过后再安排后四组。尚未下发新的执行任务。
