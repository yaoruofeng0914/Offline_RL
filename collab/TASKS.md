# 当前任务

目前没有待执行任务。

## TRAIN-012 · 其余八个环境的代表性单卡短测

**状态** `VERIFIED`。2026-12-19 已验收[学校端回执 5856111](https://github.com/yaoruofeng0914/Offline_RL/commit/58561115f98cedc9db1b9ee02f4187a9e86b65ac)，对应 [dev 7c38104](https://github.com/yaoruofeng0914/Offline_RL/commit/7c381049f803d6ba1edf22cd56fd1da35398967c)。本任务已结束，无需重复执行。

- 学校端 CPU 专项 7/7、完整回归 106/106，均无跳过。预览和 RTX 3090 短测退出码均为 0。研究端独立复跑合成 CPU 专项 7/7，并核对 8 个环境、16 项组合。
- 固定训练种子 2、污染种子 13、随机观测污染概率 0.3。每环境一对算法共用缓存。八份输入未变，缓存创建 8 次、命中 16 次。按环境汇总选中和实际改变行数均为 105,976。
- 16/16 项通过。共 160 次更新、240 次含 CUDA 模型梯度的优化器调用，严格回读 160 份编号检查点。CSV 和 JSONL 各保留同一批 240 条分数。
- 每项仅 10 次更新。本次未覆盖 UDT、Hopper 或对抗污染，未选分、未开展正式训练或独立评估。TRAIN-013 尚未下发。

[原任务与验收要求](https://github.com/yaoruofeng0914/Offline_RL/blob/26a163f77449527ae5052be49af632b12f97914e/collab/TASKS.md) · [项目进展](PROJECT.md) · [反馈日志](LOG.md)
