# 当前任务

目前没有待执行任务。

## DATA-001 · 数据来源、样本顺序与污染缓存核查

**状态** `VERIFIED`。2026-12-19 已验收只读核查结果，无需重复执行。代码仍为 [dev 5c3ff72](https://github.com/yaoruofeng0914/Offline_RL/commit/5c3ff727e61e392b0d803857dae804a70d271596)，修复尚未开始。

- RBC、CQL、RIQL、UWMSG 在九个环境中的默认训练路径均指向缺失文件。每个训练种子有 216/486 组配置会在读取污染缓存前受阻。
- 三项 Kitchen 的比例 PT 与标准 HDF5 含相同的完整轨迹，排列顺序不同。DT、RDT、UDT 加载 PT，BC、DeFog 和干净参考使用 HDF5。
- 54 份缓存可读，索引与污染种子 0 的采样分区一致。历史生成来源及顺序未知，尚未确认受扰值与输入逐行匹配。暂不启动训练。
- [原任务与验收条件](https://github.com/yaoruofeng0914/Offline_RL/blob/32434bb2ddecf67dcafcfde436cf0b80d7db8c5e/collab/TASKS.md) · [学校端回执 813393d](https://github.com/yaoruofeng0914/Offline_RL/commit/813393db62bfd5f566ac40890b1fa9364d57ab1a) · [反馈日志](LOG.md) · [项目进度](PROJECT.md)
