# 当前任务

目前没有待执行任务。

## TRAIN-011R · 同步并核对 RDT 基线

**状态** `VERIFIED`。2026-12-19 研究端已验收[学校端回执 4cfcf80](https://github.com/yaoruofeng0914/Offline_RL/commit/4cfcf80875639ed43216470861c5c1d5cf6e9887)，对应 [dev 31292e8](https://github.com/yaoruofeng0914/Offline_RL/commit/31292e8eeb4dc8b57f2b5a2a83eb3d6966373806)。旧 TRAIN-011 已撤回，本任务无需重复执行。

- 学校端独立开发区从 a10ae29 快进到 31292e8，报告索引及工作区干净。研究端核对提交链、目标树、四个文件对象和净差异。`algos/RDT.py`、`utils/dt_functions.py` 与[TRAIN-010 版本 a10ae29](https://github.com/yaoruofeng0914/Offline_RL/commit/a10ae297f702d38ae7cc985d485288327adf95d2)逐字节相同。
- 学校端合成 CPU 专项 8/8，完整回归 99/99（含专项），退出码均为 0，跳过 0。研究端验收时独立复跑专项 8/8。原奖励直接写回、RTG 重算、第 50 和 51 轮校正时机均符合预期。
- 验收范围仅限基线一致性和合成测试。未验证真实数据上的性能。RDT 缩放对照已取消，新版 UDT 留待后续设计。未启动 GPU 作业、正式训练或独立评估。

[原任务与验收要求](https://github.com/yaoruofeng0914/Offline_RL/blob/5fb65ecd1b2106310cd68c53058ec0f21946c7e5/collab/TASKS.md) · [项目进展](PROJECT.md) · [反馈日志](LOG.md)
