# 当前任务

目前没有待执行任务。

## TRAIN-013 · 正式训练前检查与版本冻结

**状态** `VERIFIED`。2026-12-19 已验收[学校端回执 216f9d2](https://github.com/yaoruofeng0914/Offline_RL/commit/216f9d2521501dfa0eda0fa6aac7ba012f301a87)，对应 [dev 7c38104](https://github.com/yaoruofeng0914/Offline_RL/commit/7c381049f803d6ba1edf22cd56fd1da35398967c)。学校端已停止，无需重复执行。

- 双方各自通过启动器 6/6、污染种子 2/2，五份清单的组合计数与摘要一致。八个 baseline 为 DT、RDT、DeFog、BC、RBC、CQL、RIQL、UWMSG，须显式指定。RDT 保持 TRAIN-010 实现，旧版 UDT 不进入计划。
- 每对种子预览 432 项，计划保留 4,320 个编号检查点及 5,940 条训练期分数。固定和更换污染种子两种方案均只做了预览。正式种子、启动批次及最终选分规则待定。
- 学校端报告九份输入的元数据符合要求，九份 IQL 权重与冻结版本匹配。文件系统可用 503.80 GiB，五对不同污染种子的预计增量为 190.25 GiB，个人配额未知。
- 本次仅验收 TRAIN-013 的训练前检查。未改代码、未启动正式训练、独立评估或 GPU 作业。尚未下发新任务。

[原任务与验收要求](https://github.com/yaoruofeng0914/Offline_RL/blob/56a1f048402998454926ba53cd5b74aa8f380ce3/collab/TASKS.md) · [项目进展](PROJECT.md) · [反馈日志](LOG.md)
