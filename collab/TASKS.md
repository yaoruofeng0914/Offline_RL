# 当前任务

目前没有待执行任务。

## DATA-002 · 第二版 · 统一数据加载与 PT 兼容性复测

**状态** `VERIFIED`。已于 2026-12-19 验收，第一版的临时 PT 读取问题已解决，无需重复执行。

- [dev 07cdc2d](https://github.com/yaoruofeng0914/Offline_RL/commit/07cdc2dab58e17458afc9197a15a54b0fb1a116d) 在学校端通过 36/36 项 CPU 测试，无跳过。合成测试覆盖 486 组配置。受限加载保留 `weights_only=True`。
- 真实路径核对 162/162 通过，每个环境实际读取一次。MuJoCo 10% 与 Adroit 1% 的六份 PT 均可加载，三份 Kitchen HDF5 的五个字段与原文件逐行一致。
- 本轮只验证污染前的输入。旧污染缓存保持原状，尚未验证其内容是否对应当前样本。未启动训练或正式评估。
- [第二版任务及验收条件](https://github.com/yaoruofeng0914/Offline_RL/blob/3734100b788fbcbbc02c3a6511cdeea1fb23da64/collab/TASKS.md) · [学校端回执 621414f](https://github.com/yaoruofeng0914/Offline_RL/commit/621414f2f34727fb26b40a922399f32ce2359a05) · [反馈日志](LOG.md) · [项目进度](PROJECT.md)
