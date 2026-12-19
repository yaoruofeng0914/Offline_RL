# 当前任务

## TRAIN-015-VERIFY · 复核八个 baseline 的单卡双并行启动器

**状态** `VERIFIED` · 2026-12-20 已验收。学校端已停止，无待执行任务。无需重跑。

[原任务及验收条件](https://github.com/yaoruofeng0914/Offline_RL/blob/4516cd6159bf854c64ce56346de7d94ac9e2b749/collab/TASKS.md) · [学校端回执 4570a9d](https://github.com/yaoruofeng0914/Offline_RL/commit/4570a9d73dc20abbe52633e5c14ff81aacccf7e0) · [TRAIN-015 f943ad5](https://github.com/yaoruofeng0914/Offline_RL/commit/f943ad5cb9dea9d7e2763dbbd45f6dfcc6eda7f3) · [项目进展](PROJECT.md) · [验收记录](LOG.md) · [协作约定](AGENTS.md)

- 双方 CPU 测试各 36/36 通过。学校端八个 baseline 各派发两项，共 16/16 项成功，1,600 次更新。160 份编号模型均通过校验和严格回读。训练期评估关闭，分数 0 条。
- 八组均通过双进程调度检查。RBC、CQL、RIQL 三组采到两个 GPU 计算进程，其余五组仅确认调度日志重叠。未逐 PID 追踪，未验证全部算法的 GPU 计算重叠、加速比或长程稳定性。
- 诊断不计入正式进度。第一组已完成 1/504，剩余 503 项。第一组全部验收通过后再安排其余四组 2,016 项。两个阶段均共用单卡的两个训练进程。尚未下发新训练或 PBC 任务。
