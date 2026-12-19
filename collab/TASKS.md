# 当前任务

## BENCH-001 · DT 在 Hopper 随机观测污染下的单种子试跑

**状态** `READY` · 2026-12-20 修订。用户在学校端触发后，只执行训练种子 0 配污染种子 1000 的一项，按原始完整日程运行。旧三组指令已被本版取代。无需启动其他种子。

[项目进展及五组种子](PROJECT.md) · [反馈日志](LOG.md) · [协作约定](AGENTS.md) · [TRAIN-013 验收记录](https://github.com/yaoruofeng0914/Offline_RL/blob/4a8e4a48c161f19d0ff950a5d285eb691fec69c8/collab/TASKS.md)

### 范围与准备

1. 通过 GitHub 连接器读取 `codex-sync` 同一最新提交下的四份协作文档，记录协作提交及 TASKS.md 对象 ID。核对任务号和单种子范围。按任务号与作业标识 `DT_hopper-medium-replay-v2_random_obs_s0_c1000` 查验历史回执、本地批次、输出与在途进程，覆盖旧任务文件对象 `57212613fc433d57e196d6d75e566c840ef735f3`。任务文件改版不代表可重跑。若已完成这一项，核验并仅补缺失回执。若已有在途作业、残留输出或中断记录，保留现场并报告，禁止重复启动、强停、清理或自动续跑。
2. 使用学校端独立开发区和既有 `offline_rl` 环境，确认本地及远端 [dev 7c38104](https://github.com/yaoruofeng0914/Offline_RL/commit/7c381049f803d6ba1edf22cd56fd1da35398967c) 均为 `7c381049f803d6ba1edf22cd56fd1da35398967c`，树为 `f33573a907dc679f51b3630697ebd22d757faca1`，索引与工作区干净。单张 RTX 3090 串行，核实 CUDA 可用、无冲突计算任务、磁盘空间和可见配额。按现有权限流程申请本次命令所需批准。禁止改代码、改权限、安装依赖、重置工程或占用其他用户的作业。
3. 使用 TRAIN-013 核对过的 Hopper 10% 子集，确认文件可读非空，执行前后在本地核对摘要。仅在开发区已忽略的 `results/baseline-7c38104/input/datasets/` 下将该文件链接为 `hopper-medium-replay-v2_ratio_0.1.pt`。使用实际目录隔离数据链接和缓存，检查父目录未指向外部工程。若链接已存在则核对目标，不覆盖。污染缓存只写独立输入根下的 `log_attack_data/v2/`，留给后续同条件算法复用。原数据与原工程只读。

### 先预览再执行

从冻结版开发区根目录执行以下预览。只使用本版的单组命令。

```bash
bash train.sh --dry-run --algorithms DT --envs hopper-medium-replay-v2 \
  --modes random --tags obs \
  --seed-pair 0 1000 \
  --dataset-path results/baseline-7c38104/input \
  --output-root results/baseline-7c38104/BENCH-001
```

- 清单恰好一行，作业标识为 `DT_hopper-medium-replay-v2_random_obs_s0_c1000`。核对训练种子 0、污染种子 1000、DT、Hopper medium-replay v2、random、obs。污染率 0.3，观测幅度系数 1，动作和奖励幅度为 0。保存模型，关闭 W&B，训练期使用 NSAOP，无独立评估参数。预期 10 个编号检查点、20 条分数。将 `DT_hopper-medium-replay-v2_random_obs_s0_c1000|20` 按 ASCII 编码且不加尾换行，SHA-256 前 16 位应为 `02c5947c4211e614`。
- 执行前确认远端任务文件仍为本次读取的版本。仅当用户已在学校端触发且查重和预览通过时，把以上命令的 `--dry-run` 替换为 `--execute`，其余参数保持不变，在可保持会话的终端中启动一次。只跑 100 个 epoch，每轮 1,000 次更新。若出现异常，停止并报告，不自动重跑或改用 CPU。完成后停止，不启动第 2 至 5 组、其他组合、独立评估、PBC 或定时任务。

### 验收与回传

- 核验退出码为 0，新增批次只有一项，进度有 1 条 `succeeded` 和 `batch_completed`。检查实际种子与配置、污染种子 1000 的缓存、输入前后摘要、损失及分数是否有限、输出是否完整。共 100,000 次更新，第 10、20、…、100 轮各保存一份编号检查点。10 份均须严格回读并通过哈希校验。每份分别保留目标回报 3600、1800 各一条分数，每条 10 回合，合计 20 条训练期分数。CSV 和 JSONL 只计一遍，不选分。研究端验收通过后计入正式计划，不重复训练。
- 成功回传 `REPORTED`，遇阻回传 `BLOCKED`，列明已完成和未完成组合、版本、实际耗时、产物大小、检查结果及未核实项。只通过 GitHub 连接器更新 `codex-sync` 的 PROJECT.md 并追加 LOG.md，按 AGENTS.md 查重、复核提交范围并回读。只上传脱敏摘要，数据、缓存、检查点、逐回合分数、原始日志与完整清单均留在学校端。结束后停止并等待验收。
