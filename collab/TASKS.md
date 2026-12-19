# 当前任务

## BENCH-001 · DT 在 Hopper 随机观测污染下的前三组种子

**状态** `READY`，待手动触发。用户已确定五组种子及前三组优先，研究端建议首个算法采用 DT。仅在用户明确向学校端发出执行 BENCH-001 的指令后启动正式训练。询问方案、读取文档或检查状态均不触发运行。

[项目进展及五组种子](PROJECT.md) · [反馈日志](LOG.md) · [协作约定](AGENTS.md) · [TRAIN-013 验收记录](https://github.com/yaoruofeng0914/Offline_RL/blob/4a8e4a48c161f19d0ff950a5d285eb691fec69c8/collab/TASKS.md)

### 范围与准备

1. 通过 GitHub 连接器按同一提交读取四份文档，记录协作提交及 TASKS.md 对象 ID。核对任务号与历史回执、本地批次及在途进程。发现已运行、已有产物或中断记录时先核实状态，保留现场，禁止重复启动或清理。若已有完整结果仅补缺失的回执。
2. 使用学校端独立开发区和既有 `offline_rl` 环境，确认本地及远端 [dev 7c38104](https://github.com/yaoruofeng0914/Offline_RL/commit/7c381049f803d6ba1edf22cd56fd1da35398967c) 均为 `7c381049f803d6ba1edf22cd56fd1da35398967c`，树为 `f33573a907dc679f51b3630697ebd22d757faca1`，索引与工作区干净。单张 RTX 3090 串行，核实 CUDA 可用、无冲突计算任务、磁盘空间和可见配额。按现有权限流程申请本次命令所需批准。禁止改代码、改权限、安装依赖、重置工程或占用其他用户的作业。
3. 使用 TRAIN-013 核对过的 Hopper 10% 子集，确认文件可读非空，执行前后在本地核对摘要。仅在开发区已忽略的 `results/baseline-7c38104/input/datasets/` 下将该文件链接为 `hopper-medium-replay-v2_ratio_0.1.pt`。使用实际目录隔离数据链接和缓存，检查父目录未指向外部工程。若链接已存在则核对目标，不覆盖。污染缓存只写独立输入根下的 `log_attack_data/v2/`，留给后续同条件算法复用。原数据与原工程只读。

### 先预览再执行

从冻结版开发区根目录执行以下预览。禁止直接使用默认全量清单。

```bash
bash train.sh --dry-run --algorithms DT --envs hopper-medium-replay-v2 \
  --modes random --tags obs \
  --seed-pair 0 1000 --seed-pair 1 1001 --seed-pair 2 1002 \
  --dataset-path results/baseline-7c38104/input \
  --output-root results/baseline-7c38104/BENCH-001
```

- 核对清单恰好三行，配对为 (0,1000)、(1,1001)、(2,1002)，均为 DT、Hopper medium-replay v2、random、obs。污染率 0.3，随机观测幅度系数 1，保存模型，关闭 W&B，训练期使用 NSAOP。无独立评估参数。按 TRAIN-013 的清单摘要算法，SHA-256 前 16 位应为 `16eb9a668cf282fa`。
- 仅在上述核验通过且用户明确触发本任务后，将预览中的 `--dry-run` 替换为 `--execute`，其他参数不变，单次启动。使用可保持会话的终端，避免 SSH 断开导致重复提交。单卡串行完成三项，每项 100 个 epoch，每个 epoch 1,000 次更新。首个失败即停止，不自动重跑或改用 CPU。不启动其他组合、其他算法、第四或第五组、独立评估或定时任务。

### 验收与回传

- 检查退出码与批次进度，完整成功应有 3 条成功记录和 `batch_completed`。检查实际种子、配置、三组独立缓存、输入摘要、日志中非有限值及输出完整性。三项共 300,000 次训练更新。每项保存第 10、20、…、100 轮的十个编号检查点，严格回读和哈希校验通过。每个编号保留目标回报 3600、1800 各一条分数，每条 10 回合。合计 30 份编号检查点、60 条训练期分数。CSV 和 JSONL 只计一遍，不选分。通过后计入正式清单，后续排除已完成项。
- 成功回传 `REPORTED`，遇阻回传 `BLOCKED`，列明已完成和未完成组合、版本、实际耗时、产物大小、检查结果及未核实项。只通过 GitHub 连接器更新 `codex-sync` 的 PROJECT.md 并追加 LOG.md，按 AGENTS.md 查重、复核提交范围并回读。只上传脱敏摘要，数据、缓存、检查点、逐回合分数、原始日志与完整清单均留在学校端。结束后停止并等待验收。
