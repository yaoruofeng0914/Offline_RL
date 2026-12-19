# 当前任务

## TRAIN-014-VERIFY · 学校端核对 Clean 与关闭训练期评估

**状态** `READY` · 2026-12-20。仅在用户于学校端明确触发本任务后执行一次，完成即停。

[项目进展](PROJECT.md) · [协作约定](AGENTS.md) · [回执日志](LOG.md) · [train-014 cfa3ac7](https://github.com/yaoruofeng0914/Offline_RL/commit/cfa3ac7cf9ba7b4535800d5a226ef50e73638781) · [上项 BENCH-001 验收记录](https://github.com/yaoruofeng0914/Offline_RL/blob/c4423d0bf0b2549bb0bbbf7538f31d399da2e18a/collab/TASKS.md)

### 1. 锁定版本和范围

- 从 `codex-sync` 同一个最新提交读取四份协作文档，记录协作提交和本任务文件对象 ID。查重时核对 TRAIN-014-VERIFY 的学校端回执、本地输出和在途进程。TRAIN-014 的研究端记录与本次学校端验证分开。已有完成结果则核对并补缺失回执，发现中断或在途作业则保留现场并报告，避免重复。
- 使用现有 `offline_rl` 环境。通过 Git 获取 `train-014`，用独立的临时工作区检出提交 `cfa3ac7cf9ba7b4535800d5a226ef50e73638781`，核对树 `a7bbbf768aba4929c047db14d9f07545c884f4f1`、源码无改动。该提交已包含 CLEAN-001。保留原工程、dev、main 及 BENCH-001 全部产物。不要合并分支、改动项目代码、安装依赖或修改权限。
- 限学校单台主机的一张 RTX 3090，先确认 CUDA、磁盘余量、无冲突任务。只读使用已核验的 Hopper 10% 子集，独立的输入链接、缓存与输出均放在本次专用且已被忽略的 `results/TRAIN-014-VERIFY/` 下，路径不得指向正式结果。只链接输入文件，核对源文件前后摘要。按现有权限流程执行。

### 2. CPU 复核及预览

在冻结代码根目录用同一 Python 环境执行。以下 CPU 环境变量仅限子 shell。每组测试必须成功且无跳过。测试自带的合成环境和诊断对照可运行。

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg WANDB_MODE=disabled
  for suite in test_training_integrity test_clean_baseline test_benchmark_launcher
  do
    python -B -m unittest discover -s tests -p "${suite}.py" -v
  done
  bash train.sh --dry-run --algorithms DT RDT DeFog BC RBC CQL RIQL UWMSG \
    --envs hopper-medium-replay-v2 --modes clean random --tags obs --seed-pair 2 13
)
```

预期 12 + 5 + 6 = 23 项测试通过。预览 16 个唯一作业，8 个 Clean、8 个 Random-Obs，训练期分数为 0。确认未包含 UDT 或正式种子对。**预览命令采用完整日程，禁止换成 `--execute`。** 不运行 `smoke_hopper.py` 或 `smoke_environments.py` 的旧 GPU 入口，它们显式开启训练期评估。

### 3. 单卡串行短测

CPU 通过、用户已触发且任务版本未变化后才做。仅用临时诊断脚本在本地调用当前代码，不修改受跟踪文件。使用上面相同筛选条件，传入独立输入和输出目录，调用 `train_benchmark.parse_args` 和 `plan` 生成作业。先测 DT 的两种条件，均通过再测其余 14 项。每项单独进程，串行启动。

1. 从作业的 `argv[3:]` 解析配置。Clean 用 `clean_baseline.parse_args` 和 `clean_config`，Random-Obs 用 `pyrallis.parse(module.TrainConfig, args=...)`。保存模型，禁用 W&B。确认 `checkpoint_only=True`，`eval_only`、`eval_attack`、`debug_eval` 均为 False，未传 `--training-eval`。训练种子 2、污染种子 13。Clean 无污染且不使用污染缓存。Random-Obs 使用概率 0.3、强度 1，动作和奖励幅度为 0，核对八算法复用相同污染数据。
2. 只在临时配置上缩短日程。设置 `num_epochs=eval_final=update_steps=10`，`num_updates_on_epoch=eval_every=warmup_steps=decay_steps=1`，如有 `max_timesteps` 则设为 10。调用 `training_integrity.preflight`。在创建 logger 和训练前逐项断言日程、设备及训练标志。每项仅 10 轮、每轮 1 次训练更新，禁止完整训练。用 `module.init_logger` 与 `module.train` 走原始训练路径，结束后关闭 logger。可以在本地诊断进程用失败即报错的监测钩子检查 `score_history.training_eval` 和环境 `step` 调用数为 0，不替代模型、数据、优化器或保存函数。
3. 每项用 `train_benchmark.check_output(job)` 校验。核对 `progress.csv` 的轮次和累计更新数均为 1 至 10、损失有限、梯度更新确实使用 CUDA。每项恰好 10 个 `policy_1.pth` 至 `policy_10.pth`，`checkpoints.jsonl` 轮次、文件名、SHA-256 一一匹配。日志应有 `Verified 10 checkpoints and 0 training scores`，全部严格回读且策略参数有限。没有训练评分文件或按分数挑选的模型。

### 4. 回传后停止

- 成功条件为 16/16 项短测、160 份编号模型、0 次训练期环境评估、0 条训练分数。以上均为诊断，正式进度仍为 1/2,520。任何失败立即停止后续项，保留现场，不重跑、不切换 CPU 代训。
- 按 [协作约定](AGENTS.md) 只更新 `codex-sync` 的 PROJECT.md 和追加 LOG.md，回读核验。成功记 `REPORTED`，遇阻记 `BLOCKED`。写明任务、协作与代码版本、环境、各组通过数、污染缓存一致性、回读与无评估检查、耗时、未验证项及失败原因。只提交脱敏摘要，数据、模型、缓存、原始日志和临时脚本全部留在学校端。
- 不重复 BENCH-001，不启动正式训练、并行测速、独立评分、PBC 或后台队列。等待研究端验收。
