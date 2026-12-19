# 当前任务

## TRAIN-016-START · 后台启动第一阶段并确认运行

**状态** `READY` · 2026-12-20。只在用户明确要求执行 TRAIN-016-START 时启动一次。仅查看或同步时不启动。

[项目进展](PROJECT.md) · [协作约定](AGENTS.md) · [执行日志](LOG.md) · [TRAIN-015-VERIFY](https://github.com/yaoruofeng0914/Offline_RL/blob/034b170ff6004a74d8b2eb3ffd9591aded2732db/collab/TASKS.md) 已验收 · [TRAIN-016 fa87878](https://github.com/yaoruofeng0914/Offline_RL/commit/fa87878be0379b1818f5d752f8cd6074c9cd88d8) · [train_queue.py](https://github.com/yaoruofeng0914/Offline_RL/blob/fa87878be0379b1818f5d752f8cd6074c9cd88d8/train_queue.py) · [启动和查看说明](https://github.com/yaoruofeng0914/Offline_RL/blob/fa87878be0379b1818f5d752f8cd6074c9cd88d8/docs/benchmark_training.md)

### 1. 先排除重复并核对版本

- 读取同一个最新协作提交的四份文档，记录协作提交和任务文件对象 ID。核对同任务回执、学校端现有正式进度、tmux 会话和计算进程。如本次任务已在运行，只查状态并给出查看命令。已完成则只补回执。若有失败、中断、冲突或进度不明，保留现场并报告，不另开目录重跑。
- 用现有 `offline_rl` 环境和独立持久工作区检出 `train-016` 提交 `fa87878be0379b1818f5d752f8cd6074c9cd88d8`，树 `b6fab69de47bdc9b99bcaf0ededa2ec4a24f1e57`。唯一父提交 `f943ad5cb9dea9d7e2763dbbd45f6dfcc6eda7f3`，仅新增 train_queue.py、tests/test_train_queue.py 并更新 docs/benchmark_training.md。尽量将新工作区放在用户主目录下的 `Offline_RL-train-016`，不覆盖已有工作区。保持工作区和解释器路径不变，不修改旧工程或合并分支。
- 确认单张 RTX 3090 空闲、tmux 可用，核对主存、磁盘、已知配额及缓存目录。首组历史估算约 46.25 GiB，按实际余量留出空间。确认 BENCH-001 原结果保留且不重跑。沿用已核验的九份输入和九份 IQL 模型。设置本地 `INPUT_ROOT` 指向含 datasets 与 original 的既有数据根目录。正式输出固定为本工作区 results/benchmark，保留整个工作区至验收和后续评估。禁止上传权重、输入、原始日志或绝对路径。

### 2. 启动前在该工作区根目录自检

```bash
(
  set -e
  export MPLBACKEND=Agg WANDB_MODE=disabled
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
  for suite in train_queue benchmark_launcher training_integrity clean_baseline corruption_cache
  do
    CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests -p "test_${suite}.py" -v
  done
  python -B train_queue.py check --dataset-path "${INPUT_ROOT:?}"
  bash train.sh --stage 1 --dry-run --dataset-path "$INPUT_ROOT" >/dev/null
  python -B train_queue.py status
)
```

预期 4 + 11 + 12 + 5 + 8 = 40 项通过。队列测试用临时模拟作业，在学校端覆盖 tmux 后台启动与关闭查看。预览应为 503 项、5,030 份模型、0 条分数、共两个进程。初始第一阶段 1/504、总计 1/2,520 含 BENCH-001。不符合预期则停并报告。复核远端任务、代码和 GPU 占用未变。

### 3. 只启动第一阶段

仅在已获上述明确触发且自检通过后执行一次。使用相同环境和工作目录。

```bash
MPLBACKEND=Agg WANDB_MODE=disabled python -B train_queue.py start --stage 1 --detach --dataset-path "${INPUT_ROOT:?}"
```

- 只读检查 `tmux -L offline-rl-queue has-session -t training` 和 `python -B train_queue.py status`。核对 queue.json、批次计划、进度及两份在跑日志。确认后台启动返回后仍有两个独立作业、训练日志或轮次继续推进。用只读 GPU 采样核对作业进程，记录实际覆盖。发现异常时核对状态，不盲目重试，不结束无关进程。
- 在学校端聊天中直接给用户一行含实际脚本路径的 `python3 -B …/train_queue.py watch` 命令，确保重新 SSH 后可从任意目录查看。每 5 秒刷新，Ctrl+C 退出查看。告知用户是否已确认可退出 Codex。主机保持运行，不删除工作区或关闭训练会话。
- 仅在 codex-sync 更新 PROJECT.md 和追加 LOG.md，按约定回读差异。启动成功记 `RUNNING`，记录版本、自检、启动核对及当时进度。遇阻记 `BLOCKED`。不把启动成功记作整批完成。确认运行后结束本次 Codex 交互，保留后台训练，不要求 Codex 持续监控。网络回传失败时先告知本地实际运行状态，禁止重复派发。
- 第一阶段 8 个算法共享两个训练进程，训练种子 0、污染种子 1000，跳过 BENCH-001。只存每项十份编号模型，训练期评估关闭。失败后停止新增作业，已启动作业正常收尾。禁止自动重试、转入后四组、启动 PBC 或改动训练参数。第一阶段结束后另行核对 504 项。
