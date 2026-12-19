# 当前任务

## TRAIN-015-VERIFY · 复核八个 baseline 的单卡双并行启动器

**状态** `READY` · 2026-12-20。仅在用户明确触发 TRAIN-015-VERIFY 后执行一次。验证结束即停，不启动正式训练。

[项目进展](PROJECT.md) · [协作约定](AGENTS.md) · [回执日志](LOG.md) · [BENCH-002](https://github.com/yaoruofeng0914/Offline_RL/blob/74193c5d85a68eca8cb9feeab768a0a7fa8c1703/collab/TASKS.md) 已验收 · [TRAIN-015 f943ad5](https://github.com/yaoruofeng0914/Offline_RL/commit/f943ad5cb9dea9d7e2763dbbd45f6dfcc6eda7f3) · [双并行训练说明](https://github.com/yaoruofeng0914/Offline_RL/blob/f943ad5cb9dea9d7e2763dbbd45f6dfcc6eda7f3/docs/benchmark_training.md)

用户已确定八个 baseline 全部双并行。这里只验证两个进程能否共用一张 RTX 3090、分别保存及核验模型，不再比较串行和四并行。正式进度仍为 1/2,520。

### 1. 核对范围

- 按协作约定读取同一最新提交的四份文档，记录提交号和 TASKS.md 对象 ID。核对同编号、同版本的回执、在途进程和已有输出。已完成则只补缺失回执。在途、中断或版本冲突时保留现场并报告，避免重复。
- 现有 `offline_rl` 环境，独立干净工作区检出 `train-015` 的 `f943ad5cb9dea9d7e2763dbbd45f6dfcc6eda7f3`，树 `0c805eab3f231036b2719587d4eed40cd854e003`。父提交 [train-014 cfa3ac7](https://github.com/yaoruofeng0914/Offline_RL/commit/cfa3ac7cf9ba7b4535800d5a226ef50e73638781)。变更限于 `train_benchmark.py`、`tests/test_benchmark_launcher.py`、`docs/benchmark_training.md`。不安装依赖、不改权限、代码或旧工作区，不合并分支。
- 确认仅一张 RTX 3090、CUDA 可用、没有其他计算任务，核对主存、磁盘余量及已知配额。只读使用已核验的 Hopper 10% 子集。将环境变量 `HOPPER_SUBSET` 导出为既有 `hopper-medium-replay-v2_ratio_0.1.pt` 文件的本地绝对路径。核对源文件执行前后摘要。使用独立且被忽略的 `results/TRAIN-015-VERIFY/`，不指向正式输出。

### 2. 先做 CPU 测试和只读预览

在该工作区根目录运行。单元测试会在临时目录使用模拟作业。禁止对正式阶段使用 `--execute`。

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1 WANDB_MODE=disabled MPLBACKEND=Agg
  for suite in benchmark_launcher training_integrity clean_baseline corruption_cache
  do
    python -B -m unittest discover -s tests -p "test_${suite}.py" -v
  done
  bash train.sh --stage 1 --dry-run --output-root results/TRAIN-015-VERIFY/preview >/dev/null
  bash train.sh --stage 2 --dry-run --output-root results/TRAIN-015-VERIFY/preview >/dev/null
)
```

预期 11 + 12 + 5 + 8 = 36 项通过，无跳过。阶段预览均显示 2 个进程、0 条训练期分数。第一阶段 503 项、5,030 份编号模型，已排除 BENCH-001。第二阶段 2,016 项、20,160 份。测试会核对清单、两进程重叠、异常停止派发、去重和阶段隔离。预览不得创建测速或训练目录。

### 3. 单卡双并行限步验证

CPU 检查通过、用户已触发且版本未变后，在上面子 shell 之外运行以下限定命令。每次只启动一个算法的两项 Random-Obs，训练种子 2 和 3，污染种子 13，每项仅 10 轮 × 10 次更新。每对完成后再换算法。仅诊断用，不纳入正式计划。禁止直接执行完整训练命令或旧版随训评估脚本。

```bash
MPLBACKEND=Agg python -B - <<'PY'
import os
from pathlib import Path
import train_benchmark as tb

def run_pairs():
    root = tb.ROOT / "results" / "TRAIN-015-VERIFY"
    source = Path(os.environ["HOPPER_SUBSET"])
    name = "hopper-medium-replay-v2_ratio_0.1.pt"
    if not source.is_absolute() or source.name != name or not source.is_file() or not source.stat().st_size:
        raise ValueError("Check the existing Hopper subset file")
    if root.parent.is_symlink() or root.exists() or root.is_symlink():
        raise ValueError("Use a fresh diagnostic directory")
    root.mkdir(parents=True, exist_ok=False)
    link = root / "input" / "datasets" / name
    link.parent.mkdir(parents=True)
    link.symlink_to(source.resolve(strict=True))
    with tb.exclusive(root) as lock_fd:
        for algo in tb.BASELINES:
            args = tb.parse_args(["--execute", "--algorithms", algo,
                "--envs", "hopper-medium-replay-v2", "--modes", "random", "--tags", "obs",
                "--seed-pair", "2", "13", "--seed-pair", "3", "13",
                "--dataset-path", str(root / "input"), "--output-root", str(root)])
            batch = root / algo
            jobs = list(tb.plan(args, batch))
            if len(jobs) != 2 or args.workers != 2 or any(job["expected_scores"] for job in jobs):
                raise ValueError("Unexpected pair")
            for job in jobs:
                job["argv"].extend(["--num_epochs", "10", "--num_updates_on_epoch", "10",
                                    "--eval_final", "10", "--eval_every", "1"])
            batch.mkdir()
            status = tb.execute(batch, jobs, args, lock_fd)
            if status:
                raise SystemExit(status)

run_pairs()
PY
```

- 核对各对 `plan.jsonl` 和 `progress.jsonl`。每对均有 2 个不同作业，`workers=2`，两条 started 先于首个 succeeded，两个退出码均为 0，最后有 batch_completed。可同步只读观察 GPU 计算进程，区分实际采到两进程与仅由启动日志推断，有采样缺口如实说明。
- 核对训练参数、日志、更新数和有限损失。预期 8 对、16 项、共 1,600 次更新，缓存首次创建 1 次、命中 15 次，键和受扰行数一致。每项 10 份编号模型，索引和摘要匹配，严格回读通过，共 160 份。训练期评估关闭，分数为 0。源文件保持不变。
- 遇到任一错误或资源冲突立即停止派发，保留已启动作业的记录和本次输出，禁止自动重试、切换串行或终止其他程序。不得重跑 BENCH-001、BENCH-002，不运行 PBC、正式训练或后续队列。

### 4. 回传后停止

仅在 `codex-sync` 更新 PROJECT.md 和追加 LOG.md，核对版本及回执差异。成功记 `REPORTED`，遇阻记 `BLOCKED`。记录任务和代码版本、环境、自检计数、两阶段预览、各算法并发证据、训练与检查点核验、异常和未覆盖范围。只发脱敏摘要，保留本机结果，等待验收。
