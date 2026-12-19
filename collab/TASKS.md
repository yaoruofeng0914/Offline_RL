# 当前任务

## BENCH-002 · RTX 3090 单卡并行吞吐量测试

**状态** `READY` · 2026-12-20。仅在用户于学校端明确触发 BENCH-002 后执行一次，完成即停。

[进展](PROJECT.md) · [协作约定](AGENTS.md) · [反馈](LOG.md) · [TRAIN-014-VERIFY](https://github.com/yaoruofeng0914/Offline_RL/blob/42be9aa33439f749889750245da8781c9baf1b4d/collab/TASKS.md) 已验收 · [bench-002 e39c2b2](https://github.com/yaoruofeng0914/Offline_RL/commit/e39c2b267ee8e3fa7af2fc0accb96eb3d71c6dc9) · [benchmark_parallel.py](https://github.com/yaoruofeng0914/Offline_RL/blob/e39c2b267ee8e3fa7af2fc0accb96eb3d71c6dc9/benchmark_parallel.py) · [test_benchmark_parallel.py](https://github.com/yaoruofeng0914/Offline_RL/blob/e39c2b267ee8e3fa7af2fc0accb96eb3d71c6dc9/tests/test_benchmark_parallel.py)

比较同一张卡上依次训练 4 项、每次并行 2 项和同时并行 4 项的总耗时。只测 DT、Hopper 10% 子集、Random-Obs、关闭训练期评估。仅做短程诊断，正式进度保持 1/2,520。不得重复 BENCH-001、开启正式训练、PBC、其他评估或后台队列。

### 1. 校验版本与运行条件

- 在 `codex-sync` 同一最新提交读取 `collab/` 四份文档，记录协作提交和 TASKS.md 的 Git 对象 ID。以任务编号和该 ID 核对回执、在途进程和既有输出。若已有完整结果，只核验并补缺失回执。中断、在途、版本冲突或状态不明时保留现场并报告，不重复运行。
- 使用学校主机现有 `offline_rl` 环境。通过 Git 取回 `bench-002`，在独立干净工作区检出 `e39c2b267ee8e3fa7af2fc0accb96eb3d71c6dc9`，树 `81693a454aeb8cb44ecdac9ccf36ebff5356fddf`。父提交为 [train-014 cfa3ac7](https://github.com/yaoruofeng0914/Offline_RL/commit/cfa3ac7cf9ba7b4535800d5a226ef50e73638781)，仅新增上述两个文件。不改受跟踪代码、依赖、权限、原工程或既有结果，不合并分支。
- 按现有权限流程核对仅一张 RTX 3090、CUDA 可用、无其他计算任务，检查主存、磁盘余量和已知配额。确认工作区的 `results/BENCH-002/` 是全新的忽略路径，独立于正式结果。只读使用已核验的 `hopper-medium-replay-v2_ratio_0.1.pt`。将本地变量 `HOPPER_SUBSET` 设为该文件的绝对路径，不能传目录。脚本只链接输入文件，使用独立缓存，并比对源文件前后摘要。

### 2. 在该工作区根目录先做 CPU 自检和预览

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export WANDB_MODE=disabled MPLBACKEND=Agg
  python -B -m unittest discover -s tests -p test_benchmark_parallel.py -v
  python -B benchmark_parallel.py
)
```

预期 10/10 通过且无跳过，预览为 1 项预热加 9 组计时。三轮并行度顺序依次为 1→2→4、2→4→1、4→1→2。每组均为训练种子 41、42、43、44，污染种子固定为 13。未写入测速目录。CPU 检查失败或预览不符即停。

### 3. 只执行一次 GPU 测速

确认用户已触发、版本未变且前述检查均通过后，在上面子 shell 之外运行。保留正常的 GPU 可见性，不运行 `train.sh --execute` 或旧 smoke 入口。

```bash
MPLBACKEND=Agg python -B benchmark_parallel.py --run-gpu "${HOPPER_SUBSET:?Set the existing Hopper subset file path}"
```

- Random-Obs 概率 0.3，幅度 1。模型训练使用 CUDA，每个进程限制数值库线程数为 1，关闭 W&B。预热种子 40，50 次更新，首次建立污染缓存，单独核对 10 个编号模型。计时期间缓存应命中 36 次，键和污染行数一致。
- 每项 10 轮，每轮 500 次更新。每组 4 项共 20,000 次更新。9 组共 36 项、180,000 次更新、360 份编号模型，不含预热。核对训练进度、有限损失、编号索引、文件摘要、严格回读和 0 条训练期分数。诊断模型单独保留，不进入正式 PBC 清单。
- 每组总耗时从首批进程启动前到四项通过输出校验为止。稳态时间按各批最早完成第 1 轮到最晚完成第 10 轮的跨度求和，稳态吞吐量按每组 18,000 次更新计算。两项都含相应的模型保存开销。每批须在共同训练时段实际采到相应数量的 GPU 计算进程。
- 脚本约每秒采样。发现外部计算进程、显存不足、子进程失败、超时、输出不全或检查失败即停止。保留已有结果，报告失败轮次、并行度、已完成组和原因。不要自动重试、换 CPU 代跑、降档补数或终止其他进程。

### 4. 脱敏回传并停止

- 在本地核对 `trials.jsonl`、各组 `samples.jsonl`、各项记录及 `summary.json`。三档各报告 3 次总耗时及中位数、相对串行的加速比、总吞吐量与稳态吞吐量（更新/秒）、稳态加速比、全程与稳态 GPU 平均利用率的中位数、整机 CPU 平均利用率的中位数、整卡显存采样峰值、单进程 PyTorch 分配峰值（MiB）和最高采样温度。加速比用串行耗时中位数除以对应档耗时中位数，稳态加速比用吞吐量中位数之比。标明数据缺失或干扰，避免将单一条件外推到其他算法。
- 记录任务对象 ID、协作及代码提交、环境、自检和预览、通过数、缓存及输入一致性、检查点与分数核验、异常和未验证范围。成功记 `REPORTED`，遇阻记 `BLOCKED`。按协作约定重新检查远端，仅更新 `codex-sync` 的 `collab/PROJECT.md` 和追加 `collab/LOG.md`，回读核对。数据、模型、原始日志、路径和完整输出留在学校端。任务结束后停止，等待研究端验收。
