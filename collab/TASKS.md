# 当前任务

## TRAIN-013 · 正式训练前检查与版本冻结

**状态** `READY`。学校端仅在用户触发后进行一次 CPU 自检、清单预览和本地只读核验。成功或遇阻均回传后停止。禁止修改代码、启动训练或独立评估、运行 GPU 作业或安排后台任务。正式种子和最终选分规则均待定。

[项目进展](PROJECT.md) · [反馈日志](LOG.md) · [协作约定](AGENTS.md) · [TRAIN-012 验收记录](https://github.com/yaoruofeng0914/Offline_RL/blob/7f08e9b35ade811361e7b5ef3951b967f8c9387e/collab/TASKS.md)

### 1. 核对冻结版本

- 通过 GitHub 连接器从同一个 `codex-sync` 提交读取四份协作文档。记录提交和 TASKS.md 的对象 ID，结合任务号查重。若已有回执，不重复运行。
- 本次以 [dev 7c38104](https://github.com/yaoruofeng0914/Offline_RL/commit/7c381049f803d6ba1edf22cd56fd1da35398967c) 的完整提交号 `7c381049f803d6ba1edf22cd56fd1da35398967c` 为准，树为 `f33573a907dc679f51b3630697ebd22d757faca1`。仅固定版本记录，不创建分支或标签。确认远端 dev 及学校独立开发区 dev 的 HEAD、树、索引和工作区符合预期，main 保持 `a946e0029de2aa1ec1947f760b8ab2a78afad974`。核对前后状态，若有偏差则报告，不切换分支、不抓取或重置。
- RDT 沿用 TRAIN-010。检查 `algos/RDT.py`、`utils/dt_functions.py` 的 Git 对象依次为 `3ac9f78fc67eef817ff8303bb551553bf3dd535b`、`e4a313a7346998656f307ecbe8d3a47d328c9c70`。本次清单排除旧版 UDT。

### 2. 小调试与只读预览

在独立开发区根目录使用已有 `offline_rl` 环境。仅在测试子进程中隐藏 GPU、禁用字节码并限制 CPU 线程。允许单元测试在自动清理的临时目录使用模拟程序、合成输入、临时权重和缓存。禁止执行真实训练子命令、加载真实数据集或真实权重进行计算。不要安装依赖、改权限或写原工程。

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  bash -n train.sh
  python -B -m unittest discover -s tests -p 'test_benchmark_launcher.py' -v
  python -B -m unittest discover -s tests -p 'test_corruption_cache.py' -k two_seed_grid -k preserve_training_rng -v
)
```

预期启动器 6 项和污染种子 2 项全通过，无跳过。现有测试可覆盖九个入口的兼容性。默认清单含旧 UDT，会列出 486 项。八基线计划必须显式指定算法。

以下为单对调试种子的预览模板。先确认两个占位目录不存在。用子进程在内存中捕获标准输出的 JSONL 和标准错误的汇总，核验后丢弃。禁止执行任何行的 `argv`，禁止给真实入口传入 `--execute`，结束时不产生目录、批次或真实缓存。

```bash
bash train.sh --dry-run --algorithms DT RDT DeFog BC RBC CQL RIQL UWMSG \
  --dataset-path results/train013-reserved-check/input \
  --output-root results/train013-reserved-check/output --seed-pair 2 13
```

对 1、3、5 对分别检查。第 i 对从 i=0 起，固定污染用 (2+i,13)，变化污染用 (2+i,13+i)。每对只加一次 `--seed-pair`，单对两者相同，共五份预览。这些数值仅用于自检。核对每份清单的实际行数、完整组合、种子参数、唯一任务 ID 和日志路径。独立复算每行的预期分数，不只读启动器汇总。

| 调试场景 | 任务数 | 编号检查点 | 训练期分数 | 预计污染配置组 | 清单 SHA-256 前 16 位 |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 对 | 432 | 4,320 | 5,940 | 54 | `fde83a52e170c06b` |
| 3 对固定 | 1,296 | 12,960 | 17,820 | 54 | `a172f0409ec71dc8` |
| 3 对变化 | 1,296 | 12,960 | 17,820 | 162 | `433198113156855a` |
| 5 对固定 | 2,160 | 21,600 | 29,700 | 54 | `07754ba2ca3c6da3` |
| 5 对变化 | 2,160 | 21,600 | 29,700 | 270 | `1a3177df15ebcce2` |

摘要算法为每行取 `job_id`、竖线字符和十进制 `expected_scores` 拼接，按 ASCII 字典序排序，用单个 LF 连接，无尾换行，取 ASCII 字节的 SHA-256。另行核验命令参数。该摘要不包含机器路径。

- 每对种子包含 8 个算法 × 9 个环境 × random/adversarial × obs/act/rew。每个算法 54 项，每个环境 48 项。同一环境、方式、分量和污染种子下，八算法的输入与污染配置应一致。固定污染时可跨训练种子复用，变化时按污染种子分隔。仅预测分组，不生成真实缓存。
- 对单对 432 项核对实际配置，可直接构造各算法 TrainConfig 并调用 `training_integrity.preflight`，无需运行训练函数。污染率 0.3，仅选中分量非零，随机奖励幅度参数为 30，其他为 1。应保存模型、关闭 W&B、启用训练期受扰评估，参数为 `test_attack_mode=nsaop`，不传独立评估种子，不进入固定检查点评估。
- DT、RDT、DeFog 每项 100 个 epoch，编号 10 至 100，步长 10，每个编号保留两个目标回报。其余五个算法每项 1,000 个 epoch，编号 910 至 1,000，步长 10，每个编号一条分数。每个 epoch 配置 1,000 次更新，每条分数 10 个回合。每对共 286,200,000 次计划更新。CSV 和 JSONL 是同一批分数，保留明细，不选分。

### 3. 核对本地输入与容量

- 仅在已知数据根目录按文件元数据确认九份输入可读、非空、指向不同的普通文件。MuJoCo 的 halfcheetah、hopper、walker2d 使用 medium-replay-v2 的 0.1 子集，Adroit 的 door、hammer、relocate 使用 expert-v0 的 0.01 子集，均为 `datasets/<env>_ratio_<ratio>.pt`。Kitchen 的 complete、mixed、partial 使用 v0 全量 `original/<env>.hdf5`。不反序列化、不复制、不下载或创建链接。
- 对上述九个环境，独立开发区已有的 `IQL_model/<env>/3000.pt` 用 `git hash-object --no-filters -- <文件>` 只读核对本地文件与冻结提交中对应的 Git 对象。合计应为 34,282,597 字节。仅回报匹配数、合计大小和异常环境标识。对抗观测和动作污染依赖这些权重。
- 仅查计划输出和独立缓存所在的现有父目录，报告可用 GiB、剩余 inode、当前用户写权限及可见配额。共用文件系统只计一次。若配额不可查就注明未知。未来拟仅在独立批次下放置数据链接和 v2 缓存，避免写原工程。本次不创建目录、不写探针文件或清理历史结果。
- 按 [TRAIN-001 历史统计](https://github.com/yaoruofeng0914/Offline_RL/blob/7f08e9b35ade811361e7b5ef3951b967f8c9387e/collab/LOG.md)和本次八算法范围复核预算。按预览命令中的算法顺序，单份规划值分别为 3.88、3.96、4.19、1.22、1.22、7.10、8.42、17.50 MiB。若能定位已完成短测，仅查其各算法编号模型大小，取上述值与短测最大值乘 1.25 中较大者重算。有缺项注明估算依据。每算法每对按 54 项、每项 10 份编号和额外 3 份模型预留。每对模型合计向上取整至 GiB，另按每对 4 GiB 的参数、日志与分数，每个不同污染种子 0.25 GiB 的缓存和一次性 4 GiB 临时空间计。若发现明显低估，报告修订估计和原因。列出五种情景的可用余量，分盘时分开说明。不要据短测推算正式耗时。

### 4. 回传与停止

- 成功回传 `REPORTED`，遇到版本、输入、测试、清单或容量阻碍时记录 `BLOCKED` 和具体原因。记录协作提交、任务文件对象 ID、代码和环境版本、测试数与退出码、五份清单校验、种子隔离、输入、磁盘估算、未验证项以及结束时工作区状态。只传脱敏汇总，禁止提交数据、权重、完整清单、原始输出、路径和机器标识。
- 经 GitHub 连接器仅更新 `codex-sync` 的 PROJECT.md 和追加 LOG.md。按 AGENTS.md 查重，核对允许路径、大小和内容，保持任务文件不变，正常快进后回读提交与差异。回传完成后停止，等待验收。此任务不授权正式训练。
