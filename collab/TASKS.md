# 当前任务

## TRAIN-012 · 其余八个环境的代表性单卡短测

**状态** `READY`。研究端已在 [dev 7c38104](https://github.com/yaoruofeng0914/Offline_RL/commit/7c381049f803d6ba1edf22cd56fd1da35398967c) 完成合成 CPU 调试。学校端只执行下列 8 个环境、16 项短测。每项 10 次更新。一张 RTX 3090 串行执行。禁止正式训练、独立评估、缩放对照或失败后自动重试。

### 核对任务与代码

1. 按 [AGENTS.md](AGENTS.md) 通过 GitHub 连接器解析 `yaoruofeng0914/Offline_RL` 的 `codex-sync` 最新提交，按同一提交读取四份协作文档，记录提交号和 TASKS.md 文件对象。按任务编号、对象及本地执行记录查重。若已有回执、任务变动或状态冲突，停止并报告。连接中断后先查进程和已有输出，不重复开跑。
2. 确认远端 dev 为目标版本，main 保持[原版](https://github.com/yaoruofeng0914/Offline_RL/commit/a946e0029de2aa1ec1947f760b8ab2a78afad974)。只用学校端现有独立 dev 开发区。核对 origin、分支、HEAD、索引、工作区及未跟踪文件。原工程只允许读取 DATA-002 第二版已核实的下表八份数据。
3. 本地 dev 干净且在父提交时运行 `git fetch --no-tags origin dev`，如需联网审批仅为本次抓取申请。核对 FETCH_HEAD、唯一父提交、目标树、文件对象及差异后执行 `git merge --ff-only FETCH_HEAD`。若已是目标版本，仅核对。出现其他状态则停止，禁止重置或强推。

| 核对项 | 预期 |
| --- | --- |
| 唯一父提交 | `31292e8eeb4dc8b57f2b5a2a83eb3d6966373806` |
| dev 目标提交 | `7c381049f803d6ba1edf22cd56fd1da35398967c` |
| 目标树 | `f33573a907dc679f51b3630697ebd22d757faca1` |
| 新增 [smoke_environments.py](https://github.com/yaoruofeng0914/Offline_RL/blob/7c381049f803d6ba1edf22cd56fd1da35398967c/smoke_environments.py) | `ad69701c6dea5a8e6f1d9d65eedada5330480e20` |
| 修改 [smoke_hopper.py](https://github.com/yaoruofeng0914/Offline_RL/blob/7c381049f803d6ba1edf22cd56fd1da35398967c/smoke_hopper.py) | `2900b5c916716630fd32a42a54b282c1df057164` |
| 新增 [tests/test_environment_smoke.py](https://github.com/yaoruofeng0914/Offline_RL/blob/7c381049f803d6ba1edf22cd56fd1da35398967c/tests/test_environment_smoke.py) | `3fc636e4af75a3b2d9283f2aef4242bbe325fd89` |

核对 `git diff --check HEAD^ HEAD`。只涉及上述三个普通 Python 文本文件。Hopper 脚本抽出限步和子进程逻辑供复用。算法、污染生成、正式启动器和模型均未改动。

### 固定组合

| 环境 | 已有输入 | 序列模型 | 非序列模型 |
| --- | --- | --- | --- |
| halfcheetah-medium-replay-v2 | 10% PT | DT | CQL |
| walker2d-medium-replay-v2 | 10% PT | RDT | RIQL |
| kitchen-complete-v0 | 原始 HDF5 | RDT | BC |
| kitchen-mixed-v0 | 原始 HDF5 | DT | UWMSG |
| kitchen-partial-v0 | 原始 HDF5 | DeFog | RBC |
| door-expert-v0 | 1% PT | DT | RBC |
| hammer-expert-v0 | 1% PT | RDT | RIQL |
| relocate-expert-v0 | 1% PT | DeFog | BC |

每个环境先生成一次随机观测污染，随后依次检查两个模型。同一环境共用一份缓存。训练种子 2，污染种子 13，污染概率 0.3，幅度系数 1。仅使用上述调试种子。训练内按现有 NSAOP 配置进行周期评估，每个目标每次 1 个回合。排除 Hopper、UDT 和对抗污染，禁止加载 IQL 权重。

### 先做 CPU 自检和只读预览

在独立 dev 根目录使用 `offline_rl`。先确认没有旧进程、已有回执或未处理的本任务批次。以下环境变量仅在子 shell 内生效。逐项核对退出码，失败即停。

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python -B -m unittest discover -s tests -p 'test_environment_smoke.py' -v
  python -B -m unittest discover -s tests -p 'test_*.py' -v
  python -B smoke_environments.py
)
```

- 预期专项 7/7，完整回归 106/106（含专项和原 Hopper 测试），均退出 0、无跳过。合成输入为 5 份 PT 和 3 份 HDF5，模拟环境运行小网络。每组 128 行、选中 53 行仅适用于合成测试。
- 预览应输出 8 条 CACHE 和 16 条 SMOKE。每项 10 轮，每轮更新 1 次，评估间隔 1，末尾窗口 10。预览不访问真实输入、不创建批次。不得复制预览参数另行启动算法。

### 真实数据单卡短测

1. 先检查 RTX 3090、空闲显存、磁盘余量及其他进程，避免影响已有作业。只读访问已核实的数据根。按预览确认 `datasets/` 下的五份比例 PT 和 `original/` 下的三份 Kitchen HDF5 均存在，非空且可读。不下载、不重采样、不改输入、依赖或加载权限。
2. 使用新目录 `results/train012/smoke-*/`，仅链接指定文件。不得覆盖既有缓存或历史结果。检查是否有旧批次、残留进程或断线记录，已启动的任务不得再开一个。GPU 命令不沿用隐藏显卡的设置。按实际需要为下列命令申请单次权限。
3. 仅执行一次下列命令。若既有数据根与默认值不同，仅可附加 `--dataset-path` 指向已核对的根目录。单个子进程上限 300 秒。异常、超时、权限不足、缺文件或显存不足时保留本机证据，报告已完成项和失败位置，停止。

```bash
MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B smoke_environments.py --run-gpu
```

### 验收标准

- 输入文件前后摘要一致。每个环境用独立随机数流重算受扰行及各维扰动，原始观测加上相应干净标准差范围内的均匀噪声。核对实际改变行、未选中行与非目标字段。每环境新建 1 份缓存、命中 2 次。同组两算法键与行数一致，跨环境键互异。共创建 8 次、命中 16 次。IQL 加载和扰动优化均为 0。
- 16 项均完成，损失与受检梯度有限。每项 10 次更新，共 160 次。含 CUDA 模型梯度的优化器调用，CQL、RIQL、UWMSG 每项 30 次，其他每项 10 次，合计 240 次。
- 每项 10 份编号检查点均通过哈希和严格加载，合计 160 份。序列模型每项 20 条分数，其他每项 10 条。CSV 与 JSONL 各保存同一批 240 条分数，不选最大值，不计入正式结果。仅核对这批短测，不据此推断性能或长期稳定性。

### 回执

复核 dev HEAD、树、索引、工作区和输入未变。按 [AGENTS.md](AGENTS.md) 重新核对协作分支及任务对象，通过 GitHub 连接器仅更新 [PROJECT.md](PROJECT.md) 并向 [LOG.md](LOG.md) 追加 TRAIN-012 回执。通过记 `REPORTED`，有阻碍或异常记 `BLOCKED`。回读验证两份文档后停止。

- 报告任务版本、同步前后代码版本、环境、两组 CPU 测试通过和跳过数、预览及 GPU 退出码。逐环境报告选中和改变行数、缓存创建及命中、两算法完成情况。汇总更新数、受检优化器调用、检查点和分数条数、梯度和损失、脚本计时及显存峰值，逐项说明例外与未验证范围。
- 仅提交可公开的脱敏摘要。数据、模型、缓存、完整日志、分数明细和本机产物全部留在学校主机。不得披露路径、主机标识、凭据、缓存键、输入摘要值或索引。不得改源码或另行启动后续任务。

[上次验收](https://github.com/yaoruofeng0914/Offline_RL/blob/8d11fc4f7a5c12eda465ba69e12b3e058a81dd01/collab/TASKS.md)
