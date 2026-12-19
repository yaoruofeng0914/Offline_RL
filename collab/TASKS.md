# 当前任务

## TRAIN-001 · 九个算法重训前只读核查

**状态** `READY`。[DATA-003 验收](https://github.com/yaoruofeng0914/Offline_RL/commit/8254499874feb988ddb6c8e1710ed8984ece0df1)已完成。只核查 [dev 5124abe](https://github.com/yaoruofeng0914/Offline_RL/commit/5124abe7e3ee2be484b87bfad0d502dbe1cac4ad)，给出问题清单和磁盘预算。发现缺陷也保留现场，修复另行安排。

### 1. 版本与范围

- 按 [AGENTS.md](AGENTS.md) 通过 GitHub 连接器在同一 `codex-sync` 提交读取四份协作文档。核对 [PROJECT.md](PROJECT.md) 与 [LOG.md](LOG.md)，记录读取提交及本任务文件对象 ID。状态不符、已有同版回执或冲突时停止。
- 核对远端 dev 与学校端 DATA-003 使用的独立开发工作区。两端必须同为 `5124abe7e3ee2be484b87bfad0d502dbe1cac4ad`，树为 `569a72d8bde45471bb6e4b3a8b070cc4550b17fc`。使用只读 Git 命令，如 `git --no-optional-locks status --porcelain`。若版本不符或开发区不干净，保留现场并报告。禁止切分支、拉取、重置或清理。
- 仅用现有 `offline_rl` 环境和 CPU。可用进程内 Python 小探针，设置 `CUDA_VISIBLE_DEVICES=""`、`python -B`、关闭 W&B。禁止写工程文件、执行训练或评估入口、启动环境交互、加载数据与已有权重、生成缓存、安装依赖或启动后台任务。仅第 4 节可读取已有输出的文件系统元数据。原工程保持原样。

### 2. 有效训练配置、种子与保存

- 对 UDT、RDT、DT、DeFog、BC、RBC、CQL、RIQL、UWMSG，分别核对 `algos/*.py` 中的 TrainConfig、初始化后覆盖、main 分支和训练循环。只看脚本实际启用的参数，区分示例、评估脚本与训练入口。可执行 `bash -n train_UDT.sh` 和 `bash train_UDT.sh --dry-run`，其余启动脚本只读取文本。核对启用的算法、覆盖范围、并发数、路径与失败时退出状态，缺失的批量入口明确标出。
- 使用 UDT 预览的九个环境 × random/adversarial × obs/act/rew × 九个算法，仅在内存构造 486 个训练配置。调试用 `seed=2`、`corruption_seed=13`、污染率 0.3、`save_model=True`，不传 `eval_seed`。每个算法至少解析一条对应命令行参数作对照。记录各算法实际 epoch、每轮更新数、batch、学习率、采样比例、归一化和攻击开关，按相同设置分组，指出环境特例。核对预设值和训练循环是否一致。
- 跟踪训练、污染、评估三类种子的去向。分别核对训练期评估与训练后固定评估。用独立配置检查传入 `eval_seed=7` 对 `fixed_eval.requested` 及 main 分支的影响，不调用 main。核查不同种子、任务或重复运行的输出是否会互相覆盖。以上种子只用于调试。
- 依照每个训练循环的实际条件推算保存轮次，对照 `utils/score_history.py` 与 `utils/fixed_eval.py`。预期 DT、RDT、UDT、DeFog 为 10 至 100，另五个为 910 至 1000，间隔均为 10。核对默认与显式开启保存的差异、`policy_{epoch}.pth` 内容、附加 best/final 文件、参数和分数路径。每次保留全部十轮及各目标回报的分数。确认训练入口是否可能漏存，旧脚本是否会掩盖失败。禁止实际调用保存函数或写出检查点。

### 3. 两个最小复现与对照

1. **DT 周期评估**。检查 `algos/DT.py` 的训练期 `score_history.training_eval` 调用，与 RDT 对照。可用 AST 读取真实调用的实参列表，按原顺序传给包装函数。用占位攻击器、只捕获入参的模拟回调和替换后的内存记录函数，禁止真实 rollout、写日志或手动补齐缺参。检查关闭攻击、普通 random、普通 adversarial、nsaop 四种情况。分别报告攻击器是否传入、记录条件与预期是否相符。区分周期评估、debug_eval 和独立固定评估。漂移模式使用内部逻辑，不以外部攻击器为空判错。
2. **CQL 初始化**。用 CPU 临时构造 `TanhGaussianPolicy(3, 2, 16, 2, orthogonal_init=flag)` 与 `FullyConnectedQFunction(3, 2, 16, 2, orthogonal_init=flag)`，各试 True、False。只做构造，分别捕获异常并对照 `utils/networks.py` 中 MLP 的接口。说明默认值和九个环境实际是否触发，区分可选参数问题和默认训练阻塞项。

### 4. 单卡主机的存储预算

- 只用现有输出目录和拟用文件系统的只读元数据。按文件系统汇总当前可用 GiB，不公开路径，不重复合计同一分区。若目标目录尚未创建，检查最近的已有父目录。历史文件只统计数量与大小，不打开文件，不跟随外部链接，不扫描无关目录。
- 按算法估计一份编号检查点的典型大小与保守上界，说明样本数和估算依据，单列额外 best/final、分数日志、v2 缓存及临时空间。无可比数据则标为未知并给出计算式。区分已有占用与增量，说明可用空间是否足够以及不确定性。
- 每一对训练与污染种子对应 486 次训练、4,860 份编号检查点。给出 1、3、5 对种子的容量情景，另列污染种子固定或变化对缓存复用的影响。相同数据和攻击配置下，九个算法共用每个污染种子的 54 个条件。以上只做容量估算，未确定正式种子数量，不执行任何一组训练。

### 5. 回执与停止条件

- 复核开发区 HEAD、树、索引和工作区未变。记录核查环境、覆盖数量、脚本和配置差异、保存轮次、三类种子去向、两项复现结果及磁盘预算。各问题给出相对文件位置、触发条件、影响范围和建议优先级，区分已复现、仅静态推断和未验证。不得将计划轮次写成已实际保存。
- 核查完成即使发现缺陷也记 `REPORTED`，关键条件不足导致核查无法完成则记 `BLOCKED` 并明确缺项。提交前复核任务对象与远端分支。仅用连接器在 `codex-sync` 一次更新 [PROJECT.md](PROJECT.md) 和追加 [LOG.md](LOG.md)，回读验证后停止。不改 TASKS、AGENTS、代码分支或原工程。只回传脱敏摘要，不上传路径、逐行日志、模型、样本、缓存或其他实验产物。
