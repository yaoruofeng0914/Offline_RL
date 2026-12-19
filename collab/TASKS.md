# 当前任务

## TRAIN-010 · Hopper 动作与奖励污染单卡短测

**状态** `READY`。研究端已在 [dev a10ae29](https://github.com/yaoruofeng0914/Offline_RL/commit/a10ae297f702d38ae7cc985d485288327adf95d2) 完成合成 CPU 调试。学校端只执行一次四组短测，合计 36 项，单张 RTX 3090 串行。每项仅 10 次训练更新。禁止启动正式训练、独立评估或自动重试。

### 核对任务与代码

1. 按 [AGENTS.md](AGENTS.md) 通过 GitHub 连接器解析 `yaoruofeng0914/Offline_RL` 的 `codex-sync` 最新提交，按同一提交读取四份协作文档，记录提交号和 TASKS.md 文件对象。按任务编号、对象及本地执行记录查重。若已有回执、任务变动或状态冲突，停止并报告。连接中断后先查进程和已有输出，不重复开跑。
2. 确认远端 dev 为目标版本，main 保持[原版](https://github.com/yaoruofeng0914/Offline_RL/commit/a946e0029de2aa1ec1947f760b8ab2a78afad974)。只用学校端现有独立 dev 开发区。核对 origin、分支、HEAD、索引、工作区及未跟踪文件。原工程只允许读取已确认的 Hopper 子集。
3. 本地 dev 干净且在父提交时运行 `git fetch --no-tags origin dev`，如需联网审批仅为本次抓取申请。核对 FETCH_HEAD、唯一父提交、目标树、文件对象及差异后执行 `git merge --ff-only FETCH_HEAD`。若已是目标版本，仅核对。出现其他状态则停止，禁止重置或强推。

| 核对项 | 预期 |
| --- | --- |
| 唯一父提交 | `ec9b965bc227e6797d91542c977accd315d893b8` |
| dev 目标提交 | `a10ae297f702d38ae7cc985d485288327adf95d2` |
| 目标树 | `8be0e108ac18a197f939ef365feaef54ee5eb671` |
| 修改 smoke_hopper.py | `6ff232c1dc8053bd0f9dc611d546a66888bdd139` |
| 修改 tests/test_hopper_smoke.py | `8f490ef240723d0ce4ace51d1a4fa6d131b4db88` |

确认 `git diff --check HEAD^ HEAD` 通过。只修改[短测脚本](https://github.com/yaoruofeng0914/Offline_RL/blob/a10ae297f702d38ae7cc985d485288327adf95d2/smoke_hopper.py)和[专项测试](https://github.com/yaoruofeng0914/Offline_RL/blob/a10ae297f702d38ae7cc985d485288327adf95d2/tests/test_hopper_smoke.py)，未改九个算法、污染实现、权重或正式训练入口。

### CPU 自检和预览

在独立开发区根目录使用 `offline_rl`。下列变量仅在自检子 shell 内生效。逐项检查退出码，遇错即停。

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python -B -m unittest discover -s tests -p 'test_hopper_smoke.py' -v
  python -B -m unittest discover -s tests -p 'test_*.py' -v
  python -B smoke_hopper.py --action-reward
)
```

- 专项 15/15，完整回归含专项 91/91，均应退出 0，无跳过。合成子集 128 行、临时 IQL 双 Q 权重、单步模拟环境和小网络。核对四组数值、缓存隔离及对照，保留两种观测污染测试。
- 预览共 40 项，含 4 次缓存生成与 36 项算法短测。不得读真实数据、启动 GPU 或写入新批次。仅对抗动作的缓存生成含 1,000 次扰动优化。

### 真实数据单卡短测

1. 核对单卡 RTX 3090 空闲显存、磁盘余量、既有任务和独立开发区。不得抢占其他计算任务。只读使用 TRAIN-009 核实的 `datasets/hopper-medium-replay-v2_ratio_0.1.pt` 与已有 IQL 权重。权重须是可读普通文件，`git hash-object --no-filters -- IQL_model/hopper-medium-replay-v2/3000.pt` 应等于 `2ef16f0d88103f30d1af9da2e23ede6f6b0789f5`。不要下载、重采样、覆盖输入或放宽加载限制。
2. 使用新批次 `results/train010/`，仅链接指定子集文件。发现已有批次、残留进程或断线记录时先核查，不能重复开跑。不要操作 TRAIN-008、TRAIN-009 或历史产物。GPU 命令不要继承 CPU 自检隐藏显卡的变量。按需为检查和下列命令申请单次审批，不长期提权。
3. 只运行一次下列命令。若已核对的数据根与默认值不同，只允许附加 `--dataset-path` 指向该根目录。各进程串行，每个进程上限 300 秒。超时、显存不足、数据异常、核对失败或权限受限时停止，保留已完成结果和失败位置。不得修改代码、依赖、种子或训练参数再试。

```bash
MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B smoke_hopper.py --action-reward --run-gpu
```

### 验收标准

仅 `hopper-medium-replay-v2` 既有 10% 子集。固定训练种子 2、污染种子 13、污染概率 0.3。在算法预处理前按干净数据原单位核对。每组独立重算受扰行，要求四组输入顺序和受扰索引完全一致。沿用相同子集时各组预期选中 9,865 行。未选中行和所有非目标字段保持不变。不得把缓存键、摘要值或索引明细写入回执。

| 执行顺序 | 条件 | 受扰值核对 |
| --- | --- | --- |
| 1 | 随机动作 | 原动作加各维均匀噪声，范围为正负一个对应维度干净动作标准差。用同种子重算数值 |
| 2 | 对抗动作 | 加载一次 IQL 双 Q 权重，10 块各 100 次仅优化扰动。每次 CUDA 梯度有限且至少一个元素非零。逐维变化不超过对应干净标准差加浮点容差 |
| 3 | 随机奖励 | 原奖励由区间 `[-30, 30]` 的均匀采样值替换，按同一随机数序列重算 |
| 4 | 对抗奖励 | 逐项取原奖励的相反数，零值取反后可不变，分别统计选中行和实际改变行 |

- 每组新建一份缓存，四个键互异，组内九算法全部命中对应的同一键。预期 4 次 `created` 和 36 次 `hit`。仅对抗动作使用 IQL，其他三组 IQL 加载次数和扰动优化次数均应为 0。
- 每组依次执行 UDT、RDT、DT、DeFog、BC、RBC、CQL、RIQL、UWMSG。各 10 轮，每轮 1 次训练更新，所有记录的损失和受检梯度有限。含 CUDA 模型梯度的优化器调用前六项各 10 次、后三项各 30 次。四组共 360 次训练更新，600 次模型优化器调用，另计 1,000 次扰动优化。
- 按 NSAOP 随训练评估，每个目标 1 个回合。每项 10 份编号检查点哈希匹配并严格回读。前四种算法各 20 条分数、后五种各 10 条，每组 90 份编号检查点与 130 条分数，总计 360 份编号检查点与 520 条分数，CSV 与 JSONL 为同一批记录。不选分，不计入正式结果。
- 只覆盖 10 轮短测。UDT 和 RDT 第 50 轮之后的异常值校正不在本次验证范围，不延长运行。

### 回执

复查 dev 的 HEAD、树、索引、工作区、输入与权重未变。再次核对任务对象与协作分支，按 [AGENTS.md](AGENTS.md) 通过 GitHub 连接器仅更新 [PROJECT.md](PROJECT.md) 并在 [LOG.md](LOG.md) 追加 TRAIN-010 回执。通过记 `REPORTED`，受阻或异常记 `BLOCKED`，写清已完成和未验证项。回读确认只改两份文档后停止。

- 回报任务版本、同步前后代码版本、环境、两组 CPU 测试统计、预览与 GPU 退出码。每组记录选中和实际改变行数、数值及字段检查、跨组索引一致性、缓存创建和命中、IQL 加载及扰动优化次数。
- 每组列明九算法完成情况、各项更新数、损失与梯度检查、优化器次数、回读和分数条数。可合并相同项，异常逐项注明。分开报告每组缓存生成和九算法合计的脚本秒数、各组 PyTorch 已分配和已保留显存峰值 MiB。
- 只提交可公开的脱敏摘要。数据、权重、缓存、检查点、分数明细及原始日志留在本机。禁止披露本机路径、机器标识或凭据，禁止更改 dev、main、TASKS.md 或 AGENTS.md 作为回执。

[上次验收](https://github.com/yaoruofeng0914/Offline_RL/blob/a2c05279aaae123ddf3ae7a3034f4f12d0be1f40/collab/TASKS.md)
