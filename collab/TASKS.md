# 当前任务

## TRAIN-009 · Hopper 对抗观测污染与单卡小测试

**状态** `READY`。研究端完成 [dev ec9b965](https://github.com/yaoruofeng0914/Offline_RL/commit/ec9b965bc227e6797d91542c977accd315d893b8) 的合成 CPU 调试。学校端限一次真实 IQL 扰动生成与九算法短测。只用独立开发区及单张 RTX 3090，禁止开启正式训练、独立评估和自动重试。

### 核对任务与代码

1. 按 [AGENTS.md](AGENTS.md) 通过 GitHub 连接器解析 `yaoruofeng0914/Offline_RL` 的 `codex-sync` 最新提交，按同一提交读取四份协作文档，记录提交号和 TASKS.md 文件对象。按任务编号、对象及本地执行记录查重。若已有回执、任务变动或状态冲突，停止并报告。连接中断后先查进程和已有输出，不重复开跑。
2. 确认远端 dev 为目标版本，main 保持[原版](https://github.com/yaoruofeng0914/Offline_RL/commit/a946e0029de2aa1ec1947f760b8ab2a78afad974)。只用学校端现有独立 dev 开发区。核对 origin、分支、HEAD、索引、工作区及未跟踪文件。原工程只允许读取已确认的 Hopper 子集。
3. 本地 dev 干净且在父提交时运行 `git fetch --no-tags origin dev`，如需联网审批仅为本次抓取申请。核对 FETCH_HEAD、唯一父提交、目标树、文件对象及差异后执行 `git merge --ff-only FETCH_HEAD`。若已是目标版本，仅核对。出现其他状态则停止，禁止重置或强推。

| 核对项 | 预期 |
| --- | --- |
| 唯一父提交 | `dd2f8a2eb58deb9acdd5452ca510e1dc20aaa049` |
| dev 目标提交 | `ec9b965bc227e6797d91542c977accd315d893b8` |
| 目标树 | `5eaf6e0d849cfded774516eb0063f52232c6c8e4` |
| 修改 algos/DT.py | `99ce34aaad223a6f8d54467e7697233e17f01cd6` |
| 修改 smoke_hopper.py | `5497ec249fc758853f443526df7d7e598d09ec20` |
| 修改 tests/test_hopper_smoke.py | `4e26a352d8a0b45a7054be47bbe624ac34c95709` |

核对 `git diff --check HEAD^ HEAD`。只改上表三个普通文本文件。DT 训练时提前判断 NSAOP，省去原先在周期评估前已被丢弃的外部评估器。普通随机和对抗评估仍使用外部评估器。正式训练入口、攻击实现及模型权重未变。

### CPU 自检

在独立开发区根目录使用 `offline_rl`。先运行以下子 shell，隐藏 GPU 只对 CPU 自检生效。逐项记录退出码，任一检查未通过即停。

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python -B -m unittest discover -s tests -p 'test_hopper_smoke.py' -v
  python -B -m unittest discover -s tests -p 'test_*.py' -v
  python -B smoke_hopper.py --adversarial
)
```

- 专项 11/11，完整回归含专项 87/87，均应退出 0，无跳过。128 行合成数据、临时 IQL 双 Q 网络和单步模拟环境。验证对抗缓存生成与九项复用、受扰位置与范围、无用评估器不再构造、缺失权重及错误输入拦截。保留随机观测污染对照。
- 预览仅列出 IQL-cache 和九个算法，不得读真实输入或创建批次。完整回归包括 DT 与 RDT 的关闭、随机、对抗和 NSAOP 周期评估对照。

### 一次受限的真实数据检查

1. 先核对 GPU、磁盘余量和现有任务。无其他计算任务争用时再执行。沿用 TRAIN-008 已确认的 `datasets/hopper-medium-replay-v2_ratio_0.1.pt`，只读访问，禁止下载或重新采样。确认开发区内既有 IQL 权重是普通可读文件，执行 `git hash-object --no-filters -- IQL_model/hopper-medium-replay-v2/3000.pt`，须与固定对象 `2ef16f0d88103f30d1af9da2e23ede6f6b0789f5` 相同。缺失、内容不符或受限加载失败均停止，不替换模型或放宽加载限制。
2. 确认 `results/train009/` 是独立输出位置，不能指向旧目录。若已有批次、残留进程或中断记录，先核查并报告，不重复运行。勿修改或清理 TRAIN-008 产物。GPU 检查与执行按 GPU-003 的经验申请单次命令审批，不永久提权，避免继承 CPU 自检隐藏显卡的变量。
3. 仅允许以下一条[短测命令](https://github.com/yaoruofeng0914/Offline_RL/blob/ec9b965bc227e6797d91542c977accd315d893b8/smoke_hopper.py)。默认数据根与既有位置不同时只允许附加 `--dataset-path` 指定已核对的根目录。不得启动批量训练脚本。各子进程串行，单进程上限 300 秒。失败、超时、显存不足、审批受限或结果异常时停止，不自行改代码、改参数或重跑。

```bash
MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B smoke_hopper.py --adversarial --run-gpu
```

| 项目 | 验收要求 |
| --- | --- |
| 配置 | 仅 `hopper-medium-replay-v2` 既有 10% 子集。对抗观测污染概率 0.3，训练种子 2、污染种子 13，保持与 TRAIN-008 一致 |
| 扰动生成 | IQL-cache 独立加载 IQL 双 Q 权重，生成一次全新缓存。10 块各 100 次优化，只更新扰动变量，不训练 IQL。梯度在 CUDA 上、有限且每次至少一个元素非零。独立重算的受扰索引必须一致，与上轮相同输入预期 9,865 行。选中行有变化，逐维幅度不超过干净观测对应维度的一个标准差（允许浮点误差）。其余观测及动作、奖励等其他字段不变 |
| 缓存 | 生成阶段一次 `created`，随后九个算法均 `hit` 同一键且行数一致。不得复用随机污染或历史缓存。只汇报一致性，不公开缓存键 |
| 训练短测 | UDT、RDT、DT、DeFog、BC、RBC、CQL、RIQL、UWMSG 各 10 轮，每轮 1 次训练更新。已记录损失及受检梯度有限。含 CUDA 模型梯度的优化器调用预计前六项各 10 次，后三项各 30 次，单独记录扰动生成的 1,000 次优化 |
| 回读与分数 | 每轮按 NSAOP 条件随训评估，每个目标一个回合。每算法 10 份编号检查点哈希匹配、严格加载，前四项各 20 条分数、后五项各 10 条。合计 90 份编号检查点和 130 条分数，保留对应 CSV 与 JSONL。不选分，不计入正式结果 |
| 资源 | 扰动生成和九个算法分开记录脚本计时秒数、PyTorch 已分配与已保留峰值 MiB。短测用时不外推训练时长 |

### 回执

复核 dev 提交、树、索引、工作区以及输入文件未变。重查协作分支和任务对象，按 [AGENTS.md](AGENTS.md) 仅经 GitHub 连接器更新 [PROJECT.md](PROJECT.md)，并在 [LOG.md](LOG.md) 末尾追加 TRAIN-009 回执。符合预期用 `REPORTED`，受阻或异常用 `BLOCKED`，注明已完成和未验证项。

记录任务版本、同步前后提交、运行环境、CPU 测试统计、预览与 GPU 退出码。回报表内各项，包括权重核对、扰动梯度与范围、污染行数、复用情况、逐算法更新、梯度、损失、回读、分数条数及耗时显存。仅提交脱敏摘要。禁止上传数据、模型、缓存、逐条分数、原始日志、本机路径、机器标识及凭据。回读确认仅上述两份文档改变后停止，等待研究端验收。

[上次验收](https://github.com/yaoruofeng0914/Offline_RL/blob/c1e49eedd23e6a619abc2857bf2a09cde677be98/collab/TASKS.md)
