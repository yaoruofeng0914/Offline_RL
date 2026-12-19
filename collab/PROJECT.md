# Offline_RL 项目目标与进展

新对话先读本页，再核对同一提交中的 [当前任务](TASKS.md) 和 [反馈日志](LOG.md) 最后一条对应记录。协作分支是 [codex-sync](https://github.com/yaoruofeng0914/Offline_RL/tree/codex-sync/collab)。[main](https://github.com/yaoruofeng0914/Offline_RL/tree/main) 保存项目代码。

## 研究目标

比较 UDT、RDT、DT 等离线强化学习方法在观测、动作和奖励受扰时的表现。保留原有实验结果，并让每次新实验都能追溯到代码提交、任务配置、随机种子和评估方式。

用户已确定后续要重新训练全部 baseline，重跑完整 benchmark。历史日志、权重和结果单独保留，可用于排查与对照。新基准汇总只使用对应新训练批次的结果。

2026-12-20 更新。八个 baseline 后续训练关闭周期评估，Clean、Random 和 Adversarial 统一使用这一设置。每次保留十份编号模型和训练进度，训练结束后再用全部编号单独做 PBC 和配对对照。各检查点和各目标回报的分数、逐回合明细均要保存，最终选分方式待定。

2026-12-19 更新。RDT 基线沿用 TRAIN-010 的算法实现，保留原奖励和 RTG 缩放、预测直接写回及原异常值校正逻辑。保留统一数据、种子、评估和检查点管理，不引入 RDT 缩放开关或对照实验。新版 UDT 后续独立设计，计划不继承 RDT 专有模块。

### 训练保存模型，测试按编号计分（2026-12-20）

新流程见 [TRAIN-014 cfa3ac7](https://github.com/yaoruofeng0914/Offline_RL/commit/cfa3ac7cf9ba7b4535800d5a226ef50e73638781) 和[训练说明](https://github.com/yaoruofeng0914/Offline_RL/blob/cfa3ac7cf9ba7b4535800d5a226ef50e73638781/docs/benchmark_training.md)。从 `clean-001` 建立 `train-014` 分支，尚未合入 `dev`。使用该版本的 `bash train.sh`，默认跳过训练期所有评估。`--training-eval` 只用于复现旧诊断。直接调用算法模块时旧默认值仍保留。

- 学校端保留整个运行目录。`params.json` 记录配置，`progress.csv` 记录训练损失和累计更新数，`checkpoints.jsonl` 将轮次和文件名绑定到 SHA-256。DT、RDT、DeFog 存第 10–100 轮，BC、RBC、CQL、RIQL、UWMSG 存第 910–1000 轮，间隔均为 10 轮。正常训练没有 `training_scores.*`，不通过环境回报选择最佳模型。
- [BENCH-001](https://github.com/yaoruofeng0914/Offline_RL/blob/c4423d0bf0b2549bb0bbbf7538f31d399da2e18a/collab/TASKS.md) 是旧流程的已验收项，保留 10 份模型和原有 NSAOP 日志，20 条训练期分数不用于 PBC。后续同样逐编号重新评估。旧版 DT 的训练批次抽样和 NSAOP 评估都会消耗 NumPy 随机数，关闭评估可能改变之后的采样序列。汇总注明版本和训练期是否评估，不假定相同种子逐步复现。原记录不覆盖，任务不自动重跑。
- 后续 PBC 和对照测试按算法、环境、训练条件、训练与污染种子、评估条件与种子、编号、目标回报和文件摘要留存原始明细。现有独立评估器支持的 NSAOP Drift 与待开发的 PBC 分开记录。
- [模型保存](https://github.com/yaoruofeng0914/Offline_RL/blob/cfa3ac7cf9ba7b4535800d5a226ef50e73638781/utils/score_history.py) · [训练完整性检查](https://github.com/yaoruofeng0914/Offline_RL/blob/cfa3ac7cf9ba7b4535800d5a226ef50e73638781/utils/training_integrity.py) · [现有独立评估](https://github.com/yaoruofeng0914/Offline_RL/blob/cfa3ac7cf9ba7b4535800d5a226ef50e73638781/utils/fixed_eval.py)

## 单卡双并行（2026-12-20）

用户确定 DT、RDT、DeFog、BC、RBC、CQL、RIQL、UWMSG 全部采用双并行。单台主机仅运行一个正式启动器，整张 RTX 3090 共用两个训练进程名额。任一作业结束且输出校验通过后补下一项，最后只剩一项时单独收尾。训练期评估仍关闭。BENCH-002 的实测加速比仅适用于当时的 DT 短测，其他算法采用相同并行度是用户的排程决策。

- [TRAIN-015 f943ad5](https://github.com/yaoruofeng0914/Offline_RL/commit/f943ad5cb9dea9d7e2763dbbd45f6dfcc6eda7f3) 基于 [train-014 cfa3ac7](https://github.com/yaoruofeng0914/Offline_RL/commit/cfa3ac7cf9ba7b4535800d5a226ef50e73638781)，尚未合入 dev。参见[双并行训练说明](https://github.com/yaoruofeng0914/Offline_RL/blob/f943ad5cb9dea9d7e2763dbbd45f6dfcc6eda7f3/docs/benchmark_training.md)。正式训练用 `bash train.sh --stage 1 --dry-run` 和 `bash train.sh --stage 2 --dry-run` 分开预览。只有经授权的正式任务才执行。[TRAIN-015-VERIFY](https://github.com/yaoruofeng0914/Offline_RL/blob/034b170ff6004a74d8b2eb3ffd9591aded2732db/collab/TASKS.md) 双并行限步复核已通过。[TRAIN-016 fa87878](https://github.com/yaoruofeng0914/Offline_RL/commit/fa87878be0379b1818f5d752f8cd6074c9cd88d8) 新增后台入口 [train_queue.py](https://github.com/yaoruofeng0914/Offline_RL/blob/fa87878be0379b1818f5d752f8cd6074c9cd88d8/train_queue.py) 和只读进度显示，详见[启动和查看说明](https://github.com/yaoruofeng0914/Offline_RL/blob/fa87878be0379b1818f5d752f8cd6074c9cd88d8/docs/benchmark_training.md)。
- 同一阶段、同一输出根重新启动时，复核历史成功项的清单、代码版本、进度、损失、编号及摘要后跳过。每次启动使用独立批次。失败停止派发，保留在途作业结果，不自动重试。不同输出根不共享锁和进度。正式阶段始终使用同一工作区和输出根。
- 第一阶段排除已验收的 BENCH-001。八个算法首组全部验收通过后，另行启动后四组。第二阶段执行前启动器会复核首组 503 个新作业的成功记录和产物，不会自动接续。

## 正式 benchmark 种子方案

2026-12-20 用户将正式训练顺序调整为 **1 + 4**。八个 baseline 先全部完成第 1 组（训练种子 0、污染种子 1000），统一验收通过后再跑第 2–5 组。五组固定配对及 PBC 种子不变。各算法和环境沿用下表，训练与污染种子逐行配对，不做笛卡尔积。

| 组别 | 训练种子 | 训练数据污染种子 | 独立评估与 PBC 攻击基准种子 | PBC 环境初始化种子（10 回合） | 顺序 |
| --- | ---: | ---: | ---: | --- | --- |
| 1 | 0 | 1000 | 2000 | 10000–10009 | 第一阶段 |
| 2 | 1 | 1001 | 2001 | 10100–10109 | 第二阶段 |
| 3 | 2 | 1002 | 2002 | 10200–10209 | 第二阶段 |
| 4 | 3 | 1003 | 2003 | 10300–10309 | 第二阶段 |
| 5 | 4 | 1004 | 2004 | 10400–10409 | 第二阶段 |

- 相同环境、输入版本与行顺序、污染方式、分量、污染种子及相关参数下，所有算法共享同一份污染数据。不同污染种子分别缓存。保留相同配置供新版 UDT 后续对照。
- 训练只传训练与污染种子。独立评估种子留给训练后的检查点评估，同组各算法和编号沿用该评估种子。保留全部十个检查点、各目标回报及分数，不把十个检查点当成十次独立训练。最终选分规则待定。
- 八个 baseline 为 DT、RDT、DeFog、BC、RBC、CQL、RIQL、UWMSG。九个环境各跑七种训练条件。所有数量均为计划值，按任务分批推进。

### 训练污染按 RDT 官方实现冻结（2026-12-20 确认）

八个 baseline 和后续新版 UDT 共用同一套训练数据污染规则，依据[RDT 官方实现 865fb60](https://github.com/jiawei415/RobustDecisionTransformer/blob/865fb60632153ed7d8a49e7941b675f026480006/utils/attack.py#L206-L346)和[本项目实现 7c38104](https://github.com/yaoruofeng0914/Offline_RL/blob/7c381049f803d6ba1edf22cd56fd1da35398967c/utils/attack.py#L293-L512)。每次训练只污染一个分量，在读取原始数据或既定子集后、归一化和构造轨迹或转移样本前完成。Clean 跳过污染。各算法的模型和训练损失沿用各自的设计。

| 训练数据分量 | Random | Adversarial |
| --- | --- | --- |
| 观测 | 各维加独立均匀噪声，范围为正负一个该维标准差 | 固定原动作，优化观测以降低预训练 IQL Twin-Q 的较小 Q 值 |
| 动作 | 各维加独立均匀噪声，范围为正负一个该维标准差 | 固定原观测，优化动作以降低同一 IQL 评价器的较小 Q 值 |
| 奖励 | 用区间 [−30, 30] 上的均匀随机数替换原奖励 | 将原奖励取反，零奖励仍为零 |

- 每行独立以 0.3 的概率入选，强度为 1。训练种子 0–4 分别配对污染种子 1000–1004。相同输入、行顺序和污染种子下，六种条件选中相同位置。同一污染条件在算法之间共享生成结果，按方式、分量和种子等信息区分缓存。
- 观测和动作的标准差 σ 按本次未污染输入逐维计算。保留官方代码的初始化，令 `z₀ = u × σ`，其中 u 的各维独立均匀采自 [−1, 1]。首次计算 Q 时使用 `x + z₀ × σ`。每步重新创建 Adam，学习率 0.01，更新后将 z 逐维裁剪到 [−1, 1]，共 100 步。最终写入 `x + z × σ`，扰动逐维不超过一个标准差。
- 论文复现说明须区分官方实现和 RDT 论文附录 C.1 的初始化描述。该约定只适用于训练数据。正式训练期不进行环境评估，PBC 在训练后独立测试。

### Clean 训练对照（2026-12-19 确认）

每个算法、环境和训练种子只训练一份 Clean，使用与污染组相同的原始输入子集，跳过训练数据污染。保留配对的污染种子作为组别记录。其余六种训练条件为 Random 和 Adversarial 各自作用于观测、动作或奖励。

| 阶段 | 六种污染训练 | Clean 训练 | 训练合计 | 编号检查点 | 新流程训练期分数行 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第 1 组 | 432 | 72 | 504 | 5,040 | 0 |
| 第 2–5 组 | 1,728 | 288 | 2,016 | 20,160 | 0 |
| 五组合计 | 2,160 | 360 | 2,520 | 25,200 | 0 |

- 所有训练条件均关闭训练期评估。训练后对同一套十个编号检查点分别测试观测、动作和奖励扰动，汇总时同一策略的重复无扰动对照只计一次。污染训练得到的策略也保留无扰动测试。后续各组均按相同测试条件、评估种子和目标回报配对比较。
- Clean 沿用算法及环境默认设置。部分污染配置会随分量改变超参数，比较结果可能同时受训练数据和超参数影响。跨条件比较使用训练后的配对评估。
- [CLEAN-001 f011d4c](https://github.com/yaoruofeng0914/Offline_RL/commit/f011d4c73821239789696774d294171e680967ce) 位于独立分支 `clean-001`，研究端 CPU 小测试通过，见[使用说明](https://github.com/yaoruofeng0914/Offline_RL/blob/f011d4c73821239789696774d294171e680967ce/docs/benchmark_training.md)。该改动已随 TRAIN-014 通过学校端 Hopper 短测，尚未合入 `dev`。[BENCH-001](https://github.com/yaoruofeng0914/Offline_RL/blob/c4423d0bf0b2549bb0bbbf7538f31d399da2e18a/collab/TASKS.md) 已使用 [dev 7c38104](https://github.com/yaoruofeng0914/Offline_RL/commit/7c381049f803d6ba1edf22cd56fd1da35398967c)，首项已验收并计入第 1 组 DT 的 54 项污染训练。连同 9 项 Clean，DT 本组共 63 项，剩余 62 项。其余七个 baseline 各剩 63 项，第一阶段共剩 503 项。

### 第一阶段验收与后四组安排（2026-12-20）

- 每个 baseline 先覆盖 9 个环境 × 7 种训练条件。第一阶段只排第 1 组，按下方已验收作业表及学校端记录查重，排除 BENCH-001。调试、短测及并行测速均不计入正式进度。
- 第 1 组全部 504 项验收通过后再安排第 2–5 组。逐项核对算法、环境、条件、配对种子、训练完成状态和累计更新数，确认记录的损失有限，每项 10 份编号模型均能严格回读，策略参数有限，文件摘要与索引或已验收的旧记录一致。新作业关闭训练期评估。保留 BENCH-001 旧版记录，无需重复训练。
- 如有失败、缺项、重复、非有限值或产物不一致，先定位问题并复核受影响的作业。问题未解决前，所有算法都留在第一阶段。第 2–5 组每个算法 252 项，共 2,016 项。后四组按原计划全部保留，PBC 在训练后独立评分，不以得分决定是否继续。

### PBC 测试种子（已确认，待开发时实施）

2026-12-19 用户确认。组索引 `i = 0…4`，回合索引 `j = 0…9`。下列规则用于训练后的 PBC 测试。

- 攻击基准种子为 `2000 + i`。沿用草稿按回合派生的方式，使用 `SeedSequence([2000 + i, 0, j]).spawn(2)` 分开生成污染发生与恢复的时序、偏差数值。每个回合独立生成完整攻击序列，策略提前结束只截取当回合的前缀，不改变后续回合的扰动。
- 计划将环境初始化种子改为 `10000 + 100 * i + j`。训练后评估时，同一组、同一环境、同一回合应在各算法、各检查点、各目标回报和对应的无污染对照中使用相同环境种子。同一组、环境和回合中，在污染分量、强度和干净参考尺度相同时，各算法和检查点共享同一条预生成的 PBC 序列。
- 开发时同步调整回合初始化、结果记录与汇总校验。记录组别、攻击基准种子、回合编号、实际环境种子。验证 50 个环境种子互异、同一条件的攻击序列可重复、提前终止不影响下一回合。旧草稿的环境种子按 `eval_seed + j` 计算，五组十回合只有 14 个不同值。
- BENCH-001 仅传入训练和训练污染种子，周期评估使用 NSAOP。其分数不能作为 PBC 测试结果。已保留全部编号检查点，后续单独评估。

## 当前状态

| 项目 | 进展 |
| --- | --- |
| 当前阶段 | 正式进度为第 1 组 1/504，第 2–5 组 0/2,016，五组合计 1/2,520。[TRAIN-014-VERIFY](https://github.com/yaoruofeng0914/Offline_RL/blob/42be9aa33439f749889750245da8781c9baf1b4d/collab/TASKS.md) 已验收。[BENCH-002](https://github.com/yaoruofeng0914/Offline_RL/blob/74193c5d85a68eca8cb9feeab768a0a7fa8c1703/collab/TASKS.md) 已验收。[TRAIN-015-VERIFY](https://github.com/yaoruofeng0914/Offline_RL/blob/034b170ff6004a74d8b2eb3ffd9591aded2732db/collab/TASKS.md) 已验收。[TRAIN-016-START](TASKS.md) 为 `RUNNING`。第一阶段剩余 503 项已在独立 tmux 会话启动，启动核验时在跑 2 项，新增通过 0 项 |
| 最近代码 | [TRAIN-016 fa87878](https://github.com/yaoruofeng0914/Offline_RL/commit/fa87878be0379b1818f5d752f8cd6074c9cd88d8) · 沿用 TRAIN-015 调度器。新增后台入口、测试和说明。研究端 CPU 测试 40/40 通过，原生 Linux 后台模式通过断开终端模拟。学校端 40/40 自检通过，tmux 独立运行、双进程推进和只读查看已确认 |
| BENCH-001 状态 | `VERIFIED` · 本次授权的 1/1 项已完成，学校端已停止。10 份编号检查点、20 条训练期分数、200 条逐回合明细已在学校端核验并保留，未选分 |
| 最近完成 | [学校端回执 4570a9d](https://github.com/yaoruofeng0914/Offline_RL/commit/4570a9d73dc20abbe52633e5c14ff81aacccf7e0) · TRAIN-015-VERIFY 在单张 RTX 3090 上按算法依次短测，每个算法同时派发两项。8 对均满足调度要求，共 1,600 次更新，训练期分数为 0。RBC、CQL、RIQL 三组采到两个 GPU 计算进程，另外五组只有调度日志重叠证据。短测不计入正式进度 |
| BENCH-001 运行记录 | [学校端回执 df250b8](https://github.com/yaoruofeng0914/Offline_RL/commit/df250b8e20ce5207fb65f254b36b49ffb786e57a) 与 [dev 7c38104](https://github.com/yaoruofeng0914/Offline_RL/commit/7c381049f803d6ba1edf22cd56fd1da35398967c) 及单项清单一致。100,000 次更新，命令耗时 587.547 秒，进程显存多次采样为 492 MiB，未测得连续峰值或 GPU 利用率 |
| 已验证的协作方式 | 双方按需通过 GitHub 连接器读取指定提交、写入协作分支并回读。实验端 Codex 已恢复终端命令执行能力 |
| 终端 Git | 学校端在 EVAL-001 中获准后通过终端 Git 抓取 dev 并快进独立工作区。协作文档通过 GitHub 连接器同步 |
| 代码基线 | 固定使用 GitHub 原版 `a946e0029de2aa1ec1947f760b8ab2a78afad974`。main 保留原版，dev 用于逐项开发，codex-sync 只同步协作记录 |
| 原有工作区 | 保留原有训练脚本改动、108 个已修改日志及 54 个未跟踪日志。新开发工作区从提交直接检出，不引入原工作区的本地改动或先前试验补丁 |
| 本地存储 | TRAIN-013 核查时文件系统可用 503.80 GiB，用户配额未知。加入 Clean 后按第一阶段 1 组、全计划 5 组不同污染种子估算，分别需要 46.25、215.25 GiB。后续运行前按实际余量和配额复核 |
| 实验资源 | 指定一台 Ubuntu 主机，一张 RTX 3090（24 GiB）。`offline_rl` 环境为 Python 3.8.20、PyTorch 2.4.1+cu124。原生 SSH 与获批的 Codex 命令均通过基础 CUDA 运算检查 |
| GPU 执行方式 | GPU-001 和 GPU-002 中默认环境看不到 NVIDIA 设备。GPU-003 经单次命令审批后，三个受检节点均可见，PyTorch 识别到一张 RTX 3090。后续需要 GPU 的命令按实际权限单独审批 |
| 验证范围 | TRAIN-012 学校端已通过 106 项 CPU 回归和 16 项单卡短测。TRAIN-013 双方各自通过启动器 6/6、污染种子 2/2，五份预览清单一致。当时仅含六种污染条件，每对种子 432 项、4,320 个编号检查点、5,940 条训练期分数。详见[反馈日志](LOG.md) |
| 存储约定 | 数据集、权重、缓存、原始日志、完整实验输出及其他大文件只保存在实验机。GitHub 仅同步获准的代码、小型配置、文档和脱敏摘要，详见[提交前检查](AGENTS.md) |
| 下一步 | 保留后台队列和持久工作区，不重复派发。第一阶段结束后另行核对 504 项，后四组及 PBC 尚未启动 |
| 当前边界 | 仅准备第一阶段，尚未启动。不重复 BENCH-001、BENCH-002 或 TRAIN-015-VERIFY。禁止自动转入后四组或 PBC。RDT 保持 TRAIN-010 实现，旧版 UDT 不进入八基线计划。最终选分待定 |

### 已验收的正式训练

| 任务 | 作业标识 | 代码 | 学校端回执 | 状态 |
| --- | --- | --- | --- | --- |
| BENCH-001 | `DT_hopper-medium-replay-v2_random_obs_s0_c1000` | [dev 7c38104](https://github.com/yaoruofeng0914/Offline_RL/commit/7c381049f803d6ba1edf22cd56fd1da35398967c) | [学校端回执 df250b8](https://github.com/yaoruofeng0914/Offline_RL/commit/df250b8e20ce5207fb65f254b36b49ffb786e57a) | 已计入，后续跳过 |

TRAIN-015 的正式阶段清单已排除上表作业。单独指定种子的自定义运行不共享阶段进度。正式执行前必须核对学校端本地记录。完整结果留在学校端，GitHub 只记录脱敏摘要。

## 协作方式

- 研究端通过 GitHub 写入任务、验收条件和决策。实验端 Codex 从 GitHub 读取当前任务，执行后写入日志，更新本页。用户在学校端触发执行，完成后通知研究端验收。研究端收到通知后再读取回执，不主动轮询。
- 每次只处理一个任务。每步修改后都做小范围调试，记录预期、实际结果和未验证项，通过并验收后再进入下一步。实验端在同一提交里更新本页和日志。研究端核对回执后再标记 `VERIFIED`，或记录需要补充的检查。
- 代码与协作记录分开管理。代码任务注明代码分支和基线提交，回执记录实际代码提交。不要用协作分支的提交号代替实验代码版本。
- 仓库公开。仅上传可公开的任务与脱敏摘要。原始日志、系统标识、凭据、数据集、检查点和未公开研究材料留在本地。
- 后续对话可直接使用 [固定入口](https://github.com/yaoruofeng0914/Offline_RL/blob/codex-sync/collab/PROJECT.md)。先核对 GitHub 最新进度，发现任务版本或状态冲突时先查提交历史，避免重复实验。

## 已确认的里程碑

- 2026-12-19 选定本仓库，分离协作记录与原始代码。完成协作分支初始化。
- 2026-12-19 完成 `SYNC-001` 验收。可使用 GitHub 连接器交换任务和脱敏反馈。实验环境仍待核实。
- 2026-12-19 完成 `GPU-001` 诊断记录验收。确认 SSH 终端与 Codex 端的 GPU 可见性存在差异，具体原因待对照。
- 2026-12-19 原生 SSH 的 `offline_rl` 环境通过 PyTorch CUDA 求和检查。已记录脱敏结果。
- 2026-12-19 完成 `GPU-002` 诊断验收。默认会话可见设备数为 0，单次审批不可用。原生 SSH 的 CUDA 运算已单独通过。
- 2026-12-19 [GPU-003 回执](https://github.com/yaoruofeng0914/Offline_RL/commit/a796e10a290b2d448673a8bacbc6fabb3412c087)已核验。学校端 Codex 通过单次审批，在目标环境中完成 CUDA 求和。
- 2026-12-19 确定大型实验文件仅在本地保留。远端已存在的历史文件保持原状。
- 2026-12-19 完成 [STAGE0-001](https://github.com/yaoruofeng0914/Offline_RL/commit/afc14bc5e054149dc5f8e104a91b38cb87b06188) 只读核查验收。仅同步脱敏摘要，原工程和历史文件保持原状。
- 2026-12-19 用户确定以 GitHub 原版为开发起点。已核验新建的远端 dev 与 main 指向同一提交，未上传实验文件。
- 2026-12-19 [BASE-001 已验收](https://github.com/yaoruofeng0914/Offline_RL/commit/554bb647d7d8d66b50adf88f44becbb40fe1dbad)。学校端独立开发工作区与 GitHub 原版一致，原工程的未提交改动全部保留。
- 2026-12-19 已核对 EVAL-001 [实验端回执 8239137](https://github.com/yaoruofeng0914/Offline_RL/commit/8239137e7a518d19d83ddb0b94747d990be5d34a)。学校端与 [dev 提交 a09b141](https://github.com/yaoruofeng0914/Offline_RL/commit/a09b14119f6735852a6a3605031d10f3e65227ba) 一致，30/30 个 CPU 单步测试组合通过，任务已验收。
- 2026-12-19 已核对 CONFIG-001 [实验端回执 6fe95a6](https://github.com/yaoruofeng0914/Offline_RL/commit/6fe95a6929792629db8ed4a706452a50c1634691)。学校端与 [dev 提交 4aa9325](https://github.com/yaoruofeng0914/Offline_RL/commit/4aa93250afa505f4283ef173244eead8edd363df) 一致，配置测试 4/4、评估开关回归测试 5/5 通过，任务已验收。
- 2026-12-19 已核对 EVAL-001B [实验端回执 6a35fb6](https://github.com/yaoruofeng0914/Offline_RL/commit/6a35fb6c5244a8c8c7d703e68c2b7dfca906adaa)。学校端与 [dev 提交 bc3d728](https://github.com/yaoruofeng0914/Offline_RL/commit/bc3d728e26d60bce7c65ec91f8b68dfe9a6742db) 一致，六个基线的评估测试和两组回归测试共 16/16 通过，任务已验收。
- 2026-12-19 已核对 EVAL-002 第二版[实验端回执 eb0e641](https://github.com/yaoruofeng0914/Offline_RL/commit/eb0e64168cb5a1faae3d93e836a1063f12efec15)。学校端与 [dev 提交 5c3ff72](https://github.com/yaoruofeng0914/Offline_RL/commit/5c3ff727e61e392b0d803857dae804a70d271596) 一致，31/31 项测试通过，520 行合成记录完整，任务已验收。主表计分规则留待后续决定。
- 2026-12-19 完成 DATA-001 只读核查验收。[学校端回执 813393d](https://github.com/yaoruofeng0914/Offline_RL/commit/813393db62bfd5f566ac40890b1fa9364d57ab1a) 确认四个算法训练路径缺失及三项 Kitchen 的样本顺序差异，旧缓存适用性仍待验证。
- 2026-12-19 完成 DATA-002 第二版验收。[学校端回执 621414f](https://github.com/yaoruofeng0914/Offline_RL/commit/621414f2f34727fb26b40a922399f32ce2359a05)与 [dev 07cdc2d](https://github.com/yaoruofeng0914/Offline_RL/commit/07cdc2dab58e17458afc9197a15a54b0fb1a116d) 一致。学校端 36 项测试、162 次路径核对和九个环境的干净数据读取全部通过。
- 2026-12-19 完成 DATA-003 验收。[学校端回执 3aba5e2](https://github.com/yaoruofeng0914/Offline_RL/commit/3aba5e26d069528170677b56a1bb45596246d775)与 [dev 5124abe](https://github.com/yaoruofeng0914/Offline_RL/commit/5124abe7e3ee2be484b87bfad0d502dbe1cac4ad) 一致。45 项 CPU 测试全部通过，972 组合成配置验证了污染种子控制和跨算法缓存复用。
- 2026-12-19 完成 TRAIN-001 只读核查验收。[学校端回执 7ab8562](https://github.com/yaoruofeng0914/Offline_RL/commit/7ab856215487d010db09696477feeb8fb31fcb58)覆盖九个算法、486 组训练配置及 1、3、5 对种子的存储预算。问题待逐项修复。[dev 5124abe](https://github.com/yaoruofeng0914/Offline_RL/commit/5124abe7e3ee2be484b87bfad0d502dbe1cac4ad) 未变。
- 2026-12-19 完成 TRAIN-002 验收。[学校端回执 82a4d6c](https://github.com/yaoruofeng0914/Offline_RL/commit/82a4d6cc8712d5c4a6e6a040bc8f978005fd32fc)与 [dev 8165ea4](https://github.com/yaoruofeng0914/Offline_RL/commit/8165ea4f2362fea2cdcc2875803a3103c914d6a5) 一致。DT 与 RDT 四模式对照通过，学校端完整 CPU 回归 46/46 通过，无跳过。
- 2026-12-19 完成 TRAIN-003 验收。[学校端回执 2f72bf4](https://github.com/yaoruofeng0914/Offline_RL/commit/2f72bf4e1cd1431ca93ddc0a14d91e3f4951c2e3)与 [dev 459af97](https://github.com/yaoruofeng0914/Offline_RL/commit/459af970eb9ec1bcdcf6cf1332e18717d1d92eb3) 一致。18 个独立子进程退出码及日志均符合预期。学校端完整 CPU 回归 49/49 通过，无跳过。
- 2026-12-19 完成 TRAIN-004 验收。[学校端回执 0398f21](https://github.com/yaoruofeng0914/Offline_RL/commit/0398f2161648906520d225fbbf99226495b8b50f)与 [dev 723f53a](https://github.com/yaoruofeng0914/Offline_RL/commit/723f53a616308e41e239b71f70d6a139b5ff222e) 一致。UDT 和 RDT 的 12 个模拟场景退出码均符合预期，学校端完整 CPU 回归 55/55 通过，无跳过。
- 2026-12-19 完成 TRAIN-005 验收。[学校端回执 27fe002](https://github.com/yaoruofeng0914/Offline_RL/commit/27fe002cadb73e5f35701ca5ef6409deb39fa1c3)与 [dev 29a7b4e](https://github.com/yaoruofeng0914/Offline_RL/commit/29a7b4e651cb8fe281473314a1e2c52b5d893ae3) 一致。学校端专项 9/9、完整 CPU 回归 64/64，研究端独立复跑专项 9/9。九个算法均通过合成检查点与分数校验。
- 2026-12-19 完成 TRAIN-006 验收。[学校端回执 f3aab1c](https://github.com/yaoruofeng0914/Offline_RL/commit/f3aab1cab1c87995f6ad32f2f276ca64f1dee7be)与 [dev 23202d4](https://github.com/yaoruofeng0914/Offline_RL/commit/23202d48681172008cd10265258e116481dc2d28) 一致。学校端专项 6/6、完整 CPU 回归 70/70。研究端独立复核 486 项及 972 项预览和专项 6/6。未启动正式训练。
- 2026-12-19 完成 TRAIN-007 验收。[学校端回执 8d1133e](https://github.com/yaoruofeng0914/Offline_RL/commit/8d1133e684dfe863c97c7ade9bea0e0c4e52c2dc)与 [dev 44bd211](https://github.com/yaoruofeng0914/Offline_RL/commit/44bd21129fcb3c9d59e7ffcf071b4605f935c35d) 一致。学校端 CQL 专项 6/6、完整 CPU 回归 76/76，研究端独立复测专项 6/6。两种初始化均通过合成张量测试。
- 2026-12-19 完成 TRAIN-008 验收。[学校端回执 65d8e42](https://github.com/yaoruofeng0914/Offline_RL/commit/65d8e423a50fc350f9008f547b9fd9082d2feadb)与 [dev dd2f8a2](https://github.com/yaoruofeng0914/Offline_RL/commit/dd2f8a2eb58deb9acdd5452ca510e1dc20aaa049) 一致。九个算法通过 Hopper 随机观测污染单卡短测，严格回读 90 份编号检查点，保留 130 条调试分数。未启动正式训练。
- 2026-12-19 完成 TRAIN-009 验收。[学校端回执 b262cd6](https://github.com/yaoruofeng0914/Offline_RL/commit/b262cd6f9cf2bc7f6f8231de51a3db1b93fad8d2)与 [dev ec9b965](https://github.com/yaoruofeng0914/Offline_RL/commit/ec9b965bc227e6797d91542c977accd315d893b8) 一致。Hopper 对抗观测扰动生成一次，九个算法复用同一缓存，严格回读 90 份编号检查点，保留 130 条调试分数。未启动正式训练。
- 2026-12-19 完成 TRAIN-010 验收。[学校端回执 436dd66](https://github.com/yaoruofeng0914/Offline_RL/commit/436dd6687689e7656572bb9123bd9d15ca0813cf)与 [dev a10ae29](https://github.com/yaoruofeng0914/Offline_RL/commit/a10ae297f702d38ae7cc985d485288327adf95d2) 一致。Hopper 随机动作、对抗动作、随机奖励、对抗奖励共 36 项短测通过，严格回读 360 份编号检查点，保留 520 条调试分数。未启动正式训练。
- 2026-12-19 完成 TRAIN-011R 验收。[学校端回执 4cfcf80](https://github.com/yaoruofeng0914/Offline_RL/commit/4cfcf80875639ed43216470861c5c1d5cf6e9887)与 [dev 31292e8](https://github.com/yaoruofeng0914/Offline_RL/commit/31292e8eeb4dc8b57f2b5a2a83eb3d6966373806) 相符。RDT 两个文件已恢复至 TRAIN-010 版本，学校端 CPU 专项 8/8、完整回归 99/99。未启动正式训练。
- 2026-12-19 完成 TRAIN-012 验收。[学校端回执 5856111](https://github.com/yaoruofeng0914/Offline_RL/commit/58561115f98cedc9db1b9ee02f4187a9e86b65ac)与 [dev 7c38104](https://github.com/yaoruofeng0914/Offline_RL/commit/7c381049f803d6ba1edf22cd56fd1da35398967c) 相符。八环境 16 项真实数据短测通过，严格回读 160 份编号检查点，保留 240 条调试分数。未启动正式训练。
- 2026-12-19 完成 TRAIN-013 验收。[学校端回执 216f9d2](https://github.com/yaoruofeng0914/Offline_RL/commit/216f9d2521501dfa0eda0fa6aac7ba012f301a87)与 [dev 7c38104](https://github.com/yaoruofeng0914/Offline_RL/commit/7c381049f803d6ba1edf22cd56fd1da35398967c) 相符。双端 CPU 自检和五份预览均通过，九份输入与九份 IQL 权重已核查。按五对不同污染种子预估，文件系统还可剩余 313.55 GiB，个人配额未知。未启动正式训练。
- 2026-12-19 确认五组种子及当时的 3+2 分阶段计划（2026-12-20 已调整为 1+4）。[BENCH-001](https://github.com/yaoruofeng0914/Offline_RL/blob/2c75a63ae8c2609265f923a19ea4b4ebc0a1ef19/collab/TASKS.md) 已完成研究端清单预览，建议从 DT 的 Hopper 随机观测污染开始，待用户在学校端触发。尚未产生正式结果。
- 2026-12-19 确认增加 Clean 训练对照。[CLEAN-001 f011d4c](https://github.com/yaoruofeng0914/Offline_RL/commit/f011d4c73821239789696774d294171e680967ce) 已在独立分支完成研究端 CPU 调试。七条件计划见本页，原六条件历史记录保留。未新增学校端执行任务。
- 2026-12-20 确认八个 baseline 及后续新版 UDT 的六种训练污染统一沿用 RDT 官方代码。保留原版对抗初始化。当前 [BENCH-001](TASKS.md) 范围、代码版本与任务文件均未改变。
- 2026-12-20 用户将 [BENCH-001](TASKS.md) 缩为单种子试跑。沿用第一组 (0,1000)，原三组执行范围已撤回。若验收合格，直接计入正式计划，避免重复训练。
- 2026-12-20 完成 BENCH-001 验收。[学校端回执 df250b8](https://github.com/yaoruofeng0914/Offline_RL/commit/df250b8e20ce5207fb65f254b36b49ffb786e57a) 确认 DT 在 Hopper 10% 子集上完成 Random-Obs (0,1000) 的完整训练。全部编号及分数保留，计入正式计划。未下发下一项。
- 2026-12-20 [TRAIN-014 cfa3ac7](https://github.com/yaoruofeng0914/Offline_RL/commit/cfa3ac7cf9ba7b4535800d5a226ef50e73638781) 关闭训练期评估。保留编号模型，后续 PBC 逐一评分。未下发新任务。
- 2026-12-20 准备 [TRAIN-014-VERIFY](https://github.com/yaoruofeng0914/Offline_RL/blob/42be9aa33439f749889750245da8781c9baf1b4d/collab/TASKS.md)。只验证当前训练与模型保存流程，未触发学校端操作。
- 2026-12-20 [TRAIN-014-VERIFY](https://github.com/yaoruofeng0914/Offline_RL/blob/42be9aa33439f749889750245da8781c9baf1b4d/collab/TASKS.md) 已验收。[学校端回执 b996aa2](https://github.com/yaoruofeng0914/Offline_RL/commit/b996aa29536d2e9f6daa2685b572c0c1a60196eb)确认 8 个算法的 Clean 与 Random-Obs 均在关闭训练期评估时按编号保存模型。未更改正式进度或代码分支。
- 2026-12-20 发布 [BENCH-002](https://github.com/yaoruofeng0914/Offline_RL/blob/90bea13af396ce57752dc0cb99e50bd047292b7f/collab/TASKS.md)，使用 [bench-002 e39c2b2](https://github.com/yaoruofeng0914/Offline_RL/commit/e39c2b267ee8e3fa7af2fc0accb96eb3d71c6dc9)。研究端在 CPU 上通过新增测试 10/10、原有回归 23/23。
- 2026-12-20 用户调整正式训练顺序。八个 baseline 先统一跑第 1 组，全部验收通过后再跑后四组。已核对新清单，BENCH-001 计入首组并跳过。BENCH-002 仍为独立测速任务。
- 2026-12-20 [BENCH-002](https://github.com/yaoruofeng0914/Offline_RL/blob/74193c5d85a68eca8cb9feeab768a0a7fa8c1703/collab/TASKS.md) 已验收。[学校端回执 454d39e](https://github.com/yaoruofeng0914/Offline_RL/commit/454d39e3f3fbcb09d1584fb04ba66948ba33aadc)确认计时 180,000 次更新，360 份编号模型核验通过，训练期分数 0 条。双并行相对串行的总加速比为 1.285 倍，稳态吞吐量为 1.230 倍。结论限于本次短测，未下发新任务。
- 2026-12-20 用户确认八个 baseline 统一双并行。[TRAIN-015 f943ad5](https://github.com/yaoruofeng0914/Offline_RL/commit/f943ad5cb9dea9d7e2763dbbd45f6dfcc6eda7f3) 已完成研究端 CPU 测试，发布 [TRAIN-015-VERIFY](https://github.com/yaoruofeng0914/Offline_RL/blob/4516cd6159bf854c64ce56346de7d94ac9e2b749/collab/TASKS.md) 限步复核任务。未启动正式作业。
- 2026-12-20 [TRAIN-015-VERIFY](https://github.com/yaoruofeng0914/Offline_RL/blob/4516cd6159bf854c64ce56346de7d94ac9e2b749/collab/TASKS.md) 已验收。[学校端回执 4570a9d](https://github.com/yaoruofeng0914/Offline_RL/commit/4570a9d73dc20abbe52633e5c14ff81aacccf7e0)记录 16/16 项成功，160 份模型通过摘要校验和严格回读。研究端复跑 36 项 CPU 测试并核对两阶段预览，均通过。采样范围见[验收记录](LOG.md)。
- 2026-12-20 [TRAIN-016 fa87878](https://github.com/yaoruofeng0914/Offline_RL/commit/fa87878be0379b1818f5d752f8cd6074c9cd88d8) 已在独立分支 `train-016` 完成研究端检查。[TRAIN-016-START](TASKS.md) 可在用户明确触发后启动首组剩余作业。两进程共享单卡，训练期评估关闭。未合并代码，未启动训练。
