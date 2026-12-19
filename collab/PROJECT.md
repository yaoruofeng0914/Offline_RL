# Offline_RL 项目目标与进展

新对话先读本页，再核对同一提交中的 [当前任务](TASKS.md) 和 [反馈日志](LOG.md) 最后一条对应记录。协作分支是 [codex-sync](https://github.com/yaoruofeng0914/Offline_RL/tree/codex-sync/collab)。[main](https://github.com/yaoruofeng0914/Offline_RL/tree/main) 保存项目代码。

## 研究目标

比较 UDT、RDT、DT 等离线强化学习方法在观测、动作和奖励受扰时的表现。保留原有实验结果，并让每次新实验都能追溯到代码提交、任务配置、随机种子和评估方式。

用户已确定后续要重新训练全部 baseline，重跑完整 benchmark。历史日志、权重和结果单独保留，可用于排查与对照。新基准汇总只使用对应新训练批次的结果。

计分约定（2026-12-19）为保留每次训练对应的全部十个检查点分数。训练期间按实际评估条件逐轮记录。训练后单独评估 Clean、Random、Adversarial、Drift，按目标回报分别保存原始与受扰回报、归一化分数及逐回合明细。最终采用哪个分数由用户后续决定。

## 当前状态

| 项目 | 进展 |
| --- | --- |
| 当前阶段 | DATA-003 污染种子与缓存一致性已验收。研究端和学校端 CPU 测试均为 45/45 通过。当前无待执行任务 |
| 最近任务 | [DATA-003 · 污染种子与缓存一致性](TASKS.md) |
| 当前状态 | `VERIFIED` |
| 最近完成 | [dev 提交 5124abe](https://github.com/yaoruofeng0914/Offline_RL/commit/5124abe7e3ee2be484b87bfad0d502dbe1cac4ad) 将新缓存放在 `log_attack_data/v2/`。同环境、同数据、同污染条件下九个算法复用相同受扰位置和数值。污染种子默认保持 0，独立于训练和评估种子。详见[种子与缓存说明](https://github.com/yaoruofeng0914/Offline_RL/blob/5124abe7e3ee2be484b87bfad0d502dbe1cac4ad/docs/fixed_eval.md) |
| 已验证的协作方式 | 双方按需通过 GitHub 连接器读取指定提交、写入协作分支并回读。实验端 Codex 已恢复终端命令执行能力 |
| 终端 Git | 学校端在 EVAL-001 中获准后通过终端 Git 抓取 dev 并快进独立工作区。协作文档通过 GitHub 连接器同步 |
| 代码基线 | 固定使用 GitHub 原版 `a946e0029de2aa1ec1947f760b8ab2a78afad974`。main 保留原版，dev 用于逐项开发，codex-sync 只同步协作记录 |
| 原有工作区 | 保留原有训练脚本改动、108 个已修改日志及 54 个未跟踪日志。新开发工作区从提交直接检出，不引入原工作区的本地改动或先前试验补丁 |
| 本地存储 | 候选检查点 43,371 个，约 167.02 GB。所统计文件按长度合计约 173.4 GB，未去重。磁盘可用约 545 GB |
| 实验资源 | 指定一台 Ubuntu 主机，一张 RTX 3090（24 GiB）。`offline_rl` 环境为 Python 3.8.20、PyTorch 2.4.1+cu124。原生 SSH 与获批的 Codex 命令均通过基础 CUDA 运算检查 |
| GPU 执行方式 | GPU-001 和 GPU-002 中默认环境看不到 NVIDIA 设备。GPU-003 经单次命令审批后，三个受检节点均可见，PyTorch 识别到一张 RTX 3090。后续需要 GPU 的命令按实际权限单独审批 |
| 验证范围 | DATA-002 已核对九个环境的干净输入。DATA-003 学校端复测 972 组合成配置，生成 108 份临时缓存，命中 864 次。固定污染种子，更换算法、训练种子或评估种子后污染位置和数值一致。污染种子从 0 换为 1 时，54/54 个条件的位置均按预期改变。研究端另用默认对抗优化步数对照修改前的 12 组合成结果，索引和数组均一致 |
| 存储约定 | 数据集、权重、缓存、原始日志、完整实验输出及其他大文件只保存在实验机。GitHub 仅同步获准的代码、小型配置、文档和脱敏摘要，详见[提交前检查](AGENTS.md) |
| 下一步 | 建议先做训练前只读核查，确认九个算法的实际训练配置、种子传递、十个检查点的保存路径和磁盘预算，重点检查 DT 训练期普通攻击器传递与 CQL 非正交初始化。尚未下发 |
| 当前边界 | DATA-003 只测合成数据与临时模型，未验证真实数据、已有 IQL 权重或 GPU 上的污染结果。未读写 54 份历史污染缓存，未启动正式训练或评估。正式种子组合与主表计分方式待定，保留十个检查点的所有分数 |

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
