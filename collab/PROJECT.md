# Offline_RL 项目目标与进展

新对话先读本页，再核对同一提交中的 [当前任务](TASKS.md) 和 [反馈日志](LOG.md) 最后一条对应记录。协作分支是 [codex-sync](https://github.com/yaoruofeng0914/Offline_RL/tree/codex-sync/collab)。[main](https://github.com/yaoruofeng0914/Offline_RL/tree/main) 保存项目代码。

## 研究目标

比较 UDT、RDT、DT 等离线强化学习方法在观测、动作和奖励受扰时的表现。保留原有实验结果，并让每次新实验都能追溯到代码提交、任务配置、随机种子和评估方式。

## 当前状态

| 项目 | 进展 |
| --- | --- |
| 当前阶段 | 主机基础 CUDA 检查通过，Codex 经单次审批后通过最小 CUDA 运算检查 |
| 最近任务 | [GPU-003](TASKS.md) |
| 当前状态 | `VERIFIED`（单次审批下的 GPU 计算已通过） |
| 最近完成 | 已核验 [GPU-003 实验端回执 a796e10](https://github.com/yaoruofeng0914/Offline_RL/commit/a796e10a290b2d448673a8bacbc6fabb3412c087)。PyTorch 在主机环境的 `cuda:0` 上将 [1, 2] 求和得到 3 |
| 已验证的协作方式 | 双方按需通过 GitHub 连接器读取指定提交、写入协作分支并回读。实验端 Codex 已恢复终端命令执行能力 |
| 终端 Git | 实验端本次未能通过终端直接连接 GitHub，未完成协作副本克隆。不能据此认定原工程可直接拉取或推送代码 |
| 代码基线 | [a946e00](https://github.com/yaoruofeng0914/Offline_RL/commit/a946e0029de2aa1ec1947f760b8ab2a78afad974) 为本次验收时的远端 main。实验端本地工程版本待核实 |
| 实验资源 | 指定一台 Ubuntu 主机，一张 RTX 3090（24 GiB）。`offline_rl` 环境为 Python 3.8.20、PyTorch 2.4.1+cu124。原生 SSH 与获批的 Codex 命令均通过基础 CUDA 运算检查 |
| GPU 执行方式 | GPU-001 和 GPU-002 中默认环境看不到 NVIDIA 设备。GPU-003 经单次命令审批后，三个受检节点均可见，PyTorch 识别到一张 RTX 3090。后续需要 GPU 的命令按实际权限单独审批 |
| 验证范围 | 这次审批仅覆盖一次求和检查。未授权长期访问，未验证训练、评估或数据管线 |
| 下一步 | 建议只读核对实验机项目目录、分支、提交、未提交改动、D4RL 与 MuJoCo 依赖及本地数据。当前没有待执行任务 |
| 当前边界 | 保留原工程和已有实验结果，尚未修改实验代码或启动训练、评估 |

## 协作方式

- 研究端通过 GitHub 写入任务、验收条件和决策。实验端 Codex 从 GitHub 读取当前任务，执行后写入日志，更新本页。用户在两端发起同步。
- 每次只处理一个任务。实验端在同一提交里更新本页和日志。研究端核对回执后再标记 `VERIFIED`，或记录需要补充的检查。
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
