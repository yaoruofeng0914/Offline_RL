# Offline_RL 项目目标与进展

新对话先读本页，再核对同一提交中的 [当前任务](TASKS.md) 和 [反馈日志](LOG.md) 最后一条对应记录。协作分支是 [codex-sync](https://github.com/yaoruofeng0914/Offline_RL/tree/codex-sync/collab)。[main](https://github.com/yaoruofeng0914/Offline_RL/tree/main) 保存项目代码。

## 研究目标

比较 UDT、RDT、DT 等离线强化学习方法在观测、动作和奖励受扰时的表现。保留原有实验结果，并让每次新实验都能追溯到代码提交、任务配置、随机种子和评估方式。

## 当前状态

| 项目 | 进展 |
| --- | --- |
| 当前阶段 | 原生 SSH 已通过 GPU 运算检查，Codex 默认环境检测失败，主机环境对照未能验证 |
| 当前任务 | [GPU-002](TASKS.md) |
| 当前状态 | `REPORTED` |
| 最近完成 | 原生 SSH 激活 `offline_rl` 后，PyTorch 识别到 RTX 3090，张量在 `cuda:0` 上求和得到 3。与[GPU-001 回执](https://github.com/yaoruofeng0914/Offline_RL/commit/55a67063f527ca8162d7b44081b9f4f5a2ea9020)的结果存在差异。GPU-002 已完成默认环境检查，单次审批不可用 |
| 已验证的协作方式 | 双方按需通过 GitHub 连接器读取指定提交、写入协作分支并回读。实验端 Codex 已恢复终端命令执行能力 |
| 终端 Git | 实验端本次未能通过终端直接连接 GitHub，未完成协作副本克隆。不能据此认定原工程可直接拉取或推送代码 |
| 代码基线 | [a946e00](https://github.com/yaoruofeng0914/Offline_RL/commit/a946e0029de2aa1ec1947f760b8ab2a78afad974) 为本次验收时的远端 main。实验端本地工程版本待核实 |
| 实验资源 | 一台 Ubuntu 主机，一张 RTX 3090（24 GiB）。SSH 端已验证基础 CUDA 运算，尚未验证训练 |
| Codex 诊断 | GPU-001 中 `offline_rl` 为 Python 3.8.20、PyTorch 2.4.1+cu124。三个受检 NVIDIA 设备节点不可见，PyTorch 可见设备数为 0。GPU-002 在默认环境复现该结果，未执行 CUDA 求和 |
| 下一步 | 研究端核对回执。若需从 Codex 验证主机环境，请先确认是否有支持单次审批的合规会话 |
| 当前边界 | 仅检查设备与最小张量运算，不改工程、依赖、权限配置或驱动，不启动训练或评估 |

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
