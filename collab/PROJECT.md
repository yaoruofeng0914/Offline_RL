# Offline_RL 项目目标与进展

新对话先读本页，再核对同一提交中的 [当前任务](TASKS.md) 和 [反馈日志](LOG.md) 最后一条对应记录。协作分支是 [codex-sync](https://github.com/yaoruofeng0914/Offline_RL/tree/codex-sync/collab)。[main](https://github.com/yaoruofeng0914/Offline_RL/tree/main) 保存项目代码。

## 研究目标

比较 UDT、RDT、DT 等离线强化学习方法在观测、动作和奖励受扰时的表现。保留原有实验结果，并让每次新实验都能追溯到代码提交、任务配置、随机种子和评估方式。

## 当前状态

| 项目 | 进展 |
| --- | --- |
| 当前阶段 | 已验收 Codex 端 GPU 诊断，等待 SSH 原生终端对照 |
| 最近任务 | [GPU-001](TASKS.md) |
| 当前状态 | `VERIFIED`（诊断记录通过核验，CUDA 计算尚未通过） |
| 最近完成 | 已核对[实验端回执 55a6706](https://github.com/yaoruofeng0914/Offline_RL/commit/55a67063f527ca8162d7b44081b9f4f5a2ea9020)。任务版本匹配，回执只涉及进度与日志 |
| 已验证的协作方式 | 双方按需通过 GitHub 连接器读取指定提交、写入协作分支并回读。实验端 Codex 已恢复终端命令执行能力 |
| 终端 Git | 实验端本次未能通过终端直接连接 GitHub，未完成协作副本克隆。不能据此认定原工程可直接拉取或推送代码 |
| 代码基线 | [a946e00](https://github.com/yaoruofeng0914/Offline_RL/commit/a946e0029de2aa1ec1947f760b8ab2a78afad974) 为本次验收时的远端 main。实验端本地工程版本待核实 |
| 实验资源 | 仅使用指定 Ubuntu 主机。原生 SSH 终端可查询一张 RTX 3090（24 GiB），此处尚未核实 PyTorch 的 GPU 计算 |
| Codex 诊断 | `offline_rl` 为 Python 3.8.20、PyTorch 2.4.1+cu124。三个受检 NVIDIA 设备节点均不可见，CUDA 可用性为 False，可见设备数为 0，未运行张量求和 |
| 下一步 | 在原生 SSH 终端以同一个 `offline_rl` 环境执行[对照检查](LOG.md)。若成功，优先核对 Codex 执行环境对设备的访问范围。若失败，保留错误摘要排查主机端 Python 环境 |
| 当前边界 | 不自动重跑 GPU-001，不改工程、依赖、驱动和系统设置，不启动训练或评估 |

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
