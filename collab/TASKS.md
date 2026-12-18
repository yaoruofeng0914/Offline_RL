# 当前任务

## CONFIG-001 · 同步 UDT 启动配置并做 CPU 小测试

**状态** `READY`。研究端已完成[dev 提交 4aa9325](https://github.com/yaoruofeng0914/Offline_RL/commit/4aa93250afa505f4283ef173244eead8edd363df)。按 [AGENTS.md](AGENTS.md) 读取同一提交的四份文档，记录任务文件对象 ID。核对 [PROJECT.md](PROJECT.md) 和 [LOG.md](LOG.md) 并查重。已有同版本回执或状态不匹配则停止。

### 1. 同步独立工作区

| 核对项 | 期望值 |
| --- | --- |
| 仓库与分支 | `yaoruofeng0914/Offline_RL` 的 `dev` |
| 基线父提交 | `a09b14119f6735852a6a3605031d10f3e65227ba` |
| 目标提交 | `4aa93250afa505f4283ef173244eead8edd363df` |
| 目标树 | `d53fea16d4aee9661a7a03c4b93813e942b92000` |
| `tests/test_udt_config.py` | `fded9c3a5673aa62e4344edfc2b95362334d494d` |
| `train_UDT.sh` | `27565d604762b594e2a629818bc3e8671c643812` |

- 只在学校端已有的 `Offline_RL-dev` 独立工作区执行。先核对原工程状态、开发工作区归属、分支、工作区与索引干净。通过连接器确认 dev 的目标、父提交和两份变更文件与表中一致。若本地已在目标版本就直接复测，若为表中父提交则只允许快进。其他状态保留现场并回报。
- 若缺少目标对象，可在独立工作区执行 `GIT_TERMINAL_PROMPT=0 git fetch --no-tags --no-recurse-submodules origin refs/heads/dev`。如遇默认环境网络限制，可按正常流程申请单次授权。核对提交、父提交、树及文件后执行 `git -c submodule.recurse=false merge --ff-only 4aa93250afa505f4283ef173244eead8edd363df`。不要切换原工程、重置、强推或自行创建替代提交。
- 本项只同步并复测。不要改代码、安装依赖、使用 GPU、加载数据或权重、运行实际训练或正式评估。不要直接运行不带 `--dry-run` 的启动脚本。

### 2. 小范围调试

在独立工作区根目录和已有 `offline_rl` 环境里运行以下检查。第一条只检查 Bash 语法，后两条执行指定的 CPU 测试。

```bash
bash -n train_UDT.sh
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python -B -m unittest discover -s tests -p 'test_udt_config.py' -v
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python -B -m unittest discover -s tests -p 'test_eval_attack.py' -v
```

| `--variant` | `use_gating` | `use_uncertainty_weighting` |
| --- | --- | --- |
| `full`（默认） | True | True |
| `wo_gating` | False | True |
| `wo_weighting` | True | False |
| `wo_both` | False | False |

- 预期语法通过，CONFIG-001 的 4 个测试方法及 EVAL-001 的 5 个测试方法全部通过，无跳过。出现导入错误或零测试计为受阻。
- 配置测试通过 `--dry-run` 检查每种配置 54 条命令，共 216 条。四种均保留 UDT 架构与 NSAOP 评估，只有门控、加权和输出路径随配置变化。无效参数应报错。预览不启动训练、不创建结果目录。
- 测试各取一条命令经 Pyrallis 和 TrainConfig 解析，调用原日志器在临时目录核对 `params.json` 与检查点的目标目录，不保存模型。正式运行时每个批次独立存放于 `results/udt_runs/<配置>/batch.<随机标识>/`，预览只展示占位路径 `preview`。
- 复测后核对目标版本、开发工作区与索引干净，原工程的 HEAD、工作区状态和索引未变。发生问题只报告原因，不扩展修改范围。

### 3. 反馈后停止

只在 `codex-sync` 同一次提交更新 [PROJECT.md](PROJECT.md) 和 [LOG.md](LOG.md)。记录 UTC 时间、任务编号、协作读取提交、任务文件对象 ID、实际同步方式、代码 HEAD 与树、环境、语法与两组测试通过数、是否跳过、工作区保护结果和未验证项。通过记 `REPORTED`，遇阻记 `BLOCKED`。只提交脱敏摘要，回读确认后停止，不启动下一项。
