# 当前任务

## EVAL-001B · 六个基线的评估开关与回报记录

**状态** `READY`。学校端只同步 [dev 提交 bc3d728](https://github.com/yaoruofeng0914/Offline_RL/commit/bc3d728e26d60bce7c65ec91f8b68dfe9a6742db) 并做 CPU 小测试。按 [AGENTS.md](AGENTS.md) 用 GitHub 连接器读取 `codex-sync` 同一提交的四份文档，记录读取提交及本任务文件的对象 ID。核对 [PROJECT.md](PROJECT.md) 和 [LOG.md](LOG.md)。同版本已有回执或状态不符时停止，避免重复执行。

### 1. 同步独立工作区

| 核对项 | 期望值 |
| --- | --- |
| 仓库与分支 | `yaoruofeng0914/Offline_RL` 的 `dev` |
| 父提交 | `4aa93250afa505f4283ef173244eead8edd363df` |
| 目标提交 | `bc3d728e26d60bce7c65ec91f8b68dfe9a6742db` |
| 目标树 | `9ce2232cdfe8502e923effe5b8aa97f743ac5ad4` |
| `algos/BC.py` | `a3e6a2aea5e3ca435749f4c52331b6672e6ffdea` |
| `algos/RBC.py` | `01293ce7688cea5de25101f4261ae609f8410338` |
| `algos/CQL.py` | `33c0367040ed71b20d3972ed5a403a0a26fe7d71` |
| `algos/RIQL.py` | `da76796c011fa42503050e9ca200c9a8877fc8fd` |
| `algos/UWMSG.py` | `b4ed45ed953b40f00a135c6a304578df98da6955` |
| `algos/DeFog.py` | `3c07cc02b8ca37f60c7570cd9725282dae1d6bd7` |
| `utils/functions.py` | `59b06eae84c4b8ee38641512208c22a3921eb2f4` |
| `tests/test_baseline_eval.py` | `1335cdc5d240febd5606e410493626999d8258ee` |

- 只在已有的 `Offline_RL-dev` 独立开发工作区操作。先只读记录原工程的 HEAD、工作区及索引状态，确认开发工作区的仓库、远端和分支正确，工作区和索引干净。通过连接器确认远端 dev、父提交、树和变更清单，仅允许上表八个文件，逐项核对文件对象 ID。
- 本地已在目标提交时直接复测。在表中父提交时只允许快进。若缺少对象，可在独立工作区执行 `GIT_TERMINAL_PROMPT=0 git fetch --no-tags --no-recurse-submodules origin refs/heads/dev`，网络受限时可按正常流程申请单次授权。核对本地目标对象、父提交、树和八个文件后执行 `git -c submodule.recurse=false merge --ff-only bc3d728e26d60bce7c65ec91f8b68dfe9a6742db`。其他情况保留现场并报告。
- 禁止修改源码、提交到代码分支、重置工作区、安装依赖、使用 GPU、加载真实数据或权重、启动训练及正式评估。不要操作原工程的文件。

### 2. 小范围调试

在独立工作区根目录和已有的 `offline_rl` 环境执行三组测试。

```bash
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python -B -m unittest discover -s tests -p 'test_baseline_eval.py' -v
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python -B -m unittest discover -s tests -p 'test_eval_attack.py' -v
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python -B -m unittest discover -s tests -p 'test_udt_config.py' -v
```

| 测试 | 预期 | 核对内容 |
| --- | --- | --- |
| EVAL-001B | 7/7 | 4 个测试方法覆盖 6 个算法 × 3 个受扰分量 × 4 种条件，共 72 个单步组合。其余 3 个方法核对旧字段、关闭时忽略传入的攻击器，以及漂移随回合重置并与普通攻击互斥 |
| EVAL-001 | 5/5 | DT、RDT、UDT 的评估开关回归测试 |
| CONFIG-001 | 4/4 | 四种 UDT 配置共 216 条命令预览，以及参数解析和临时输出路径检查 |

- 新测试使用合成环境和模拟策略，调用 BC、RBC、CQL、RIQL、UWMSG、DeFog 的独立测试入口。临时目录的空文件仅用于模拟检查点文件名，不含模型。配置测试只预览命令。
- 观测和动作初值均为 0.25，环境回报为 1。关闭攻击时，无论是否选择 NSAOP，三者均保持原值。开启攻击时仅选中分量改变。固定首步漂移条件下，观测或动作变为 0.40，奖励受扰时变为 0.85。固定普通扰动下相应值为 0.75 或 1.50。原始回报始终为 1，原始归一化分数为 50。DeFog 的单维动作保留向量形状。
- 共 16 个测试方法，均应通过且无跳过。缺少依赖、零测试、跳过或断言失败均报告具体原因。复测后核对独立工作区 HEAD、树、工作区和索引，确认原工程 HEAD、状态和索引未变。

### 3. 回传后停止

再次核对协作分支和任务文件对象 ID。只使用 GitHub 连接器在 `codex-sync` 的一次提交中更新 [PROJECT.md](PROJECT.md) 和 [LOG.md](LOG.md)，保留其余文件。记录 UTC 时间、任务号、读取提交、任务文件对象 ID、实际同步方式、代码 HEAD 与树、八个文件核对结论、环境、三组测试通过数与跳过数、工作区保护结果及未验证项。通过记 `REPORTED`，受阻记 `BLOCKED`。只记录脱敏摘要，禁止上传数据、模型、缓存及原始日志。回读远端验证后停止，不启动下一项。
