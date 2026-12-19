# 当前任务

## TRAIN-007 · CQL 关闭正交初始化时的输出层修复

**状态** `READY`。研究端已提交 [dev 44bd211](https://github.com/yaoruofeng0914/Offline_RL/commit/44bd21129fcb3c9d59e7ffcf071b4605f935c35d)。学校端只同步独立开发区并做 CPU 复测。不得启动正式训练、真实数据验证、单独评估或 GPU 作业。

### 同步前后核对

1. 依照 [AGENTS.md](AGENTS.md)，通过 GitHub 连接器读取 `yaoruofeng0914/Offline_RL` 的 `codex-sync` 最新同一提交下四份协作文档，记录提交号和 TASKS.md 文件对象。按编号和文件对象查重。若已有同版回执、任务被替换或状态冲突，停止并报告。
2. 确认远端 dev 为下列目标，main 保持[原版](https://github.com/yaoruofeng0914/Offline_RL/commit/a946e0029de2aa1ec1947f760b8ab2a78afad974)。仅使用已有独立 dev 开发区，核对 origin、分支、HEAD、索引与工作区，包含未跟踪文件。不操作原工程。
3. 本地 dev 在父提交且工作区干净时，执行 `git fetch --no-tags origin dev`。如需联网审批，只为本次抓取申请。核对 FETCH_HEAD、唯一父提交、目标树、差异与下列文件对象，确认后执行 `git merge --ff-only FETCH_HEAD`。若本地已在目标且无回执，核对后直接复测。遇到版本不符、工作区改动、分叉或受阻，保留现场并报告。禁止覆盖、切换分支、改代码或推送开发代码。

| 核对项 | 预期 |
| --- | --- |
| 唯一父提交 | `23202d48681172008cd10265258e116481dc2d28` |
| dev 目标提交 | `44bd21129fcb3c9d59e7ffcf071b4605f935c35d` |
| 目标树 | `90379fc5f4e3b401f99fab05b48e925e86db8448` |
| 修改 algos/CQL.py | `da51ae8fbb232b35e91528789b3f96fc8d65c26a` |
| 新增 tests/test_cql_initialization.py | `390e232a596e005c00181e53c3b7efe1d770abe1` |

同步后 `git diff --check HEAD^ HEAD` 应通过。仅上述两个普通文本文件有变。CQL.py 仅改两行，在关闭正交初始化时通过 `base_network.net[-1]` 和 `network.net[-1]` 取得输出层。默认开启的分支、训练超参数、共享 MLP 和其他算法未变。

### CPU 小范围调试

在学校端 `offline_rl` 环境、独立开发区根目录运行下列命令。变量仅对本轮测试生效。记录版本及两组退出码、通过、失败、错误与跳过数。

```bash
export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s tests -p 'test_cql_initialization.py' -v
python -B -m unittest discover -s tests -p 'test_*.py' -v
```

- [专项测试](https://github.com/yaoruofeng0914/Offline_RL/blob/44bd21129fcb3c9d59e7ffcf071b4605f935c35d/tests/test_cql_initialization.py)预期 6/6，完整 CPU 回归含专项预期 76/76。均退出 0，无跳过。
- 专项使用合成张量、观测维度 3、动作维度 2、隐藏宽度 16。关闭正交初始化时，策略和 Q 网络只对输出层权重应用增益为 0.01 的 Xavier 均匀初始化，隐藏层与偏置沿用构造值。默认正交初始化的逐层参数与随机状态应符合原实现。两种开关均能通过参数解析、单动作及多动作前向、双 Q 最小值核对、有限梯度及跨初始化方式严格加载。
- 专项无优化器更新，完整回归沿用仓库原有合成 CPU 微型用例。不得另跑训练命令、使用真实样本、已有策略、旧缓存或 GPU。不得自行安装或修改依赖、改代码、跳过测试。失败时仅记录脱敏原因和失败用例。

### 回执

复核 dev 的提交、树、索引及工作区，确认未动原工程。再核对协作分支和任务文件对象。通过 GitHub 连接器仅更新 `codex-sync` 上 [PROJECT.md](PROJECT.md) 的当前状态并在 [LOG.md](LOG.md) 追加一条 TRAIN-007 回执。符合预期用 `REPORTED`，失败或受阻用 `BLOCKED`。记录任务版本、同步前后代码提交、环境、检查项、实际结果和未验证项。禁止上传数据、模型、本地路径、凭据、机器标识或原始日志。回读确认只改上述两份文档，TASKS.md 和 AGENTS.md 未变，然后停止，等待研究端验收。

[上次验收](https://github.com/yaoruofeng0914/Offline_RL/blob/f70878a54e2c7321f8730dcc9178a0301f0b6246/collab/TASKS.md)
