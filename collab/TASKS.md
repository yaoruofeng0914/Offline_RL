# 当前任务

## EVAL-002 · 第二版 · 十个检查点分数留存与单轮回归测试

**状态** `READY`。本版涵盖[第一版任务](https://github.com/yaoruofeng0914/Offline_RL/blob/91d097b9baa144e6cd7b7fcdad0259c738a5c678/collab/TASKS.md)的全部复测要求。第一版尚未收到学校端回执，执行本版即可。请按 [AGENTS.md](AGENTS.md) 用 GitHub 连接器读取 `codex-sync` 同一提交的四份文档，记录协作提交和本版任务文件对象 ID。核对 [PROJECT.md](PROJECT.md) 和 [LOG.md](LOG.md)。已有同版本回执或状态不符时停止。

只同步 [dev 提交 5c3ff72](https://github.com/yaoruofeng0914/Offline_RL/commit/5c3ff727e61e392b0d803857dae804a70d271596) 并做 CPU 小测试。不得运行训练、实际检查点评估或后台任务。[评估与文件说明](https://github.com/yaoruofeng0914/Offline_RL/blob/5c3ff727e61e392b0d803857dae804a70d271596/docs/fixed_eval.md)中的评估命令用于后续实验，本项不运行这些命令。

### 1. 同步学校端独立工作区

| 核对项 | 期望值 |
| --- | --- |
| 仓库与分支 | `yaoruofeng0914/Offline_RL` 的 `dev` |
| 上次验收的代码 | `bc3d728e26d60bce7c65ec91f8b68dfe9a6742db` |
| 第一版代码，本版父提交 | `6da4ce42e2d3056368009a2d602d462e2427b85b` |
| 本版目标提交 | `5c3ff727e61e392b0d803857dae804a70d271596` |
| 目标树 | `e43a232c517d1356870e5f57dea647eb2e523e84` |
| `algos/BC.py` | `c487a9c6f3f8a1af9691d5085a5109af78cb6b75` |
| `algos/CQL.py` | `a2749de0ef9ebcbb3e34dcbb1e8f6957bdd9e77f` |
| `algos/DT.py` | `b4886eb789574885d34f85e6007e64ddcc3843ec` |
| `algos/DeFog.py` | `54950cb2098388feae1b1cc8683232a3a91426cb` |
| `algos/RBC.py` | `f2808438cb61b923e8ecda589c20b5046d961799` |
| `algos/RDT.py` | `b95b823bd1fdc1455df3533805a5d350846fec3c` |
| `algos/RIQL.py` | `189f6411afed980305d599257971aface6f3b624` |
| `algos/UDT.py` | `979a629f1dd801e0f89553360f88641b275e6aa5` |
| `algos/UWMSG.py` | `6b2837268c34e9710edd9c0373f87c04f82f3250` |
| `docs/fixed_eval.md` | `bef8fbac17182326e21e9fba0cee86009de2dabd` |
| `tests/test_fixed_eval.py` | `72577e7d2ad0e52fa53872ee6d1ed5d7a82dd18a` |
| `tests/test_score_history.py` | `9413823e43e1768d12a08073eee45618812f30a8` |
| `train_UDT.sh` | `42d559f5e7ae152f8e15bafa686422d9dab429a2` |
| `utils/dt_functions.py` | `c87c74d4591c8fec82c40b43151c222d0b113516` |
| `utils/dt_functions_UDT.py` | `4349cdcbfcf86d3b1b742585b5fb581830559692` |
| `utils/fixed_eval.py` | `e3ba1493da2bb38544bf7d89d11190facd33ca60` |
| `utils/functions.py` | `abc1ed57517469acf9853553afc52f8e9de32251` |
| `utils/score_history.py` | `639b2fa7a7c7cc3efd489983dca9cc997d5b0d4c` |

- 只读记录原工程的 HEAD、工作区和索引状态。只在已有的 `Offline_RL-dev` 独立开发工作区执行，确认仓库、远端、分支正确且工作区和索引干净。通过连接器核对目标提交、父提交、树和表中 18 个文件的对象 ID。
- 本地在目标版本时直接复测。在 `bc3d728` 时核对两次提交，第一版 12 个变更文件见[第一版任务](https://github.com/yaoruofeng0914/Offline_RL/blob/91d097b9baa144e6cd7b7fcdad0259c738a5c678/collab/TASKS.md)，本版变更 17 个文件，累计 18 个文件。本版保留第一版的 `tests/test_fixed_eval.py`。若已在 `6da4ce4`，只需快进本次变更。其他状态保留现场并报告。
- 缺少本地对象时可运行 `GIT_TERMINAL_PROMPT=0 git fetch --no-tags --no-recurse-submodules origin refs/heads/dev`。如遇网络限制，可按正常流程申请单次授权。核对本地提交关系、树和文件后用 `git -c submodule.recurse=false merge --ff-only 5c3ff727e61e392b0d803857dae804a70d271596` 快进。禁止修改代码、重置、强推、安装依赖、切换原工程或向代码分支提交。

### 2. 运行 CPU 测试

在独立工作区根目录和已有 `offline_rl` 环境中运行以下检查。环境变量仅在本次测试子进程生效。

```bash
bash -n train_UDT.sh
(
  export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python -B -m unittest discover -s tests -p 'test_score_history.py' -v
  python -B -m unittest discover -s tests -p 'test_fixed_eval.py' -v
  python -B -m unittest discover -s tests -p 'test_baseline_eval.py' -v
  python -B -m unittest discover -s tests -p 'test_eval_attack.py' -v
  python -B -m unittest discover -s tests -p 'test_udt_config.py' -v
)
```

| 组别 | 预期 | 核对内容 |
| --- | --- | --- |
| 十轮留存 | 7/7 | 九个算法全部预期组合、训练与测试扰动分离、观测与动作、模拟中断、缺失检查点和参数冲突、训练汇总及记录前后分数一致 |
| 单轮评估 | 8/8 | 27 个组合、CQL 加载兼容、固定目标、默认评估种子、输入校验、严格加载和输出隔离 |
| EVAL-001B | 7/7 | 六个基线的 72 个组合和边界测试 |
| EVAL-001 | 5/5 | DT、RDT、UDT 评估开关 |
| CONFIG-001 | 4/4 | 四种配置的 216 条预览命令和路径检查 |

- 测试在临时目录创建微型随机初始化模型和测试用检查点。合成环境只走单步。禁止读取真实数据集、已有策略或攻击器权重，禁止使用 GPU。测试完成后不保留临时产物。
- 十轮主测试对每个算法加载十份指定策略各一次。BC、RBC、CQL、RIQL、UWMSG 各 40 行，DT、RDT、UDT、DeFog 每个目标单列一行，各 80 行，共 520 行。期望每个轮次、目标回报和条件恰好出现一次。原始归一化分数为 50，干净、随机、对抗、漂移条件下的合成奖励记录依次为 1、1.5、−2、0.85。中断后保留完成的行，不应有完成标记。
- 单轮测试仅取第 20 轮，干扰文件不能被读取。校验相同评估种子及所选检查点摘要。所有测试数值均为调试输入或预期，不是正式基准分数。
- 预期 Bash 语法通过，五组共 31/31 通过，无跳过。逐组确认退出状态。零测试、跳过、导入错误或断言失败时保留现场并报告，不自行扩展修改。复测后再次确认 dev 版本、树、索引和工作区，核对原工程状态未变。

### 3. 反馈并停止

再次核对协作分支与本版任务文件对象 ID。仅在 `codex-sync` 通过连接器一次更新 [PROJECT.md](PROJECT.md) 和 [LOG.md](LOG.md)。记录 UTC 时间、EVAL-002 第二版、读取提交、任务文件对象 ID、实际同步方式、起止提交和目标树、文件核对结论、Python 与 PyTorch 版本、语法检查、每组通过与跳过数、工作区保护结果及未验证项。通过记 `REPORTED`，遇阻记 `BLOCKED`。只回传脱敏摘要，不上传数据、模型、原始日志或完整分数表。回读确认后停止。
