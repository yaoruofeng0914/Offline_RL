# 当前任务

## EVAL-002 · 固定检查点与配对评估

**状态** `READY`。本次只同步 [dev 提交 6da4ce4](https://github.com/yaoruofeng0914/Offline_RL/commit/6da4ce42e2d3056368009a2d602d462e2427b85b) 并完成 CPU 测试。后续重新训练全部基线已记入计划，本任务不启动训练。

按 [AGENTS.md](AGENTS.md) 通过 GitHub 连接器读取 `codex-sync` 同一提交的四份协作文档，记录协作提交和任务文件对象 ID。核对 [PROJECT.md](PROJECT.md) 和 [LOG.md](LOG.md) 并查重。已有同版本回执或状态不符时停止。

### 1. 同步独立工作区

| 核对项 | 期望值 |
| --- | --- |
| 仓库与分支 | `yaoruofeng0914/Offline_RL` 的 `dev` |
| 父提交 | `bc3d728e26d60bce7c65ec91f8b68dfe9a6742db` |
| 目标提交 | `6da4ce42e2d3056368009a2d602d462e2427b85b` |
| 目标树 | `6d19dc9c9161d4fce4cd7d0f5dcd532ad43bef1c` |
| `algos/BC.py` | `4b3d6614a8032f6eb9711fcc999bfbcebbd31b46` |
| `algos/CQL.py` | `6d3aa9b1f073405a5557b0d92f805954961d0ce9` |
| `algos/DT.py` | `d470ca58026be946448b788047e21bda31b1b388` |
| `algos/DeFog.py` | `b3819ce75c6721e8f6cef74341207b15adcab847` |
| `algos/RBC.py` | `66193997a832b29aea169a355b10302e4ae81252` |
| `algos/RDT.py` | `b84634f4161b7e7cfc035afa558f48d3078ee672` |
| `algos/RIQL.py` | `22c4bb0458c4200a409f05c0e1c3a9b063fddc44` |
| `algos/UDT.py` | `e4442e3274a0f9659a3e8e7e9124eac20eb79a56` |
| `algos/UWMSG.py` | `46001d212b8a191c185b3a7b2ae84e876be9fed3` |
| `utils/fixed_eval.py` | `54f7c7d84f4984753259791c7c6b6d01e2a874c6` |
| `tests/test_fixed_eval.py` | `72577e7d2ad0e52fa53872ee6d1ed5d7a82dd18a` |
| `docs/fixed_eval.md` | `590f33c6ee758e03cf8ba3f7054543e755bf5877` |

- 只在学校端已有的 `Offline_RL-dev` 独立工作区操作。先只读记录原工程的 HEAD、工作区及索引状态。确认独立工作区的仓库、远端和分支正确，工作区和索引干净。通过连接器核对 dev 最新提交、父提交、树和差异，仅允许上表 12 个文件。逐个核对文件对象 ID。
- 本地已在目标版本就直接复测。若本地为表中父提交且缺少目标对象，可执行 `GIT_TERMINAL_PROMPT=0 git fetch --no-tags --no-recurse-submodules origin refs/heads/dev`，遇到网络权限限制时可按正常流程申请单次授权。核对本地目标、父提交、树和 12 个文件后执行 `git -c submodule.recurse=false merge --ff-only 6da4ce42e2d3056368009a2d602d462e2427b85b`。其他状态保留现场并报告。
- 不改原工程、源码或环境，不安装依赖、重置、强推或向代码分支提交。禁止使用 GPU、读取真实数据集或已有模型、启动训练或正式评估。[固定评估说明](https://github.com/yaoruofeng0914/Offline_RL/blob/6da4ce42e2d3056368009a2d602d462e2427b85b/docs/fixed_eval.md)中的真实评估示例仅用于说明，本项不运行示例。

### 2. CPU 小范围调试

在独立工作区根目录和已有的 `offline_rl` 环境中运行四组测试。

```bash
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python -B -m unittest discover -s tests -p 'test_fixed_eval.py' -v
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python -B -m unittest discover -s tests -p 'test_baseline_eval.py' -v
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python -B -m unittest discover -s tests -p 'test_eval_attack.py' -v
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python -B -m unittest discover -s tests -p 'test_udt_config.py' -v
```

| 测试 | 预期 | 核对内容 |
| --- | --- | --- |
| EVAL-002 | 8/8 | 九个算法各测仅干净、干净与漂移、干净与普通扰动，共 27 个组合。另测 CQL 加载兼容性、固定目标与默认评估种子、非法参数、缺失检查点与训练参数冲突、严格加载与输出隔离 |
| EVAL-001B | 7/7 | 六个基线的 72 个单步组合与 3 个边界测试 |
| EVAL-001 | 5/5 | DT、RDT、UDT 的评估开关 |
| CONFIG-001 | 4/4 | 四种 UDT 配置、216 条命令预览、参数解析和输出路径 |

- EVAL-002 测试在临时目录创建随机初始化的微型网络和测试用检查点，退出时自动清理。禁止上传这些文件。合成单步环境的观测维度为 3，动作维度为 2。指定第 20 轮，另放置第 10 轮和最佳模型的干扰文件。只允许读取指定轮次一次，摘要应与所选文件匹配。
- 主测试使用训练种子 2 和评估种子 7，四个序列模型的唯一目标回报为 1800。两种条件共用同一份权重并以相同评估种子起步。环境原始归一化分数为 50，干净、漂移、普通奖励扰动的测试回报分别为 1、0.85 和 1.5。所有数值只用于调试。
- 预期共 24 个测试方法通过，无跳过。导入失败、零测试、跳过、配置错误或断言失败均报告具体原因，不自行改代码。复测后核对独立工作区版本、树、工作区和索引状态，确认原工程 HEAD、工作区和索引未变。

### 3. 回传并停止

再次核对协作分支与任务文件对象 ID。仅用 GitHub 连接器在 `codex-sync` 同一次提交更新 [PROJECT.md](PROJECT.md) 与 [LOG.md](LOG.md)。写明 UTC 时间、任务号、读取提交、任务文件对象 ID、实际同步方式、代码 HEAD 与树、12 个文件核对结论、Python 和 PyTorch 版本、各组测试通过数与跳过数、工作区保护结果及未覆盖项。通过记 `REPORTED`，受阻记 `BLOCKED`。只回传脱敏摘要，禁止上传数据、权重、缓存、实验产物或原始日志。回读远端确认后停止。
