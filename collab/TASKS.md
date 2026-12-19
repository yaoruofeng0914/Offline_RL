# 当前任务

## TRAIN-005 · 九个算法的检查点与分数完整性校验

**状态** `READY`。研究端已提交 [dev 29a7b4e](https://github.com/yaoruofeng0914/Offline_RL/commit/29a7b4e651cb8fe281473314a1e2c52b5d893ae3)。学校端仅在独立开发区快进并复测。使用合成输入、临时目录和 CPU，结束后回传一次脱敏摘要。保留所有分数，暂不选分。

### 同步和核对

1. 遵守 [AGENTS.md](AGENTS.md)。用 GitHub 连接器读取 `yaoruofeng0914/Offline_RL` 的 `codex-sync` 最新同一提交下四份协作文档，记录提交号和 TASKS.md 文件对象。按任务号和文件对象查重。若已有本任务回执、任务被替换或状态冲突，停止并报告。
2. 确认远端 dev 为下方目标、main 仍为[原版](https://github.com/yaoruofeng0914/Offline_RL/commit/a946e0029de2aa1ec1947f760b8ab2a78afad974)。仅使用已有独立 dev 工作区。核对 origin、分支、HEAD、索引及工作区干净，包含未跟踪文件。不要操作原工程、协作副本或历史实验目录。
3. 本地 dev 若在父提交，执行 `git fetch --no-tags origin dev`，如需联网审批，仅为这次抓取申请。核对 FETCH_HEAD、唯一父提交、树、差异及文件对象，确认后执行 `git merge --ff-only FETCH_HEAD`。若本地已在目标且尚无回执，核对后直接复测。其他状态、同步冲突或权限受阻则报告 BLOCKED。禁止强制覆盖、切换其他分支、改源码、提交或推送开发代码。

| 核对项 | 预期 |
| --- | --- |
| 唯一父提交 | `723f53a616308e41e239b71f70d6a139b5ff222e` |
| dev 目标提交 | `29a7b4e651cb8fe281473314a1e2c52b5d893ae3` |
| 目标树 | `de59389ca13e8d70ca7d00ad88ab96ea2807716d` |
| 变更范围 | 恰好下列 13 个普通文本文件，新增两个 training_integrity 相关文件，其余 11 个修改，`git diff --check HEAD^ HEAD` 在同步后无异常 |

| 文件 | 目标 Git 文件对象 |
| --- | --- |
| `algos/BC.py` | `52ed75fbe1d18ff6fa0222ec0afca4176211bd1b` |
| `algos/CQL.py` | `d834cd47963f41e7c882f2de075a2c531c579ed2` |
| `algos/DT.py` | `7ec09995067e869ee665fb4c8b049ced5a7e42e7` |
| `algos/DeFog.py` | `d7fa412632280f45dc7b0a966b07d2117d1f873a` |
| `algos/RBC.py` | `cb90f8f803fa3bd147e10433296108259bae7a32` |
| `algos/RDT.py` | `3ac9f78fc67eef817ff8303bb551553bf3dd535b` |
| `algos/RIQL.py` | `2f8c9bc613fa8bbb5052de60d0703be991bba01e` |
| `algos/UDT.py` | `d91d2be59ec5be3234c71cd5ad5e455143b0de68` |
| `algos/UWMSG.py` | `c1ddc8e0c3f5844c1f0eddf6ea598962242607cb` |
| `tests/test_training_integrity.py` | `0cfeed0a0a81cb1152d0143616469a3b3acdac82` |
| `utils/fixed_eval.py` | `21dfd62cfa1c92029af37347dcb532445353fadc` |
| `utils/score_history.py` | `3d68d4b7ad75d94bc4945f63eefddfd8017347aa` |
| `utils/training_integrity.py` | `3076d54d4052ec98152d6211d5a323a01ea7fccd` |

### 小范围调试

在 `offline_rl` 环境、独立开发区根目录运行下面两组命令。环境变量仅在本次测试中设置，记录两组退出码、通过数、失败数和跳过数。不要安装依赖或修改本地配置。

```bash
export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s tests -p 'test_training_integrity.py' -v
python -B -m unittest discover -s tests -p 'test_*.py' -v
```

- 专项预期 9/9，完整 CPU 回归含专项预期 64/64，均退出 0、无跳过。两组都使用仓库测试。不要另跑训练或评估脚本。
- 正常对照用合成数据和单步环境走九个训练入口，每个算法十轮，每轮更新一次。训练种子 2、污染种子 13 只用于测试。专项正常用例共严格加载 90 份编号检查点，校验 130 条训练期记录。DT、RDT、UDT、DeFog 每轮两个目标回报，各 20 条。BC、RBC、CQL、RIQL、UWMSG 各 10 条。默认日程另行断言为前四个算法 10 至 100、后五个 910 至 1000，步长均为 10。
- 负例应捕获非法计划、文件缺失或多余、轮次互换、权重截断或形状错误、分数缺失或重复、CSV 与 JSONL 不符、目标或种子错位、非有限值与逐回合明细异常。缺文件错误须从训练入口传出。校验后模型参数应保持原样。关闭模型保存时允许短调试，单独的评估入口和旧分数文件保持原行为。
- 只验证程序与测试。不要读取真实样本、历史权重或旧缓存，不启动正式训练、批量评估或 GPU 作业，不上传数据、模型、缓存或原始日志。若失败，记录失败项和脱敏异常原因，保留现场，勿自行修改或跳过测试。

### 回执

复核 dev 提交、树、索引及工作区。再次确认协作分支和任务文件对象。仅用 GitHub 连接器更新 `codex-sync` 的 [PROJECT.md](PROJECT.md) 当前状态并在 [LOG.md](LOG.md) 追加一条 TRAIN-005 回执。结果符合预期用 `REPORTED`，失败或受阻用 `BLOCKED`。记录任务版本、实际代码同步前后版本、环境版本、检查项、实际结果及未覆盖范围。不要写入机器名、本地绝对路径、凭据、原始输出或实验文件。回读确认远端仅这两份文件有变，TASKS.md 与 AGENTS.md 未变，然后停止，等待研究端验收。

[上次验收记录](https://github.com/yaoruofeng0914/Offline_RL/blob/a62e5341abc9aa566ef92574c146e59e6a0249a1/collab/TASKS.md)
