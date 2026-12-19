# 当前任务

## TRAIN-006 · 九算法统一批量训练入口

**状态** `READY`。研究端已提交 [dev 23202d4](https://github.com/yaoruofeng0914/Offline_RL/commit/23202d48681172008cd10265258e116481dc2d28)。本任务仅允许同步独立开发区、只读预览和 CPU 测试。**不启动正式训练，禁止对实际仓库的入口使用执行开关。** 不执行预览输出中的命令，不启动独立评估或 GPU 作业。

### 版本与同步

1. 遵守 [AGENTS.md](AGENTS.md)。通过 GitHub 连接器读取 `yaoruofeng0914/Offline_RL` 的 `codex-sync` 最新同一提交下四份协作文档。记录协作提交号与任务文件对象 ID，按任务号和文件对象查重。若任务已被替换、已有同版回执或状态冲突，停止并报告。
2. 确认远端 dev 指向下方目标，main 保持[原版](https://github.com/yaoruofeng0914/Offline_RL/commit/a946e0029de2aa1ec1947f760b8ab2a78afad974)。仅操作学校端现有独立 dev 开发区，核对 origin、分支、HEAD、索引与工作区，包含未跟踪文件。保留原工程。
3. 本地在父提交且工作区干净时，执行 `git fetch --no-tags origin dev`。如需联网审批，只为这次抓取申请。核对 FETCH_HEAD、唯一父提交、树、差异及文件对象后，执行 `git merge --ff-only FETCH_HEAD`。已在目标且无回执则直接核对并复测。如有分叉、工作区改动、权限受阻或版本不符，停止并报告。禁止覆盖、改源码、切换分支或推送开发代码。

| 核对项 | 预期 |
| --- | --- |
| 唯一父提交 | `29a7b4e651cb8fe281473314a1e2c52b5d893ae3` |
| dev 目标 | `23202d48681172008cd10265258e116481dc2d28` |
| 目标树 | `bab2b32c1cda01c1b22e6d015a1f4dccdd5073c8` |
| 差异 | 仅修改 train.sh，新增下列其余三个普通文本文件。同步后 `git diff --check HEAD^ HEAD` 通过 |

| 文件 | Git 文件对象 |
| --- | --- |
| `docs/benchmark_training.md` | `f1331a55314b429d20ef2de971c38bbafbeb9cf4` |
| `tests/test_benchmark_launcher.py` | `0e93c399ec2517aeb96b1b42bb507e76f989d0fa` |
| `train.sh` | `d2e48695bc4cbc072396de41206f407908baa4c2` |
| `train_benchmark.py` | `75a075073de4e1c1dfbe2c6b26e28fabc098c53c` |

### 小范围调试

在 `offline_rl` 环境、独立开发区根目录运行以下命令。环境变量仅本次测试有效。记录每条命令退出码、两次预览的统计、两组测试的通过数和失败、跳过情况。

```bash
export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash -n train.sh
bash train.sh --dry-run --seed-pair 2 13 > /dev/null
bash train.sh --dry-run --seed-pair 2 13 --seed-pair 3 13 > /dev/null
python -B -m unittest discover -s tests -p 'test_benchmark_launcher.py' -v
python -B -m unittest discover -s tests -p 'test_*.py' -v
```

- 所有退出码应为 0。两次预览的标准错误摘要依次为 486 项、4,860 个编号模型、7,020 条分数和 972 项、9,720 个编号模型、14,040 条分数。这些都是计划数。预览不创建训练文件。
- 专项预期 6/6，完整 CPU 回归含专项预期 70/70，均无跳过。专项覆盖 486 个配置、九个真实参数解析器、两对种子不交叉、重复或无效参数拒绝、批次隔离和进度记录。显式开启模型保存，训练时不传 eval_seed。UDT 用完整模型。训练种子 2、3 和污染种子 13 仅用于调试。
- 测试程序在临时目录复制入口并仅使用替身进程模拟批次。检查中间任务退出 23、信号终止 143、无输出、缺文件、轮次错误、分数不足和污染种子错位，后五种应退出 1。所有失败均须阻断第三项，不显示整批完成。只运行上述命令，不另行调用实际执行模式。完整回归保留原有 CPU 合成微型用例。不得加载真实样本、历史权重或旧缓存，不安装依赖，不上传命令清单、数据、模型或原始日志。失败时保留现场并报告，勿自行修复或跳过测试。

### 回执与停止条件

复核 dev 提交、树、索引及工作区，确认原工程未动。再次核对协作分支和任务文件对象。仅通过 GitHub 连接器更新 `codex-sync` 的 [PROJECT.md](PROJECT.md) 当前状态、在 [LOG.md](LOG.md) 追加 TRAIN-006 回执，符合预期用 `REPORTED`，失败或受阻用 `BLOCKED`。记录任务版本、同步前后版本、环境、脱敏结果与未验证项。不得包含本地绝对路径、机器标识、凭据或原始输出。回读确认远端只改这两份文档，TASKS.md 和 AGENTS.md 不变，随后停止，等待研究端验收。

[入口说明](https://github.com/yaoruofeng0914/Offline_RL/blob/23202d48681172008cd10265258e116481dc2d28/docs/benchmark_training.md) · [上次验收](https://github.com/yaoruofeng0914/Offline_RL/blob/155bacc037de3ecaf68c30837c911e25185d83f5/collab/TASKS.md)
