# 当前任务

## TRAIN-004 · UDT 与 RDT 批处理失败检测

**状态** `READY`。[TRAIN-003 验收](https://github.com/yaoruofeng0914/Offline_RL/commit/0b658002b8b66f92a02840c8a0c885c700d26c67)后，研究端已将修复与[批处理回归测试](https://github.com/yaoruofeng0914/Offline_RL/blob/723f53a616308e41e239b71f70d6a139b5ff222e/tests/test_training_batches.py)提交至 [dev 723f53a](https://github.com/yaoruofeng0914/Offline_RL/commit/723f53a616308e41e239b71f70d6a139b5ff222e)。学校端仅同步该版本并复测，禁止启动真实训练、批量评估或自行修改代码。

### 1. 核对并同步独立开发区

- 按 [AGENTS.md](AGENTS.md) 通过连接器从同一个 `codex-sync` 提交读取四份文档，核对 [PROJECT.md](PROJECT.md) 和 [LOG.md](LOG.md)。记录协作提交和任务文件对象 ID，按编号及对象 ID 查重。非 READY、已有同版回执或冲突时停止。
- 通过连接器确认远端 dev 指向下表目标。只用已有的独立 dev 开发区。核对仓库、分支、HEAD、索引和干净状态。仅允许从下表唯一父提交快进，或在已同步的目标上直接复测。版本不符、工作区有改动或权限不足时保留现场并报告。
- 需要同步时仅执行 `git fetch --no-tags origin dev` 抓取开发分支。先核对 FETCH_HEAD、唯一父提交、目标树、四个文件对象和差异。仅修改两个启动脚本，新增共享脚本及一份测试。核对后执行 `git merge --ff-only 723f53a616308e41e239b71f70d6a139b5ff222e`，复核 HEAD、树和干净状态。不得推送开发分支、操作旧工程、重置或清理。

| 核对项 | 目标值 |
| --- | --- |
| 代码分支 | `yaoruofeng0914/Offline_RL` 的 `dev` |
| 唯一父提交 | `459af970eb9ec1bcdcf6cf1332e18717d1d92eb3` |
| 目标提交 | `723f53a616308e41e239b71f70d6a139b5ff222e` |
| 目标树 | `b63ced88e3d5288f91ec69424f5d559952d88230` |
| `train_UDT.sh` | `3d94313a42a948d2ac2598445bbbcbe09620406e` |
| `train_RDT.sh` | `d6add5d1932164594f95b14d81d37ccf67fe9fd6` |
| `utils/training_batch.sh` | `29e408b34edce37c8cc4331301a3e5de646ffb75` |
| `tests/test_training_batches.py` | `7aa519396e475bb364bb0423822fefaf47541c26` |

### 2. 语法及 CPU 小测试

在独立开发区根目录使用已有 `offline_rl` 环境。逐条检查语法、批处理专项和完整回归。分别记录退出码，均应为 0。遇阻时停止并报告。禁止执行真实启动命令、安装依赖、使用 GPU 或读取真实样本、已有权重及旧缓存。

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  bash -n train_UDT.sh
  bash -n train_RDT.sh
  bash -n utils/training_batch.sh
  python -B -m unittest discover -s tests -p 'test_training_batches.py' -v
  python -B -m unittest discover -s tests -p 'test_*.py' -v
)
```

- 专项只在临时目录运行脚本副本，以替身模拟 Python 训练进程和 UDT 汇总。两个脚本各覆盖 6 个场景，预期 6/6 项、共 12 个子用例通过。默认任务表保持 UDT 54 项、RDT 1 项。小任务表仅在临时副本中使用一整批和最后两个任务，UDT 每批最多 6 个，RDT 每批最多 3 个。
- 下表为测试断言中的脚本退出码。非零值由模拟任务故意产生，外层单元测试应通过。中间失败时，同批延迟完成的任务应被等待。出现多个失败时应列出全部失败项，并按启动顺序返回首个失败码。不得继续发起下一批、显示 100% 完成或生成本次汇总。

| 模拟场景 | UDT | RDT |
| --- | ---: | ---: |
| 默认任务全部成功 | 0 | 0 |
| 缩小任务表全部成功 | 0 | 0 |
| 整批中间失败 | 21 | 21 |
| 尾批首项失败 | 26 | 23 |
| 尾批最后一项失败 | 27 | 24 |
| 同批两项失败，分别返回 20 与 22 | 20 | 20 |

- 检查错误提示能定位算法、环境、污染模式、分量、训练种子、退出码和对应日志。UDT 另有变体和污染种子。完整 CPU 回归包含专项，预期 55/55 通过，无跳过。
- 仅验证模拟任务下的批次控制流程，真实权重及十轮分数完整性另行检查。

### 3. 反馈后停止

核对独立开发区 HEAD、树、索引与工作区未变。记录同步方式及版本、环境、三项语法检查、专项及完整回归的退出码、通过与跳过数、失败定位和未验证范围。回传前再次核对协作分支与任务对象。只通过连接器在 `codex-sync` 一次更新 [PROJECT.md](PROJECT.md) 和追加 [LOG.md](LOG.md)。通过记 `REPORTED`，遇阻记 `BLOCKED` 并记录脱敏原因。不得上传机器标识、路径、原始日志、数据、缓存或模型。回读确认后停止。
