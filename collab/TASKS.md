# 当前任务

## TRAIN-011 · UDT 和 RDT 第 50、51 轮异常值校正复测

**状态** `READY`。研究端已在 [dev ec5e0af](https://github.com/yaoruofeng0914/Offline_RL/commit/ec5e0af6b1b94647107d6b5abdca97f00ccb4c18) 通过合成 CPU 测试。学校端仅在独立开发区同步该版本并复跑两组 CPU 测试。无需使用 GPU、读取真实数据或启动正式训练。禁止独立评估、后台任务及自动重试。

### 核对任务与代码

1. 按 [AGENTS.md](AGENTS.md) 通过 GitHub 连接器解析 `yaoruofeng0914/Offline_RL` 的 `codex-sync` 最新提交，按同一提交读取四份协作文档，记录提交号和 TASKS.md 文件对象。按任务编号、对象及本地执行记录查重。若已有回执、任务变动或状态冲突，停止并报告。连接中断后先查进程和已有输出，不重复开跑。
2. 确认远端 dev 为目标版本，main 保持[原版](https://github.com/yaoruofeng0914/Offline_RL/commit/a946e0029de2aa1ec1947f760b8ab2a78afad974)。只用学校端现有独立 dev 开发区。核对 origin、分支、HEAD、索引、工作区及未跟踪文件。不访问原工程、真实数据或既有模型。
3. 本地 dev 干净且在父提交时运行 `git fetch --no-tags origin dev`，如需联网审批仅为本次抓取申请。核对 FETCH_HEAD、唯一父提交、目标树、文件对象及差异后执行 `git merge --ff-only FETCH_HEAD`。若已是目标版本，仅核对。出现其他状态则停止，禁止重置或强推。

| 核对项 | 预期 |
| --- | --- |
| 唯一父提交 | `a10ae297f702d38ae7cc985d485288327adf95d2` |
| dev 目标提交 | `ec5e0af6b1b94647107d6b5abdca97f00ccb4c18` |
| 目标树 | `178cb7aadfcf7d91b72b09075871dbbaa868da45` |
| 修改 [algos/RDT.py](https://github.com/yaoruofeng0914/Offline_RL/blob/ec5e0af6b1b94647107d6b5abdca97f00ccb4c18/algos/RDT.py) | `83d96ca12858f0b9f53a0760af2382879e544f8e` |
| 修改 [algos/UDT.py](https://github.com/yaoruofeng0914/Offline_RL/blob/ec5e0af6b1b94647107d6b5abdca97f00ccb4c18/algos/UDT.py) | `e3712d2db865efbaa7c07443f91362ef7f3513b8` |
| 新增 [tests/test_outlier_correction.py](https://github.com/yaoruofeng0914/Offline_RL/blob/ec5e0af6b1b94647107d6b5abdca97f00ccb4c18/tests/test_outlier_correction.py) | `7dd2805d90e6360ace691f9b9d9e9a4ff18bd515` |
| 修改 [utils/dt_functions.py](https://github.com/yaoruofeng0914/Offline_RL/blob/ec5e0af6b1b94647107d6b5abdca97f00ccb4c18/utils/dt_functions.py) | `92d0b020cd069deb6bb0e649fcef5aa32463d2b8` |
| 修改 [utils/dt_functions_UDT.py](https://github.com/yaoruofeng0914/Offline_RL/blob/ec5e0af6b1b94647107d6b5abdca97f00ccb4c18/utils/dt_functions_UDT.py) | `60d3da5d433f83720a087cbf5bf3dc2347db0edd` |
| 新增 [utils/outlier_correction.py](https://github.com/yaoruofeng0914/Offline_RL/blob/ec5e0af6b1b94647107d6b5abdca97f00ccb4c18/utils/outlier_correction.py) | `f72dab253e2077bf05c32f2fb4e0fb9100aaf71d` |

确认 `git diff --check HEAD^ HEAD` 通过。差异仅含以上 6 个普通 Python 文本文件。保留污染生成、训练与污染种子、网络结构、优化器、校正阈值和调度、检查点及计分规则。

### 在独立开发区根目录复测

使用现有 `offline_rl` 环境。以下设置仅在子 shell 内生效。逐项检查退出码，失败即停。无需另行运行训练脚本或 GPU 短测。

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python -B -m unittest discover -s tests -p 'test_outlier_correction.py' -v
  python -B -m unittest discover -s tests -p 'test_*.py' -v
)
```

预期专项 7/7，完整回归 98/98（含这 7 项），均退出 0、无跳过。专项使用合成轨迹及小网络。真实训练循环只注入第 50、51 两个轮次，UDT、RDT 各测 act、rew、obs 三种配置，各 6 次微型 CPU 更新。无须把训练跑满 51 轮。

- `correct_start=50`。专项设 `correct_freq=2` 检查间隔。动作、奖励模式在第 50 轮只更新统计量，第 51 轮仅在步号 0、2 触发。观测模式不调用校正。仅目标字段写回，重叠窗口按批内顺序处理。
- Hopper 缩放 0.001，合成原始奖励为 [1, 2, 3]。中间预测 0.007 对应原始奖励 7，下一次采样仍为 0.007。原始 RTG 更新为 [11, 10, 3]。核对缓存和即时重算两条路径，也核对 Kitchen、Adroit 缩放 1 的对照。动作保持原单位，动作校正不改 RTG。
- 排除填充位置，按轨迹编号和绝对时间写回。翻转污染标签不改变候选。校正前统计量用于检测，等于阈值不触发。零方差和全填充安全。1 个命中、1 个候选、2 个真实受扰位置时，查准率为 1、召回率为 0.5。

### 回执

复查 dev 的 HEAD、树、索引及工作区，无新增或修改的跟踪文件。通过 GitHub 连接器再次核对协作分支和任务对象，按 [AGENTS.md](AGENTS.md) 仅更新 [PROJECT.md](PROJECT.md) 并在 [LOG.md](LOG.md) 追加 TRAIN-011 回执。通过记 `REPORTED`，受阻或结果不符记 `BLOCKED`。写明任务提交及文件对象、同步前后代码版本、环境版本、两组测试数及退出码、跳过数、上述断言结果和未验证项。明确区分专项断言和额外实测。提交并回读确认只改两份文档后停止。

只回传脱敏摘要。禁止上传数据、模型、缓存、检查点、原始日志或披露本机路径、机器标识及凭据。不要修改源码、任务文件、协作约定或其他分支，不进入下一项。

[上次验收](https://github.com/yaoruofeng0914/Offline_RL/blob/84a0014a8c4a5d760fb964d91e920657edd23d4b/collab/TASKS.md)
