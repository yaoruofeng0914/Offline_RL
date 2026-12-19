# 当前任务

## TRAIN-011R · 同步并核对 RDT 基线

**状态** `READY`。此任务取代旧 TRAIN-011，旧版复测已撤回。学校端仅同步 [dev 31292e8](https://github.com/yaoruofeng0914/Offline_RL/commit/31292e8eeb4dc8b57f2b5a2a83eb3d6966373806) 并复跑合成 CPU 测试。不要执行旧任务、缩放对照、正式训练、独立评估或新版 UDT 设计。

### 同步与核对

1. 按 [AGENTS.md](AGENTS.md) 用 GitHub 连接器读取同一最新提交下的四份协作文档，记录协作提交和 TASKS.md 文件对象，核对任务编号、状态及已有回执。旧 TRAIN-011 的记录单独保留。若原进程仍在运行或存在待提交改动，保留现场、报告并停止。不要重复执行。
2. 使用学校端现有独立 dev 开发区。核对 origin 指向 `yaoruofeng0914/Offline_RL`、分支、HEAD、索引、工作区及未跟踪文件。原工程、真实数据、既有模型和 main 均不动。若已是目标版本，仅核对。若干净且位于下表两个起点之一，执行 `git fetch --no-tags origin dev`，核查 FETCH_HEAD、提交链、树和逐提交差异，必要时仅申请本次抓取。其余情况停止并报告。
3. 目标的唯一父提交为 ec5e0af，后者的唯一父提交为 a10ae29。从 a10ae29 开始时检查中间提交，只允许旧 TRAIN-011 的六个文件。由 ec5e0af 到目标仅修改表中四个文件。核对后直接 `git merge --ff-only FETCH_HEAD` 到目标，不在中间提交运行测试。不重置、不强推。

| 核对项 | Git 对象 |
| --- | --- |
| 起点一，TRAIN-010 | `a10ae297f702d38ae7cc985d485288327adf95d2` |
| 起点二，原 TRAIN-011 | `ec5e0af6b1b94647107d6b5abdca97f00ccb4c18` |
| 目标提交 | `31292e8eeb4dc8b57f2b5a2a83eb3d6966373806` |
| 目标树 | `53fb8e69ba67349f0f63fd707548d0060c91d6de` |
| [algos/RDT.py](https://github.com/yaoruofeng0914/Offline_RL/blob/31292e8eeb4dc8b57f2b5a2a83eb3d6966373806/algos/RDT.py) | `3ac9f78fc67eef817ff8303bb551553bf3dd535b` |
| [tests/test_outlier_correction.py](https://github.com/yaoruofeng0914/Offline_RL/blob/31292e8eeb4dc8b57f2b5a2a83eb3d6966373806/tests/test_outlier_correction.py) | `67f15e65a610574fe2e86ac6ba73b0a19789433c` |
| [utils/dt_functions.py](https://github.com/yaoruofeng0914/Offline_RL/blob/31292e8eeb4dc8b57f2b5a2a83eb3d6966373806/utils/dt_functions.py) | `e4a313a7346998656f307ecbe8d3a47d328c9c70` |
| [utils/outlier_correction.py](https://github.com/yaoruofeng0914/Offline_RL/blob/31292e8eeb4dc8b57f2b5a2a83eb3d6966373806/utils/outlier_correction.py) | `cc4b40791a2ff40eca4cc643e7b4141cdbbcf8dc` |

旧 TRAIN-011 的六个文件为上表四个文件及 `algos/UDT.py`、`utils/dt_functions_UDT.py`。目标与 a10ae29 相比，RDT 两个文件的对象完全相同，净差异仅保留 UDT 两个文件、校正辅助文件与测试。若仓库为浅克隆且缺少核对所需对象，通过连接器核对相关提交和对象，禁止改写本地历史。

### CPU 小调试

在独立 dev 根目录使用 `offline_rl`。先核对目标 HEAD、树和四个文件对象，再执行下列检查。遇错停止。

```bash
(
  set -e
  git diff --check HEAD^ HEAD
  git diff --exit-code a10ae297f702d38ae7cc985d485288327adf95d2 HEAD -- algos/RDT.py utils/dt_functions.py
  export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python -B -m unittest discover -s tests -p 'test_outlier_correction.py' -v
  python -B -m unittest discover -s tests -p 'test_*.py' -v
)
```

若本地缺少起点或父提交对象，仅用连接器比较对应差异和文件对象，跳过无法运行的 git diff 命令，在回执说明替代核对方式。两组 CPU 测试均须执行。

- RDT 两个基线文件无差异。专项 8/8、完整回归 99/99（含专项），均退出 0、无跳过。测试只使用合成数据。
- Hopper 合成轨迹在缩放 0.001 时，RDT 直接写入预测 0.007，再采样约 0.000007，按原路径重算 RTG。缩放 1 为对照。测试目标是复现原有行为，不据此推断性能。
- 边界测试只注入第 50、51 轮，各 3 步。设校正频率为 2，动作和奖励仅在第 51 轮步号 0、2 触发，观测不触发。现有 UDT 按独立断言回归，暂不改动算法。

### 回执

核对开发区 HEAD、树、索引和工作区。通过连接器复核协作分支与任务对象，仅更新 [PROJECT.md](PROJECT.md) 并向 [LOG.md](LOG.md) 追加 TRAIN-011R 回执。写明任务版本、同步前后提交、RDT 基线文件比对、测试环境、退出码、通过和跳过数、未验证项及异常。通过记 `REPORTED`，遇阻记 `BLOCKED`。仅提交脱敏摘要并回读验证后停止。不得上传数据、模型、缓存、原始日志、主机标识、本地路径及凭据。不得自行修改代码或启动 GPU 作业。
