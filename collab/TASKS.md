# 当前任务

## TRAIN-002 · DT 周期评估修复与四模式复测

**状态** `READY`。[TRAIN-001 验收](https://github.com/yaoruofeng0914/Offline_RL/commit/1c49ab0323772045c5ca0e2b382e0f5a0a3bf87f)后，研究端已将修复与[周期评估回归测试](https://github.com/yaoruofeng0914/Offline_RL/blob/8165ea4f2362fea2cdcc2875803a3103c914d6a5/tests/test_dt_periodic_eval.py)提交至 [dev 8165ea4](https://github.com/yaoruofeng0914/Offline_RL/commit/8165ea4f2362fea2cdcc2875803a3103c914d6a5)。学校端只同步该版本并复测，无需另行修改代码。

### 1. 核对版本并同步独立开发区

- 按 [AGENTS.md](AGENTS.md) 通过 GitHub 连接器从同一个 `codex-sync` 提交读取四份协作文档。核对 [PROJECT.md](PROJECT.md) 和 [LOG.md](LOG.md)，记录读取提交和本任务文件对象 ID。按编号及文件对象 ID 查重。非 READY、已有同版回执或冲突时停止。
- 通过连接器确认远端 dev 指向下表目标。只使用学校端已有的独立 dev 工作区。先核对仓库、分支、起点、索引和工作区。只允许从下表唯一父提交快进，或在目标提交直接复测。若版本不符、存在本地改动或无权限，保留现场并报告，禁止重置、清理、重建或更改原工程。

| 核对项 | 目标值 |
| --- | --- |
| 分支 | `yaoruofeng0914/Offline_RL` 的 `dev` |
| 唯一父提交 | `5124abe7e3ee2be484b87bfad0d502dbe1cac4ad` |
| 目标提交 | `8165ea4f2362fea2cdcc2875803a3103c914d6a5` |
| 目标树 | `b35a9924e2b6bc06ff77b626487c7e9e07a0043f` |
| `algos/DT.py` | `eb82925c700894ac888ae7781ee6a658d0040ebb` |
| `tests/test_dt_periodic_eval.py` | `e83fc47111d927a32e7e7cd17f74baf7624161a1` |

需要同步时在独立开发区执行 `git fetch --no-tags origin dev`。先核实 FETCH_HEAD 为目标，确认父提交、树、两项文件对象和差异，只有 DT 周期调用补传 eval_attacker 及新增测试。核对通过后执行 `git merge --ff-only 8165ea4f2362fea2cdcc2875803a3103c914d6a5`。再次核对 HEAD、树及干净状态。终端 Git 只用于独立开发区，协作分支用连接器。

### 2. 只做合成 CPU 小测试

在独立开发区根目录及现有 `offline_rl` 环境执行。先跑专项，通过后再跑全套，分别记录退出码。遇到错误只报告，禁止现场修复、安装依赖或切换任务。

```bash
(
  export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python -B -m unittest discover -s tests -p 'test_dt_periodic_eval.py' -v &&
  python -B -m unittest discover -s tests -p 'test_*.py' -v
)
```

- 专项为 1 个测试，包含 DT 与 RDT 各 4 个子用例。用合成批次、一步模拟环境和小型 CPU 网络，每组只做 10 次梯度更新。在第 5、10 轮各检查两个目标回报，共 32 条临时 JSONL 记录。训练种子 2、污染种子 13 仅供调试。奖励分量使用固定随机输入，真实 IQL 权重加载已替换。
- 验收以测试断言为准。每组原始回报均为 1。关闭攻击时无外部攻击器，记 clean，回报 1。普通随机、对抗模式分别应传入对应攻击器，记 random 和 adversarial，受扰回报为 1.5 和 −2。漂移模式不传外部攻击器，记 drift，受扰回报为 0.85。以上仅为合成测试期望值。
- 专项与全套均应退出 0。全套含专项，期望 46/46 无跳过。原有七组分别为缓存 8、数据加载 5、十轮留存 7、固定评估 8、六基线 7、攻击开关 5、UDT 配置 5。完整测试只在临时目录使用模拟数据与临时模型。无需单独运行训练或评估脚本，不读取真实数据、已有模型与旧缓存，不生成正式实验产物，不使用 GPU。

### 3. 回传并停止

- 复核独立工作区 HEAD、树和干净状态，确认原工程保持原样。记录版本、实际同步方式、环境、专项和全套的退出码、通过数、跳过数、四模式对照结论及未覆盖范围。若失败，注明具体阶段和脱敏错误，未执行的检查留空并说明原因。
- 回传前再次核对远端和任务文件对象。只用连接器在 `codex-sync` 一次更新 [PROJECT.md](PROJECT.md) 并追加 [LOG.md](LOG.md)。通过记 `REPORTED`，遇阻记 `BLOCKED`。回读验证后停止。不改其他文件，不推代码分支，不上传样本、模型、缓存、原始日志、机器或本地路径信息。
