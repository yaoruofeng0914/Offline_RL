# 当前任务

## DATA-003 · 污染种子与缓存一致性

**状态** `READY`。按 [AGENTS.md](AGENTS.md) 用连接器读取同一提交的四份协作文档，核对 [PROJECT.md](PROJECT.md) 和 [LOG.md](LOG.md)，记录读取提交与任务文件对象 ID。按编号和任务文件对象 ID 查重，已有同版回执或状态不符时停止。[DATA-002 第二版](https://github.com/yaoruofeng0914/Offline_RL/blob/9d958fbcc8692bdced7a294c90c54d338549a753/collab/TASKS.md) 已验收。

仅同步 [dev 提交 5124abe](https://github.com/yaoruofeng0914/Offline_RL/commit/5124abe7e3ee2be484b87bfad0d502dbe1cac4ad) 并做 CPU 复测。参考[种子与缓存说明](https://github.com/yaoruofeng0914/Offline_RL/blob/5124abe7e3ee2be484b87bfad0d502dbe1cac4ad/docs/fixed_eval.md)与[缓存测试](https://github.com/yaoruofeng0914/Offline_RL/blob/5124abe7e3ee2be484b87bfad0d502dbe1cac4ad/tests/test_corruption_cache.py)。保留全部旧缓存。在真实数据目录内不生成、加载或移除污染文件。不读真实样本、已有模型或检查点，不运行正式训练、评估或后台任务。测试仅使用临时目录、合成数组及临时初始化的 IQL 网络。

### 1. 同步独立开发工作区

| 核对项 | 期望值 |
| --- | --- |
| 代码分支 | `yaoruofeng0914/Offline_RL` 的 `dev` |
| 唯一父提交 | `07cdc2dab58e17458afc9197a15a54b0fb1a116d` |
| 目标提交 | `5124abe7e3ee2be484b87bfad0d502dbe1cac4ad` |
| 目标树 | `569a72d8bde45471bb6e4b3a8b070cc4550b17fc` |
| `docs/fixed_eval.md` | `386b70eb8c9280031543c96b165a59aa56efe73f` |
| `tests/test_corruption_cache.py` | `22369b100b0c4643267feb6fa9c5b826505e81a6` |
| `tests/test_score_history.py` | `36f33e5598fb988acf6a641da64852bd721e6011` |
| `tests/test_udt_config.py` | `4acc1041a1db87b9aa90ec8fd778046d7422b59a` |
| `train_UDT.sh` | `ae755aeabc24d6500b87ef7d2673087fc41f7ff5` |
| `utils/attack.py` | `c541782f641acb10aea64f76fc96dcb44b86c147` |
| `utils/corruption_cache.py` | `a17eb69996ce4fc069ce48877132b04f91685cce` |

先只读记录原工程 HEAD、索引与工作区状态。仅在已有的 `Offline_RL-dev` 独立工作区操作，确认仓库、分支正确且工作区与索引干净。已在目标版本则跳过快进。在表中父提交且目标对象缺失时可用 `GIT_TERMINAL_PROMPT=0 git fetch --no-tags --no-recurse-submodules origin refs/heads/dev`，遇网络限制可按正常流程申请单次授权。核对唯一父提交、目标树、七个变动文件及对象 ID 后执行 `git -c submodule.recurse=false merge --ff-only 5124abe7e3ee2be484b87bfad0d502dbe1cac4ad`。有冲突或版本不符时保留现场并报告。禁止编辑代码、重置、安装依赖或向代码分支提交。

### 2. 运行 CPU 小测试

在独立工作区根目录，使用现有 `offline_rl` 环境。逐条记录退出码。只做以下语法、忽略规则及单元测试检查。配置测试会自行预览脚本，无须另行启动脚本。

```bash
bash -n train_UDT.sh
git check-ignore -q -- log_attack_data/v2/example/check.npz
(
  export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python -B -m unittest discover -s tests -p 'test_*.py' -v
)
```

- 预期三条命令均返回 0。缓存 8 项、数据加载 5 项、十轮留存 7 项、固定轮次 8 项、六基线 7 项、评估开关 5 项、配置 5 项，共 45/45 项通过，无跳过。失败时给出脱敏错误与阶段，不修复、不切换任务。
- 污染种子 0、1 各覆盖九个环境 × 两种模式 × 三个分量。每个条件使用九个算法的配置。以 100 行模拟样本核对 972 组结果，预期产生 108 份临时缓存，其余 864 次命中。按种子独立计算预期受扰位置，同条件跨算法逐项对比污染值。合成网络每个分块仅优化一步。
- 核对首次生成、命中、强制重建均保留训练随机状态。覆盖样本重排与来源改变、IQL 权重变化、无效或截断缓存拒读、并发发布、中断恢复和旧文件保护。核对固定评估拒绝污染种子不符的配置。
- UDT 默认污染种子 0。显式设为 13 时，54 条预览命令仍保持训练种子 2026。十轮分数记录用训练种子 2、污染种子 13、评估种子 7 做区分。这些均为调试值，不据此安排正式实验。

### 3. 反馈后停止

复核开发工作区的 HEAD、树、索引与干净状态，确认原工程状态未变。提交前复核协作分支与本版任务对象 ID。只在 `codex-sync` 上通过连接器一次更新 [PROJECT.md](PROJECT.md) 并追加 [LOG.md](LOG.md)。记录时间、任务编号、读取提交、任务对象 ID、实际同步方式与起止版本、树和文件核对结论、环境版本、退出码、各组通过与跳过数、种子和缓存对照结果、未覆盖项与工作区保护结果。全部通过记 `REPORTED`，遇阻记 `BLOCKED`。不上传样本、缓存、模型、指纹、原始日志、绝对路径或主机信息。回读验证后停止。
