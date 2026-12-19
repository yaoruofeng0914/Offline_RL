# 当前任务

## TRAIN-008 · Hopper 真实数据与单卡小测试

**状态** `READY`。研究端已完成 [dev dd2f8a2](https://github.com/yaoruofeng0914/Offline_RL/commit/dd2f8a2eb58deb9acdd5452ca510e1dc20aaa049) 的合成 CPU 自检。学校端获准在独立开发区做一次受限的 GPU 短跑。目标是验证真实数据、污染缓存、梯度、损失、显存、耗时和检查点读写。不得启动完整 benchmark、额外评估或后台重试。

### 核对任务与代码

1. 按 [AGENTS.md](AGENTS.md) 通过 GitHub 连接器解析 `yaoruofeng0914/Offline_RL` 的 `codex-sync` 最新提交，按同一提交读取四份协作文档，记录提交号和 TASKS.md 文件对象。按任务编号、对象及本地执行记录查重。若已有回执、任务变动或状态冲突，停止并报告。连接中断后先查进程和已有输出，不重复开跑。
2. 确认远端 dev 为目标版本，main 保持[原版](https://github.com/yaoruofeng0914/Offline_RL/commit/a946e0029de2aa1ec1947f760b8ab2a78afad974)。只用学校端现有独立 dev 开发区。核对 origin、分支、HEAD、索引、工作区及未跟踪文件。原工程只允许读取已确认的 Hopper 子集。
3. 本地 dev 干净且在父提交时运行 `git fetch --no-tags origin dev`，如需联网审批仅为本次抓取申请。核对 FETCH_HEAD、唯一父提交、目标树、文件对象及差异后执行 `git merge --ff-only FETCH_HEAD`。若已是目标版本，仅核对。出现其他状态则停止，禁止重置或强推。

| 核对项 | 预期 |
| --- | --- |
| 唯一父提交 | `44bd21129fcb3c9d59e7ffcf071b4605f935c35d` |
| dev 目标提交 | `dd2f8a2eb58deb9acdd5452ca510e1dc20aaa049` |
| 目标树 | `34c4b98d1686ee58acd8282f8eba18a477792757` |
| 新增 smoke_hopper.py | `4024dd8d3184676f89ed151634090e9c03dcf4fd` |
| 新增 tests/test_hopper_smoke.py | `f908c71ac7dc869bb66e0d424cd6b34fa127b223` |
| 修改 utils/drop_fn.py | `f517eac9525b476925f16d20281808cb8cbc5f20` |

执行 `git diff --check HEAD^ HEAD`，只应有上述三处文件变更。DeFog 的布尔掩码类型从 `np.bool8` 换成等价的 `np.bool_`。不改算法参数、数据或本机配置。

### CPU 自检

在独立开发区根目录使用 `offline_rl`。下列环境变量仅在子 shell 内生效。两组测试均应退出 0，无跳过。专项预期 7/7，完整回归含专项预期 83/83。预览只应列出九项，无数据读取或训练。任一检查失败立即停止。

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python -B -m unittest discover -s tests -p 'test_hopper_smoke.py' -v
  python -B -m unittest discover -s tests -p 'test_*.py' -v
  python -B smoke_hopper.py
)
```

专项用合成子集、单步模拟环境、小网络跑九个训练循环。检查种子、缓存、损失、梯度、回读与分数，覆盖默认预览、缺失输入、无 GPU、超时、缓存键不一致及 DeFog 掩码对照。不得跳过测试或自行修复。

### 学校端 GPU 执行范围

- 先查空闲显存、磁盘余量及既有任务。确认只有一张可用的 RTX 3090，未与其他计算任务争用，数据根目录下已有可读的 `datasets/hopper-medium-replay-v2_ratio_0.1.pt`。不得下载、重采样或覆盖。开发区 `results/train008/` 应使用本机独立目录，避免指向历史实验。若存在本任务批次，先核对执行情况，不能自动重跑。
- 用 GPU-003 已验证的单次审批方式。仅对需要的检查和下面的固定命令按需申请一次性权限，不长期提权。GPU 命令不要继承 CPU 测试隐藏显卡的设置。脚本会检查单卡、型号和 CUDA 求和。不可见即停，禁止回退 CPU。

```bash
MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B smoke_hopper.py --run-gpu
```

仅当已核对的本地数据根与默认值不同，允许增加 `--dataset-path` 指向该根目录。不要将路径写入回执。只运行一次[小测试脚本](https://github.com/yaoruofeng0914/Offline_RL/blob/dd2f8a2eb58deb9acdd5452ca510e1dc20aaa049/smoke_hopper.py)，禁止运行正式训练入口。每个算法用独立进程串行执行，单进程上限 300 秒。失败、超时、显存不足、数据异常或审批不可用时停止并保留本地进度，不能改参数继续。

| 项目 | 验收要求 |
| --- | --- |
| 任务 | 仅 `hopper-medium-replay-v2` 的既有 10% 子集。随机观测污染，概率 0.3。训练种子 2，污染种子 13，均只用于本次调试 |
| 缓存 | 新批次只链接该子集文件，所有新缓存和模型留在本批次。首项 `created`，其余 8 项 `hit`，同一缓存键、相同非零污染行数，原数据和旧缓存未变 |
| 更新 | UDT、RDT、DT、DeFog、BC、RBC、CQL、RIQL、UWMSG 各 10 轮，每轮 1 次训练循环更新。每轮所有已记录 loss 与受检梯度有限。每个算法至少 10 次含 CUDA 模型梯度的优化器调用，多优化器可超过 10 次 |
| 回读 | 每轮随训练按现有 `nsaop` 条件评估，每个目标 1 个回合。各 10 份编号检查点哈希匹配并严格加载。前四项各 20 条分数，后五项各 10 条，合计 90 份编号检查点、130 条分数，保留 CSV 与 JSONL。不得择优或计入正式结果 |
| 资源 | 逐算法记录同步后的墙钟秒数（含数据加载、训练、随训评估、回读及检查）及 PyTorch 峰值已分配、已保留显存 MiB。仅用于估计本次开销 |

### 回执

核对 dev 提交、树、索引和工作区，确认原工程未改。复查协作分支和任务对象，仅经 GitHub 连接器更新 [PROJECT.md](PROJECT.md) 并在 [LOG.md](LOG.md) 末尾追加 TRAIN-008 回执。通过记 `REPORTED`，否则记 `BLOCKED`，列出失败点、已做和未做的检查。

回执包括任务版本、同步前后提交、环境、两组 CPU 测试统计与退出码、GPU 命令退出码、缓存一致性和每算法的更新数、损失与梯度检查、回读数、分数条数及资源统计。只交脱敏摘要，禁止上传数据、缓存键、模型、原始输出、样本、分数明细、主机标识、本地路径或凭据。回执不得更改 dev、main、TASKS.md 或 AGENTS.md。回读确认只更新两份文档后停止，等待研究端验收。

[上次验收](https://github.com/yaoruofeng0914/Offline_RL/blob/f9d2159d414a4f17df3e7e7a7e92c0e6d7b66802/collab/TASKS.md)
