# 当前任务

## TRAIN-003 · 九个算法的异常退出与日志

**状态** `READY`。[TRAIN-002 验收](https://github.com/yaoruofeng0914/Offline_RL/commit/84ade8195c829883581bb00c8be33f1db6b05dd9)后，研究端已将修复与[入口异常回归测试](https://github.com/yaoruofeng0914/Offline_RL/blob/459af970eb9ec1bcdcf6cf1332e18717d1d92eb3/tests/test_training_exit.py)提交至 [dev 459af97](https://github.com/yaoruofeng0914/Offline_RL/commit/459af970eb9ec1bcdcf6cf1332e18717d1d92eb3)。本任务在学校端复核进程退出码、错误日志和正常流程，只同步指定版本并运行小测试。

### 1. 接收与同步

- 按 [AGENTS.md](AGENTS.md) 用连接器读取 `codex-sync` 同一提交中的四份协作文档。核对 [PROJECT.md](PROJECT.md) 和 [LOG.md](LOG.md)，记录读取提交和本任务文件对象 ID。按编号和任务对象查重。非 READY、已有同版回执或冲突时停止。
- 通过连接器确认远端 dev 指向下表目标。仅用学校端已有的独立开发区，核对仓库、分支、HEAD、工作区与索引。仅允许从下表父提交快进，或在已同步的目标提交上直接复测。版本不符、存在本地改动或权限不足时保留现场并报告。
- 需要同步时在独立开发区执行 `git fetch --no-tags origin dev`。确认 FETCH_HEAD、唯一父提交、目标树和下列十个文件对象。九个算法文件均只在记录异常后增加一行 `raise`，新增一个测试文件。核对通过后执行 `git merge --ff-only 459af970eb9ec1bcdcf6cf1332e18717d1d92eb3`，复核 HEAD、树和干净状态。禁止重置、清理、改代码、操作原工程或向代码分支推送。

| 核对项 | 目标值 |
| --- | --- |
| 代码分支 | `yaoruofeng0914/Offline_RL` 的 `dev` |
| 唯一父提交 | `8165ea4f2362fea2cdcc2875803a3103c914d6a5` |
| 目标提交 | `459af970eb9ec1bcdcf6cf1332e18717d1d92eb3` |
| 目标树 | `b4e0086a190446c1d93fcc5ff25c7fc0ad575056` |
| `algos/BC.py` | `e012d5581317620d22025995e13558d15233fa54` |
| `algos/CQL.py` | `c2a47bbf930839e58f0e56758dcca57a2364a975` |
| `algos/DT.py` | `c9ba5c56a46292abeef0a9b028967f034f0f4d73` |
| `algos/DeFog.py` | `c6eb51da3b6615123bb1206df55b004cba185691` |
| `algos/RBC.py` | `46440e6dfbcdbfbd32956c0eaae66af76c8153ae` |
| `algos/RDT.py` | `85237dad6487e6d2003b44cfa7d5a7a5796192f8` |
| `algos/RIQL.py` | `b9f5bb120ac803d8c3c872d1fa72677c1660d215` |
| `algos/UDT.py` | `e3436d7c9c42039145b5323d52b927f4df2b0f31` |
| `algos/UWMSG.py` | `7a51d748028a0aa8aeb4ce124d437d69365543e9` |
| `tests/test_training_exit.py` | `4765cde216a344d65b7bd1d2f8ac3ecf1bfa165a` |

### 2. CPU 专项测试

使用现有 `offline_rl` 环境，进入独立开发区根目录。以下三段按顺序运行，分别记录外层退出码。每段均应返回 0。若外层命令失败或结果不符，停止并回报，禁止现场修复或安装依赖。仅用临时目录、合成数据及模拟任务。禁止使用 GPU、真实样本、已有权重或历史缓存，禁止启动正式训练或评估。

```bash
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m unittest discover -s tests -p 'test_training_exit.py' -v
```

预期 3/3 通过，无跳过。覆盖九算法的训练成功、训练异常和旧版 eval_only 的成功与异常，共 36 个子用例。核对成功时正常返回，异常时保留原异常对象和完整调用栈，日志内无虚假完成标记。

### 3. 实测训练入口的进程退出码

以下父进程按顺序运行 18 个短子进程，用真实的命令行解析和项目日志，进程内先将 train 替换为模拟函数。每个算法的 ok 子进程应返回 0，error 子进程故意触发 RuntimeError，应返回 1。父进程核验日志和标准错误后应返回 0。使用临时目录，不写工程。若某个子进程无法导入或未生成日志，报告对应阶段，不得把导入失败当作通过。

```bash
(
  unset PYTHONOPTIMIZE
  export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python -B - <<'PY'
import os
import subprocess
import sys
import tempfile
from pathlib import Path

child = """
import importlib
import sys

module = importlib.import_module("algos." + sys.argv.pop(1))
mode = sys.argv.pop(1)

def probe(config, logger):
    logger.info("probe-start")
    if mode == "error":
        raise RuntimeError("TRAIN-003 deliberate error")
    logger.info("probe-end")

module.train = probe
module.main()
"""

failure = "RuntimeError: TRAIN-003 deliberate error"
for name in "BC CQL DT DeFog RBC RDT RIQL UDT UWMSG".split():
    for mode in ("ok", "error"):
        with tempfile.TemporaryDirectory() as folder:
            cmd = [sys.executable, "-B", "-c", child, name, mode,
                   "--env", "hopper-medium-replay-v2", "--device", "cpu",
                   "--use_wandb", "0", "--seed", "2", "--corruption_seed", "13",
                   "--corruption_mode", "random", "--corruption_tag", "obs",
                   "--logdir", folder]
            result = subprocess.run(cmd, capture_output=True, text=True,
                                    env=dict(os.environ, LOG_FORMAT="log"))
            print(name, mode, result.returncode, flush=True)
            path, = Path(folder).rglob("log.txt")
            log = path.read_text(encoding="utf-8")
            assert "probe-start" in log
            if mode == "ok":
                assert result.returncode == 0 and "probe-end" in log
                assert "Traceback" not in log and failure not in result.stderr
            else:
                assert result.returncode == 1 and failure in result.stderr
                assert "probe-end" not in log and log.count(failure) == 1
                assert "Traceback (most recent call last)" in log and "in probe" in log
PY
)
```

### 4. 完整回归与回执

```bash
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m unittest discover -s tests -p 'test_*.py' -v
```

- 全套含新增专项，预期 49/49 通过，无跳过。上一步的 18 个进程独立计数。复核独立开发区的 HEAD、树、工作区与索引。原工程保持原样。
- 记录起止版本和同步方式、变更文件核对结论、环境版本、外层退出码、通过与跳过数、正常和失败子进程数量及退出码、日志保留情况和未覆盖项。禁止上传路径、机器信息、逐行输出、堆栈、数据、权重或缓存。
- 回传前复核远端与任务文件对象 ID。仅通过连接器在 `codex-sync` 一次更新 [PROJECT.md](PROJECT.md) 并追加 [LOG.md](LOG.md)。符合预期记 `REPORTED`，受阻记 `BLOCKED`，回读验证后停止。不要开始批处理脚本或其他修复。
