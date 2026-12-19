# 当前任务

## DATA-002 · 统一九个算法的训练输入与干净参考

**状态** `READY`。按 [AGENTS.md](AGENTS.md) 用连接器读取同一提交的四份协作文档，核对 [PROJECT.md](PROJECT.md) 和 [LOG.md](LOG.md)。记录读取提交与任务文件对象 ID，按任务编号和对象 ID 查重。已有同版回执或状态不符时停止。[DATA-001](https://github.com/yaoruofeng0914/Offline_RL/blob/1d68ac223e1564dcf59683cd708591f484d7d66e/collab/TASKS.md) 已验收。

仅同步 [dev 提交 f11247a](https://github.com/yaoruofeng0914/Offline_RL/commit/f11247a188ac5117409d184d02d5c46cae94d448)，运行 CPU 小测试，再只读核对九个环境的本地干净输入。改动见[公共加载函数](https://github.com/yaoruofeng0914/Offline_RL/blob/f11247a188ac5117409d184d02d5c46cae94d448/utils/dataset_io.py)和[数据加载测试](https://github.com/yaoruofeng0914/Offline_RL/blob/f11247a188ac5117409d184d02d5c46cae94d448/tests/test_dataset_sources.py)。不改代码或依赖，不训练、评估真实模型或运行后台任务。不调用真实污染流程，不读取、生成或清理污染缓存。不下载、复制或上传任何数据或权重。

### 1. 同步独立开发工作区

| 核对项 | 期望值 |
| --- | --- |
| 代码分支 | `yaoruofeng0914/Offline_RL` 的 `dev` |
| 唯一父提交 | `5c3ff727e61e392b0d803857dae804a70d271596` |
| 目标提交 | `f11247a188ac5117409d184d02d5c46cae94d448` |
| 目标树 | `a330e3029b5632d1cf5bcb21ffc6de06f6b76155` |
| `algos/BC.py` | `09890ca24a48819e92392369cfabe0a9d9488e51` |
| `algos/CQL.py` | `73f66f332ceef600447f7ba06ff706e6dd421f2e` |
| `algos/DT.py` | `486257f55b5c74adc88b1c8cf2f922b6f40aa0ac` |
| `algos/DeFog.py` | `e8d6af3cfcb3a75e9f6f5ced6bd021d011967b3e` |
| `algos/RBC.py` | `35425155175deb1e53a851707f816c9f66e31c5a` |
| `algos/RDT.py` | `e76474417281ca9cf2ec0b5280cf4e45bd0b296a` |
| `algos/RIQL.py` | `635de76db17094906e7e9b3874ec54819b3b087b` |
| `algos/UDT.py` | `d09e6f3ca395f995a85692f8def06a2e26abd3a6` |
| `algos/UWMSG.py` | `b928bd04613a70e9fbb429e2e5b224f2a7821826` |
| `tests/test_dataset_sources.py` | `fecc1934a287d68505a968fed31cd7d8c10ef5f8` |
| `utils/dataset_io.py` | `7fa35057ac49b6782a825d7575fcea14b173aa2a` |
| `utils/dt_functions.py` | `e4a313a7346998656f307ecbe8d3a47d328c9c70` |
| `utils/dt_functions_UDT.py` | `30b4b451634995c2f25849e3d5d2ffcfcf9cd347` |
| `utils/functions.py` | `4a98046d2a396a6c29a9fd68a70a8011e0806002` |

先只读记录原工程 HEAD、索引和工作区状态，保留原工程全部改动。仅在学校端已有的 `Offline_RL-dev` 操作，确认远端、分支正确，工作区及索引干净。已在目标版则跳过快进。若在表中父提交且缺少目标对象，可运行 `GIT_TERMINAL_PROMPT=0 git fetch --no-tags --no-recurse-submodules origin refs/heads/dev`。如有网络限制，可按正常流程申请单次授权。核对父提交、树、14 个变动文件及对象 ID，执行 `git -c submodule.recurse=false merge --ff-only f11247a188ac5117409d184d02d5c46cae94d448`。如版本或改动范围不符，保留现场并报告。禁止重置、强推、复制旧工作区改动或向代码分支提交。

### 2. CPU 小测试

在独立开发工作区根目录使用已有 `offline_rl` 环境。测试使用合成输入与临时文件。检查每条命令的退出状态。

```bash
bash -n train_UDT.sh
(
  export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python -B -m unittest discover -s tests -p 'test_*.py' -v
)
```

- 预期数据加载 4 项、十轮留存 7 项、固定轮次 8 项、六基线 7 项、评估开关 5 项、配置 4 项，共 35/35 通过，无跳过。核对退出码和实际测试数。若有失败或跳过，停止进入真实数据检查，报告原因，不自行放宽加载限制或修复。
- 新测试在污染函数入口拦截，核对 9 个算法 × 9 个环境 × 2 种训练污染 × 3 个分量共 486 组训练、评估和干净参考路径。Kitchen 用两条顺序相反的模拟轨迹对照，检查奖励、受扰位置和干净参考。另测临时 NumPy PT 的独立读取、文件缺失和环境关闭。

### 3. 真实输入只读核对

以下命令只用于已确认来源的本地干净数据。先确认 `offline_rl` 与九个环境的本地输入都在原有位置。使用 CPU，每个环境只实际加载一份输入。只调用配置构造和干净加载函数。不要用真实数据调用训练、评估或攻击入口。无需加载任何模型。若存在异常，记录已完成项和失败阶段，保留现场，不下载、替换或重新生成文件。

```bash
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B - <<'PY'
import sys
from pathlib import Path
import h5py
import numpy as np
sys.path.insert(0, "tests")
from test_dataset_sources import ALL, RATIOS
from utils.dataset_io import resolve_dataset_path, load_clean_dataset

assert len(ALL) == len(RATIOS) == 9
fields = ("observations", "actions", "rewards", "terminals", "timeouts")
counts = {"paths": 0, "pt": 0, "hdf5": 0}
for name, ratio in RATIOS.items():
    reference = None
    for module in ALL:
        for evaluate in (False, True):
            cfg = module.TrainConfig(env=name, device="cpu", use_wandb=0,
                                     eval_only=evaluate, corruption_mode="random", corruption_tag="obs")
            assert cfg.sample_ratio == ratio and cfg.dataset_path
            root = Path(cfg.dataset_path).expanduser()
            expected = (root / "original" / (name + ".hdf5") if ratio == 1.0 else
                        root / "datasets" / f"{name}_ratio_{ratio}.pt")
            path = Path(resolve_dataset_path(cfg))
            assert path == expected and path.is_file() and path.stat().st_size > 0
            if reference is None:
                reference = path
            assert reference.samefile(path)
            counts["paths"] += 1
    data = load_clean_dataset(cfg)
    n = len(data["rewards"])
    assert n and all(len(data[key]) == n for key in fields)
    if ratio == 1.0:
        with h5py.File(str(reference), "r") as src:
            for key in fields:
                for start in range(0, n, 8192):
                    section = slice(start, start + 8192)
                    a = np.asarray(data[key][section])
                    b = np.asarray(src[key][section])
                    assert len(src[key]) == n and np.array_equal(a.reshape(len(a), -1), b.reshape(len(b), -1))
        counts["hdf5"] += 1
    else:
        counts["pt"] += 1
    del data
assert counts == {"paths": 162, "pt": 6, "hdf5": 3}
print(counts)
PY
```

预期九个算法 × 九个环境 × 训练与评估两种配置，共 162 次路径核对均指向对应环境的同一文件。MuJoCo 0.1、Adroit 0.01 共六份 PT 可加载。Kitchen 1.0 的三份 HDF5 与原始文件中观测、动作、奖励、终止及超时五个字段逐行一致。此步骤不判定历史缓存适用性。

### 4. 回传后停止

复查独立工作区版本、树、索引与工作区，并核对原工程状态不变。再次检查协作分支和任务文件对象 ID。只在 `codex-sync` 上通过连接器一次更新 [PROJECT.md](PROJECT.md) 并追加 [LOG.md](LOG.md)。记录 UTC 时间、DATA-002、读取提交、任务对象 ID、同步方式、实际起止版本、目标树及文件核对结论、环境版本、各组通过与跳过数、路径及读取检查汇总、工作区状态和未验证项。全部通过记 `REPORTED`，遇阻记 `BLOCKED`。只传脱敏摘要，省略绝对路径、机器信息、逐行输出、样本与数据指纹。回读验证后停止。
