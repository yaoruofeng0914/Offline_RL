# 当前任务

## GPU-001 · 核实实验端的 GPU 访问

研究端已从用户提供的 SSH 终端输出确认，主机在查询时可见一张 RTX 3090（24 GiB）。上次 Codex 终端未能与驱动通信。本任务只核查两种执行环境的差异，不预设原因。

**接收** 通过 GitHub 连接器读取 `yaoruofeng0914/Offline_RL` 的 `codex-sync` 分支，按 [同步约定](AGENTS.md) 记录读取提交和本任务文件对象 ID。只处理 [项目状态](PROJECT.md) 为 `READY` 且没有同版本回执的 GPU-001。无需克隆仓库。

### 只读检查

1. 在学校主机的 Codex 终端执行 `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader`。检查 `/dev/nvidia0`、`/dev/nvidiactl`、`/dev/nvidia-uvm` 是否可见及当前进程的读写权限。只报告设备可见性与权限摘要。记录 `CUDA_VISIBLE_DEVICES` 是未设置、为空还是已设置，不公开变量值。
2. 查找已有的 `offline_rl` Conda 环境。若存在，使用该环境的 Python 运行下方探测。若无此环境，记录“未找到”，不要用 base 代替。即使第一步失败，也独立检查此项。
3. 分开记录 GPU 管理工具能否查询设备、PyTorch 能否看到 CUDA、一次极小张量运算是否返回 3。若命令执行被限制，记录限制和未完成项，不推断驱动损坏。不要调整权限或切换到其他主机。

```bash
conda run -n offline_rl python -B -c '
import sys, torch
print("python", sys.version.split()[0], "torch", torch.__version__)
print("torch_cuda_build", torch.version.cuda)
available = torch.cuda.is_available()
print("cuda_available", available, "device_count", torch.cuda.device_count())
if available:
    print("device", torch.cuda.get_device_name(0))
    x = torch.tensor([1, 2], device="cuda:0")
    print("gpu_sum", x.sum().item())
'
```

### 回执与停止条件

- 在 [反馈日志](LOG.md) 追加 UTC 时间、任务编号、读取提交、任务文件对象 ID、各项检查结论、脱敏错误摘要及下一步。不要公开主机名、绝对路径、完整终端输出、设备标识符或凭据。
- 同步更新 [项目状态](PROJECT.md) 的本轮结果和下一步。已取得检查结果记 `REPORTED`，无法开展检查记 `BLOCKED`。保留 SSH 侧已确认的事实。只提交这两份文档到 `codex-sync`，回读确认后停止。
- 不使用 sudo，不修改本机工程、依赖、系统设置或驱动，不重启，不启动训练、评估或其他实验。除上述一次小张量求和外不运行计算负载。
