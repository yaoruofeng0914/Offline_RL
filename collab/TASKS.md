# 当前任务

## GPU-002 · 验证 Codex 能否在学校主机上执行最小 CUDA 运算

**已知结果** 原生 SSH 激活 `offline_rl` 后能在 RTX 3090 上求和得到 3。GPU-001 中 Codex 进程看不到受检 NVIDIA 设备节点。希望确认能否从 Codex 启动相同计算，并记录成功所需的执行条件。

**接收** 用户发起同步后，通过 GitHub 连接器读取 `yaoruofeng0914/Offline_RL` 的 `codex-sync` 分支。按 [同步约定](AGENTS.md) 记录读取提交、任务文件对象 ID 并查重。仅处理本编号且 [项目状态](PROJECT.md) 为 `READY` 的任务。

### 检查步骤

1. 在学校主机当前 Codex 会话的默认执行环境中运行下方固定命令。若已看到目标卡且求和成功，直接回传，省略第二次运行。
2. 若 GPU 仍不可见或计算失败，而且本机政策允许申请单次命令审批，通过 Codex 内置审批流程，仅对下方同一条命令申请一次在主机环境中执行的许可。提示用户用途是核对 CUDA 可见性。保持完全相同的 Conda 环境、命令和工作目录。审批未获准或不可用时，记录限制并停止运行命令，不调整设置、不寻找绕过办法。
3. 分别报告每次实际执行的上下文、设备节点可见性、PyTorch 版本、CUDA 可用性、GPU 数量、型号、张量设备与求和结果。若两次执行未能保持一致，明确说明差异。只报告有证据的结论。

```bash
conda run -n offline_rl python -B -c '
import os, torch
print("nodes", [os.path.exists("/dev/" + n) for n in ("nvidia0", "nvidiactl", "nvidia-uvm")])
ok = torch.cuda.is_available()
print("torch", torch.__version__, "cuda_available", ok, "count", torch.cuda.device_count())
if ok:
    x = torch.tensor([1, 2], device="cuda:0")
    print("device", torch.cuda.get_device_name(0), x.device, "sum", x.sum().item())
'
```

### 回执与边界

- 通过条件为实际在 RTX 3090 的 `cuda:0` 上求和得到 3。注明默认执行通过、单次审批后通过、检测失败或未能验证。不要将 SSH 结果当作 Codex 测试结果。
- 只在 [反馈日志](LOG.md) 追加脱敏结果，并更新 [项目状态](PROJECT.md)。记录时间、读取提交、任务文件对象 ID、审批情况、各项结果和建议。状态使用 `REPORTED` 或 `BLOCKED`。仅提交这两份文档至 `codex-sync`，回读后停止。
- 不使用 sudo，不改权限或沙箱配置，不申请长期授权，不安装依赖，不修改实验工程，不运行模型训练或评估。不得发布原始终端输出、主机信息、凭据或本地路径。
