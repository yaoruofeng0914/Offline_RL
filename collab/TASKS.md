# 当前任务

## GPU-003 · 单次审批下的 CUDA 检查

**目标** 只完成 [GPU-002](https://github.com/yaoruofeng0914/Offline_RL/blob/ef88084dccb0507d01be6f17834fef6de0f0df10/collab/TASKS.md) 尚未执行的第二项检查。原生 SSH 已成功，默认沙箱中 GPU 不可见。不要重复默认沙箱测试。

**前提** 用户明确发起 GPU-003 后，按 [同步约定](AGENTS.md) 从 GitHub 连接器读取同一版本的四份协作文档，核对任务状态和编号，记录读取提交及任务文件对象 ID，检查是否已有回执。

1. 仅当当前会话允许向用户申请单次命令审批时，通过 Codex 内置审批流程，为下方命令申请在学校主机环境执行一次。向用户展示完整命令，说明仅核实 PyTorch 能否识别目标 GPU 并执行小张量求和。不要申请永久权限、命令前缀规则或整场会话授权。
2. 只有本次命令获准后才执行一次。若审批不可用或未获准，记录 `BLOCKED`，不要运行其他命令代替。不得调整权限配置、切换主机、使用 sudo、安装软件、变更工程、启动训练或评估。
3. 核实 `cuda:0` 对应 RTX 3090，求和结果为 3。只记录此次实际结果，区分“未执行”和“已执行但 CUDA 不可用”。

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

**回执** 在 [反馈日志](LOG.md) 追加任务编号、UTC 时间、读取提交、任务文件对象 ID、审批是否可用及是否获准、是否执行、设备和求和结果。只在 [项目状态](PROJECT.md) 更新本次结果和下一步。已执行记 `REPORTED`，未执行记 `BLOCKED`。禁止公开身份信息、主机路径、截图、凭据或原始终端输出。通过连接器只提交上述两份文档至 `codex-sync`，回读并停止。
