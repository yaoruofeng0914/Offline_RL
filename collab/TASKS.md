# 当前任务

## BASE-001 · 从 GitHub 原版建立独立开发工作区

**目标** 实验端从指定的 GitHub 提交检出一份干净的原版代码，保留旧工程和本地实验资产。此任务只建立和验证开发起点。

| 基线 | 期望值 |
| --- | --- |
| 仓库 | `yaoruofeng0914/Offline_RL` |
| GitHub 分支 | `main` 和 `dev` |
| 固定提交 | `a946e0029de2aa1ec1947f760b8ab2a78afad974` |
| Git 树 | `46106f2f597e1b084431094a081bb4962d17f5bb` |
| 原版跟踪条目 | 3011 个普通文件，4 个嵌套仓库引用（gitlink） |

### 操作

1. 用户发起后按 [同步约定](AGENTS.md) 查重，通过连接器在同一提交读取四份协作文档。确认 `BASE-001` 为 `READY`。核对 GitHub 的 main 与 dev 均指向上表提交。协作分支只接收回执。
2. 在 Stage 0 已核实的原工程中，只读检查仓库身份、当前 HEAD、目标提交和树、本地分支、已有工作区及磁盘空间。用不刷新索引的方式在本地比较原工程操作前后的 HEAD、工作区与暂存区状态。不要把文件清单或内容发到 GitHub。
3. 目标为与原目录同级的 `Offline_RL-dev`。新建独立 Git worktree，使用本地已存在的固定提交。只允许创建独立工作区及所需 Git 元数据和本地分支。示例在原仓库根目录执行，`dst` 必须事先解析为未占用的目标目录。

```bash
base=a946e0029de2aa1ec1947f760b8ab2a78afad974
dst="$(dirname "$(git rev-parse --show-toplevel)")/Offline_RL-dev"
git -c submodule.recurse=false worktree add -b dev "$dst" "$base"
```

- 仅在目标路径不存在（包括符号链接）且本地 dev 未占用时使用上述新建命令。若该独立工作区已存在且属于同仓库、本地 dev、固定提交及干净状态，直接核验复用。若本地 dev 已指向正确提交且没有工作区使用它，可省去 `-b` 并用已有 dev 作为检出目标。其他占用、权限或版本冲突应保留现场并反馈，不覆盖、不强制切换。若写入需授权，只能通过正常流程申请本次操作的权限。
- 不从原工程复制未提交文件，不对原工作区做 checkout、reset、restore、clean、stash、暂存或提交。无需 fetch 或 pull，不初始化嵌套仓库，不复制或链接本地数据集、权重、缓存、仿真资源和实验产物。原提交本就跟踪的文件随检出保留，不另行上传。

### 验收与回执

- 在新工作区核对 `git rev-parse HEAD`、`git rev-parse HEAD^{tree}`、`git branch --show-current`、`git status --porcelain=v1 --untracked-files=all` 和 `git diff --quiet HEAD --`。核对工作树和索引无改动、无未跟踪文件，文件实际完整检出，核对九个算法入口。按原提交核对 4 个 gitlink 的指针，不对其内部内容作运行验证。
- 核对旧工程工作区状态与之前一致。只通过连接器更新 `codex-sync` 的 [项目进度](PROJECT.md) 和 [反馈日志](LOG.md)。同一提交中写入 UTC 时间、任务编号、读取提交、任务文件对象 ID、代码 HEAD、树、分支、清洁状态、旧工程保护结果及未核实项。只提交脱敏摘要，完整通过记 `REPORTED`，受阻记 `BLOCKED`。回读远端后停止。
- 不修改源码、配置、依赖和历史，不推送本地代码或大文件，不运行实验，不进行第一项功能修改。
