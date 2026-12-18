# 当前任务

## EVAL-001 · 同步评估开关修复并做 CPU 小测试

**状态** `READY`。先按 [AGENTS.md](AGENTS.md) 读取同一提交的四份文档并查重。以 [PROJECT.md](PROJECT.md) 和 [LOG.md](LOG.md) 的最新状态为准。已有同版本回执则停止。

研究端已在 [dev 提交 a09b141](https://github.com/yaoruofeng0914/Offline_RL/commit/a09b14119f6735852a6a3605031d10f3e65227ba) 完成修改。实验端只同步该提交并复测，保留原工程、main 和本地实验文件。不要重复改代码、另建代码提交、安装依赖、加载权重或数据集、训练或运行正式评估。

| 核对项 | 期望值 |
| --- | --- |
| 仓库 | `yaoruofeng0914/Offline_RL` |
| 分支和独立工作区 | `dev`，`Offline_RL-dev` |
| 原版父提交 | `a946e0029de2aa1ec1947f760b8ab2a78afad974` |
| 目标提交 | `a09b14119f6735852a6a3605031d10f3e65227ba` |
| 目标树 | `ff2ee9716d1dcbc10b9e90c4b42a1cc874a51cc8` |
| `utils/dt_functions.py` | `19fa18b1e3d432620136f086bf14039adbee485f` |
| `utils/dt_functions_UDT.py` | `3c8bf0e5ec39066fdbd6efcccec47c7e519e8301` |
| `tests/test_eval_attack.py` | `0f4712e78228f2b5d0ee31a7192e5162bdc1956a` |

### 1. 只同步这一次改动

- 通过连接器确认远端 dev 指向目标，父提交和三项差异与表格一致。确认学校端原工程状态，独立工作区属于同一仓库、本地分支为 dev，工作区与索引干净。HEAD 已是目标就直接复测。若为上表父提交则只允许快进。其他状态保留现场并报告。
- 在独立工作区优先使用已有目标对象，缺失时可执行 `GIT_TERMINAL_PROMPT=0 git fetch --no-tags --no-recurse-submodules origin refs/heads/dev`。核对目标提交、父提交、树和三项变更后，用 `git -c submodule.recurse=false merge --ff-only a09b14119f6735852a6a3605031d10f3e65227ba`。不拉取其他分支，不切换原工程，不推送代码。
- 若终端 Git 无法直连，允许通过连接器按目标提交读取表中三份文件及 Git 提交元数据。按原字节核对三个 blob，两个已有源码文件末尾都没有换行。使用临时索引，依次用 `git read-tree` 读取父提交的树，再用 `git update-index --add --cacheinfo`（文件模式均为 `100644`）和 `git write-tree` 生成并核对目标树。只在临时索引操作时指定 `GIT_INDEX_FILE`。可用 `git hash-object` 存入已核对的原始对象。此提交未签名，author 和 committer 使用元数据中的原始身份、Unix 秒和 `+0800`，提交消息末尾无换行。按标准 Git 格式核对 commit 哈希，完全匹配后才导入原提交并快进。不要将身份信息写入回执。任一哈希不符则停止，不制造替代提交，不覆盖工作区。

### 2. 小范围调试

在独立工作区根目录、已有 `offline_rl` 环境中运行。测试仅使用 CPU、单步模拟环境和合成输入。

```bash
MPLBACKEND=Agg python -B -m unittest discover -s tests -p 'test_eval_attack.py' -v
```

- 预期运行 5 个测试方法，全部通过且没有跳过。每个方法覆盖 DT/RDT 共用模块与 UDT 模块的 obs、act、rew，共 30 个组合。零测试或单纯导入成功不算通过。
- 关闭评估攻击后，即使指定 NSAOP 或传入外部攻击器，观测、执行动作和奖励均保持干净。开启时只扰动指定分量，原始环境回报始终为 1。测试固定首次触发，避免因随机未触发而误判。
- 运行后核对目标 HEAD、树、独立工作区与索引干净，原工程工作区和暂存状态未变。若失败，记录脱敏原因，保留现场，不自行扩大修改范围。

### 3. 回执后停止

只通过连接器更新 `codex-sync` 的 [PROJECT.md](PROJECT.md) 和 [LOG.md](LOG.md)，同一次提交记录 UTC 时间、任务编号、协作读取提交、任务文件对象 ID、代码 HEAD、实际同步方式、环境、测试数与结果、工作区保护结果和未验证项。通过记 `REPORTED`，受阻记 `BLOCKED`。只写脱敏摘要，回读确认后停止，不启动下一项。
