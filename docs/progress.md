# 开发交接

先按 [AGENTS.md](../AGENTS.md) 直查远端 `work` 并核对本地。实际 HEAD 取自 Git。设计理由和重评条件见[架构取舍](architecture.md)。

## 当前事项

- **本批基线**　`bf8fdc1`。最新提交按上方 Git 核对。
- **当前批准**　为 Knuth CLI 实现 ACP V2，包含必要的共享运行时增强和协议验证。
- **已完成**　按会话工作目录执行内置工具并确认审批目录，见 `concurrent_workspaces`、`command_approval`。
- **已完成**　直接插入与提交同一事件，恢复投影和慢订阅补齐，见 `direct_insertion`、`subscribe_from`。
- **已完成**　编辑器可发现已初始化会话、复用会话装配并开启写入审批，见 `discovery_reads_live`、`editor_approvals`。
- **已完成**　Actor 接受中断后丢弃迟到的模型结果，取消单次模型请求，见 `interrupt_before_queued_step_completion`。
- **已完成**　[ACP V2](acp.md) stdio、会话、流式消息、工具与审批、重试及恢复，见 `acp_v2`。
- **已完成**　编辑器本地命令、重试回执和用量恢复，见 `acp_v2_local_commands`。
- **已完成**　新建和恢复时支持追加或覆盖系统指令，见 `acp_v2_system_instructions`。
- **已完成**　共享策略可按会话限制写入、确认工作区外访问并复核授权目标，见 `workspace_access`。
- **已完成**　支持额外工作区目录和跨目录确认，恢复时重新指定范围，见 `acp_v2_extra_roots`。
- **已完成**　可预查会话选项、初始化和运行中切换只读，见 `acp_v2_session_options`、`acp_v2_changing_mode`。
- **已完成**　运行时和编辑器可单独停止一个工具并继续并行任务和下一步，见 `cancel_one_invocation`、`acp::tool_cancel`。
- **已实测**　编辑器读取版本、批准改码和运行 Bash 测试，终端接续后回到编辑器，重试不重复执行，见 `acp_v2_edit_test_and_continue`。
- **已完成**　SQLite 支持用户标题和独占软删除，旧结构首次修改时迁移，见 `session_metadata_edits`。
- **已完成**　编辑器可重命名和软删除活跃及已关闭会话，见 `acp::history`。
- **已实测**　缺少模型配置时握手和发现仍可用，图片及资源跨模型重放，私有标注和重试键不传给模型，见 `acp::content`。
- **已实测**　等待授权时强杀进程，重开拒绝执行缺少工具回执的会话，仍可管理历史，见 `acp_v2_lost_tool_receipt`。
- **已完成**　会话发送错误保留未送达事件，常规回复无需内嵌事件大小，见 `send_failure_keeps_the_event`。
- **下一步**　完成 ACP V2 互操作和回归验收。F6、11B 和 12D-2 不在本批范围。
- **后续文件工具候选**　超长单行超过读取上限时获取版本，长行 diff 裁剪时保留实际变化位置。本轮只记录。

只在这里简记当前范围、进度和下一步。用户确认才算已批准，部分实施要注明缺口。已提交只说明有本地提交，已推送需远端证据。历史批准不延伸到新任务，后续功能或语义变化随同一提交更新相关条目，不追加逐轮日志。

## 已落地能力

提交以 Git 历史为准。末列是定向测试过滤词示例，在根目录运行 `cargo test --locked --workspace <过滤词>`。源码和测试入口不等于当轮复测。

| 能力 | 提交 | 测试过滤词 |
|---|---|---|
| 输入身份、撤回、确认接收、失败隔离、限定中断 | `9dfa99d` 至 `82c124d` | `interrupt_after_natural_end`、`dispatch_failure_consumes` |
| 一次重放及每 Loop 归并 | `0003073`、`1053c83` | `input_policy_replay` |
| SQLite、提示初始化、交互默认保存 | `976e0fc`、`17d816e`、`f726ba2` | `sqlite_crash_recovery`、`resume_requires_a_committed_prompt`、`chat_persists` |
| 12A–12D-1 工具义务、恢复准入、Turn 进度、只读检查 | `a455a54`、`95847ce`、`b4864ce`、`ec15047` | `sqlite_create_matches_fresh_replay`、`sqlite_unanswered_tool_call`、`inspection_requires_owner` |
| Anthropic SSE、Responses 工具批次校验 | `d671ab9`、`15de9b4` | `tool_batches_require`、`tool_batch_checks_identity` |
| 当前工作区会话按最近工作排序、可选预览、恢复原文、消费回显、未确认及失败标记 | `3cc9c92`、`a5f75fa`、`2ad4fab`、`1706b83`、`4ab549c` | `preview_is_one`、`restored_echoes`、`unconfirmed_turns_are_marked` |
| P2 管道输出和等待归属 | `e948537` | `only_the_consuming_turn` |
| F1 默认注册表文件修改互斥 | `7c6eb6b` | `tools::fs::tests::mutations`、`sqlite_same_step_edits` |
| P3A 按工具能力限制 AcceptEdits | `6153012` | `policy_checks_all_capabilities`、`accept_edits_denials` |
| P4A TUI 文件写入参数预览 | `8d5a6f5` | `preview` |
| F2 目录、文件模式与内容搜索 | `9542511` | `exploration` |
| F3 读取版本、受保护的修改、成功 diff | `d170177`、`0a46535`、`0e4a221` | `versioned_reads`、`tools::fs`、`reliable_edits`、`sqlite_after_write`、`file_diff_only` |
| F4 Bash 实时执行 | `32147c2`、`8575a55`、`24bc532`、`6f7e600` | `tools::bash`、`tool_progress`、`bash_progress`、`bash_rows` |
| F5 一次性命令授权 | `b277a86`、`71d6e22` | `command_approval`、`ask_fails_closed`、`approval_requires`、`ask_python` |
| grep 忽略大小写、上下文及文件列表 | `8b07d5e` | `grep_context`、`exploration` |
| 交互端状态、用量、工具及技能 | `47edee5` | `local_command_completion`、`session_usage` |
| 项目路径补全 | `b9d8d71` | `path_selection`、`path_choices`、`exploration_reports_links` |
| 交互式命令菜单、流式回复、工具回执和队列撤回 | `git log -1 --grep="^Refresh interactive chat"` | `interaction_tests`、`path_selection`、`bash_rows` |
| 当前目录按首条输入或 ID 查找会话、结果限量 | `git log -1 --grep="^Filter saved sessions"` | `session_search`、`preview_is_one` |

## 证据及限制

以下为当时的实验摘要，原始轨迹未随文档入库。

- **11B，原会话实测，未实施修复。** 在 `e948537` 的仓库外副本仅让 Faux 分片并记录请求。真实 Rust TUI、PTY、SQLite WAL，无工具或故障注入。M0 长回复中排队 A，空框 Ctrl+D 退出码 0。序号 5 接收 A，6 为 SessionEnded(Success)，M0 缺 Step 和 Turn 结束，A 仍待处理。恢复只追加 7 SessionStarted，无请求。8 接收 B，9 启动 A，13 启动 B，B 看到了 A 的回答。A、B 接收相隔 6.426591 秒，分两轮，共 18 个事件，完整性通过。与归并无关，未测写副作用。
- **P2，原会话实测。** 管道已按本次输入匹配输出和完成，旧 Pending 的 read_file 仍可执行。Ctrl+C 另议。不要把输出过滤当成跨重启执行许可。
- **F1，已实测。** `e948537` 基线 402 项通过。屏障使同 Step 两次编辑都读到 `timeout=30 retries=2`，SQLite 两条成功回执却只留下 `timeout=30 retries=5`。修复后 Faux 与 SQLite 核对得到 `timeout=60 retries=5`。两种获锁顺序、冲突、取消、丢弃等待任务和失败释放均验证，工作区 406 项通过。互斥不保证模型顺序，取消不能证明未写入。
- **P3A，已实测。** 修复前 Bash 和 Python 均写出临时标记并返回成功。修复后四种模式各验证 16 种能力组合，拒绝项均未进入工具实现。Faux 与 SQLite 验证同一 Turn 中两条拒绝回执和四条成功回执，继续编辑、读取、加载 Skill 并完成回答。以更宽权限重开后回执不变，未重做工具。
- **P4A，已实测。** 仓库外 Faux 分片与真实 PTY 在 JSON 闭合前从仅显示 Working 变为显示文件名、正文开头和参数字节数（46 至 20,046）。取消、断流、报错均未派发，正常完成只写一次，管道和 SQLite 恢复无临时预览。本地 SSE 验证 Anthropic 残缺 JSON 不派发、ReadOnly 拒绝后继续，Responses 两组交错参数对应各自文件与回执。工作区 412 项通过。
- **F2，已实测。** [Faux 集成测试](../crates/knuth-kit/tests/exploration.rs)在 ReadOnly、AcceptEdits 下各跑一轮 SQLite 会话。目录错误后继续，从列表取目录查测试文件，从错误文本搜索结果取随机源码路径和行号给 read_file，再从源码提取符号查两处引用。每轮 7 步、6 条有效回执，未调用 Bash 或 Python。工作区 420 项通过。Faux 根据真实上下文构造下一次调用，未验证真实模型的自主选择。
- **F3 基线实测。** `9542511` 原生 Rust 默认工具读取 [dev] 后外部改为 [prod]，仍把 timeout 从 30 改到 60。新增同值的 [prod] 后 replace_all 同时修改两节。两次都返回成功。
- **F3 版本，已实测。** 两个反例、保留 mtime 的内容变化及仅追加注释均拒绝。批量匹配、重叠拒绝、编码、空文件、并发新建、分段读取后显式覆盖、删除和两种获锁顺序有回归。Faux 与 SQLite 中同 Step 两笔 V0 只有一笔成功，重读后完成另一笔，最终 timeout=60 retries=5。外部修改再恢复，旧版本调用冲突，磁盘保持外部内容。
- **F3 回执，已实测。** 仓库外本地 SSE 驱动真实 Concise PTY 和管道。读取经默认 Hook 截断后取版本，一批改两处、拒绝旧版本、显式覆盖长文件。SQLite 四条回执，两份成功变更各 227 字节 11 行、471 字节 22 行（截断）。外部再改后恢复，两份变更与实时逐行一致且各显示一次，未重写或请求模型。ReadOnly 拒绝、预览中取消无写入。Rust SQLite 测试在写后取消或令 Hook 超时，文件已变，回执及历史无成功 diff。工作区 431 项通过。
- **F4 基线实测。** `0e4a221` 本地 SSE 驱动真实 PTY。脚本向 stdout、stderr 各写一段无换行文本并等待放行，600 ms 后仍只有 Running，放行后两路输出才出现在退出码 7 的回执中。
- **F4 工具与进度，已实测。** `32147c2` 双路各约 2 MB、无换行、控制字符、跨块 UTF-8、忽略 TERM 的后代及继承管道。进度测试见 [bash_progress](../crates/knuth-kit/tests/bash_progress.rs) 和 `tool_progress`。同 Step 重复调用 ID 由 InvocationId 区分，Faux 根据真实错误回执补齐 fixture。慢订阅者收到全部三条回执，恢复未重跑。ReadOnly 和 AcceptEdits 无执行、无输出预览。
- **F4 展示，已实测。** 本地 SSE、真实 CLI 与 SQLite 对照。放行前 PTY 能看到中文 stdout 和 stderr，静默命令显示运行计时，拒绝时无运行行。双路持续输出时 Ctrl+C 到中断提示一次约 0.21 秒，只有一条 Cancelled 回执。重定向 stdout 放行前为空，终端 stderr 有进度。退出码 7 的最终结果在实时和恢复各显示一次，重开只增加会话开关事件。工作区 440 项通过。
- **F4 定向复核，Linux 实测。** `24bc532` 在外壳已回收、后代仍持管道时取消，返回 Cancelled 后同组后代仍写出标记。修正后 `cancel_during_pipe_drain_after_leader_exit` 通过。仓库外跟踪两种退出时序均见组 TERM、约 200 ms 后组 KILL、回收组长，未写出标记。Faux 双路洪峰一次 2,054 次有效读取，订阅端 40 个快照，退出码 17 和 stderr 末尾原因进入回执。慢订阅恢复后收到新快照和前后两轮回执。后处理期间取消只保留取消提示，已写文件仍在。
- **F5 策略，已实测。** [Faux 与 SQLite](../crates/knuth-kit/tests/command_approval.rs) 用同一模型 ID 发两条命令，Hook 改写一条，逆序回复后只执行被允许的实际参数。三个请求在通道积压时中断，旧许可不能放行下一轮 Python。恢复六条回执，外部改动保留，没有再次询问。单元测试覆盖无应答端、断开和取消与允许同时就绪。
- **F5 客户端，已实测。** 仓库外本地 SSE 驱动真实 PTY，从 grep、读取版本、修改登录判断、补测试到授权 Bash 运行 unittest，SQLite 五条成功回执。并行命令重复输入前一短码未放行，长命令翻页、Python 允许与拒绝、取消、管道及单次模式均已核对。恢复不执行旧命令，重新提出同一命令再次询问。等待时杀掉 CLI，缺回执沿用 12B 阻止恢复。工作区 445 项通过，未使用付费模型。
- **基础功能，已实测。** 两种受限模式用实际 grep 命中驱动读取。本地 SSE 与真实 PTY 核对 /st 加 Tab、/usage、/skills、/tools、/help，零请求且 SQLite 事件不变。两轮模型用量合计 42，首轮及重开均为 21。 PTY 选中含空格的中文路径，第一次回车无请求，第二次只发送带路径的消息。F5 登录修复、并行审批和管道拒绝回归通过。
- **历史查找，已实测。** 临时项目三段交互会话，六次列表查询覆盖 ID、预览范围外的中英文、最近工作顺序与限量、隐藏输入、跨目录和未命中。查询前后事件相同，没有新增模型请求。整批工作区 452 项通过。
