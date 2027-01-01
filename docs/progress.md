# 开发交接

先按 [AGENTS.md](../AGENTS.md) 直查远端 `work` 并核对本地。实际 HEAD 取自 Git。设计理由和重评条件见[架构取舍](architecture.md)。

## 当前事项

- **本批基线**　`c76a54b`。最新提交按上方 Git 核对。
- **本次授权已完成**　层级 AGENTS.md 第一期。CLI 和 ACP 共用按目标发现、逐调用写入检查和可重放的指令增量。未扩展至记忆、多 Agent、通用压缩或 ai crate。
- **[离线实测](../crates/knuth-kit/tests/project_instructions.rs)**　同批 3 项写入执行 1 项，拦下 2 项，3 条唯一回执，重开后只执行模型新提出的 2 项。跨目录 151 次请求完整保留 150/150 对逻辑前缀。共探测 451 个候选位置，首尾二级目录均为 3 个。二级写入的预检和锁内复核各 3 个。未测线上命中率。
- **验收**　SQLite 重放、扫描与审批中取消、读取失败恢复、同工作区不同会话、[ACP 和终端往返](../crates/knuth-cli/tests/acp/history.rs)及进程中断通过。默认工作区 552 项、全特性全目标 620 项通过，格式和严格 Clippy 通过。

### 上批前缀稳定性

- **范围**　分阶段保护 harness 的模型输入前缀，复用 ConversationState，保持 ai crate 不变。
- **进度**　已固定工具声明，保证系统提示更新和步骤提交先于请求。离线验证 100 次连续工具调用、跨轮与 SQLite 重开。ContextHook 只追加可持久化的提醒，ConversationState 记录重建原因与首处差异。CLI 与 ACP 的 `/usage` 同时展示输入缓存命中率与逻辑前缀保留率。
- **验收**　[离线用例](../crates/knuth-agent/src/harness/tests/sqlite/prefix.rs) 的 103 次请求完整保留 102/102 个前缀。本地三条模拟协议路径各 19 个请求，实发内容和重建边界一致，每条路径只有一次模型失败和两次工具声明变化导致失效，11 条工具回执均在。真实 PTY 重开后的 `/usage` 与 SQLite 独立核算一致。默认工作区 540 项、全特性全目标 608 项通过，格式和严格 Clippy 通过。未测线上命中率变化。

### 上批长会话实测

- **范围**　用 GPT-6.2 Sol 和 Claude Sonnet 5.6 在大型仓库实测长上下文、多轮开发，修复复现的问题。首要性能指标是缓存读取占全部输入 token 的比例，分母含缓存写入。
- **已完成**　修复缓存控制与计价、Sol 上下文窗口、重定向输出、审批中取消的回执，以及两种模型在工具参数中途截断时的用量与批次处理。Sol 抄错版本号时，编辑和覆盖均提示版本不匹配并要求重读，避免误报文件已改变。模型报错前若已有工具回执，后续会提醒模型省略的指令可能更新过需求，回退前应先核实。模型声明使用工具却未给出调用时报告错误，保留用量。主动退出时自动撤回队列仍按[架构取舍](architecture.md)的 11B 暂缓。
- **验收**　Django、CPython 六条主会话共 171 轮、932 次模型请求，缓存命中率 Sol 98.94%、Sonnet 98.04%。Go 复测和缓存对照另计。锁定依赖后默认工作区 535 项、全特性全目标 603 项、发布构建的 `acp_v2` 和 `session_init` 共 34 项通过。格式、严格 Clippy 和模型目录脚本的 11 项测试通过。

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
| 工具工作目录、会话装配、发现与审批 | `28dd89b`、`031c976` | `concurrent_workspaces`、`discovery_reads_live`、`editor_approvals` |
| 插入回执、订阅补齐和取消后阻断迟到响应 | `87b44c0`、`842c071` | `direct_insertion`、`subscribe_from`、`interrupt_before_queued_step_completion` |
| ACP V2 入口、会话、幂等提交、重放、本地命令与系统指令 | `e15167f`、`fb634bd`、`bc9a576` | `acp_v2`、`acp_v2_local_commands`、`acp_v2_system_instructions` |
| 额外工作目录与会话只读模式 | `096ebb1`、`c060643`、`22a2f12` | `workspace_access`、`acp_v2_extra_roots`、`acp_v2_changing_mode` |
| 按调用取消工具和对应审批 | `235c9bf`、`15027d3` | `cancel_one_invocation`、`acp::tool_cancel` |
| 用户标题、独占软删除与目录分页 | `7fe6e63`、`e3656f5` | `session_metadata_edits`、`acp::history` |
| 终端接续、附件和断线恢复验收 | `fd685ee`、`70a87d2`、`20b4b56` | `acp_v2_edit_test_and_continue`、`acp::content`、`acp_v2_lost_tool_receipt` |
| 缩小会话命令回复 | `489f134` | `send_failure_keeps_the_event` |
| 等待 Bash 的实际输出再测试带副作用的取消 | `c76fdf0` | `bash_progress_and_receipts` |
| 区分断开连接与客户端拒绝授权 | `521d2a9` | `acp_v2_disconnect_during_permission`、`acp_v2_peer_permission_error` |
| 成功和失败回执预算、会话内分页取回、大输出与完整差异 | `3a2b70a` 至 `473c073` | `tool_offload`、`output_store`、`tools::output`、`acp::output` |
| 双模型配置、跨模型工具配对、附件、截断与中断后续聊 | `6974663` 至 `c6b544e` | `invalid_historical_inputs`、`graceful_close`、`truncation_before_visible_output`、`sonnet_rechecks_preserved` |

## 证据及限制

以下为当时的实验摘要，原始轨迹未随文档入库。

- **真实模型验收。** 在 Linux 上用 `c6b544e` 的发布构建各跑 64 个场景，覆盖登录修复、权限、并发文件版本、大输出、终端、管道、ACP、附件、跨模型恢复与断流。首轮 126/128 通过。两组因模型额外申请命令或未拆分并行编辑而未达判据，按原条件独立复测均通过。两款模型都复现了 11B，发送新消息仍可能触发旧输入。补测确认以只读模式恢复时，旧输入发起的写入被拒绝。另用本地 SSE 跑 [ACP TCK](acp.md#复验)，工具模式 229 项通过、135 项跳过，纯文本 199 项通过、165 项跳过，均为 `CONFORMANT`。
- **ACP 运行时。** `9044a04` 将撤回的 `pin-project-lite` 升至 0.2.19。锁定依赖后，默认工作区 493 项、全特性全目标 561 项通过，格式和严格 Clippy 通过。另将 Bash 启动推迟 500 ms，两个测试构建各连续通过 5 次。
- **ACP V2 Preview 验收。** Linux 上的 22 项 CLI 端到端测试在调试和发布构建中均通过，各额外重复 10 轮共 440 次，无失败。上游实验性 TCK 0.6.0 在文件写入及 Bash 审批场景通过 229 项、跳过 135 项，纯文本通过 199 项、跳过 165 项，均为 `CONFORMANT`。跳过项包括未启用的登录、未协商的 V1 及未触发的功能，详见[复验说明](acp.md#复验)。
- **ACP 客户端。** 发布安装版与官方 Rust SDK 5.10.0 的 `v2_one_shot_client` 互通。本地 Anthropic SSE 验证授权拒绝、纯文本及本地命令，Responses 验证读取中文文件名、工具回执关联和流式回答。未接入付费模型或图形编辑器。
- **ACP 旧会话和并发。** 用 `bf8fdc1` 的终端创建会话，新版 ACP 改名、重放和续聊后切回新版终端，原 8 条事件和哈希一致。另在 6 个工作区发送 144 次请求，每条输入提交两次，按幂等键撤回 6 组，保留 66 条。重启重放后再重试 132 次，共 66 次模型请求。
- **等待 ACP 审批时断线。** 每轮打开 5 个会话，每个会话有 3 个并行审批，再关闭输入管道。修复前 525 条回执中有 2 条误记为策略拒绝。修复后 100 轮的 1,500 条 SQLite 回执均为取消，未写出文件或追加模型调用。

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
