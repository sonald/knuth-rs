# 架构取舍

[开发约定](../AGENTS.md) · [提交、证据和当前授权](progress.md)

## 已实现的执行模型

- **分层。** `ai` 适配模型协议，`knuth-core` 定义身份、事件和存储，`knuth-agent` 执行循环，`knuth-kit` 提供共享配置、策略、技能和 Hook，CLI 装配客户端。核心提供机制，应用注入策略，避免显示或配置变化牵动运行时。
- **身份。** Session 保存可延续的身份和历史，一次打开只占其中一段。当前单 Loop 由 Actor 串行管理状态，耗时操作异步送回。一次 Turn 可消费多条输入、包含多个 Model Step，每个工具调用有自己的 Invocation。任务、锁、通道和临时预览随运行结束而消失。
- **事实来源。** [EventLog](../crates/knuth-agent/src/event_log.rs) 先成功追加 Durable 事件，再应用并发布。新建后的实时执行和重放都通过 `apply_event` 从相同前缀得到相同的对话、待处理输入、工具证据和执行进度。Live 可丢，不能作为执行证据。重放不调用模型、不执行工具、不补成功回执。
- **保存。** 交互会话默认用[绑定会话及工作区的 SQLite](../crates/knuth-core/src/store/sqlite.rs)，新建非交互可用内存。CLI 确认系统提示提交后才能使用新会话，恢复沿用已提交提示。OSC 7577 只影响入口展示。
- **存储取舍。** SQLite 用独占锁保护运行中的会话，在 WAL 事务内读取链尾并追加事件，重放逐条校验。旧 JSONL 提案会重复这套工作。只有实际并发、部署或性能需求超出现有能力时，才重评存储。

## 输入与客户端

整轮取消或模型请求明确失败后，后续模型上下文用相应说明替代那一轮的用户指令，避免模型将未答复的指令与下一轮合并执行。依据已提交的模型取消、错误或在准备上下文、执行工具期间结束的回合判断。保留工具调用和回执配对、原始会话及重放。主动重试需重新提交指令，ACP 沿用同一个键只返回原回执。取消单个工具不撤销整轮，进程丢失也不推定为主动取消。

模型耗尽输出额度时，若尚未给出非空正文、图片或工具调用，后续模型只收到停止说明，略过原指令和未完成的推理。已有部分正文时保留指令和正文，便于续写。两种情形均保留原始回放、截断标记及模型已报告的用量。

历史中出现替代说明、已有消息后更改系统提示，或重新打开非空会话时，Agent 在请求选项标记历史已重建。恢复时工具定义来自当前注册表，旧定义未持久化。Sonnet 5.6 适配器据此在发送原生推理块时启用前缀校验的 `drop_block` 选项，让服务端略过与当前前缀不符的块。保留有效块和工具配对，不改原始事件。

旧版可能已把空输入或损坏的图片提交到会话，每轮重发都会被模型拒绝。默认[历史处理 Hook](../crates/knuth-kit/src/hooks/history.rs) 只在构建模型请求时用说明替代这类旧消息，连同失去附件的指令一起略过。有效图片旁的空白块单独略过。保留原始事件、回显、重试回执和当前输入。

[Actor](../crates/knuth-agent/src/harness.rs) 入队前分配 MessageId，提交 `MessageAccepted` 后确认接收。未消费输入可按 ID 撤回。启动 Turn 时，Loop 的 [InputPolicy](../crates/knuth-agent/src/hooks/types.rs) 取 FIFO 前缀，默认合并距首条不超过五秒的已排队普通输入，不额外等五秒。保留原文、ID 和 accepted_at，`AgentTurnStarted` 记录 trigger_message_ids 和有效消息，重放不重新归并。调度失败单独记录，后续输入可继续。

客户端自行管理等待队列时，可调用 `AgentSession::insert_input`。仅在空闲且没有旧 Pending 时一次性提交 `AgentTurnStarted`，内含单条消息 ID、有效内容及客户端的 `ClientSubmission`（来源、可选重试键、原始表示）。提交后立即确认，后续错误属于回合。重试去重由持有会话的客户端适配层按已提交记录索引。普通入队和旧事件不写这个字段，旧哈希保持不变。旧二进制不能校验带新字段的历史。

`resume_for_insertion` 在原有校验重放中构造客户端投影，失败须丢弃投影。拒绝含旧 Pending 的会话，避免重开后意外执行。慢订阅断开后可用 `subscribe(Some(next_seq))` 先补齐已提交前缀再接实时流，起点含自身。历史不占实时通道，Live 增量不重放。

会话 Actor 在处理模型结束消息时检查本 Step 的取消令牌。先接受的中断使随后到达的回答及工具调用失效，提交取消且不产生新的工具义务。停止读取时也通知模型提供方终止本次请求，不取消下一步可复用的父令牌。已提交的工具仍按原流程收回执。

每个工具调用持有该批次令牌的子令牌，贯穿 Hook、审批和执行。`cancel_tool` 只接受活跃的 InvocationId，确认发出信号，最终以 `ToolResultReceived` 为准。单独取消仍等所有回执再继续模型，整轮中断则一起停止。仅当策略层确认在调用工具前取消时，回执才明确写出工具未执行。已经启动或无法确认时，不能据取消推断副作用已撤销。

会话命令共用 `AgentSessionError`。`ChannelSendError` 将未投递的完整事件放在 `Box` 内，避免每个成功回复都为最大事件预留空间。Rust 调用方可继续通过 `SendError<AgentEvent>::into()` 转换，显式构造该变体时需传入 `Box`。

从 `bf8fdc1` 升级 Rust 调用方时，构造旧输入的 `AgentTurnStarted` 需传 `submission: None`。`PolicyContext` 新增 `workspace`，`SessionSummary` 新增 `workspace` 和 `title`。直接匹配底层命令和存储错误时还需处理插入、单工具取消、订阅返回的 `Result` 及 `MetadataFailed`。一般客户端可直接调用 `AgentSession`。

[TUI](../crates/knuth-cli/src/tui.rs) 的 queued 负责回显和中断关联，忙时仍交 Actor 接收。中断限定观察到的 Turn 和输入快照。恢复展示原文、已提交回答、未确认结束及失败或取消标记。旧 Pending 实际消费时才回显。[管道](../crates/knuth-cli/src/pipe.rs) 按本次 MessageId 找消费它的 Turn，按 Step 过滤 Live，只等对应结束。输出归属不改变调度或授权。

[交互本地命令](../crates/knuth-cli/src/tui/local.rs)使用同一份列表渲染筛选菜单和帮助，支持方向键和 Tab 补全。/status 显示当前配置和会话 ID，/tools 与 /skills 列出本次打开时注册的工具与技能摘要，仍受策略约束。/usage 对已提交的 ModelStepEnded 累计模型报告的 token，打开时从重放快照接续，未报告或全零的步骤只计步数。计数不能推算剩余上下文或账单。命令沿用本地输入历史，不进模型和会话事件。

[路径补全](../crates/knuth-cli/src/tui/paths.rs) 在独立词 `@片段` 后短暂停顿或按 Tab 触发，按 glob 规则后台枚举至多 20,000 项，按名称和路径优先级给出最多五个相对路径。遇错、非 UTF-8、无法原样安全展示或超过 1024 字节的路径可跳过。菜单中回车只替换该词，不附加正文。修改草稿、粘贴、Esc 或授权请求使旧结果失效，Ctrl+C 仍按原逻辑中断。

交互端用 Ctrl+O 或 `/style` 切换后续输出。回复按行渲染 Markdown，历史和实时使用相同的显示规则。工具按 InvocationId 匹配已提交回执，`/last` 只保留本次打开后最近一次结果，命令与文件修改沿用有界展示。`/dequeue` 只尝试撤回本次打开后排队的最后一个 MessageId，Actor 确认撤回成功后才恢复草稿。撤回沿用 PendingInputWithdrawn，不改调度或自动重发。

[会话列表](../crates/knuth-cli/src/sessions.rs) 复用原目录的只读 SQLite 摘要。`sessions --search TEXT` 对 ID 和首条接收的文本做不区分大小写的子串过滤，先过滤再按最近工作时间排序和 `-n N` 限量。搜索使用裁剪前的首条文本，只有 `--preview` 展示摘要。不查后续对话、不启动会话。

交互终端和编辑器共用 `Settings::agent_config` 及 `DefaultPolicyEngine::with_skills` 装配模型、Hook 和工具。SQLite 的 `discover` 只读接口可跨目录查找已提交系统提示的会话，含空会话。终端 `sessions` 仍只列本目录有实际工作的记录。

用户标题和软删除标记保存在 SQLite 的 `session` 行，旧库在首次修改时才事务迁移。它们不进入模型上下文，不改变事件、哈希或最近工作时间。标题可在工作期间单独提交。软删除要求持有独占锁，此后列表和恢复均排除这条会话，原数据库与附件仍保留。旧版本不识别删除标记。

[ACP V2](acp.md) 用官方 SDK 处理 stdio 和握手。[适配层](../crates/knuth-acp/src/session.rs) 每个活跃会话只有一个按序处理请求、投影和审批的任务。请求待插入时仅驻留连接，重试键与原始内容在同一条 Turn 开始事件中提交。主动恢复和重启复用同一投影，分片是预览，已提交的完整消息与工具回执覆盖预览。只有全部前台工作等待批准才报告 `requires_action`。

SDK 可能先结束等待中的审批请求，再报告连接结束。适配层按 SDK 标记的传输错误识别断线，先中断回合再释放审批，保证工具回执为取消。客户端返回的同名错误仍按拒绝处理，不会终止会话。

## 工具与恢复边界

终端正常退出用 `AgentSession::close_gracefully`，Actor 收到 `CloseAfterTurn` 后取消活跃回合，等已有工具上报结果并提交回合结束，跳过下一次调度。会话结束持久化失败时返回错误。SDK 的 `close` 仍立即关闭。强杀或崩溃缺少回执时沿用恢复门槛，不能推断外部副作用已撤销。

在 Anthropic SSE 和 Responses 路径上，派发前先校验批次完整性。缺失参数不能补成空对象，残缺或无效批次不得派发。根据已提交的 `ModelStepEnded` 的结束原因和内容确定工具义务，`ToolCallProposed` 绑定 InvocationId。Hook 可拦截或修改参数，Policy 对实际调用作决定。请求在策略检查之前，观察到返回也可能是拒绝。

Sonnet 5.6 使用默认参数调用 `list_dir` 时，起始块带 `input: {}`，随后发出空字符串的参数片段并关闭块。只有请求中声明为对象且明确没有必填字段的工具才接受这种表示。没有片段、片段只有空白或 JSON 不完整时仍拒绝整批。

Sonnet 在生成工具参数时耗尽输出额度，可能先发 `max_tokens`，再以 `message_stop` 结束，省略未完成工具的结束块。此时保留截断标记、正文和用量，整批工具都不派发，包括已经关闭的同批调用。缺少终止事件或停止原因冲突仍报错。

Responses 可能在参数尚未写完时发出 `function_call_arguments.done`，也可能省略之前的增量。已有片段必须与参数快照一致。只有工具项明确为 `incomplete`、调用身份与最终快照吻合且终止事件确认 `max_output_tokens` 时，才按截断保留用量并丢弃整批调用。完成事件不能放行截断的调用。

[默认工具策略](../crates/knuth-kit/src/policy.rs) 在调用工具实现前检查其声明的能力。`accept-edits` 允许读写、编辑和只读 Skill，凡含命令执行或网络访问能力（即使混有文件能力）都返回 `PolicyDenied`。因此 Bash 和 Python 也不能自动跑测试。拒绝走正常工具回执，Loop 可继续。`read-only` 还拒绝写入，默认 `auto` 和 `bypass-permissions` 仍放行。此检查信任能力声明，不限制文件路径，也不提供沙箱。

编辑器可选择 `tool_approvals` 应答端，复用单次授权通道。此时 `auto` 和 `ask` 对写操作和命令要求逐次授权。拒绝、断开、无调用身份和取消均不放行。显式 `read-only`、`accept-edits`、`bypass-permissions` 沿用原策略。终端的 `command_approvals` 只处理命令。

`WorkspaceAccess` 可给单个策略实例增加只读限制或工作区范围。启用时，内置文件和搜索工具按解析后的路径判断是否跨目录，创建新文件时检查最近已有的父目录。除显式跳过授权外，越界访问也要逐次确认。放行时复核目标和只读状态。它不撤回已开始的执行，也无法消除检查和打开文件之间的竞态或限制命令内部的文件访问。

**F5 终端授权不变量。** 显式 `ask` 沿用 accept-edits 的文件能力，仅 Bash 和 python_exec 可逐次询问。先提交请求，再由策略把 Hook 改写后的实际参数、当前目录和调用身份交给交互端。请求不证明已经启动。仅该调用自己的单次回复可以放行，模型 ID、显示短码和历史都不能充当许可。并行调用各自等待，Actor 不等待用户，控制通道与可丢弃的进度分开。拒绝、无交互端或通道关闭均不执行。等待期间取消优先，放行后再检查取消及目录，已启动的副作用无法撤销。重放仅用已提交回执，缺回执沿用原恢复准入。若有重复授权负担，再评持久规则。

运行 `KNUTH_POLICY_MODE=ask cargo run -p knuth-cli -- chat` 或在配置中写 `policy_mode: ask`。[TUI](../crates/knuth-cli/src/tui/approval.rs) 显示目录和完整 JSON 参数，长命令按左右键或 PgUp/PgDn 查看。到末页后手输本次短码并回车允许一次，`n` 加回车拒绝本次，Esc 或 Ctrl+C 中断整轮。每次应答消耗独立的 oneshot，短码含本次打开期间的请求序号，防止重复按键误批下一条。授权输入不进聊天记录，已提交的工具请求仍包含参数。两种命令都沿用 F4 的临时进度和已提交回执。管道和 `chat -p` 没有应答端，显式拒绝命令。

SDK 使用 `PolicyContext::default()` 构造上下文，Actor 填入调用身份和会话工作目录。默认策略通过 `AgentTool::execute_in` 把目录交给文件工具、探索工具、Bash 和 Python，审批显示并复核同一目录。多会话不切换进程目录，自定义工具需显式使用这个参数。直接调用 `execute` 仍使用进程目录。自建客户端使用 [command_approvals](../crates/knuth-kit/src/policy.rs) 接收请求。无身份或未接入该通道的直接调用无法放行命令。只确认本次参数与目录，无法冻结脚本内容、环境、路径解析或命令的后续行为。授权执行可产生任意命令副作用。

[恢复检查](../crates/knuth-agent/src/event_log/recovery.rs) 可在未启动 Session 时读取证据。区分未提出、已提出未请求、已请求但结果未知和已有有效回执。已有结果直接使用，缺结果时外部操作可能已经成功，禁止据此重试。12B 对缺必要回执或矛盾证据阻止恢复。历史进度、能否打开、是否调度旧输入、是否授权执行分别判断。新 Actor 空闲或 `SessionEnded(Success)` 均不证明前一轮完成，未结束 Turn 也不一律阻塞。

## 工具输出

默认配置在所有客户端使用同一个 [OutputOffloadHook](../crates/knuth-kit/src/hooks/tool_offload.rs)。`hooks.output_offload.max_bytes` 默认 4,000，含提示和模型错误前缀，按 UTF-8 边界和配置的首尾行数截取。极小预算可能只够固定错误前缀或部分提示。已提交的回执决定历史和模型上下文，重放不重新执行或读取归档。

超限的成功和失败结果在当前会话 `offload/<调用 UUID>.txt` 内保存，单条最多 16 MiB。先写临时文件，完整写入后再发布，写入失败保留原结论并标明全文不可用。取消和拒绝不归档。模型可调用只读工具 [read_output](../crates/knuth-kit/src/hooks/output_store.rs)，传提示中的 `output_id` 并按 `next_offset` 继续，offset 和 limit 均按字节计，不能指定路径。归档随会话目录保留，可能含敏感信息。

[采集器](../crates/knuth-agent/src/tools/output.rs)分开处理两路命令输出，跨块解码 UTF-8，替换非法字节和终端控制字符，统一换行。归档保存处理后的文本。每路超过 64 KiB 转入匿名临时文件，保留有界首尾供预览。Hook 根据实际长度选择内联返回或流式写入会话。管道未排空、临时文件失败或超过归档限制时仍保留可用的首尾。SDK 构造内联结果改用 `ToolResult::new(outcome, content)`，需要处理完整结果的 Hook 可用 `is_preview()` 和 `write_full_output()`。临时文件不进入事件。

## F2 只读代码探索

[默认注册表](../crates/knuth-agent/src/tools/tools.rs)将[三个工具](../crates/knuth-agent/src/tools/explore.rs)声明为 READ_FILE。ReadOnly 与 AcceptEdits 均可探索，无需开放命令执行。沿用 read_file 的路径基准（会话工作目录，允许绝对路径），不提供文件沙箱。

- `list_dir` 按名称列出一层，含隐藏和被忽略的名称，区分 dir、file、symlink、other。递归搜索按名称排序后深度优先，不跟随遇到的链接，拒绝把链接作为直接搜索根。显式路径的父组件仍由系统解析。
- `glob` 的 pattern 不带 `/` 时匹配任意深度文件名，带 `/` 时匹配相对搜索根的路径，`**` 可跨目录。递归遵循 .ignore 和 .gitignore（含上级，无需 Git 仓库），关闭全局 Git 忽略和 info/exclude，默认跳过隐藏项、target、node_modules。显式指定根可单独探索。
- `grep` 的 pattern 默认区分大小写、按字面量逐行匹配，`regex=true` 启用 Rust 正则。用 path 指定目录或单文件，glob 进一步限制范围。字面量与正则均支持 `ignore_case`。设 `context=1..3` 额外返回每个命中的 before/after 数组，按原文顺序每行最多 120 字节，分页仍按命中行计数。只需定位文件时用 `files_only=true`，每个路径仅返回一次，按文件分页，不能同时请求前后文。每个命中行返回首个匹配附近最多 240 字节的片段（另加省略号），把结果的 path、line 直接传给 read_file 的 path、offset。行号从 1 开始。
- 模式各限 1,024 字节。每页最多 50 条，通常在 4,000 字节内分页。单条超限时独立成页供 Hook 保存。较小的回执预算保留完整行和续查位置，若一条也放不下，先用 read_output 读完保存的页。有 next_offset 就以同参数更新 offset 重查，目录变化可能导致重复或漏项。每次最多处理 20,000 个过滤后的子项（单目录排序仍需枚举该层），grep 扫描预算为 32 MiB，跳过超过 1 MiB、含 NUL 或非 UTF-8 的文件。incomplete 提示预算耗尽或跳过内容，缩小目录或 glob 后重查，不能据空页断言无匹配。取消时丢弃部分结果，阻塞任务在遍历项和行间检查，不能打断系统调用或目录排序。
- 复用 Policy、回执和重放，无索引或持久游标。只有重扫成本实际妨碍日常定位时才重评。

## F3 文件版本与修改

[read_file](../crates/knuth-agent/src/tools/fs.rs) 从一次读取的完整原始字节计算 SHA-256，再按编辑器相同的 UTF-8、UTF-16 或 GB18030 规则解码。原始文件最多 32 MiB。按行选择后，将带行号的文本分批交给同一采集器，长行也能取回。空文件和分段读取都有完整版本，BOM 和换行变化会改变摘要。默认输出 Hook 截断正文时保留版本。摘要只标识内容，不证明模型看过全文。

- 默认 edit_file 必传 expected_version 和非空 edits 数组。F1 锁内对当前原始字节比对，全部匹配位置基于同一原文，逐项唯一或显式 replace_all，拒绝重叠。校验并按原编码生成完整内容后才写一次。成功返回新字节的版本。两次独立调用同用 V0 时，先改动内容的一次使另一次过期，模型需重读再判断。其他读取不会刷新既有决定，历史无版本也需先重读。
- write_file 默认以 create_new 新建 UTF-8 文件。覆盖必须 overwrite=true 且带匹配版本，保留检测出的编码和 BOM，目标消失不重建。分段读取的版本也允许整体覆盖，优先局部编辑。即使仅追加注释也拒绝过期编辑，以免唯一匹配已转移上下文。若误拒实际妨碍日常编辑再重评粒度。
- 校验失败整批零写入。外部程序可在校验和写入间改动文件，I/O 失败或崩溃可能留下部分内容。无跨进程锁、事务、自动重试或合并。

- [修改回执](../crates/knuth-agent/src/tools/fs/diff.rs)在写入成功后用锁内原文和写入文本生成一份 unified diff。write_file 可能返回旧行，声明读写两种能力，四种权限模式不变。旧文本会进入模型上下文和已保存的会话。上下文为一行。两侧合计超过 512 KiB 或 2 万行省略 diff，算法设 80 ms 计算预算，生成失败保留成功摘要。完整生成的变更文本交给 Hook，超出预算时默认优先节选增删行，长行替换围绕首个不同字符展示。节选不能当补丁应用。
- 参数预览只表示正在生成，执行状态只表示已请求。TUI、管道和历史共用[回执投影](../crates/knuth-agent/src/event_log/transcript.rs)，只为已提交 ToolResultReceived 的 ExecSuccess 展示变更，绕开普通五行或三行摘要。Live 结束只清理修改工具的运行状态。旧记录退回摘要，恢复不访问当前文件，不改 SQLite 结构。取消或后处理失败可能已有写入，重读确认后再判断。终端另限变更预览为 40 行、4,000 字节，折叠时保留取回提示。

## F4 长命令

执行进度允许丢失，不能阻塞工具、Agent 调度、用户取消或最终回执。模型和历史以已提交的 ToolResultReceived 为准。

- [Bash 和 Python](../crates/knuth-agent/src/tools/command.rs)并发排空两路管道，stdin 关闭。Python 保留 30 秒超时。无跨流顺序保证。两路关闭后直接等待外壳。管道仍开时约每 100 ms 检查外壳，发现退出后再排空最多 500 ms，届时仍未关闭会标记不完整。
- Unix 新建进程组。支持 waitid 的平台用 WNOWAIT 保留组长到排空结束，避免回收后丢失组身份或误用已复用的 PID。执行或排空中取消向组发 TERM，200 ms 后发 KILL，再回收直接子进程。缺少该接口时回收后无法再取消残留组，非 Unix 只处理直接子进程。脱组进程、正常返回后仍存活的后台任务和已有副作用不在保证内。需要常驻服务或交互时再评独立任务管理。
- 工具与策略可选实现 execute_with_progress，默认沿用 execute，先过权限检查。Bash 和 Python 每 100 ms 合并有变化的两路尾部，单路最多 256 字节。用非阻塞预留只向空 mailbox 投递，另留一个位置。Actor 核对 Turn、Step、InvocationId、代次和执行状态，取消后丢弃。Live 的 ToolExecutionUpdated 改为带 InvocationId 的 snapshot，替换原预留 delta 字段。调用方按需适配，不涉及持久化。与参数预览共用订阅队列额外一格，积压就丢进度。普通事件本身超出原缓冲时仍可掉订阅。
- ToolExecutionRequested 发生在权限检查之前，只登记归属。进程启动后首个 100 ms 周期报告进度，静默时约每秒刷新一次，短命令可能只有结果。TUI 按 InvocationId 替换临时行，管道只在 stderr 是终端时显示进度。已提交的 ToolResultReceived 决定最终状态和内容，实时、管道与恢复复用同一有界展示。Live 结束不再重复打印。超长结果按上文的工具输出规则取回。

## 产品决定与重评条件

| 事项 | 当前选择与理由 | 何时重评 |
|---|---|---|
| F1 已实现 | 同一默认注册表的编辑与写入共用[修改锁](../crates/knuth-agent/src/tools/fs.rs)，防止旧快照覆盖。阻塞任务从读前持锁至实际写完。取消不能证明未写入，顺序取决于获锁次序。不同文件也串行，外部进程、Bash 和其他注册表不受保护。 | 独立文件写入的等待实测影响日常任务，且路径别名、符号链接等同一文件识别有可验证方案时，再按路径拆锁。 |
| 11B 暂缓，11B-1 已否决 | 保存原文和跨重启执行是两个决定。AwaitingDecision、拒绝普通输入、整队授权、两条管理命令及拒绝管道会阻断正常新输入，整队许可也过宽。 | 当能区分主动退出与崩溃、处理自然消费竞争时，再评仅在交互主动退出时撤回未启动输入，标明原因并保留原文供重发。须保留 FIFO 和 SDK 语义。历史遗留及崩溃队列风险仍在。 |
| 12D-2 暂缓 | 让用户手工提供外部证据负担大，也难可靠判定副作用。保留只读检查。 | 从中断的 edit_file 如何自然继续出发，有可靠文件证据能区分已写和未写时重评 12B 的阻塞范围。 |
| P4A 已实现 | [write_file 预览](../crates/knuth-agent/src/agent_step/preview.rs)以 StepId 和 content_index 临时关联，每 100 毫秒合并为可丢的 Live 快照。订阅队列空时才发，另留一个位置。TUI 只显示当前 Step，结束即清除，管道忽略。每步同时最多三个预览，各取前 4 KiB 参数，路径或正文可能缺失。字节数只表示收到的参数量。预览不参与最终参数、授权、执行或恢复。 | 确有端到端稳定身份需求再评 InvocationId 前移（I1）。真正提前执行需另证批次、取消、授权和恢复安全。当前批量顺序只约束现实现。 |
| 多 Loop 预留 | 单 Loop 足以处理当前会话，避免为假想并发增加协调协议。 | 同一会话确需独立并发工作时，为每个 Loop 划分 mailbox、输入策略、进度及事件归属，重新检查中断与重放。 |
