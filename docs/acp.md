# Knuth 的 Agent Client Protocol V2 接口

`knuth-cli acp` 是 [ACP V2 Preview](https://agentclientprotocol.com/protocol/v2/overview) 的 Agent 端。使用官方 Rust SDK 5.10.0，协议号为 2。预览规范仍会变化，构建时请保留 `Cargo.lock`。

## 连接

1. 按[安装说明](../README.md#开始使用)设置模型及凭据。编辑器从启动环境继承 `KNUTH_MODEL`、`KNUTH_API_KEY`、`KNUTH_POLICY_MODE` 等变量。也可使用用户配置或 `knuth-cli -c /绝对路径/knuth.yaml acp`。此模式忽略项目的 `.env`。
2. 让客户端通过管道启动 `knuth-cli`，传入参数 `["acp"]`。标准输入和输出使用每行一条的 JSON-RPC 2.0，诊断写入标准错误。没有有效模型配置时仍可握手和列出会话。
3. 握手后用项目绝对路径创建会话。例如，以下是客户端依次发送的三行请求，最后一行要替换为第二步返回的 ID。

```jsonl
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":2,"info":{"name":"editor","version":"1"}}}
{"jsonrpc":"2.0","id":2,"method":"session/new","params":{"cwd":"/absolute/project"}}
{"jsonrpc":"2.0","id":3,"method":"session/prompt","params":{"sessionId":"<id>","idempotencyKey":"task-1","prompt":[{"type":"text","text":"找出测试入口"}]}}
```

`messageId` 确认输入已插入。请持续接收该会话的 `session/update`，从活动状态等到 `idle` 并检查 `stopReason`。启动时的空闲快照不代表新任务完成。分片按 ID 追加，同 ID 的完整消息替换已有内容。工具按 `toolCallId` 合并。

## 会话、重试和中断

- 一个进程可同时打开多个项目。相对路径、技能发现和命令目录跟随各自的 `cwd`。客户端可发送文本、资源链接和内嵌资源，图片取决于模型能力。链接按引用传给模型，适配器不自动取回 URI。
- 图片须为可解码的 PNG、JPEG、GIF 或 WebP，MIME 类型须与内容相符。无效图片和只有空白的输入在插入前返回 `-32602`，修正后可沿用原重试键。图片旁的空白文本块只保留在原始回显和重放中。
- 旧会话中已接收的无效图片消息仍可重放。恢复后模型只收到该条已略过的说明。如需重新处理，请修正图片并用新重试键提交。
- `cwd` 是[项目指令](../README.md#项目指令)的根。`additionalDirectories` 不扩展指令范围。恢复沿用已提交的指令，重放不读取当前文件，继续执行按实际目标刷新。首次直接写入缺少规则时，该项先返回未执行回执，模型重新提出的写入仍须按当前权限审批。
- 用 `additionalDirectories` 指定可读的额外目录，必须是现存目录的绝对路径。每次恢复都要重新传入完整列表，省略会清空。列表按主目录过滤，活跃会话还会返回额外目录。文件工具访问这些根以外的路径也要逐次批准，显式 `bypass-permissions` 除外。根目录范围不限制命令内部的访问。
- 新建和恢复响应中的 `availableCommands` 包含 `/help`、`/status`、`/tools`、`/skills`、`/usage`。这些查询也通过 `session/prompt` 提交，按序回显并完成。命令及回答只在本次打开期间可见，不进入模型上下文或历史。关闭后再打开可重用这类命令的重试键。
- 同会话忙时按接收顺序等待，插入前不回成功。重试请复用同一会话的 `idempotencyKey`，新的提交使用新键。已提交的输入跨重启返回原 ID。等待中的重复请求共享结果，向其中任一请求发 `$/cancel_request` 可撤回未插入的整组。
- 整轮取消、模型请求明确失败或在首个可见答复前截断时，原指令仍可回放，后续模型只收到相应的停止说明及已有工具记录。需要再执行时，先检查是否已有副作用，再用新键重新提交指令。已有部分正文时可以要求续写。
- `session/cancel` 是通知。它清空未插入的请求并中断当前工作，等待中的权限请求同步撤回。`session/close` 还释放会话所有权。断开输入管道会取消全部活动会话。取消无法撤销已经发生的副作用。
- 只想停止一个工具时，在该调用声明 `capabilities.cancel` 期间用 `sessionId` 和 `toolCallId` 请求 `tool_call/cancel`。空结果表示收到取消请求，最终状态以 `tool_call_update` 为准。该工具的授权框会撤回，其他调用和下一步模型工作继续。
- `session/list` 可按 `cwd` 过滤并用 `nextCursor` 翻页。`session/resume` 需要原目录，默认只同步当前状态。传 `"replayFrom":{"type":"start"}` 时先收到历史和一次 `replay_complete`，再收到当前快照及响应。重放不会重新调用模型或执行工具。
- `session/set_title` 可重命名活跃或已关闭的会话。标题收拢空白、移除控制字符，最多保留 80 个字符。已保存的标题优先于根据首条输入生成的标题。
- `session/delete` 会先停止本连接的工作，等待关闭后再软删除。其他进程占用时不能删除。此后编辑器和终端都不再列出或恢复该会话。磁盘上的事件和附件仍存在，旧版本不识别删除标记。请只连接可信客户端。
- 新建和恢复可用 `systemPrompt` 传入非空的文本块数组。`append` 在默认提示后追加，`override` 替换内置指令，保留环境和 `~/.agents/AGENTS.md`。都不改变工具权限。更新从下一次构建模型上下文生效，恢复时省略则沿用已保存的提示，包括以后从终端恢复时。
- 会话保存在同一用户配置目录的 `knuth/sessions` 中，包含输入、附件和工具记录。只连接可信客户端，它可以跨项目列出并恢复历史。关闭后可在原目录用同版本 `knuth-cli chat --resume <ID>` 继续。含终端待处理输入、缺少工具回执或已被占用的会话会拒绝恢复。旧版 Knuth 无法校验写入 ACP 输入后的新记录。
- 从 OpenAI Responses 切换到 Anthropic Messages 续聊时，发送给 Claude 的历史保留原回答和工具回执，省略外部推理块，并为不符合 Messages 格式的工具 ID 生成配对标识。已保存的事件保持原样，切回原模型仍可使用原标识。
- Sonnet 5.6 的推理块绑定此前的消息、系统提示和工具定义。重新打开有历史的会话、修改系统提示或隔离停止的指令后，若请求带有原生推理块，客户端使用 [Anthropic 的前缀校验选项](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks)让服务端只略过已失效的块。代理需要转发 `anthropic-beta` 请求头。

## 权限和兼容范围

`session/options` 可在打开前查询选项和命令，不激活会话。编辑器中的 `mode` 可以在启动策略和更严格的 `read-only` 之间选择。`auto` 在编辑器里显示为 `ask`。以 `read-only` 启动时只能使用只读模式。

在 `session/new` 或 `session/resume` 中传入 `"configOptions":[{"configId":"mode","type":"id","value":"read-only"}]` 即可只读打开。运行中可通过 `session/set_config_option` 更新，成功后检查返回的完整选项。切换到只读会撤回等待中的授权。关闭后重新打开以启动配置为准，需要保持只读时请重新传入选项或设置启动策略。

| 启动策略 | 编辑器中的行为 |
|---|---|
| `read-only` | 拒绝写入、命令和网络能力 |
| `auto`、`ask` | 写文件、编辑、Bash、Python 逐次发送 `session/request_permission` |
| `accept-edits` | 允许直接修改文件，拒绝命令和网络能力 |
| `bypass-permissions` | 显式跳过逐次确认 |

当状态为 `requires_action` 时，客户端要处理尚未回答的请求。审批时显示 `session/request_permission` 携带的实际工具参数和目标，只有用户确认后才从该请求的 `options` 取出对应 `optionId`。例如，用户选定允许一次后，回复以下格式，替换请求 ID 和选项 ID。

```json
{"jsonrpc":"2.0","id":7,"result":{"outcome":{"outcome":"selected","optionId":"<optionId>"}}}
```

用户取消对话框时返回 `{"outcome":{"outcome":"cancelled"}}` 作为 `result`。收到 Agent 发来的 `$/cancel_request` 时撤下相应对话框。并行调用可能产生多个独立的请求，其他任务仍在推进时状态可以是 `running`。

批准只适用于当前工具调用。拒绝、未知选项、旧选项和错误响应都不会授权。工作目录不构成操作系统沙箱。用量快照的 `used` 来自最近完整模型回复的 token 计数，`size` 来自模型窗口，未知时清空。

以握手声明为准。当前未声明音频、MCP 服务、客户端登录、终端委托、子会话、分叉或实验性的增量历史游标。

## 复验

在仓库根目录运行 `cargo test --locked -p knuth-cli --test acp_v2`。这些测试使用真实的 CLI 子进程、SQLite、临时项目和本地 SSE 模型，涵盖审批、并行取消、进程丢失、断线重试及编辑器与终端之间的接续。需要本地回环端口，执行命令的用例需要 Bash。

可另用上游 [ACP TCK](https://github.com/agentclientprotocol/acp-tck) 0.6.0 检查互操作。以下命令使用 `uv` 安装固定版本，TCK 需要 Python 3.14 或更高版本。

```sh
uv tool install git+https://github.com/agentclientprotocol/acp-tck@9ac481c8f418471fe53cc3305990cba219f8345c
cargo build --locked --release -p knuth-cli
python3 scripts/acp_tck.py --agent target/release/knuth-cli --report /tmp/knuth-v2.json
```

[脚本](../scripts/acp_tck.py) 使用独立的临时配置和会话目录，不传入个人凭据。默认让模型依次请求在脚本的临时目录内创建文件、用 Bash 执行 `printf`，再分片回复。加 `--text-only` 可验证不调用工具的路径。用 `--tck` 指定已安装的可执行文件，若设置了 `CARGO_TARGET_DIR` 请相应调整 `--agent`。

TCK 仍处于实验阶段，覆盖的草案包含部分可选和实验性功能。判断结果时同时查看 `verdict`、失败项和跳过原因。`CONFORMANT` 只代表通过该版本实际执行的检查。
