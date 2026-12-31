# knuth-rs

在终端中查找代码、修改文件、运行测试，并在原目录继续上次的会话。当前开发分支是 `work`。

## 开始使用

在仓库根目录用支持 Rust 2024 的最新稳定版工具链安装。模型示例使用 Anthropic，请通过环境安全设置自己的 `KNUTH_API_KEY`。发送请求可能产生费用。

```sh
cargo install --locked --path crates/knuth-cli
knuth-cli --version
export KNUTH_MODEL=anthropic/claude-sonnet-4-6
export KNUTH_POLICY_MODE=ask
knuth-cli chat
```

从希望处理的项目目录启动聊天。建议在可信项目显式选用 `ask`，它允许文件修改，执行 Bash 或 Python 前逐次询问。只做探索可选 `read-only`。默认 `auto` 可直接执行命令。工具权限不提供文件系统沙箱。

## 在编辑器中使用

在支持 [Agent Client Protocol V2 Preview](docs/acp.md) 的客户端中，将启动程序设为 `knuth-cli`，参数设为 `["acp"]`。模型和凭据由启动环境或用户配置提供。编辑器模式下 `auto` 和 `ask` 都会在写文件和执行命令前逐次请求批准。仅支持 V1 的客户端不能直接连接。

## 日常操作

- 用 `chat -p "描述图片" -i photo.jpg` 附上图片，重复 `-i` 可传多张。支持 PNG、JPEG、GIF 和 WebP，按文件内容识别格式。`-i` 必须与 `-p` 一起用，只发图片可用 `-p ""`。没有图片时需要非空白文本。
- 工具结果默认最多 4,000 字节。看到 `read_output output_id=…` 时，可让助手在本会话按字节位置继续读，无需重跑命令。持久会话重启恢复后仍可取回。每条归档最多 16 MiB，存于会话目录的 `offload/`，可能包含敏感日志。提示全文不可用时只能依据现有节选判断。

- 输入 `/` 浏览命令，继续输入筛选，方向键选择，Tab 补全，回车执行。单独输入 `?` 显示快捷键，Esc 收起菜单。`/clear` 只清屏。
- 交互默认用紧凑模式展示工具结果。Ctrl+O 或 `/style` 切换后续输出，`/last` 查看本次打开后最近一次工具回执。命令和文件修改仍受回执长度限制。显式配置和 `-s default` 可覆盖交互默认值，管道和 `chat -p` 保留原默认值。
- 运行中回车可排队。用 `/dequeue` 撤回本次打开后最后一条仍在等待的消息，再编辑或重发。已经开始处理的消息无法撤回。恢复时若提示有旧的待处理输入，`/dequeue` 无法撤回它们，发送新消息可能触发旧操作。要避开旧队列，请另开会话。
- 输入「登录失败，提示 Invalid session token。找到报错位置，修复并运行相关测试」。需要指明文件时，输入 `@login` 等待候选或按 Tab，方向键选择，回车插入相对路径。检查草稿后再回车发送。
- 用 `/help` 查快捷键，`/st` 加 Tab 补全 `/status`，查看当前目录、模型、权限和会话 ID。`/tools` 与 `/skills` 列出本次可见的工具和技能。`/usage` 显示已报告的累计 token。
- Ctrl+C 中断当前任务，已发生的文件修改或命令副作用可能保留。空输入框按 Ctrl+D 退出，或输入 `/exit`、`/quit`。正常退出会请求中断并等待工具回执写完。退出前检查排队消息，旧输入可能在恢复后提交新消息时先执行。
- 交互会话默认保存到本机。在原目录用 `knuth-cli sessions --search login -n 5` 按 ID 或首条输入查找，显式加 `--preview` 显示首条输入摘要。用 `knuth-cli chat --resume <ID>` 恢复，启动前检查本次权限配置。
- `chat -p` 和管道输入遇到模型请求失败或回复因输出上限截断时以非零状态退出。截断时保留已输出的正文，提示写到标准错误。可在配置中调整 `options.max_tokens`。管道仍会处理后续行，后续成功不会覆盖之前的失败。同一轮中工具失败后模型继续并正常回答，仍算成功。
- 整轮取消、模型请求明确失败或在首个可见答复前截断时，下一轮不会重发那一轮的用户指令。恢复时仍可查看原文。需要重试时，先检查已执行的工具及文件变更，再重新输入指令。已有部分正文时可以要求续写。

更多用法见 `knuth-cli chat --help` 和 `knuth-cli sessions --help`。参与开发前请读[开发约定](AGENTS.md)、[架构取舍](docs/architecture.md)和[当前进度](docs/progress.md)。
