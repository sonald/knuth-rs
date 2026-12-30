# knuth-rs

在终端中查找代码、修改文件、运行测试，并在原目录继续上次的会话。当前开发分支是 `work`。

## 开始使用

在仓库根目录用支持 Rust 2024 的最新稳定版工具链安装。模型示例使用 Anthropic，请通过环境安全设置自己的 `KNUTH_API_KEY`。发送请求可能产生费用。

```sh
cargo install --locked --path crates/knuth-cli
knuth-cli --version
export KNUTH_MODEL=anthropic/claude-sonnet-4-6
export KNUTH_POLICY_MODE=ask
knuth-cli -s concise chat
```

从希望处理的项目目录启动聊天。建议在可信项目显式选用 `ask`，它允许文件修改，执行 Bash 或 Python 前逐次询问。只做探索可选 `read-only`。默认 `auto` 可直接执行命令。工具权限不提供文件系统沙箱。

## 日常操作

- 输入「登录失败，提示 Invalid session token。找到报错位置，修复并运行相关测试」。需要指明文件时，输入 `@login` 按 Tab，方向键选择，回车插入相对路径。检查草稿后再回车发送。
- 用 `/help` 查快捷键，`/st` 加 Tab 补全 `/status`，查看当前目录、模型、权限和会话 ID。`/tools` 与 `/skills` 列出本次可见的工具和技能。`/usage` 显示已报告的累计 token。
- Ctrl+C 中断当前任务，已发生的文件修改或命令副作用可能保留。空输入框按 Ctrl+D 退出。退出前检查排队消息，旧输入可能在恢复后提交新消息时先执行。
- 交互会话默认保存到本机。在原目录用 `knuth-cli sessions --search login -n 5` 按 ID 或首条输入查找，显式加 `--preview` 显示首条输入摘要。用 `knuth-cli chat --resume <ID>` 恢复，启动前检查本次权限配置。

更多用法见 `knuth-cli chat --help` 和 `knuth-cli sessions --help`。参与开发前请读[开发约定](AGENTS.md)、[架构取舍](docs/architecture.md)和[当前进度](docs/progress.md)。
