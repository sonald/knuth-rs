# 主动型 Personal Agent 原型实施计划

> **给执行 agent：** 实施本计划时逐 Phase 按复选框推进，每个 Phase 结束必须跑通该 Phase 的验收检查再进入下一个。Phase 之间有严格依赖顺序，不要并行或跳过。

**目标：** 在现有 knuth 运行时之上，搭出一个能长期常驻、被定时器/消息触发、主动给用户推送、重启不失忆的 personal agent 原型。

**评估基线（已确认的现状）：**

> 基线于 2026-11-11 对照 `a95a81c` 复核：五个缺口无一关闭，行号已按该提交更新。

- 核心循环已够用：actor 邮箱 + 事件溯源 + hash 链（`knuth-core::EventStore`）+ hooks + policy engine。
- `AgentSession::submit_input`（`harness.rs:1189`）可从外部向空闲 session 注入消息；turn 进行中到达的输入进 `pending_input_queue`（`harness.rs:419`）排队，turn 结束后消费（已有测试 `queued_inputs_run_as_separate_turns`）——触发源不需要新机制。
- `HookRegistry` 已有 `ContextHook`（`Hook::Context`，经 `ContextPatch` 注入上下文）——记忆召回的现成接缝。
- 缺口：只有 `InMemoryEventStore`，且在 `AgentActor::new`（`harness.rs:334`）里写死、`AgentConfig` 没有 store 字段；`EventLog::new` 不从 store 回放（`ConversationState::default()`）；CLI 只有交互式 `chat_loop`，`list_sessions` 是打印 `Sessions: empty` 的桩；没有任何出站推送通道；没有跨 session 记忆。
- `a95a81c` 顺手清掉了三个会在常驻模式下爆的坑：多字节截断 panic（中文输入必踩）、每轮工具调用落盘一条空 user message、回放时间戳秒/毫秒不一致（resume 后的消息会和实时消息对不上）。
- 无人值守下的存活性问题（交互模式靠人按 Ctrl-C 兜底，常驻模式没人兜）：工具任务 panic 后 `ToolFinished` 永不送达，turn 永久卡在 `RunningTools`（`harness.rs:973` 的 `tokio::spawn` 句柄被丢弃）；`BashTool` 没有超时（`PythonTool` 有 30s）；`StoreError` 让 actor 直接 `Break`，外部无感知。见 Phase 2 的 2.4–2.6。

## 边界

- **不新增 crate**，全部工作落在现有四个 crate 内；外呼复用 workspace 已有的 `reqwest`（经 `crates/ai` 依赖）。
- **推送走 tool，不走订阅转发**：注册一个 `notify` AgentTool，由模型决定何时给用户发消息。不要在 daemon 里把每条 assistant message 都转发出去——主动 agent 的核心是模型可以选择沉默，否则每个 cron tick 都会吵醒用户。
- 推送通道默认 Telegram Bot API（一个 bot 同时解决入站触发和出站推送，HTTP long-polling，无需公网回调）。如果用户换通道（macOS 通知、邮件），只替换 Phase 3 的 channel actor 和 notify tool 的实现，接口不变。
- 不做多用户、不做鉴权体系（单用户原型，Telegram 侧用 chat_id 白名单过滤）。
- 不改 `EventStore` trait、`AgentEvent` 枚举和 hash 链格式；JSONL store 是该 trait 的第二个实现。
- 遵守仓库要求：如无必要，勿增实体。

## 技术栈

Rust 2024、`tokio`（含 `time`、`signal`，workspace 已启用）、`serde_json`、现有 `knuth-agent` actor 框架、Telegram Bot API（`reqwest`）。

## 全局约束

- 每个行为都先有失败的测试或可运行的验收检查。
- `InMemoryEventStore` 保留，测试继续用它。
- 所有新 actor 用现有 `Actor` trait + `spawn_actor`，不引入第二套并发模型。
- secrets（bot token、chat_id）走 `knuth-cli/src/config.rs` 的 `UserSettings`，沿用现有 redact 逻辑，不落日志。

---

## Phase 1 — 持久化与 session 恢复（最阻塞，先做）

**为什么是两个任务不是一个：** store 落盘后，`EventLog` 仍然从空的 `ConversationState` 起步；不回放，持久化的事件就只是尸体。

- [ ] 1.1 新增 `knuth-core/src/jsonl_store.rs`：`JsonlEventStore`，实现现有 `EventStore` trait。
  - 每行一个 `serde_json` 序列化的 `StoredEvent`，append-only，`append` 时 `flush`。
  - 打开已有文件时读到尾部，恢复 `stream_seq` 和 `parent_hash`，并跑一次 `verify_hash_chain`（trait 已提供默认实现）。
  - 文件路径：`<session_dir>/<session_id>/events.jsonl`。
  - 测试：写 N 条 → 重开 → `range(0, N)` 与写入一致、hash 链校验通过；尾部半行（模拟掉电）→ 打开时截断报告而不是 panic。
- [ ] 1.2 `EventLog` 增加回放构造：`EventLog::resume(store) -> Result<Self>`，内部 `range(0, ..)` 后逐条 `ConversationState::apply_event`，不触发订阅广播。
- [ ] 1.3 store 改为注入：`AgentConfig` 增加 store 字段（沿用 tool registry / policy engine 的注入方式），`AgentActor::new`（`harness.rs:334`）不再写死 `InMemoryEventStore`；`AgentSession::build_with_id`（`harness.rs:1151`）拿到非空 store 时走 `EventLog::resume`。`knuth-cli` 的 `build_session` 根据 session_id 是否已存在选择 new/resume。
- [ ] 1.4 `knuth sessions` 列出 `session_dir` 下的持久化 session（id、最后事件时间、事件数）。

**验收：** `knuth chat` 对话两轮 → kill 进程 → 以同一 session id 重启 → `messages()` 与 kill 前一致、hash 链校验通过、追问能引用前两轮内容。

## Phase 2 — 常驻进程与定时触发

- [ ] 2.1 `knuth-cli` 新增 `Serve` 子命令：构建（或 resume）一个长活 session，装上 Phase 1 的 JSONL store，`tokio::signal::ctrl_c` 优雅关停（`AgentSession::close`）。
- [ ] 2.2 新增 `TickerActor`（用现有 `Actor` trait）：持有 session 的输入通道，按配置的间隔表（`UserSettings` 新增 `triggers: Vec<{name, interval, prompt}>`）定时调 `submit_input`。
  - tick 到达时 turn 在跑：直接 submit——`pending_input_queue` 会排队；同名 trigger 在队列里已有未消费的一条时跳过本次 tick（防堆积）。
  - tick 的 prompt 模板里带上触发名和时刻，让模型知道"这是定时唤醒，不是用户说话"。
- [ ] 2.3 系统提示词补一段常驻语境：说明自己是常驻 agent、会被定时/消息唤醒、沉默是合法选项。
- [ ] 2.4 工具任务 panic 不再卡死 turn：`harness.rs:973` 的 spawn 里用 `futures::FutureExt::catch_unwind`（`futures` 已是 workspace 依赖）包住 `policy_engine.execute`，panic 转成一条 `ToolFinished { result: Err(..) }`。测试：注册一个必 panic 的工具 → turn 以工具错误结束而不是挂起。
- [ ] 2.5 `BashTool` 加超时，照抄 `PythonTool` 的 `sleep` 分支（`python.rs:45`）；时长走配置，默认值比 python 的 30s 宽。
- [ ] 2.6 `serve` 监听 session actor 退出（`StoreError` 会让它 `Break`）：退出即记日志并以非零码结束进程，交给外层 launchd/systemd 重启，不在进程内做自愈。

**验收：** `knuth serve` 挂起 → 配置一个 1 分钟 trigger → 观察事件日志里每分钟出现一个完整 turn → Ctrl-C 干净退出 → 重启后历史还在。另：让 agent 跑一条 `sleep 99999` → 超时后 turn 正常结束，后续 tick 照常触发。

## Phase 3 — Telegram 通道（出站推送 + 入站消息）

- [ ] 3.1 新增 `knuth-agent/src/tools/notify.rs`：`NotifyTool` 实现 `AgentTool`，参数 `{message: String}`，调 Telegram `sendMessage`；在 `AgentToolRegistry` 注册（serve 模式下）。token/chat_id 从 config 注入 tool 构造器。
- [ ] 3.2 新增 `TelegramPollActor`：`getUpdates` long-polling，白名单 chat_id 的消息作为用户输入 `submit_input` 进 session；非白名单丢弃并记日志。
- [ ] 3.3 入站消息和 cron tick 共用同一条 `pending_input_queue` 路径，无需额外协调。
- [ ] 3.4 policy：`notify` 工具在 policy engine 里默认放行（serve 模式），但单 turn 调用次数设上限（防刷屏），超限返回工具错误。

**验收：** 给 bot 发"明早提醒我 X" → agent 回复确认（经 notify）；一个 cron tick 让模型判断"无事发生" → 事件日志有 turn 但 Telegram 无消息（验证沉默路径）。

## Phase 4 — 跨 session 记忆

- [ ] 4.1 记忆目录 `<config_dir>/memory/`：`MEMORY.md` 索引 + 每条记忆一个 md 文件（复用你在用的 Claude Code memory 约定即可，格式不是重点）。
- [ ] 4.2 新增 `MemoryRecallHook` 实现 `ContextHook`：每个 model step 前读 `MEMORY.md`，以 `ContextPatch` 注入 system 区；`Hook::Context` 注册。
- [ ] 4.3 写记忆不需要新机制：serve 模式的系统提示词告诉模型用现有 `write_file` 工具写记忆目录；policy 对该目录放行。

**验收：** session A 里告诉 agent 一个偏好并让它记住 → `knuth serve` 换一个新 session id 重启 → 提问时答案体现该偏好。

---

## 文件清单

- 新增：`crates/knuth-core/src/jsonl_store.rs` — `JsonlEventStore`
- 新增：`crates/knuth-agent/src/tools/notify.rs` — `NotifyTool`
- 新增：`crates/knuth-cli/src/serve.rs` — `Serve` 子命令、`TickerActor`、`TelegramPollActor`、`MemoryRecallHook`（原型期一个文件装下，膨胀再拆）
- 修改：`crates/knuth-core/src/lib.rs` — 导出 jsonl_store
- 修改：`crates/knuth-agent/src/event_log.rs` — `EventLog::resume`
- 修改：`crates/knuth-agent/src/harness.rs` — `AgentConfig` 注入 store、`build_with_id` 的 resume 路径、工具任务 panic 捕获
- 修改：`crates/knuth-agent/src/tools/bash.rs` — 超时
- 修改：`crates/knuth-cli/src/main.rs` — `Serve` 子命令接线、`sessions` 读磁盘
- 修改：`crates/knuth-cli/src/config.rs` — `triggers`、`telegram: {token, chat_id}`、`memory_dir`
- 修改：`crates/knuth-cli/src/policy.rs` — notify 放行 + 次数上限、memory 目录写放行

## 覆盖矩阵

| 能力 | 实现 | 验证 |
|---|---|---|
| 重启不失忆 | `JsonlEventStore` + `EventLog::resume` | kill-restart 后 messages 一致 + hash 链通过 |
| 损坏容错 | 打开时截断半行 | 掉电模拟测试 |
| 定时触发 | `TickerActor` → `submit_input` | serve 下每分钟一个 turn |
| 触发防堆积 | 同名 trigger 队列去重 | 长 turn 期间连续 tick 只排一条 |
| 工具 panic 不卡死 | spawn 内 `catch_unwind` | 必 panic 工具 → turn 以工具错误结束 |
| 工具挂起不卡死 | `BashTool` 超时 | `sleep 99999` 超时后后续 tick 照常 |
| actor 死亡可见 | `serve` 监听退出、非零码结束 | 注入 store 错误 → 进程退出并留日志 |
| 主动推送 | `NotifyTool`（模型自主调用） | 提醒场景 Telegram 收到消息 |
| 可以沉默 | 推送走 tool 而非订阅转发 | 空 tick 无出站消息 |
| 入站触发 | `TelegramPollActor` 白名单 | bot 消息进入 turn；陌生 chat_id 被丢 |
| 跨 session 记忆 | memory 目录 + `ContextHook` | 新 session 复现旧偏好 |
| 防刷屏 | policy 限 notify 次数 | 超限返回工具错误 |
