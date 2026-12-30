> **历史候选方案。SQLite 已覆盖主线的事件持久化与恢复。JSONL、常驻个人助手、Telegram、定时触发及每日轮转未获当前主线授权。** 下文保留原计划，旧指令和复选框不构成当前授权。先读[开发约定](../../../AGENTS.md)和[当前进度](../../progress.md)。

# 主动型 Personal Agent 原型实施计划

> **给执行 agent：** 实施本计划时逐 Phase 按复选框推进，每个 Phase 结束必须跑通该 Phase 的验收检查再进入下一个。Phase 0 与 Phase 1 互不依赖，Phase 2 起依赖前两者。

**目标：** 新建一个 `personal-agent` crate，作为建在 knuth 核心之上的外层 agent：长期常驻、被定时器/消息触发、主动给用户推送、重启不失忆。

**方向修订（2026-11-11）：** 不改造 `knuth-cli`。CLI 里两边都要用的部分抽到共享 crate，CLI 行为零变化；常驻、触发、推送、记忆全部落在新 crate。

## crate 结构

```
ai ← knuth-core ← knuth-agent ← knuth-kit ← knuth-cli        （现有，行为不变）
                                          ← personal-agent   （新增）
```

- **`knuth-kit`（新增，共享件）**：从 `knuth-cli` 原样搬出的应用层组件。
- **`personal-agent`（新增，应用）**：常驻进程、触发源、Telegram 通道、记忆。
- 两个名字都是占位，改名只影响目录和 `Cargo.toml`。

**为什么是新 crate 而不是并进 `knuth-agent`：** `e3eb167` 已经把 `DefaultPolicyEngine` 从运行时挪到应用侧注入（运行时只留 trait），并回去是走回头路；配置加载还会把 `serde_yaml`、环境变量读取、`auth.json` 读写带进运行时。

## 基线（对照 `18d183a` 核实）

- 核心循环够用：actor 邮箱 + 事件溯源 + hash 链 + hooks + policy trait。
- `AgentSession::submit_input`（`harness.rs:1189`）可从外部注入消息；turn 进行中到达的输入进 `pending_input_queue`（`harness.rs:419`）排队（已有测试 `queued_inputs_run_as_separate_turns`）。
- `ContextHook`（`Hook::Context` → `ContextPatch.hints`）是记忆召回的现成接缝。
- 核心层缺口：只有 `InMemoryEventStore`，写死在 `AgentActor::new`（`harness.rs:334`）；`EventLog::new` 不回放；没有上下文压缩（`ContextEditData` 只能改写单条消息，不能丢弃历史）。
- 无人值守下的存活性问题：工具任务 panic 后 `ToolFinished` 永不送达（`harness.rs:973` 的 spawn 句柄被丢弃）；`BashTool` 无超时；`StoreError` 让 actor 直接 `Break`，外部无感知。

## knuth-cli 复用盘点

| 模块 | 行数 | 依赖 | 结论 |
|---|---|---|---|
| `policy.rs`：`PolicyMode`、`DefaultPolicyEngine` | 388 | ai / knuth-agent / knuth-core | 整体搬入 kit |
| `skill.rs`：`SkillSet`、`SkillTool` | 542 | 同上 + serde_yaml | 整体搬入 kit |
| `hooks/common.rs`：`ToolCountHook`、`RepeatedToolCallWarning` | 211 | knuth-agent / knuth-core | 整体搬入 kit |
| `hooks/tool_offload.rs`：`OutputOffloadHook` | 492 | 同上 | 整体搬入 kit |
| `config.rs`：模型选择、`StreamOptions`、Codex `auth.json` 加载与刷新、配置目录 | 1098 | ai + `OutputStyle` | 拆分，见下 |
| `main.rs`：`build_user_guidance`（读 `~/.agents/AGENTS.md`） | ~10 | — | 搬入 kit |
| `main.rs`：`build_environment` | ~25 | os_info | **不共享**：它把"今天日期"写进 system prompt，常驻进程里会过期 |
| `main.rs`：`build_session`、`data/system.md` | — | — | 留在 CLI；两个 app 的装配和提示词本来就不同 |
| `output.rs`、`tui.rs`、`CliRenderer` | 1685+ | clap / crossterm / indicatif | 留在 CLI，纯终端呈现 |

**`config.rs` 的拆法：** 唯一的 CLI 专属耦合是 `output_style`。kit 持有 `Settings { model, options, policy_mode, hooks }` 和加载逻辑；把现有的 `hook_config::<T>(key)` 泛化成按顶层键取任意段的 `section::<T>(key)`。CLI 的 `UserSettings` 变成 `{ base: kit::Settings, output_style }`，`KNUTH_OUTPUT_STYLE` 覆盖留在 CLI。personal-agent 从同一个 `knuth.yaml` 取自己的 `personal:` 段，并与 CLI 共用同一份 `auth.json`。

## 边界

- `knuth-cli` 的改动仅限 Phase 0：`use` 路径、`Cargo.toml`、`UserSettings` 薄包装。不加子命令，不改行为。
- 核心层只做三处机制性改动（Phase 1 与 2.4–2.5），全部是新增入口或内部加固，不改现有公开签名——`AgentConfig` 不加字段，CLI 不需要跟着改。
- 不改 `EventStore` trait、`AgentEvent` 枚举和 hash 链格式。
- **推送走 tool，不走订阅转发**：模型自己决定何时开口，空 tick 可以沉默。
- 通道默认 Telegram Bot API（long-polling，无需公网回调）；换通道只动 `personal-agent/src/telegram.rs`。
- 单用户原型：不做多用户和鉴权体系，入站用 chat_id 白名单。
- 遵守仓库要求：如无必要，勿增实体。

## 全局约束

- 每个行为都先有失败的测试或可运行的验收检查。
- 新 actor 一律用现有 `Actor` trait + `spawn_actor`。
- bot token 走环境变量（`TELEGRAM_BOT_TOKEN`，`dotenvy` 已在用），不进 yaml、不落日志。
- `reqwest` 版本与 feature 对齐 `crates/ai/Cargo.toml:55`，提升为 workspace 依赖，不引入第二个 HTTP 栈。

---

## Phase 0 — 抽取 `knuth-kit`（纯搬迁，行为不变）

- [x] 0.1 新建 `crates/knuth-kit`，加入 workspace；依赖 `ai`（带 CLI 现在启用的四个 provider feature）、`knuth-core`、`knuth-agent`、`serde_yaml`。
- [x] 0.2 `git mv` 搬入 `policy.rs`、`skill.rs`、`hooks/`，测试随文件走，只改 `use` 路径。
- [x] 0.3 拆 `config.rs`：模型/选项/认证/目录函数进 kit；`output_style` 相关与 `default_history_file` 留在 CLI。`hook_config` 原样保留（宽松，读 `hooks:` 下的键），另加 `section`（严格，读任意顶层键，值非法即报错）。
- [x] 0.4 `build_user_guidance` 搬入 kit 的 `config.rs`（紧挨它依赖的 `default_agents_file`，不单开文件）。
- [x] 0.5 `knuth-cli` 改为依赖 kit，删掉自己用不到的直接依赖。

**验收：** `cargo test --workspace` 全绿，kit + cli 的测试总数等于搬迁前 cli 的测试数（`18d183a` 上是 72 个，只搬不改）；`cargo clippy --workspace` 无新告警；`knuth-cli chat -p "hi"` 与 `--print-config` 输出与搬迁前一致。

**完成记录（2026-11-11）：** 测试 cli 29 + kit 43 = 72；clippy 仍是搬迁前的 23 条既有告警；`--print-config` 逐行一致（`provider_extras` 是 `HashMap`，行序本身每次运行都会变）；真实 `chat -p` 一轮通过。与"只搬不改"的两处出入：`yaml_file_shape_parses` 里对 `output_style` 的一行断言改为 `extra.is_empty()`；`EnvGuard` 测试辅助在 cli 的 `config.rs` 里留了一份副本。

## Phase 1 — 核心：持久化与恢复

- [ ] 1.1 新增 `knuth-core/src/jsonl_store.rs`：`JsonlEventStore` 实现现有 `EventStore` trait。
  - 每行一个 `StoredEvent`，append-only，`append` 后 `flush`。
  - 打开已有文件时恢复 `stream_seq` 与 `parent_hash`，跑一次 `verify_hash_chain`。
  - 测试：写 N 条 → 重开 → `range` 一致且校验通过；尾部半行（模拟掉电）→ 截断并报告，不 panic。
- [ ] 1.2 `EventLog::resume(store)`：`range(0, ..)` 后逐条 `apply_event`，不广播。
- [ ] 1.3 新增入口 `AgentSession::build_with_store(id, name, description, config, store)`，store 非空即走 `resume`；现有 `build_with_id` 改为带 `InMemoryEventStore` 调它。`AgentActor::new`（`harness.rs:334`）改为接收 store。

**验收：** 集成测试——用 `JsonlEventStore` 跑两轮 → drop session → 同路径重建 → `messages()` 与之前一致、hash 链校验通过、第三轮的请求里带着前两轮内容。CLI 测试不受影响。

## Phase 2 — `personal-agent` 骨架：常驻、定时触发、加固

- [ ] 2.1 新建 `crates/personal-agent`：clap 两个子命令 `serve` 与 `sessions`。目录约定：`<config_dir>/personal/{sessions,memory,workspace}`。
- [ ] 2.2 装配：kit 的 `Settings`、`DefaultPolicyEngine`（默认工具 + `SkillTool`）、三个 after-tool hook，加自己的 `data/system.md`（常驻语境：会被定时/消息唤醒、沉默是合法选项；**不写日期**）。经 `build_with_store` 挂 `JsonlEventStore`。
- [ ] 2.3 `TickerActor`：按 `personal.triggers: [{name, every, prompt}]` 定时 `submit_input`。
  - 输入前缀带触发名和当前时刻——这同时是模型获知"现在几点"的唯一来源。
  - 同名 trigger 队列里已有未消费的一条时跳过本次（防堆积）。
- [ ] 2.4 **会话轮转**：核心没有上下文压缩，单个永续 session 迟早撑爆窗口。`current.json` 记 `{session_id, started_on}`；启动时同日则 resume，跨日则新开；运行中跨日后在下一次空闲时关旧开新。连续性由 Phase 4 的记忆承担。
  - `ponytail:` 按天轮转是粗粒度上限；核心有了压缩后改为按 token 预算。
- [ ] 2.5 工具任务 panic 不再卡死 turn（knuth-agent）：`harness.rs:973` 的 spawn 里用 `futures::FutureExt::catch_unwind` 包住 `policy_engine.execute`，panic 转成 `ToolFinished` 的错误结果。测试：必 panic 的工具 → turn 以工具错误结束。
- [ ] 2.6 `BashTool` 加超时（knuth-agent）：照抄 `python.rs:45` 的 `sleep` 分支，默认值比 python 的 30s 宽。
- [ ] 2.7 `serve` 监听 session actor 退出与连续模型调用失败：记日志并以非零码结束，交给 launchd/systemd 重启，不在进程内自愈。
  - 这同时兜住 Codex OAuth 过期：token 只在启动时刷新一次（`load_codex_auth_json`），常驻数小时后会失效，重启即重新刷新。
  - `ponytail:` 靠重启续期；嫌粗再给 `AgentSession` 加运行时换 `StreamOptions` 的入口。
- [ ] 2.8 `sessions` 子命令：列出持久化 session（id、起始日、事件数）。

**验收：** `personal-agent serve` 配一个 1 分钟 trigger → 事件日志每分钟一个完整 turn → Ctrl-C 干净退出 → 重启后接着同一个 session。让 agent 跑 `sleep 99999` → 超时后 turn 正常结束、后续 tick 照常。把 `current.json` 的日期改成昨天后重启 → 新开 session。

## Phase 3 — Telegram 通道

- [ ] 3.1 `personal-agent/src/telegram.rs`：`NotifyTool` 实现 `AgentTool`，参数 `{message}`，调 `sendMessage`；注册进 2.2 的工具表。工具内自带时间窗限流（防刷屏），超限返回工具错误——不需要动 policy。
- [ ] 3.2 `TelegramPollActor`：`getUpdates` long-polling，白名单 chat_id 的消息 `submit_input` 进 session，其余丢弃并记日志。
- [ ] 3.3 入站消息与 tick 共用 `pending_input_queue`，无需额外协调。

**验收：** 给 bot 发"明早提醒我 X" → 经 notify 收到确认；一个判断为"无事发生"的 tick → 日志有 turn、Telegram 无消息；陌生 chat_id 的消息不产生 turn。

## Phase 4 — 跨 session 记忆

- [ ] 4.1 记忆目录 `<config_dir>/personal/memory/`：`MEMORY.md` 索引 + 每条记忆一个 md。
- [ ] 4.2 `MemoryRecallHook` 实现 `ContextHook`：每个 model step 前读 `MEMORY.md`，放进 `ContextPatch.hints`。
- [ ] 4.3 写记忆不加新机制：system prompt 指示模型用现有 `write_file` 写该目录；轮转前（2.4）插入一条"把今天值得留下的写进记忆"的输入。

**验收：** 告诉 agent 一个偏好并让它记住 → 触发轮转（改 `current.json` 日期后重启）→ 新 session 里的回答体现该偏好。

---

## 文件清单

**knuth-kit（新增）**
- `Cargo.toml`、`src/lib.rs`
- `src/policy.rs`、`src/skill.rs`、`src/hooks/{mod,common,tool_offload}.rs` — 自 knuth-cli 搬入
- `src/config.rs` — 自 knuth-cli 拆出的模型/选项/认证/目录部分 + `section` + `build_user_guidance`

**personal-agent（新增）**
- `Cargo.toml`、`data/system.md`
- `src/main.rs` — clap、装配、`serve`、`sessions`、轮转
- `src/ticker.rs` — `TickerActor`
- `src/telegram.rs` — `NotifyTool`、`TelegramPollActor`
- `src/memory.rs` — `MemoryRecallHook`

**knuth-core**
- 新增 `src/jsonl_store.rs`；`src/lib.rs` 导出

**knuth-agent**
- `src/event_log.rs` — `EventLog::resume`
- `src/harness.rs` — `build_with_store`、`AgentActor::new` 接收 store、工具任务 panic 捕获
- `src/tools/bash.rs` — 超时

**knuth-cli**
- `Cargo.toml`、`src/main.rs`、`src/config.rs`、`src/tui.rs` — 仅 `use` 路径与 `UserSettings` 包装
- 删除（搬走）：`src/policy.rs`、`src/skill.rs`、`src/hooks/`

**根 `Cargo.toml`**
- workspace 成员加两个 crate；`reqwest` 提为 workspace 依赖

## 覆盖矩阵

| 能力 | 实现 | 所在 crate | 验证 |
|---|---|---|---|
| CLI 行为不变 | 纯搬迁 | kit / cli | 测试总数不变且全绿 |
| 重启不失忆 | `JsonlEventStore` + `EventLog::resume` | core / agent | 重建后 messages 一致 + hash 链通过 |
| 损坏容错 | 打开时截断半行 | core | 掉电模拟测试 |
| 定时触发 | `TickerActor` → `submit_input` | personal-agent | 每分钟一个 turn |
| 触发防堆积 | 同名 trigger 去重 | personal-agent | 长 turn 期间只排一条 |
| 上下文不撑爆 | 按天轮转 session | personal-agent | 改日期后重启新开 session |
| 工具 panic 不卡死 | spawn 内 `catch_unwind` | agent | 必 panic 工具 → 工具错误 |
| 工具挂起不卡死 | `BashTool` 超时 | agent | `sleep 99999` 后 tick 照常 |
| 故障可见、认证续期 | 非零码退出交给外层重启 | personal-agent | 注入 store 错误 → 进程退出并留日志 |
| 主动推送 | `NotifyTool`（模型自主调用） | personal-agent | 提醒场景收到消息 |
| 可以沉默 | 推送走 tool | personal-agent | 空 tick 无出站消息 |
| 防刷屏 | `NotifyTool` 内时间窗限流 | personal-agent | 超限返回工具错误 |
| 入站触发 | `TelegramPollActor` 白名单 | personal-agent | 陌生 chat_id 不产生 turn |
| 跨 session 记忆 | 记忆目录 + `ContextHook` | personal-agent | 轮转后复现旧偏好 |
