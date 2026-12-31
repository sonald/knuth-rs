# 模型目录更新记录 · 2026-10-16

第一批只更新目录和生成流程；第二批请求行为与验证记录见下文。目录记录存在不等于真实 API 已验证可用。

## 固定来源

- 上游：[earendil-works/pi](https://github.com/earendil-works/pi)，原 `badlogic/pi-mono` 地址现重定向到这里。
- 提交：[`4954d760504c11df9b2cbdc040346107b6a8153d`](https://github.com/earendil-works/pi/commit/4954d760504c11df9b2cbdc040346107b6a8153d)，提交时间 2026-10-15 19:21:57 UTC。
- 该提交的 [nix/model-catalog.json](https://github.com/earendil-works/pi/blob/4954d760504c11df9b2cbdc040346107b6a8153d/nix/model-catalog.json) 固定目录版本为 `sha256-ffa3e98626230f378f80200debb736c4a2238b5f2ba246a92cfc7d8e19604678`。
- [固定目录下载地址](https://pi.dev/api/models/revisions/sha256-ffa3e98626230f378f80200debb736c4a2238b5f2ba246a92cfc7d8e19604678?types=chat,image,classifier)。本次取得 931299 字节，实际 SHA256 与版本一致。
- 机器可读的版本及更新范围保存在 [models.upstream.json](models.upstream.json)。生成时只读取固定版本，不读取浮动的 `main` 或实时目录。

上游现在将模型数据通过 pi.dev 单独发布；`models.generated.ts` 引用各 provider 的封装文件，后者读取未纳入 Git 的 JSON。因此只下载 TS 文件或固定 Git 提交不足以复现目录，还必须固定数据版本。

## 原有目录与 8 个未提交条目的来源

Knuth 导入提交 `8cf2049b5f7513f152543f8310f3e87f562cf865` 中的 938 条目录，与本机 `c4pt0r/pie` 的目录字节完全一致，SHA256 为 `814c3935c22e90f58e7c0feec86604a4e990ed3fb343325c66d4667fca4dfce1`。该目录在 pie 中来自初始提交 `ced9d5becbc08c8d7b6a819ba0bcfdca068a8bd9`。

本次开始时的工作区比 Knuth HEAD `6350f6616cb95ab8a6d59927add6815bcef2edc1` 多 8 条：`openai` 和 `openai-codex` 各有 `gpt-5.6-luna`、`gpt-5.6-sol`、`gpt-5.6-terra`、`gpt-6-astra`。上游历史可证实这些模型及字段；无法据此确定原未提交修改由谁、何时、从哪个精确版本生成。

| 上游变更 | 提交与日期 |
|---|---|
| 两个 provider 加入 GPT-5.6 Luna / Sol / Terra | [7df2a94e](https://github.com/earendil-works/pi/commit/7df2a94e0fb1606aace92e662a176d668b93d20d)，2026-07-09 |
| 两个 provider 加入 GPT-6 Astra | [17de82d7](https://github.com/earendil-works/pi/commit/17de82d7bea18a6589677a9761baabc2060c9efb)，2026-09-04 |
| 统一 Sol 标准价格，包含 Codex | [db91e033](https://github.com/earendil-works/pi/commit/db91e0331942c251e6b21fa8fc6e75403207ce2b)，2026-09-22 |
| 直接 OpenAI GPT-6 支持会话中调整 effort | [60ac3bcc](https://github.com/earendil-works/pi/commit/60ac3bcc3b8d6df34a44c0ed677a9eb9c74e52ac)，2026-10-14 |

这些变更均可在上游 `packages/ai/scripts/generate-models.ts` 的历史中核对。

## 本批差异

相对开始时的工作区：946 → 950 条，新增 4 条、修改 2 条、删除 0 条。相对 Knuth HEAD：新增 12 条，原有 938 条全部保持原值。

| 条目 | 相对开始时工作区的变化 |
|---|---|
| `openai/gpt-5.6-luna`、`gpt-5.6-sol`、`gpt-5.6-terra` | 与固定上游一致，无变化 |
| `openai/gpt-6-astra` | `compat.supportsMidConvoEffort` 增加为 `true` |
| `openai-codex/gpt-5.6-luna`、`gpt-5.6-terra`、`gpt-6-astra` | 与固定上游一致，无变化 |
| `openai-codex/gpt-5.6-sol` | 修正基础和长上下文档价格，见下表 |
| `anthropic/claude-fable-5-1`、`claude-opus-5-5`、`claude-sonnet-5-5`、`claude-haiku-5-5` | 新增，全部字段取自固定上游 |

Sol 目录价格单位为美元 / 百万 token。这里记录上游元数据变化，不代表账户实际账单；当前 Rust 仅使用基础价格。

| Codex Sol 价格字段 | 原值 | 新值 |
|---|---:|---:|
| input / output / cacheRead / cacheWrite | 5 / 30 / 0.5 / 6.25 | 4 / 20 / 0.4 / 5 |
| 输入超过 272000 token 的同四项 | 10 / 45 / 1 / 12.5 | 8 / 30 / 0.8 / 10 |

新 Anthropic 条目与 [Anthropic 官方当前模型概览](https://platform.claude.com/docs/en/models/overview) 的 API ID、1M context、128K output 和基础输入/输出价格交叉核对一致：Fable 5.1 为 10/50、Opus 5.5 为 4/20、Sonnet 5.5 为 2/10、Haiku 5.5 起价为 0.1/0.5。详细缓存和分档元数据保留固定上游值。

使用准确 API ID，例如 `anthropic/claude-haiku-5-5`；没有创建 `claude-haiku-5.5` 这样的点号别名。只加入当前官方主力四款的 Anthropic 直连条目，本批没有扩展 Bedrock、Vertex、代理条目，也没有删除旧型号。

## 生成与复现

从仓库根目录运行：

```bash
bash crates/ai/scripts/regen_models.sh

# 已下载的固定目录也可离线使用，仍验证 SHA256。
CATALOG_PATH=/absolute/path/to/catalog.json bash crates/ai/scripts/regen_models.sh

node --test crates/ai/scripts/regen_models.test.mjs
cargo test -p ai --features all-providers --test models_catalog
```

脚本仅覆盖 pin 中列出的 12 个 `(provider, id)`，其余目录条目保留。因此固定版本只适用于这 12 条，不表示整个 950 条目录与最新上游一致。相同旧目录和固定数据重跑得到相同字节；未经选择的本地变更仍保留。

转换仅过滤 `type == "chat"` 并移除 `type` 字段，适配 Rust 已有的纯聊天目录格式。其他字段原样保留，包括 Rust 暂不消费的元数据。下载、校验和、条目唯一性、provider/API 和必需字段验证全部成功后，才在同一文件系统内以 rename 替换目标；失败时保留原文件并清理临时文件。旧 `TS_PATH` 参数显式报错，避免误用旧流程。

未来升级需同时审阅并更新提交号、目录 revision、选择清单，再审查语义差异。无需新增运行时联网更新或引入上游的完整模型生成工具链。

### 本次验证

- 固定目录的在线下载生成、离线生成均成功；实际下载内容通过 SHA256 验证。
- 脚本 9 项回归测试通过：重复生成字节一致、保留未选择条目与未知字段，以及 checksum、缺失/重复模型、必需字段、API、数值、下载失败时保留原文件并清理临时目录。覆盖空格和单引号路径。
- Rust 目录集成测试 5 项通过，包含 pin 中全部 12 个模型经 `get_model` 查找成功。
- 逐项比较确认原有 938 条不变，12 个选择条目除移除 `type` 外与固定上游完全一致。
- Bash 语法检查、ai crate 格式检查、`git diff --check` 通过。
- 未运行完整 provider 回归，也未发起真实模型 API 请求。本批不改请求实现，不将目录验证作为调用成功证据。

## 第二批：思考等级与 Anthropic adaptive thinking

继续使用上述固定上游版本。本批只补请求参数，不更新模型目录或用户配置。

- 现有 `ThinkingLevel`、`ModelThinkingLevel` 增加 `Max`，加载器保留 `thinkingLevelMap.max` 和显式 `null`。没有新增公开类型。
- Responses/Codex/Azure 的 Simple 入口先按上游顺序选择支持等级（先更高、再更低），没有声明的 `xhigh/max` 视为不支持；原生入口不降级，缺失映射时保留显式值。两条路径均只在请求构造处应用一次映射。原生入口遇到显式 null 时在本地报错。
- 显式 `none/off` 使用目录的 `off` 映射；目录禁止关闭时本地报错，不悄悄开启。无 effort 时仍保留服务端默认。无推理能力的模型不发送 reasoning。未知字符串或非字符串 effort 走公开 Error 事件。
- Anthropic 四款新模型按 `forceAdaptiveThinking` 默认使用 `thinking.type=adaptive`；旧 enabled/budget 写法转成 adaptive 并移除 budget。未填写 effort 时不擅自设置档位。
- CLI 已有的 `reasoning_effort` 和 Simple reasoning 写入 `output_config.effort`，minimal 收敛为 low；Simple 显式等级优先于基础 effort。显式 adaptive 的其他字段保留。
- `off:null` 的 Anthropic 模型拒绝 disabled；Haiku 5.5 可以 disabled，但不能同时用 xhigh/max。disabled 与 Simple reasoning 冲突时本地报错。旧预算模型忽略 effort，非推理模型不发送 thinking；Simple 自动预算受输出总上限约束并保留 1024 token 答复空间，显式预算不静默修改，非法预算在本地报错。
- adaptive/预算思考期间不发送 temperature，`supportsTemperature:false` 也不发送。其他 provider 仅补齐新增枚举的分支，沿用原有高档回退方式；Azure 复用 Responses 请求构造，因此同时获得其映射和校验。

参数依据：[OpenAI reasoning](https://developers.openai.com/api/docs/guides/reasoning)、[Anthropic effort](https://platform.claude.com/docs/en/build-with-claude/effort)；目录支持范围以固定元数据为准。未移植上游的会话中 effort 标记或 `between_tools` 模式。

第二批初次验证（下述复审又补充了边界修复）：

- 修复前复现了 `max` 反序列化失败、Codex minimal 未映射、Anthropic 新模型缺失 adaptive、显式 adaptive 被 Simple 覆盖及非法请求被发出的失败。
- `cargo test -p ai --features all-providers`：252 项通过。新增 7 组 OpenAI/Codex 与 7 组 Anthropic 请求捕获测试，覆盖普通/Simple 入口、目录模型、映射一次、缺省、null、关闭、非法参数、温度和旧预算。
- `cargo test -p knuth-cli config::tests`：15 项通过。
- `cargo test --workspace --no-run`：全部测试目标编译成功。
- `cargo clippy -p ai --features all-providers --tests -- -D warnings`、ai 格式检查和 diff 检查通过。
- 所有请求测试使用本地模拟服务；未发起真实模型 API 请求。

## 两批复审与修复

复审发现以下问题并补上先失败、修复后通过的回归测试。

| 问题与触发条件 | 修复与覆盖 |
|---|---|
| 原生 Responses/Codex/Azure 请求指定 xhigh/max、模型没有对应映射时，被 Simple 的规则静默降为 high | 只有 Simple 选择支持等级；原生入口保留没有映射的已知等级。修正原先把回归当正确结果的断言，补 Azure 和真实旧 gpt-5.2 |
| 旧 Sonnet 4.5、Haiku 4.5 等预算模型使用已有 reasoning_effort 配置，被新增不支持的 output_config | 只在 adaptive 路径消费 effort，预算模型保留原先忽略行为。普通和 Simple 均覆盖 |
| 新 Max 默认预算 32768 超过 Opus 4.0/4.1 的 32000 上限；High 配合 4096 输出额度也超限 | 自动预算限制在模型/用户总输出额度内，留 1024 token 答复空间；过小额度或显式越界预算在本地报错 |
| Claude 3 等非推理模型的 Simple 等级生成 thinking 参数（既存缺口） | 请求构造按 model.reasoning 判断，不发送 thinking/effort，保留 temperature |
| 本地目录根或 provider 内容误写成数组，生成脚本报告成功但选定条目在 JSON 序列化时丢失 | 写入前验证现有目录结构；两条失败回归确认原文件原样保留 |

本轮验证：ai all-providers **259 项通过**，生成脚本 **11 项通过**，CLI 配置 **15 项通过**；workspace 测试目标编译、ai 严格 clippy、格式和 diff 检查均通过。没有真实模型 API 调用。

仍有意保留的上游差异：

- 未配置 OpenAI/Codex effort 时保留 Knuth 原来的 API 默认行为，不照搬上游的显式 none 默认值。
- 原生请求遇到目录显式 null、未知等级或非字符串时在本地报错，不照搬上游部分透传/省略逻辑；缺失映射不等于显式不支持。
- Anthropic Simple 的 `max_tokens` 继续表示实际总输出上限，不像上游那样在显式额度上再加思考预算；因此缩减自动预算，或在额度不够时本地报错。
- 旧预算模型的 Opus 4.5 effort 仍保持原先忽略行为，没有额外添加按型号判断能力的白名单。

## 当前行为与剩余差异

| 上游数据 | 当前 Rust 行为 |
|---|---|
| `thinkingLevelMap.max` | 已加载；Responses/Codex 和 Anthropic 支持相应请求映射 |
| Codex 等级映射 | 普通和简化调用均使用模型映射，已做 HTTP 请求捕获验证 |
| Anthropic adaptive thinking、effort、温度限制 | 已接入并验证四款新模型及旧预算路径 |
| `cost.tiers` | JSON 保留，Rust 费用仍按基础固定价格计算 |
| `inputLimits`、`promptCache` | JSON 保留，当前加载器不读取 |
| 新 `compat` 标志 | 作为 JSON 保留，不能据此宣称 grammar tools、tool search、会话中调整 effort 等行为已实现 |

请求构造已通过本地模拟 HTTP/SSE 验证；真实端点、认证、账号权限和完整会话仍需单独验收。目录中的其余能力标记不能据此视为已实现。

## 2026-10-29：OpenAI 模型刷新

固定上游提交更新为 [babe30a7](https://github.com/earendil-works/pi/commit/babe30a7e6c185346c85859da30b58183e5964f0)，目录 revision 为 `sha256-7fe1b41feaf43a7aad4bc832e6b306c7ced56e6d41bbc724b74e91eeacff6edf`。新增 `openai` 和 `openai-codex` 的 `gpt-6-luna`、`gpt-6-sol`、`gpt-6.1-sol`，其余目录条目不变。

[OpenAI 官方模型目录](https://developers.openai.com/api/docs/models)也列出 `gpt-6.1-terra`，但此固定上游目录没有对应聊天模型，暂未加入。官方列出的旗舰模型上下文窗口为 1.05M；上游目录的上下文额度更保守（直接 API 为 272000，Codex 的 6.1 Sol 为 500000），本次沿用上游值。目录记录不代表账号拥有访问权限或真实请求已验证，分档费用仍不参与 Rust 的费用计算。

## 2026-12-31 直连模型

实测 `openai/gpt-6.2-sol` 在缺省和显式推理强度下都拒绝 `temperature`。Responses 对该模型缺省省略温度，显式的 `compat.supportsTemperature` 优先。Sonnet 5.6 沿用目录中的禁用设置。保留上游生成文件原值。

按 [pi v1.12.0 的固定目录](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/nix/model-catalog.json) 重新生成所选 20 项。新增 `openai/gpt-6.2-sol` 和 `anthropic/claude-sonnet-5-6`，可直接用作 `KNUTH_MODEL`，无需自定义地址。原有条目中只有 `openai-codex` 的 GPT-6 Astra、Luna、Sol 和 6.1 Sol 增加 `supportsMidConvoEffort` 元数据，运行时仍不消费该字段。

[OpenAI](https://developers.openai.com/api/docs/models/gpt-6.2-sol) 和 [Anthropic](https://platform.claude.com/docs/en/about-claude/pricing) 的标准短上下文价格均为每百万输入 2 美元、输出 10 美元。直连 Sol 按标准价估算时，新输入、缓存读取和写入合计超过 272,000 token，整次请求的输入、缓存读写单价翻倍，输出单价乘 1.5。输出不计入分档门槛。其他模型和自定义价格未启用这项分档。账号权限和实际费用以服务商为准。

实测直连 Sol 接受 295,489 个输入 token。内置 `openai/gpt-6.2-sol` 加载时将上游的 272,000 修正为官方总窗口 1,050,000，让 ACP 和终端按实际容量显示用量。官方单次输入上限 922,000，输出上限 128,000。保留固定目录原文和自定义窗口。
