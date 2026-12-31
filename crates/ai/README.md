# pie-ai (Rust)

Rust port of [`@earendil-works/pie-ai`](https://github.com/earendil-works/pi) — a unified streaming
LLM client. Every supported model (Anthropic, OpenAI Responses / Completions / Codex, Google
Gemini, Vertex, Bedrock, Mistral, Azure, Cloudflare, OpenAI-compatible endpoints) is reached
through a single `stream(model, context, options)` call that yields a normalized
`AssistantMessageEventStream`.

## Status

A feature-gated source-level port mirroring the TypeScript layout. The table records implemented
behavior and the explicit remaining limitations.

| Layer | Status |
|-------|--------|
| Core types (`types.rs`) | implemented |
| Event stream (`utils/event_stream.rs`) | implemented + tested |
| Registry + entry points (`api_registry.rs` / `stream.rs`) | implemented |
| Anthropic | working — SSE, text/thinking/tool_use, cache_control, budget/adaptive thinking, model-aware effort, compat |
| OpenAI Responses | working — text/refusal/reasoning/function_call, model-aware effort, output-item replay, cache key and model-specific retention |
| OpenAI Completions | working — catch-all; parallel tool_calls, reasoning_content, `[DONE]` |
| OpenAI Codex | working (HTTP/SSE path) — instructions body, codex headers, model-aware effort; WebSocket transport TODO |
| Azure OpenAI Responses | working — reuses Responses consumer; deployment-name + api-key header |
| Google Gemini | working — text/thought parts, functionCall, thinking budget |
| Google Vertex | working — access token or service-account ADC via `GOOGLE_APPLICATION_CREDENTIALS`; reuses Gemini consumer |
| Amazon Bedrock | working — Converse Stream with Bearer token or SigV4 environment credentials |
| Mistral | working — chat-completions-shaped; x-affinity, alphanumeric tool ids |
| Cloudflare | catalog + base-url placeholder support; the `cloudflare` feature alone does not wire a provider. Enable the model's corresponding `anthropic`, `openai-responses`, or `openai-completions` feature to make requests. |
| Faux | scriptable — queue `AssistantMessage`s, replayed as event sequences |
| Models registry | generated catalog loaded from `models.generated.json` |
| Cost accounting | `Usage.cost` uses `Model.cost` with the cache lifetime and long input adjustments below |
| Cross-provider `transform_messages` | implemented helper (image downgrade, thinking, id normalization, synthetic results); provider-local conversion remains the default and global handoff is caller-owned |
| Context-overflow detection (`overflow.rs`) | implemented — all provider error patterns |
| Anthropic OAuth (PKCE) | implemented — authorize URL, local listener, exchange, refresh |
| OpenAI Codex / Copilot OAuth | not implemented |
| Images | unsupported — `images(...)` returns an explicit error |

Cost estimates use the per-million-token prices in `Model.cost`. With the standard
$2.50 cache write price, [GPT-6.2 Sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol)
12-hour writes cost $5 per million and [Claude Sonnet 5.6](https://platform.claude.com/docs/en/about-claude/pricing)
1-hour writes cost $4 per million. Only the subset reported by the service at
that lifetime gets this rate. Missing breakdowns and other configured prices
retain the catalog calculation.

For direct GPT-6.2 Sol at standard prices, more than 272,000 input tokens
(including cache reads and writes) doubles the input and cache rates and
multiplies the output rate by 1.5 for the whole request. The context window
is 1,050,000 tokens. Custom rates and other models keep their base prices.
Service tiers remain outside this estimate.

`bedrock_anthropic::Converter` is a standalone utility for legacy Bedrock-Anthropic event
envelopes. It is not a provider registered by `register_builtins`; the built-in Amazon Bedrock
path is the Converse Stream implementation in `providers::amazon_bedrock`.

Mock-SSE end-to-end tests (`tests/anthropic_sse_e2e.rs`) prove the shared HTTP→SSE→event pipeline
against a local server (no API key). Catalog entries describe upstream metadata, not verified
live API availability. OpenAI/Codex reasoning maps and Anthropic adaptive thinking/effort are
covered by request-capture tests. Other pricing thresholds, input limits and
mid-conversation effort updates remain unimplemented. See the
[catalog update record](MODEL_CATALOG.md).

Responses function tools explicitly send `strict: false` so the API keeps optional
arguments optional. For instance, creating a file must omit `expected_version`.
Tool batch validation and file version checks still run locally.

For [Responses prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching)
on models advertising `supportsExplicitPromptCacheMode` (including GPT-6.2 Sol),
`cache_retention: none` uses explicit mode with no breakpoints. The default
`short` uses automatic 30-minute caching. Opting into `long` requests 12 hours
and doubles the cache write rate on Sol. Older endpoints retain the legacy
24-hour option where supported.

### HTTPS

The HTTP client validates server certificates using both WebPKI and the native trust
store. On Linux, a managed proxy's CA can be supplied through the system trust
store or the process's `SSL_CERT_FILE` PEM bundle. Hostname verification stays enabled.

### Tests

```
cargo test -p ai --features all-providers
```

## Layout

```
src/
  lib.rs                         barrel
  types.rs                       core types
  stream.rs                      stream() / streamSimple() / complete()
  api_registry.rs                registerApiProvider / getApiProvider
  models.rs / models_generated.rs
  images.rs / image_models.rs      image generation model metadata; generation unsupported
  env_api_keys.rs
  oauth.rs
  session_resources.rs
  providers/
    anthropic.rs
    openai_responses.rs
    openai_completions.rs
    ...                          one file per wire protocol or vendor
  utils/
    event_stream.rs
    sanitize_unicode.rs
    json_parse.rs
    ...
    oauth/
      anthropic.rs
      github_copilot.rs
      ...
```

Each Rust file has the same name as its TS counterpart (snake_case instead of kebab-case).

## Updating the model catalog

`models.upstream.json` pins an upstream Git commit, its pi.dev catalog revision (SHA256), and
the model IDs to refresh. The script updates only that selection, preserving all other entries
in `src/models.generated.json`. This is a scoped refresh, not a full catalog or provider sync.

```bash
bash crates/ai/scripts/regen_models.sh
# Offline: use the exact downloaded catalog; its checksum is still required to match.
CATALOG_PATH=/path/to/pinned-catalog.json bash crates/ai/scripts/regen_models.sh
node --test crates/ai/scripts/regen_models.test.mjs
```

Run these commands from the repository root. Generation requires Bash, Node.js 18+ and curl
(curl is not needed with `CATALOG_PATH`). Downloads, checksums and selected model fields are
validated before an atomic replacement of the existing file. `TS_PATH` is no longer accepted:
current upstream TypeScript catalogs depend on separately hydrated model data.

For a future refresh, review a specific upstream commit's `nix/model-catalog.json`, update
the commit/revision and selected IDs together, rerun the script, inspect the semantic diff,
and run `cargo test -p ai --features all-providers --test models_catalog`. Prices and capabilities
must be reviewed separately from the Rust provider implementation. The provenance, current
selection and deferred behavior are recorded in [MODEL_CATALOG.md](MODEL_CATALOG.md).

## Thinking levels

For Responses/Codex/Azure, Simple reasoning selects a supported universal level before
the request builder applies `thinking_level_map` once. It selects the next supported higher
level, then a lower level; missing `xhigh`/`max` entries are unsupported for Simple selection.
Native `StreamOptions.provider_extras["reasoning_effort"]` does not clamp: absent mappings
preserve the requested level, including `xhigh/max` on custom endpoints. An explicit null
mapping returns a local error. Explicit `none`/`off` uses the model's `off` mapping; a model
that forbids disabling reasoning returns an error before sending HTTP. Unknown effort
strings and non-string values also return errors. Omitted effort preserves the server default.

Anthropic models with `compat.forceAdaptiveThinking` use adaptive thinking, including when
the caller supplies the old enabled/budget shape. `reasoning_effort` becomes
`output_config.effort`; omitted effort preserves the API default. Explicit adaptive options
are preserved, and temperature is omitted for active thinking or `supportsTemperature: false`.
Simple reasoning overrides base effort for adaptive models. Legacy budget models ignore
`reasoning_effort` as before, and non-reasoning models send no thinking fields. Simple automatic
budgets fit within the model/user output ceiling and leave 1024 tokens for the answer; an
impossible budget returns a local error. Explicit budgets must be at least 1024 and below
`max_tokens`, and are not silently changed. Explicit disabled thinking conflicts with Simple reasoning.
Models with `off: null` reject disabled thinking; Haiku 5.5 permits disabled thinking only
through `high` effort. Existing budget-thinking models keep their budget path.

When `StreamOptions.provider_extras["rebuilt_history"]` is true and a request to
`anthropic/claude-sonnet-5-6` includes preserved thinking with thinking enabled,
the adapter asks Anthropic to [drop blocks whose original prefix no longer matches](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks).
It sends the corresponding beta header and respects an explicit `thinking.block_binding`.
Knuth sets the hint after reopening a saved conversation, changing system instructions,
or replacing earlier prompts. A normal append-only conversation keeps the API default.

Example Knuth YAML (credentials configured separately):

```yaml
model: anthropic/claude-haiku-5-5
options:
  max_tokens: 4096
  reasoning_effort: high
```

The request contains `thinking: {type: adaptive}` and `output_config: {effort: high}`.
For `openai/gpt-6-astra` or `openai-codex/gpt-6-astra`, the same option becomes
`reasoning.effort`, including `max` when requested.

## Build

```bash
cargo check
cargo build --features all-providers
cargo run --example anthropic_hello --features anthropic   # needs ANTHROPIC_API_KEY
```
