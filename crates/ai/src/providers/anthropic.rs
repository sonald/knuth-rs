//! Anthropic Messages provider. Partial 1:1 port of
//! `packages/ai/src/providers/anthropic.ts` (~1.2k lines).
//!
//! Implemented:
//! - Provider trait + registration
//! - HTTP request shape (POST /v1/messages, streaming)
//! - SSE → AssistantMessageEvent translation (text / thinking / tool_use)
//! - `cache_control` markers on system, last user content, and last tool def
//! - Long-cache retention TTL (`ttl: "1h"`) via `cache_retention: long`
//! - Adaptive thinking and effort from model metadata / provider extras
//! - Budget-based thinking from `provider_extras.thinking` or `SimpleStreamOptions.reasoning`
//! - Compat overrides (Fireworks etc. disable eager-stream + cache_control on tools)
//! - Tool name preservation (no Claude-Code "stealth" rename — that lives in the harness)
//!
//! TODO:
//! - Interleaved-thinking beta toggle
//! - OAuth bearer-token auth path
//! - `redacted_thinking` content blocks
//! - Tool-choice (`auto` / `any` / `none` / specific tool)
//! - Fine-grained tool-streaming beta header negotiation

use async_trait::async_trait;
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;

use crate::api_registry::ApiProvider;
use crate::models::calculate_usage_cost_with_long_writes;
use crate::types::*;
use crate::utils::abort::{self, AbortErrorOrReqwest, AbortableNext};
use crate::utils::event_stream::{AssistantMessageEventSender, AssistantMessageEventStream};
use crate::utils::sse::SseStream;

/// Default Anthropic API host. Used as the fallback when `Model::base_url` is empty.
#[allow(dead_code)]
const ANTHROPIC_BASE_URL: &str = "https://api.anthropic.com";
const ANTHROPIC_API_VERSION: &str = "2023-06-01";

/// Beta flags we always send. Cache + interleaved-thinking + fine-grained-tool-streaming.
const ANTHROPIC_BETAS: &[&str] = &[
    "prompt-caching-2024-07-31",
    "interleaved-thinking-2025-05-14",
    "fine-grained-tool-streaming-2025-05-14",
];

/// Anthropic-compat overrides. Mirrors TS `getAnthropicCompat`.
#[derive(Clone, Debug)]
struct Compat {
    supports_long_cache_retention: bool,
    send_session_affinity_headers: bool,
    supports_cache_control_on_tools: bool,
    allow_empty_signature: bool,
    force_adaptive_thinking: bool,
    supports_temperature: bool,
    #[allow(dead_code)]
    supports_eager_tool_input_streaming: bool,
}

fn resolve_compat(model: &Model) -> Compat {
    let provider = model.provider.0.as_str();
    let base_url = model.base_url.as_str();
    let is_fireworks = provider == "fireworks";
    let is_cf_anthropic = provider == "cloudflare-ai-gateway" && base_url.contains("anthropic");

    // model.compat is an opaque JSON value carrying the AnthropicMessagesCompat shape.
    let compat = model.compat.as_ref();
    let read_bool = |key: &str, default: bool| -> bool {
        compat
            .and_then(|c| c.get(key))
            .and_then(|v| v.as_bool())
            .unwrap_or(default)
    };

    Compat {
        supports_long_cache_retention: read_bool("supportsLongCacheRetention", !is_fireworks),
        send_session_affinity_headers: read_bool(
            "sendSessionAffinityHeaders",
            is_fireworks || is_cf_anthropic,
        ),
        supports_cache_control_on_tools: read_bool("supportsCacheControlOnTools", !is_fireworks),
        allow_empty_signature: read_bool("allowEmptySignature", false),
        force_adaptive_thinking: read_bool("forceAdaptiveThinking", false),
        supports_temperature: read_bool("supportsTemperature", true),
        supports_eager_tool_input_streaming: read_bool(
            "supportsEagerToolInputStreaming",
            !is_fireworks,
        ),
    }
}

/// Anthropic-specific opts mirror `AnthropicOptions` on the TS side. Threaded through
/// `provider_extras` on the universal path.
#[derive(Clone, Debug, Default, Serialize)]
pub struct AnthropicOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<AnthropicThinking>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AnthropicThinking {
    /// Per Anthropic API: `"enabled"`, `"adaptive"`, or `"disabled"`.
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_tokens: Option<u32>,
}

#[derive(Default)]
pub struct AnthropicProvider {}

#[async_trait]
impl ApiProvider for AnthropicProvider {
    fn api(&self) -> &str {
        KnownApi::AnthropicMessages.as_str()
    }

    fn stream(
        &self,
        model: &Model,
        context: &Context,
        options: Option<&StreamOptions>,
    ) -> AssistantMessageEventStream {
        let (stream, sender) = AssistantMessageEventStream::new();
        let model = model.clone();
        let context = context.clone();
        let options = options.cloned().unwrap_or_default();
        tokio::spawn(async move {
            run(model, context, options, sender).await;
        });
        stream
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: &Context,
        options: Option<&SimpleStreamOptions>,
    ) -> AssistantMessageEventStream {
        let mut translated = options.map(|o| o.base.clone()).unwrap_or_default();
        if let Some(options) = options {
            if let Some(level) = options.reasoning.filter(|_| model.reasoning) {
                let thinking = translated.provider_extras.get("thinking");
                if thinking.and_then(|t| t["type"].as_str()) == Some("disabled") {
                    let (stream, mut sender) = AssistantMessageEventStream::new();
                    push_error(
                        &mut sender,
                        model,
                        "reasoning conflicts with disabled thinking".into(),
                    );
                    return stream;
                }
                if resolve_compat(model).force_adaptive_thinking
                    || thinking.and_then(|t| t["type"].as_str()) == Some("adaptive")
                {
                    // The explicit simple level wins over the base effort; map it once below.
                    translated
                        .provider_extras
                        .insert("reasoning_effort".into(), json!(level));
                } else if thinking.is_none() {
                    let max_tokens = translated
                        .max_tokens
                        .unwrap_or(model.max_tokens)
                        .min(model.max_tokens);
                    translated.max_tokens = Some(max_tokens);
                    let budget = options
                        .thinking_budgets
                        .as_ref()
                        .and_then(|b| budget_for(b, level))
                        .unwrap_or(default_budget_for(level))
                        .min(max_tokens.saturating_sub(1024));
                    translated.provider_extras.insert(
                        "thinking".into(),
                        json!({ "type": "enabled", "budget_tokens": budget }),
                    );
                }
            }
        }
        self.stream(model, context, Some(&translated))
    }
}

fn budget_for(b: &ThinkingBudgets, level: ThinkingLevel) -> Option<u32> {
    match level {
        ThinkingLevel::Minimal => b.minimal,
        ThinkingLevel::Low => b.low,
        ThinkingLevel::Medium => b.medium,
        ThinkingLevel::High | ThinkingLevel::Xhigh | ThinkingLevel::Max => b.high,
    }
}

fn default_budget_for(level: ThinkingLevel) -> u32 {
    match level {
        ThinkingLevel::Minimal => 1024,
        ThinkingLevel::Low => 4096,
        ThinkingLevel::Medium => 8192,
        ThinkingLevel::High => 16_384,
        ThinkingLevel::Xhigh | ThinkingLevel::Max => 32_768,
    }
}

// ────────────────────────────────────────────────────────────────────────────────────────────
// HTTP + SSE pipeline
// ────────────────────────────────────────────────────────────────────────────────────────────

async fn run(
    model: Model,
    context: Context,
    options: StreamOptions,
    mut sender: AssistantMessageEventSender,
) {
    let api_key = match options
        .api_key
        .clone()
        .or_else(|| crate::env_api_keys::get_env_api_key("anthropic"))
    {
        Some(k) => k,
        None => {
            push_error(&mut sender, &model, "ANTHROPIC_API_KEY is not set".into());
            return;
        }
    };

    let compat = resolve_compat(&model);
    let body = match build_request_body(&model, &context, &options, &compat) {
        Ok(b) => b,
        Err(e) => {
            push_error(&mut sender, &model, format!("build request body: {e}"));
            return;
        }
    };

    let client = match crate::utils::node_http_proxy::build_client(options.timeout_ms) {
        Ok(c) => c,
        Err(e) => {
            push_error(&mut sender, &model, format!("http client: {e}"));
            return;
        }
    };

    let base = if model.base_url.is_empty() {
        Ok(ANTHROPIC_BASE_URL.to_string())
    } else {
        #[cfg(feature = "cloudflare")]
        {
            if crate::providers::cloudflare::is_cloudflare_provider(&model.provider.0) {
                crate::providers::cloudflare::resolve_cloudflare_base_url(&model)
            } else {
                Ok(model.base_url.clone())
            }
        }
        #[cfg(not(feature = "cloudflare"))]
        {
            Ok::<_, String>(model.base_url.clone())
        }
    };
    let base = match base {
        Ok(base) => base,
        Err(error) => {
            push_error(&mut sender, &model, error);
            return;
        }
    };
    let url = format!("{}/v1/messages", base.trim_end_matches('/'));
    let mut betas = ANTHROPIC_BETAS.join(",");
    if body.pointer("/thinking/block_binding").is_some() {
        betas.push_str(",thinking-binding-controls-2026-08-01");
    }
    let mut req = client
        .post(&url)
        .header("x-api-key", api_key)
        .header("anthropic-version", ANTHROPIC_API_VERSION)
        .header("anthropic-beta", betas)
        .header("content-type", "application/json")
        .header("accept", "text/event-stream");

    if compat.send_session_affinity_headers {
        if let Some(sid) = &options.session_id {
            req = req.header("x-session-affinity", sid.as_str());
        }
    }

    let custom_headers = match crate::utils::headers::merged_model_and_option_headers(
        model.headers.as_ref(),
        options.headers.as_ref(),
    ) {
        Ok(headers) => headers,
        Err(error) => {
            push_error(
                &mut sender,
                &model,
                format!("custom request headers: {error}"),
            );
            return;
        }
    };
    req = req.headers(custom_headers);

    let req = req.json(&body);
    let resp = match crate::utils::retry::send_with_retry(&options, req).await {
        Ok(r) => r,
        Err(e) => {
            if e.is_aborted() {
                abort::push_aborted(&mut sender, &model);
            } else {
                push_error(&mut sender, &model, format!("http error: {e}"));
            }
            return;
        }
    };

    if !resp.status().is_success() {
        let status = resp.status();
        let txt = match abort::response_text_or_abort(resp, options.abort.as_ref()).await {
            Ok(txt) => txt,
            Err(AbortErrorOrReqwest::Aborted) => {
                abort::push_aborted(&mut sender, &model);
                return;
            }
            Err(AbortErrorOrReqwest::Reqwest(_)) => String::new(),
        };
        push_error(&mut sender, &model, format!("HTTP {status}: {txt}"));
        return;
    }

    let mut partial = empty_partial(&model);
    let mut state = ResponseState::default();
    sender.push(AssistantMessageEvent::Start {
        partial: partial.clone(),
    });

    let mut sse = SseStream::strict(resp.bytes_stream());
    loop {
        if sender.is_closed() {
            return; // consumer dropped — abort silently.
        }
        let item = match abort::next_or_abort(&mut sse, options.abort.as_ref()).await {
            AbortableNext::Item(item) => item,
            AbortableNext::Eof => break,
            AbortableNext::Aborted => {
                abort::push_aborted(&mut sender, &model);
                return;
            }
        };
        match item {
            Err(e) => {
                push_error(&mut sender, &model, format!("sse: {e}"));
                return;
            }
            Ok(ev) => {
                // The first terminal resolves stream.result(). Never publish Done and
                // then try to correct it, or resume parsing after an integrity error.
                match handle_sse(
                    &ev,
                    &model,
                    context.tools.as_deref().unwrap_or_default(),
                    &mut partial,
                    &mut state,
                    &mut sender,
                ) {
                    Ok(true) => {}
                    Ok(false) => return,
                    Err(reason) => {
                        push_error(&mut sender, &model, format!("anthropic stream: {reason}"));
                        return;
                    }
                }
            }
        }
    }

    partial.stop_reason = StopReason::Error;
    partial.error_message = Some("anthropic stream ended before terminal event".into());
    calculate_usage_cost_with_long_writes(&model, &mut partial.usage, state.long_writes);
    sender.push(AssistantMessageEvent::Error {
        reason: ErrorReason::Error,
        error: partial,
    });
}

// Index by the original content position, including text and thinking blocks.
// A placeholder input object is never evidence that a call is complete.
enum Block {
    OpenText,
    OpenThinking,
    OpenRedacted,
    ClosedOther,
    InvalidOther,
    Unsupported,
    Collecting {
        raw: Option<String>,
        allow_empty: bool,
    },
    ClosedTool,
}

#[derive(Default)]
struct ResponseState {
    saw_message_event: bool,
    blocks: BTreeMap<usize, Block>,
    stop_reason: Option<String>,
    long_writes: u64,
}

impl ResponseState {
    fn has_open_tool(&self) -> bool {
        self.blocks
            .values()
            .any(|b| matches!(b, Block::Collecting { .. }))
    }

    fn observe_usage(&mut self, usage: &mut Usage, snapshot: &Value) {
        update_usage(usage, snapshot);
        // A later message_delta may report only output_tokens.
        if let Some(long) = snapshot
            .pointer("/cache_creation/ephemeral_1h_input_tokens")
            .and_then(Value::as_u64)
        {
            self.long_writes = long;
        }
    }
}

fn block_index(payload: &Value) -> Result<usize, &'static str> {
    payload["index"]
        .as_u64()
        .and_then(|i| usize::try_from(i).ok())
        .ok_or("invalid content block index")
}

/// Ok(false) means a terminal event has already been sent.
fn handle_sse(
    ev: &crate::utils::sse::SseEvent,
    model: &Model,
    tools: &[Tool],
    partial: &mut AssistantMessage,
    state: &mut ResponseState,
    sender: &mut AssistantMessageEventSender,
) -> Result<bool, &'static str> {
    let payload: Value = serde_json::from_str(&ev.data).map_err(|_| "invalid SSE data")?;
    let kind = payload["type"].as_str().ok_or("missing event type")?;
    if ev.event.as_deref().is_some_and(|event| event != kind) {
        return Err("conflicting SSE event types");
    }
    // Some compatible endpoints omit message_start. Once this response has
    // begun, a second header must never inherit the previous fragments.
    if kind == "message_start" && state.saw_message_event {
        return Err("duplicate or late message_start");
    }
    if matches!(
        kind,
        "content_block_start" | "content_block_delta" | "content_block_stop"
    ) && state.stop_reason.is_some()
    {
        return Err("content after stop reason");
    }
    match kind {
        "message_start" => {
            state.saw_message_event = true;
            if let Some(u) = payload.pointer("/message/usage") {
                state.observe_usage(&mut partial.usage, u);
            }
            if let Some(id) = payload.pointer("/message/id").and_then(|v| v.as_str()) {
                partial.response_id = Some(id.to_string());
            }
        }
        "content_block_start" => {
            state.saw_message_event = true;
            let idx = block_index(&payload)?;
            if state.blocks.contains_key(&idx) {
                return Err("duplicate content block");
            }
            // The snapshot is dense. Bound sparse expansion from an untrusted
            // wire index without imposing an arrival order on independent blocks.
            if idx > partial.content.len() && idx > model.max_tokens as usize {
                return Err("content block index exceeds output budget");
            }
            let block = &payload["content_block"];
            state.blocks.insert(
                idx,
                match block["type"].as_str().ok_or("missing block type")? {
                    "tool_use" => {
                        if block["id"].as_str().is_none_or(str::is_empty)
                            || block["name"].as_str().is_none_or(str::is_empty)
                            || block
                                .get("input")
                                .is_some_and(|v| !v.as_object().is_some_and(Map::is_empty))
                        {
                            return Err("invalid tool start");
                        }
                        // Sonnet streams a no-argument call as input: {}, one
                        // empty input_json_delta, then content_block_stop.
                        // Never infer that shape from a start block alone.
                        let allow_empty = block.get("input").is_some()
                            && tools.iter().any(|tool| {
                                block["name"] == tool.name
                                    && tool.parameters["type"] == "object"
                                    && tool.parameters["required"]
                                        .as_array()
                                        .is_some_and(Vec::is_empty)
                            });
                        Block::Collecting {
                            raw: None,
                            allow_empty,
                        }
                    }
                    "text" => Block::OpenText,
                    "thinking" => Block::OpenThinking,
                    "redacted_thinking" => Block::OpenRedacted,
                    _ => Block::Unsupported,
                },
            );
            on_content_block_start(block, idx, partial, sender);
        }
        "content_block_delta" => {
            let idx = block_index(&payload)?;
            let delta = &payload["delta"];
            match (state.blocks.get_mut(&idx), delta["type"].as_str()) {
                (Some(Block::Collecting { raw, .. }), Some("input_json_delta")) => {
                    let fragment = delta["partial_json"]
                        .as_str()
                        .ok_or("invalid tool argument fragment")?;
                    raw.get_or_insert_with(String::new).push_str(fragment);
                    sender.push(AssistantMessageEvent::ToolCallDelta {
                        content_index: idx,
                        delta: fragment.to_owned(),
                        partial: partial.clone(),
                    });
                }
                (_, Some("input_json_delta")) => return Err("unexpected tool argument fragment"),
                (Some(Block::Collecting { .. } | Block::ClosedTool), _) => {
                    return Err("invalid content block delta");
                }
                (Some(block), Some(kind)) => {
                    // A tool may only appear later. Keep violations sticky until
                    // we know whether this response can dispatch a client tool.
                    if matches!(
                        (&*block, kind),
                        (Block::ClosedOther, _)
                            | (Block::OpenText, "thinking_delta" | "signature_delta")
                            | (Block::OpenThinking, "text_delta")
                            | (
                                Block::OpenRedacted,
                                "text_delta" | "thinking_delta" | "signature_delta"
                            )
                    ) {
                        *block = Block::InvalidOther;
                    }
                    on_content_block_delta(delta, idx, partial, sender)
                }
                _ => return Err("invalid content block delta"),
            }
        }
        "content_block_stop" => {
            let idx = block_index(&payload)?;
            let block = state.blocks.get_mut(&idx).ok_or("unknown content block")?;
            match block {
                Block::Collecting { raw, allow_empty } => {
                    let Some(ContentBlock::ToolCall(call)) = partial.content.get_mut(idx) else {
                        return Err("tool block mismatch");
                    };
                    let raw = raw.as_deref().ok_or("missing tool arguments")?;
                    call.arguments = if *allow_empty && raw.is_empty() {
                        Map::new()
                    } else {
                        serde_json::from_str(raw)
                            .map_err(|_| "tool arguments must be a complete JSON object")?
                    };
                    *block = Block::ClosedTool;
                }
                Block::ClosedTool => return Err("tool block already closed"),
                Block::OpenText | Block::OpenThinking | Block::OpenRedacted => {
                    *block = Block::ClosedOther;
                }
                Block::ClosedOther => *block = Block::InvalidOther,
                Block::InvalidOther | Block::Unsupported => {}
            }
            on_content_block_stop(idx, partial, sender);
        }
        "message_delta" => {
            state.saw_message_event = true;
            if let Some(raw) = payload
                .pointer("/delta/stop_reason")
                .filter(|v| !v.is_null())
            {
                let reason = raw.as_str().ok_or("invalid stop reason")?;
                if reason != "max_tokens" && state.has_open_tool() {
                    return Err("stop reason before tool block closed");
                }
                if reason == "schema_enforcement_failed" {
                    return Err("schema_enforcement_failed");
                }
                if state
                    .stop_reason
                    .as_deref()
                    .is_some_and(|prior| prior != reason)
                {
                    return Err("conflicting stop reasons");
                }
                state.stop_reason = Some(reason.to_owned());
                partial.stop_reason = map_stop_reason(reason);
            }
            if let Some(u) = payload.get("usage") {
                state.observe_usage(&mut partial.usage, u);
            }
        }
        "message_stop" => {
            calculate_usage_cost_with_long_writes(model, &mut partial.usage, state.long_writes);
            if partial.stop_reason == StopReason::Error {
                if partial.error_message.is_none() {
                    partial.error_message = Some("anthropic refusal".into());
                }
                sender.push(AssistantMessageEvent::Error {
                    reason: ErrorReason::Error,
                    error: partial.clone(),
                });
                return Ok(false);
            }
            // Sonnet can hit the output limit mid-argument without sending
            // content_block_stop. Only message_stop confirms this terminal.
            let truncated =
                state.stop_reason.as_deref() == Some("max_tokens") && state.has_open_tool();
            let has_tool = truncated
                || state
                    .blocks
                    .values()
                    .any(|b| matches!(b, Block::ClosedTool));
            // ensure_block may leave temporary empty text slots during
            // out-of-order delivery. Never publish a placeholder as real text.
            for (position, (&idx, block)) in state.blocks.iter().enumerate() {
                if position != idx
                    || (idx < partial.content.len() && matches!(block, Block::Unsupported))
                {
                    return Err("missing content block");
                }
                match block {
                    Block::OpenText | Block::OpenThinking | Block::OpenRedacted if has_tool => {
                        return Err("unfinished non-tool block in tool batch");
                    }
                    Block::InvalidOther if has_tool => {
                        return Err("invalid non-tool block in tool batch");
                    }
                    Block::Collecting { .. } if !truncated => return Err("unfinished tool block"),
                    Block::ClosedTool
                        if !truncated && state.stop_reason.as_deref() != Some("tool_use") =>
                    {
                        return Err("tool batch requires a tool_use stop reason");
                    }
                    _ => {}
                }
            }
            if truncated {
                // The harness dispatches calls from the terminal message.
                // Discard the entire batch, including closed siblings.
                partial
                    .content
                    .retain(|c| !matches!(c, ContentBlock::ToolCall(_)));
            }
            let reason = match partial.stop_reason {
                StopReason::ToolUse => DoneReason::ToolUse,
                StopReason::Length => DoneReason::Length,
                _ => DoneReason::Stop,
            };
            sender.push(AssistantMessageEvent::Done {
                reason,
                message: partial.clone(),
            });
            return Ok(false);
        }
        "error" => {
            let msg = payload
                .pointer("/error/message")
                .and_then(|v| v.as_str())
                .unwrap_or("anthropic error")
                .to_string();
            partial.stop_reason = StopReason::Error;
            partial.error_message = Some(msg);
            calculate_usage_cost_with_long_writes(model, &mut partial.usage, state.long_writes);
            sender.push(AssistantMessageEvent::Error {
                reason: ErrorReason::Error,
                error: partial.clone(),
            });
            return Ok(false);
        }
        _ => {}
    }
    Ok(true)
}

fn on_content_block_start(
    block: &Value,
    idx: usize,
    partial: &mut AssistantMessage,
    sender: &mut AssistantMessageEventSender,
) {
    match block["type"].as_str().unwrap_or("") {
        "text" => {
            ensure_block(partial, idx, ContentBlock::text(""));
            sender.push(AssistantMessageEvent::TextStart {
                content_index: idx,
                partial: partial.clone(),
            });
        }
        "thinking" => {
            ensure_block(
                partial,
                idx,
                ContentBlock::Thinking(ThinkingContent::default()),
            );
            sender.push(AssistantMessageEvent::ThinkingStart {
                content_index: idx,
                partial: partial.clone(),
            });
        }
        "redacted_thinking" => {
            let data = block["data"].as_str().unwrap_or("").to_string();
            ensure_block(
                partial,
                idx,
                ContentBlock::Thinking(ThinkingContent {
                    thinking: "[Reasoning redacted]".into(),
                    thinking_signature: Some(data),
                    redacted: true,
                }),
            );
            sender.push(AssistantMessageEvent::ThinkingStart {
                content_index: idx,
                partial: partial.clone(),
            });
        }
        "tool_use" => {
            let id = block["id"].as_str().unwrap_or("").to_string();
            let name = block["name"].as_str().unwrap_or("").to_string();
            ensure_block(
                partial,
                idx,
                ContentBlock::ToolCall(ToolCall {
                    id,
                    name,
                    arguments: Map::new(),
                    thought_signature: None,
                }),
            );
            sender.push(AssistantMessageEvent::ToolCallStart {
                content_index: idx,
                partial: partial.clone(),
            });
        }
        _ => {}
    }
}

fn on_content_block_delta(
    delta: &Value,
    idx: usize,
    partial: &mut AssistantMessage,
    sender: &mut AssistantMessageEventSender,
) {
    match delta["type"].as_str().unwrap_or("") {
        "text_delta" => {
            let t = delta["text"].as_str().unwrap_or("").to_string();
            if let Some(ContentBlock::Text(tc)) = partial.content.get_mut(idx) {
                tc.text.push_str(&t);
            }
            sender.push(AssistantMessageEvent::TextDelta {
                content_index: idx,
                delta: t,
                partial: partial.clone(),
            });
        }
        "thinking_delta" => {
            let t = delta["thinking"].as_str().unwrap_or("").to_string();
            if let Some(ContentBlock::Thinking(tc)) = partial.content.get_mut(idx) {
                tc.thinking.push_str(&t);
            }
            sender.push(AssistantMessageEvent::ThinkingDelta {
                content_index: idx,
                delta: t,
                partial: partial.clone(),
            });
        }
        "signature_delta" => {
            let sig = delta["signature"].as_str().unwrap_or("").to_string();
            if let Some(ContentBlock::Thinking(tc)) = partial.content.get_mut(idx) {
                let mut s = tc.thinking_signature.clone().unwrap_or_default();
                s.push_str(&sig);
                tc.thinking_signature = Some(s);
            }
        }
        _ => {}
    }
}

fn on_content_block_stop(
    idx: usize,
    partial: &AssistantMessage,
    sender: &mut AssistantMessageEventSender,
) {
    let snapshot = partial.content.get(idx).cloned();
    match snapshot {
        Some(ContentBlock::Text(tc)) => {
            sender.push(AssistantMessageEvent::TextEnd {
                content_index: idx,
                content: tc.text,
                partial: partial.clone(),
            });
        }
        Some(ContentBlock::Thinking(tc)) => {
            sender.push(AssistantMessageEvent::ThinkingEnd {
                content_index: idx,
                content: tc.thinking,
                partial: partial.clone(),
            });
        }
        Some(ContentBlock::ToolCall(tc)) => {
            sender.push(AssistantMessageEvent::ToolCallEnd {
                content_index: idx,
                tool_call: tc,
                partial: partial.clone(),
            });
        }
        _ => {}
    }
}

fn map_stop_reason(s: &str) -> StopReason {
    match s {
        "end_turn" => StopReason::Stop,
        "max_tokens" => StopReason::Length,
        "tool_use" => StopReason::ToolUse,
        "refusal" => StopReason::Error,
        _ => StopReason::Stop,
    }
}

fn ensure_block(partial: &mut AssistantMessage, idx: usize, default: ContentBlock) {
    while partial.content.len() <= idx {
        partial.content.push(ContentBlock::text(""));
    }
    partial.content[idx] = default;
}

fn update_usage(usage: &mut Usage, val: &Value) {
    if let Some(n) = val.get("input_tokens").and_then(|v| v.as_u64()) {
        usage.input = n;
    }
    if let Some(n) = val.get("output_tokens").and_then(|v| v.as_u64()) {
        usage.output = n;
    }
    if let Some(n) = val.get("cache_read_input_tokens").and_then(|v| v.as_u64()) {
        usage.cache_read = n;
    }
    if let Some(n) = val
        .get("cache_creation_input_tokens")
        .and_then(|v| v.as_u64())
    {
        usage.cache_write = n;
    }
    usage.total_tokens = usage
        .input
        .saturating_add(usage.output)
        .saturating_add(usage.cache_read)
        .saturating_add(usage.cache_write);
}

// ────────────────────────────────────────────────────────────────────────────────────────────
// Request body construction
// ────────────────────────────────────────────────────────────────────────────────────────────

fn build_request_body(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
    compat: &Compat,
) -> Result<Value, String> {
    let retention = options.cache_retention.unwrap_or(CacheRetention::Short);
    let cache_control = build_cache_control(retention, compat);

    let messages = convert_messages(&context.messages, cache_control.as_ref(), compat);

    let mut body = json!({
        "model": model.id,
        "stream": true,
        "max_tokens": options.max_tokens.unwrap_or(model.max_tokens),
        "messages": messages,
    });
    if let Some(sys) = &context.system_prompt {
        let mut sys_block = json!({ "type": "text", "text": sys });
        if let Some(cc) = cache_control.as_ref() {
            sys_block["cache_control"] = cc.clone();
        }
        body["system"] = json!([sys_block]);
    }

    let mut thinking = options
        .provider_extras
        .get("thinking")
        .filter(|_| model.reasoning)
        .cloned();
    if let Some(value) = &thinking {
        let kind = value
            .get("type")
            .and_then(Value::as_str)
            .ok_or("thinking must be an object with a type")?;
        match kind {
            "enabled" => {
                if value
                    .get("budget_tokens")
                    .and_then(Value::as_u64)
                    .filter(|budget| {
                        *budget >= 1024
                            && (compat.force_adaptive_thinking
                                || *budget
                                    < u64::from(options.max_tokens.unwrap_or(model.max_tokens)))
                    })
                    .is_none()
                {
                    return Err(
                        "enabled thinking requires 1024 <= budget_tokens < max_tokens".into(),
                    );
                }
            }
            "adaptive" | "disabled" => {
                if value.get("budget_tokens").is_some() {
                    return Err(format!("{kind} thinking does not support budget_tokens"));
                }
            }
            _ => return Err(format!("Invalid thinking type: {kind}")),
        }
    }
    let adaptive = compat.force_adaptive_thinking
        || thinking.as_ref().and_then(|t| t["type"].as_str()) == Some("adaptive");
    let effort = options
        .provider_extras
        .get("reasoning_effort")
        .filter(|_| adaptive && model.reasoning)
        .map(|value| {
            let level = value.as_str().ok_or("reasoning_effort must be a string")?;
            super::simple_options::clamp_reasoning_effort(model, level)?
                .map(|selected| super::simple_options::resolve_reasoning_effort(model, selected))
                .transpose()
                .map(Option::flatten)
        })
        .transpose()?
        .flatten();
    // Anthropic has no minimal effort; the shared resolver preserves that generic default.
    let effort = effort
        .as_deref()
        .map(|level| if level == "minimal" { "low" } else { level });
    let disabled = thinking.as_ref().and_then(|t| t["type"].as_str()) == Some("disabled");
    if disabled || matches!(effort, Some("none" | "off")) {
        super::simple_options::resolve_reasoning_effort(model, "off")?;
        if matches!(effort, Some("xhigh" | "max")) {
            return Err("disabled thinking does not support xhigh or max effort".into());
        }
        if !disabled && thinking.is_some() {
            return Err("off effort conflicts with enabled thinking".into());
        }
        thinking = Some(json!({ "type": "disabled" }));
    } else if compat.force_adaptive_thinking && model.reasoning {
        let value = thinking.get_or_insert_with(|| json!({ "type": "adaptive" }));
        value["type"] = json!("adaptive");
        value.as_object_mut().unwrap().remove("budget_tokens");
    }
    if let Some(level) = effort.filter(|level| !matches!(*level, "none" | "off")) {
        if !matches!(level, "low" | "medium" | "high" | "xhigh" | "max") {
            return Err(format!("Invalid Anthropic effort mapping: {level}"));
        }
        body["output_config"] = json!({ "effort": level });
    }
    let thinking_enabled = thinking
        .as_ref()
        .and_then(|value| value["type"].as_str())
        .is_some_and(|kind| kind != "disabled");
    if let Some(t) = options.temperature {
        if !thinking_enabled && compat.supports_temperature {
            body["temperature"] = json!(t);
        }
    }
    if let Some(tools) = &context.tools {
        body["tools"] = json!(serialize_tools(tools, cache_control.as_ref(), compat));
    }
    if let Some(mut thinking) = thinking {
        // Sonnet binds preserved thinking to the original system prompt,
        // tools and preceding messages. When reconstructing history, let the
        // API discard only mismatches. Never edit or re-sign a block.
        if thinking_enabled
            && model.provider.0 == "anthropic"
            && model.id == "claude-sonnet-5-6"
            && options.provider_extras.get("rebuilt_history") == Some(&Value::Bool(true))
            && thinking.get("block_binding").is_none()
            && messages.iter().any(carries_preserved_thinking)
        {
            thinking["block_binding"] = json!({"prefix_mismatch_behavior":"drop_block"});
        }
        body["thinking"] = thinking;
    }
    if let Some(meta) = &options.metadata {
        if let Some(user_id) = meta.get("user_id") {
            body["metadata"] = json!({ "user_id": user_id });
        }
    }
    Ok(body)
}

// Inspect the final representation after foreign and unsigned blocks have
// been filtered or converted. An empty thinking string can still be signed.
fn carries_preserved_thinking(message: &Value) -> bool {
    message["role"] == "assistant"
        && message["content"].as_array().is_some_and(|blocks| {
            blocks.iter().any(|block| {
                matches!(
                    block["type"].as_str(),
                    Some("thinking" | "redacted_thinking")
                )
            })
        })
}

fn build_cache_control(retention: CacheRetention, compat: &Compat) -> Option<Value> {
    if matches!(retention, CacheRetention::None) {
        return None;
    }
    let mut cc = json!({ "type": "ephemeral" });
    if matches!(retention, CacheRetention::Long) && compat.supports_long_cache_retention {
        cc["ttl"] = json!("1h");
    }
    Some(cc)
}

fn serialize_tools(tools: &[Tool], cc: Option<&Value>, compat: &Compat) -> Vec<Value> {
    let last = tools.len().saturating_sub(1);
    tools
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let mut v = json!({
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
            });
            if let Some(cc) = cc {
                if i == last && compat.supports_cache_control_on_tools {
                    v["cache_control"] = cc.clone();
                }
            }
            v
        })
        .collect()
}

// Responses stores call_id|item_id. Messages accepts only [a-zA-Z0-9_-]+.
// Map both sides from the full ID, independent of result arrival order, and
// leave native IDs and the original conversation untouched.
fn messages_tool_id(id: &str) -> std::borrow::Cow<'_, str> {
    use sha2::{Digest, Sha256};

    if !id.is_empty()
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        id.into()
    } else {
        hex::encode(Sha256::digest(id)).into()
    }
}

fn convert_messages(msgs: &[Message], cc: Option<&Value>, compat: &Compat) -> Vec<Value> {
    let last_user_idx = msgs
        .iter()
        .rposition(|m| matches!(m, Message::User(_) | Message::ToolResult(_)));
    let mut out = Vec::with_capacity(msgs.len());
    let mut i = 0;
    while i < msgs.len() {
        let m = &msgs[i];
        let apply_cc = cc.filter(|_| Some(i) == last_user_idx);
        match m {
            Message::User(u) => {
                let content = user_content_to_value(&u.content, apply_cc);
                out.push(json!({ "role": "user", "content": content }));
            }
            Message::Assistant(a) => {
                // A foreign reasoning item is not a signed Claude block.
                let native = a.api.0 == KnownApi::AnthropicMessages.as_str();
                let arr: Vec<Value> = a
                    .content
                    .iter()
                    .filter(|b| native || !matches!(b, ContentBlock::Thinking(_)))
                    .filter_map(|b| content_block_to_value(b, compat))
                    .collect();
                if !arr.is_empty() {
                    out.push(json!({ "role": "assistant", "content": arr }));
                }
            }
            Message::ToolResult(_) => {
                let start = i;
                let mut blocks = Vec::new();
                while let Some(Message::ToolResult(tr)) = msgs.get(i) {
                    let inner: Vec<Value> = tr.content.iter().map(user_block_to_value).collect();
                    let mut result_block = json!({
                        "type": "tool_result",
                        "tool_use_id": messages_tool_id(&tr.tool_call_id),
                        "is_error": tr.is_error,
                        "content": inner,
                    });
                    if Some(i) == last_user_idx
                        && let Some(cc) = cc
                    {
                        result_block["cache_control"] = cc.clone();
                    }
                    blocks.push(result_block);
                    i += 1;
                }
                out.push(json!({
                    "role": "user",
                    "content": blocks,
                }));
                debug_assert!(i > start);
                continue;
            }
        }
        i += 1;
    }
    out
}

fn user_content_to_value(content: &UserContent, cc: Option<&Value>) -> Value {
    match content {
        UserContent::Text(s) => {
            let mut block = json!({ "type": "text", "text": s });
            if let Some(cc) = cc {
                block["cache_control"] = cc.clone();
            }
            Value::Array(vec![block])
        }
        UserContent::Blocks(blocks) => {
            let mut arr: Vec<Value> = blocks.iter().map(user_block_to_value).collect();
            if let (Some(cc), Some(last)) = (cc, arr.last_mut()) {
                last["cache_control"] = cc.clone();
            }
            Value::Array(arr)
        }
    }
}

fn user_block_to_value(b: &UserContentBlock) -> Value {
    match b {
        UserContentBlock::Text(t) => json!({ "type": "text", "text": t.text }),
        UserContentBlock::Image(i) => json!({
            "type": "image",
            "source": { "type": "base64", "media_type": i.mime_type, "data": i.data },
        }),
    }
}

fn content_block_to_value(b: &ContentBlock, compat: &Compat) -> Option<Value> {
    match b {
        ContentBlock::Text(t) => Some(json!({ "type": "text", "text": t.text })),
        ContentBlock::Thinking(t) => {
            if t.redacted {
                return t
                    .thinking_signature
                    .as_ref()
                    .filter(|sig| !sig.is_empty())
                    .map(|sig| json!({ "type": "redacted_thinking", "data": sig }));
            }
            if let Some(sig) = t.thinking_signature.as_ref().filter(|sig| !sig.is_empty()) {
                return Some(json!({
                    "type": "thinking",
                    "thinking": t.thinking,
                    "signature": sig,
                }));
            }
            if compat.allow_empty_signature {
                return Some(json!({
                    "type": "thinking",
                    "thinking": t.thinking,
                    "signature": "",
                }));
            }
            Some(json!({ "type": "text", "text": t.thinking }))
        }
        ContentBlock::Image(i) => Some(json!({
            "type": "image",
            "source": { "type": "base64", "media_type": i.mime_type, "data": i.data },
        })),
        ContentBlock::ToolCall(tc) => Some(json!({
            "type": "tool_use",
            "id": messages_tool_id(&tc.id),
            "name": tc.name,
            "input": tc.arguments,
        })),
    }
}

fn empty_partial(model: &Model) -> AssistantMessage {
    AssistantMessage {
        role: AssistantRole::Assistant,
        content: vec![],
        api: model.api.clone(),
        provider: model.provider.clone(),
        model: model.id.clone(),
        response_model: None,
        response_id: None,
        diagnostics: None,
        usage: Usage::default(),
        stop_reason: StopReason::Stop,
        error_message: None,
        timestamp: chrono::Utc::now().timestamp_millis(),
    }
}

fn push_error(sender: &mut AssistantMessageEventSender, model: &Model, msg: String) {
    let mut p = empty_partial(model);
    p.stop_reason = StopReason::Error;
    p.error_message = Some(msg);
    sender.push(AssistantMessageEvent::Error {
        reason: ErrorReason::Error,
        error: p,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_model() -> Model {
        Model {
            id: "claude-test".into(),
            name: "Claude Test".into(),
            api: Api::known(KnownApi::AnthropicMessages),
            provider: Provider::from("anthropic"),
            base_url: "https://api.anthropic.com".into(),
            reasoning: false,
            thinking_level_map: None,
            input: vec![],
            cost: ModelCost::default(),
            context_window: 200_000,
            max_tokens: 4096,
            headers: None,
            compat: None,
        }
    }

    #[test]
    fn binding_controls_require_rebuilt_sonnet_history_and_respect_explicit_options() {
        let mut model = mk_model();
        model.id = "claude-sonnet-5-6".into();
        model.reasoning = true;
        model.compat = Some(json!({"forceAdaptiveThinking":true}));
        let mut options = StreamOptions::default();
        options
            .provider_extras
            .insert("rebuilt_history".into(), true.into());
        let mut reply = empty_partial(&model);
        reply.content.push(ContentBlock::Thinking(ThinkingContent {
            redacted: true,
            thinking_signature: Some("opaque".into()),
            ..Default::default()
        }));
        let binding = |m: &Model, opts: &StreamOptions, response: &AssistantMessage| {
            let context = Context {
                messages: vec![Message::Assistant(response.clone())],
                ..Default::default()
            };
            let body = build_request_body(m, &context, opts, &resolve_compat(m)).unwrap();
            assert!(body.get("rebuilt_history").is_none());
            body["thinking"]["block_binding"]["prefix_mismatch_behavior"].clone()
        };
        assert_eq!(binding(&model, &options, &reply), "drop_block");
        assert!(binding(&model, &StreamOptions::default(), &reply).is_null());
        let mut other = model.clone();
        other.id = "claude-test".into();
        assert!(binding(&other, &options, &reply).is_null());
        let mut foreign = reply.clone();
        foreign.api = Api::known(KnownApi::OpenAIResponses);
        assert!(binding(&model, &options, &foreign).is_null());
        options.provider_extras.insert(
            "thinking".into(),
            json!({
                "type":"adaptive", "block_binding":{"prefix_mismatch_behavior":"error"}
            }),
        );
        assert_eq!(binding(&model, &options, &reply), "error");
    }

    #[test]
    fn cumulative_usage_replaces_delta_values() {
        let mut usage = Usage::default();
        update_usage(
            &mut usage,
            &json!({
                "input_tokens": 10,
                "output_tokens": 0,
                "cache_read_input_tokens": 1,
                "cache_creation_input_tokens": 2,
            }),
        );
        update_usage(&mut usage, &json!({ "output_tokens": 2 }));
        update_usage(
            &mut usage,
            &json!({
                "output_tokens": 5,
                "cache_read_input_tokens": 3,
                "cache_creation_input_tokens": 4,
            }),
        );

        assert_eq!(usage.input, 10);
        assert_eq!(usage.output, 5);
        assert_eq!(usage.cache_read, 3);
        assert_eq!(usage.cache_write, 4);
        assert_eq!(usage.total_tokens, 22);
    }

    #[test]
    fn redacted_thinking_serializes_as_redacted_thinking() {
        let messages = convert_messages(
            &[Message::Assistant(AssistantMessage {
                role: AssistantRole::Assistant,
                content: vec![ContentBlock::Thinking(ThinkingContent {
                    thinking: "[Reasoning redacted]".into(),
                    thinking_signature: Some("opaque-data".into()),
                    redacted: true,
                })],
                api: Api::known(KnownApi::AnthropicMessages),
                provider: Provider::from("anthropic"),
                model: "claude-test".into(),
                response_model: None,
                response_id: None,
                diagnostics: None,
                usage: Usage::default(),
                stop_reason: StopReason::Stop,
                error_message: None,
                timestamp: 0,
            })],
            None,
            &resolve_compat(&mk_model()),
        );

        assert_eq!(messages[0]["content"][0]["type"], "redacted_thinking");
        assert_eq!(messages[0]["content"][0]["data"], "opaque-data");
        assert!(messages[0]["content"][0].get("thinking").is_none());
        assert!(messages[0]["content"][0].get("signature").is_none());
    }

    #[test]
    fn thinking_without_signature_downgrades_to_text_by_default() {
        let messages = convert_messages(
            &[Message::Assistant(AssistantMessage {
                role: AssistantRole::Assistant,
                content: vec![ContentBlock::Thinking(ThinkingContent {
                    thinking: "private thought".into(),
                    thinking_signature: None,
                    redacted: false,
                })],
                api: Api::known(KnownApi::AnthropicMessages),
                provider: Provider::from("anthropic"),
                model: "claude-test".into(),
                response_model: None,
                response_id: None,
                diagnostics: None,
                usage: Usage::default(),
                stop_reason: StopReason::Stop,
                error_message: None,
                timestamp: 0,
            })],
            None,
            &resolve_compat(&mk_model()),
        );

        assert_eq!(messages[0]["content"][0]["type"], "text");
        assert_eq!(messages[0]["content"][0]["text"], "private thought");
    }

    #[test]
    fn compat_can_preserve_empty_thinking_signature() {
        let mut m = mk_model();
        m.compat = Some(json!({ "allowEmptySignature": true }));
        let messages = convert_messages(
            &[Message::Assistant(AssistantMessage {
                role: AssistantRole::Assistant,
                content: vec![ContentBlock::Thinking(ThinkingContent {
                    thinking: "provider accepts this".into(),
                    thinking_signature: None,
                    redacted: false,
                })],
                api: Api::known(KnownApi::AnthropicMessages),
                provider: Provider::from("anthropic"),
                model: "claude-test".into(),
                response_model: None,
                response_id: None,
                diagnostics: None,
                usage: Usage::default(),
                stop_reason: StopReason::Stop,
                error_message: None,
                timestamp: 0,
            })],
            None,
            &resolve_compat(&m),
        );

        assert_eq!(messages[0]["content"][0]["type"], "thinking");
        assert_eq!(messages[0]["content"][0]["signature"], "");
    }

    #[test]
    fn responses_history_uses_matching_messages_ids_without_foreign_signatures() {
        let model = mk_model();
        let mut reply = empty_partial(&model);
        reply.api = Api::known(KnownApi::OpenAIResponses);
        reply.provider = "openai".into();
        reply.model = "gpt-6.2-sol".into();
        reply.content.push(ContentBlock::Thinking(ThinkingContent {
            thinking_signature: Some(r#"{"type":"reasoning","encrypted_content":"opaque"}"#.into()),
            ..Default::default()
        }));
        let thinking_only = reply.clone();
        reply.content.push(ContentBlock::text("Reading files"));
        let call = |id: &str| {
            ContentBlock::ToolCall(ToolCall {
                id: id.into(),
                name: "read_file".into(),
                arguments: Map::new(),
                thought_signature: None,
            })
        };
        let result = |id: &str| {
            Message::ToolResult(ToolResultMessage {
                role: ToolResultRole::ToolResult,
                tool_call_id: id.into(),
                tool_name: "read_file".into(),
                content: vec![UserContentBlock::text("file contents")],
                details: None,
                is_error: false,
                timestamp: 0,
            })
        };
        let (a, b) = ("call_a|fc_1", "call_b|fc_2");
        reply.content.extend([call(a), call(b)]);
        let history = [
            Message::Assistant(thinking_only),
            Message::Assistant(reply),
            result(b),
            result(a),
        ];
        let messages = convert_messages(&history, None, &resolve_compat(&model));
        assert_eq!(messages.len(), 2, "{messages:?}");
        let calls = &messages[0]["content"];
        assert_eq!(calls[0]["text"], "Reading files");
        assert_eq!(calls.as_array().unwrap().len(), 3);
        let results = &messages[1]["content"];
        assert_ne!(calls[1]["id"], calls[2]["id"]);
        for i in 1..=2 {
            let id = calls[i]["id"].as_str().unwrap();
            assert!(!id.is_empty());
            assert!(
                id.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            );
            assert_eq!(id, results[2 - i]["tool_use_id"]);
        }
        assert!(!json!(messages).to_string().contains("opaque"));
        assert!(json!(history).to_string().contains(a));
    }

    #[test]
    fn consecutive_tool_results_merge_into_one_user_message() {
        let messages = convert_messages(
            &[
                Message::ToolResult(ToolResultMessage {
                    role: ToolResultRole::ToolResult,
                    tool_call_id: "tool_1".into(),
                    tool_name: "one".into(),
                    content: vec![UserContentBlock::text("first")],
                    details: None,
                    is_error: false,
                    timestamp: 0,
                }),
                Message::ToolResult(ToolResultMessage {
                    role: ToolResultRole::ToolResult,
                    tool_call_id: "tool_2".into(),
                    tool_name: "two".into(),
                    content: vec![UserContentBlock::text("second")],
                    details: None,
                    is_error: true,
                    timestamp: 0,
                }),
            ],
            None,
            &resolve_compat(&mk_model()),
        );

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[0]["content"].as_array().unwrap().len(), 2);
        assert_eq!(messages[0]["content"][0]["tool_use_id"], "tool_1");
        assert_eq!(messages[0]["content"][1]["tool_use_id"], "tool_2");
        assert_eq!(messages[0]["content"][1]["is_error"], true);
    }

    #[test]
    fn cache_control_applied_to_system_and_last_user() {
        let m = mk_model();
        let ctx = Context {
            system_prompt: Some("sys".into()),
            messages: vec![
                Message::User(UserMessage {
                    role: UserRole::User,
                    content: UserContent::Text("first".into()),
                    timestamp: 0,
                }),
                Message::User(UserMessage {
                    role: UserRole::User,
                    content: UserContent::Text("last".into()),
                    timestamp: 0,
                }),
            ],
            tools: None,
        };
        let opts = StreamOptions {
            cache_retention: Some(CacheRetention::Short),
            ..Default::default()
        };
        let body = build_request_body(&m, &ctx, &opts, &resolve_compat(&m)).unwrap();

        let sys = &body["system"];
        assert_eq!(sys[0]["cache_control"]["type"], "ephemeral");

        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2);
        assert!(
            msgs[0]["content"][0]["cache_control"].is_null(),
            "first user should not have cache_control"
        );
        assert_eq!(
            msgs[1]["content"][0]["cache_control"]["type"], "ephemeral",
            "last user should have cache_control"
        );
    }

    #[test]
    fn long_retention_adds_ttl() {
        let m = mk_model();
        let ctx = Context {
            system_prompt: Some("sys".into()),
            messages: vec![Message::User(UserMessage {
                role: UserRole::User,
                content: UserContent::Text("hi".into()),
                timestamp: 0,
            })],
            tools: None,
        };
        let opts = StreamOptions {
            cache_retention: Some(CacheRetention::Long),
            ..Default::default()
        };
        let body = build_request_body(&m, &ctx, &opts, &resolve_compat(&m)).unwrap();
        assert_eq!(body["system"][0]["cache_control"]["ttl"], "1h");
    }

    #[test]
    fn temperature_dropped_when_thinking_enabled() {
        let mut m = mk_model();
        m.reasoning = true;
        let ctx = Context {
            system_prompt: None,
            messages: vec![Message::User(UserMessage {
                role: UserRole::User,
                content: UserContent::Text("hi".into()),
                timestamp: 0,
            })],
            tools: None,
        };
        let mut opts = StreamOptions {
            temperature: Some(0.7),
            max_tokens: Some(8192),
            ..Default::default()
        };
        opts.provider_extras.insert(
            "thinking".into(),
            json!({ "type": "enabled", "budget_tokens": 4096 }),
        );
        let body = build_request_body(&m, &ctx, &opts, &resolve_compat(&m)).unwrap();
        assert!(
            body.get("temperature").is_none(),
            "temperature must be dropped"
        );
        assert_eq!(body["thinking"]["type"], "enabled");
    }

    #[test]
    fn tools_get_cache_control_on_last() {
        let m = mk_model();
        let tools = vec![
            Tool {
                name: "a".into(),
                description: "a".into(),
                parameters: json!({ "type": "object" }),
            },
            Tool {
                name: "b".into(),
                description: "b".into(),
                parameters: json!({ "type": "object" }),
            },
        ];
        let ctx = Context {
            system_prompt: None,
            messages: vec![Message::User(UserMessage {
                role: UserRole::User,
                content: UserContent::Text("hi".into()),
                timestamp: 0,
            })],
            tools: Some(tools),
        };
        let opts = StreamOptions {
            cache_retention: Some(CacheRetention::Short),
            ..Default::default()
        };
        let body = build_request_body(&m, &ctx, &opts, &resolve_compat(&m)).unwrap();
        let tools_v = body["tools"].as_array().unwrap();
        assert!(
            tools_v[0].get("cache_control").is_none(),
            "first tool should not have cc"
        );
        assert_eq!(tools_v[1]["cache_control"]["type"], "ephemeral");
    }

    #[test]
    fn fireworks_compat_disables_cache_on_tools() {
        let mut m = mk_model();
        m.provider = Provider::from("fireworks");
        let compat = resolve_compat(&m);
        assert!(!compat.supports_cache_control_on_tools);
        assert!(!compat.supports_long_cache_retention);
        assert!(compat.send_session_affinity_headers);
    }
}
