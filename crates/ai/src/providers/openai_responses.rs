//! OpenAI Responses provider. Partial 1:1 port of
//! `packages/ai/src/providers/openai-responses.ts` (~312 lines) plus the shared SSE→event
//! pipeline that lives in `openai-responses-shared.ts` on the TS side.
//!
//! Implemented:
//! - Provider trait + registration scaffold
//! - `OpenAIResponsesOptions` typed knobs
//! - HTTP request shape (POST /v1/responses, streaming JSON SSE)
//! - SSE → AssistantMessageEvent mapping for the happy path
//! - `prompt_cache_key` and model-specific prompt cache controls
//! - `reasoning.effort` + `reasoning.summary` + `include: ["reasoning.encrypted_content"]`
//! - service_tier request knob; cost estimates assume standard service
//!
//! TODO:
//! - Cross-provider transform_messages
//! - GitHub Copilot dynamic headers
//! - Tool-call id `call|item` normalization across provider handoffs

mod tool_batch;

use async_trait::async_trait;
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};

use crate::api_registry::ApiProvider;
use crate::models::{calculate_usage_cost, calculate_usage_cost_with_long_writes};
use crate::providers::simple_options::{clamp_reasoning_effort, resolve_reasoning_effort};
use crate::types::*;
use crate::utils::abort::{self as abort_utils, AbortErrorOrReqwest, AbortableNext};
use crate::utils::event_stream::{AssistantMessageEventSender, AssistantMessageEventStream};
use crate::utils::sse::SseStream;

const OPENAI_BASE_URL: &str = "https://api.openai.com";

#[derive(Clone, Debug)]
pub(crate) struct Compat {
    pub send_session_id_header: bool,
    pub supports_explicit_prompt_cache_mode: bool,
    pub supports_long_cache_retention: bool,
    pub supports_temperature: bool,
    /// Replay assistant thinking content as `{"type":"reasoning"}` input items.
    /// Needed by servers that do byte-exact KV prefix matching on the rendered
    /// history (e.g. ds4 / DeepSeek V4 local): omitting the reasoning changes
    /// the rendered prefix and invalidates their cache checkpoints.
    pub replay_reasoning_content: bool,
}

pub(crate) fn resolve_compat(model: &Model) -> Compat {
    let read_bool = |key: &str, default: bool| -> bool {
        model
            .compat
            .as_ref()
            .and_then(|c| c.get(key))
            .and_then(|v| v.as_bool())
            .unwrap_or(default)
    };
    Compat {
        send_session_id_header: read_bool("sendSessionIdHeader", true),
        supports_explicit_prompt_cache_mode: read_bool("supportsExplicitPromptCacheMode", false),
        supports_long_cache_retention: read_bool("supportsLongCacheRetention", true),
        // The pinned catalog omits this flag for Sol. The Responses API
        // rejects temperature both with and without an explicit effort.
        supports_temperature: read_bool(
            "supportsTemperature",
            !(model.provider.0 == "openai" && model.id == "gpt-6.2-sol"),
        ),
        replay_reasoning_content: read_bool("requiresReasoningContentOnAssistantMessages", false),
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct OpenAIResponsesOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
}

#[derive(Default)]
pub struct OpenAIResponsesProvider {}

#[async_trait]
impl ApiProvider for OpenAIResponsesProvider {
    fn api(&self) -> &str {
        KnownApi::OpenAIResponses.as_str()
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
        let translated = match translate_simple_options(model, options) {
            Ok(options) => options,
            Err(error) => {
                let (stream, mut sender) = AssistantMessageEventStream::new();
                push_error(&mut sender, model, error);
                return stream;
            }
        };
        self.stream(model, context, Some(&translated))
    }
}

pub(crate) fn translate_simple_options(
    model: &Model,
    options: Option<&SimpleStreamOptions>,
) -> Result<StreamOptions, String> {
    let mut base = options.map(|o| o.base.clone()).unwrap_or_default();
    if let Some(level) = options.and_then(|o| o.reasoning) {
        let requested = match level {
            ThinkingLevel::Minimal => "minimal",
            ThinkingLevel::Low => "low",
            ThinkingLevel::Medium => "medium",
            ThinkingLevel::High => "high",
            ThinkingLevel::Xhigh => "xhigh",
            ThinkingLevel::Max => "max",
        };
        match clamp_reasoning_effort(model, requested)? {
            Some(effort) => {
                base.provider_extras
                    .insert("reasoning_effort".into(), json!(effort));
            }
            None => {
                base.provider_extras.remove("reasoning_effort");
            }
        }
    }
    Ok(base)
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
    let api_key = match resolve_openai_compatible_api_key(&model, &options) {
        Some(k) => k,
        None => {
            push_error(
                &mut sender,
                &model,
                missing_openai_compatible_api_key_message(&model),
            );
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
        Ok(OPENAI_BASE_URL.to_string())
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
    let url = crate::utils::openai_compat_url::build_responses_url(&base);
    let mut req = client
        .post(&url)
        .bearer_auth(api_key)
        .header("content-type", "application/json")
        .header("accept", "text/event-stream");

    if let Some(sid) = &options.session_id {
        if compat.send_session_id_header {
            req = req.header("session_id", sid.as_str());
        }
        req = req.header("x-client-request-id", sid.as_str());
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
                abort_utils::push_aborted(&mut sender, &model);
            } else {
                push_error(&mut sender, &model, format!("http error: {e}"));
            }
            return;
        }
    };

    if !resp.status().is_success() {
        let status = resp.status();
        let txt = match abort_utils::response_text_or_abort(resp, options.abort.as_ref()).await {
            Ok(txt) => txt,
            Err(AbortErrorOrReqwest::Aborted) => {
                abort_utils::push_aborted(&mut sender, &model);
                return;
            }
            Err(AbortErrorOrReqwest::Reqwest(_)) => String::new(),
        };
        push_error(&mut sender, &model, format!("HTTP {status}: {txt}"));
        return;
    }

    consume_responses_sse(resp, &model, &mut sender, options.abort.as_ref()).await;
}

/// Shared Responses-API SSE consumer. Reused by the Azure provider, which differs only in URL
/// shape and auth header. Pushes `Start`, drains the SSE stream into events, and emits the
/// terminal `Done`/`Error`.
pub(crate) async fn consume_responses_sse(
    resp: reqwest::Response,
    model: &Model,
    sender: &mut AssistantMessageEventSender,
    abort_token: Option<&tokio_util::sync::CancellationToken>,
) {
    let mut partial = empty_partial(model);
    let mut state = StreamState::default();
    sender.push(AssistantMessageEvent::Start {
        partial: partial.clone(),
    });

    let mut sse = SseStream::strict(resp.bytes_stream());
    loop {
        if sender.is_closed() {
            return;
        }
        let item = match abort_utils::next_or_abort(&mut sse, abort_token).await {
            AbortableNext::Item(item) => item,
            AbortableNext::Eof => break,
            AbortableNext::Aborted => {
                abort_utils::push_aborted(sender, model);
                return;
            }
        };
        match item {
            Err(e) => {
                push_error(sender, model, format!("sse: {e}"));
                return;
            }
            Ok(ev) => {
                if !handle_event(&ev, model, &mut partial, &mut state, sender) {
                    return;
                }
            }
        }
    }

    partial.stop_reason = StopReason::Error;
    partial.error_message = Some("openai-responses stream ended before terminal event".into());
    calculate_usage_cost(model, &mut partial.usage);
    sender.push(AssistantMessageEvent::Error {
        reason: ErrorReason::Error,
        error: partial,
    });
}

// ────────────────────────────────────────────────────────────────────────────────────────────
// SSE → event translation
// ────────────────────────────────────────────────────────────────────────────────────────────

#[derive(Default)]
struct StreamState {
    item_to_content: HashMap<String, usize>,
    output_to_content: HashMap<usize, usize>,
    output_content_to_content: HashMap<(usize, usize), usize>,
    output_message_signatures: HashMap<usize, String>,
    tools: tool_batch::ToolBatch,
    created: bool,
    ended_content: HashSet<usize>,
}

fn handle_event(
    ev: &crate::utils::sse::SseEvent,
    model: &Model,
    partial: &mut AssistantMessage,
    state: &mut StreamState,
    sender: &mut AssistantMessageEventSender,
) -> bool {
    match apply_event(ev, model, partial, state, sender) {
        Ok(more) => more,
        Err(message) => {
            push_error(sender, model, message.into());
            false
        }
    }
}

fn apply_event(
    ev: &crate::utils::sse::SseEvent,
    model: &Model,
    partial: &mut AssistantMessage,
    state: &mut StreamState,
    sender: &mut AssistantMessageEventSender,
) -> Result<bool, &'static str> {
    let payload: Value =
        serde_json::from_str(&ev.data).map_err(|_| "invalid Responses SSE payload")?;
    let kind = payload["type"]
        .as_str()
        .ok_or("missing Responses event type")?;
    if ev.event.as_deref().is_some_and(|e| e != kind) {
        return Err("conflicting Responses event types");
    }
    if let Some(id) = payload.pointer("/response/id").and_then(Value::as_str)
        && partial
            .response_id
            .as_deref()
            .is_some_and(|current| current != id)
    {
        return Err("conflicting response IDs");
    }
    if kind == "response.created" {
        if state.created || !partial.content.is_empty() {
            return Err("unexpected response.created");
        }
        state.created = true;
    }
    match kind {
        "response.created" | "response.in_progress" => {
            if let Some(id) = payload.pointer("/response/id").and_then(|v| v.as_str()) {
                partial.response_id = Some(id.to_string());
            }
        }
        "response.output_item.added" => {
            state.tools.add(&payload, partial, sender)?;
            on_output_item_added(&payload, partial, state, sender);
        }
        "response.output_item.done" if payload["item"]["type"] == "function_call" => {
            state.tools.close(&payload, partial, sender)?;
        }
        "response.output_item.done" => on_output_item_done(&payload, partial, state, sender),
        "response.content_part.added" => on_content_part_added(&payload, partial, state, sender),
        "response.content_part.done" => on_content_part_done(&payload, partial, state, sender),
        "response.output_text.delta" => on_text_delta(&payload, partial, state, sender),
        "response.refusal.delta" => on_text_delta(&payload, partial, state, sender),
        "response.output_text.done" => on_text_done(&payload, "text", partial, state, sender),
        "response.refusal.done" => on_text_done(&payload, "refusal", partial, state, sender),
        "response.reasoning_summary_text.delta" => {
            on_thinking_delta(&payload, partial, state, sender)
        }
        "response.reasoning_summary_text.done" => on_thinking_done(&payload, partial, state),
        "response.function_call_arguments.delta" => state.tools.delta(&payload, partial, sender)?,
        "response.function_call_arguments.done" => state.tools.arguments_done(&payload, partial)?,
        "response.completed" => {
            state
                .tools
                .validate(&payload["response"], partial, "completed")?;
            finish_usage(model, &mut partial.usage, &payload);
            let stop = openai_stop_reason(&payload);
            partial.stop_reason = stop;
            let reason = match stop {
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
        "response.incomplete" => {
            state
                .tools
                .validate(&payload["response"], partial, "incomplete")?;
            // A cut batch cannot authorize even its completed siblings.
            partial
                .content
                .retain(|c| !matches!(c, ContentBlock::ToolCall(_)));
            partial.stop_reason = StopReason::Length;
            finish_usage(model, &mut partial.usage, &payload);
            sender.push(AssistantMessageEvent::Done {
                reason: DoneReason::Length,
                message: partial.clone(),
            });
            return Ok(false);
        }
        "response.cancelled" => {
            partial.stop_reason = StopReason::Aborted;
            finish_usage(model, &mut partial.usage, &payload);
            sender.push(AssistantMessageEvent::Error {
                reason: ErrorReason::Aborted,
                error: partial.clone(),
            });
            return Ok(false);
        }
        "response.failed" | "response.error" | "error" => {
            let msg = payload
                .pointer("/error/message")
                .or_else(|| payload.pointer("/response/error/message"))
                .and_then(|v| v.as_str())
                .unwrap_or("openai-responses error")
                .to_string();
            partial.stop_reason = StopReason::Error;
            partial.error_message = Some(msg);
            finish_usage(model, &mut partial.usage, &payload);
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

fn on_output_item_added(
    payload: &Value,
    partial: &mut AssistantMessage,
    state: &mut StreamState,
    sender: &mut AssistantMessageEventSender,
) {
    let item = &payload["item"];
    let output_index = payload["output_index"].as_u64().map(|n| n as usize);
    match item["type"].as_str().unwrap_or("") {
        "message" => {
            if let (Some(output_index), Some(signature)) =
                (output_index, text_signature_for_item(item))
            {
                state
                    .output_message_signatures
                    .insert(output_index, signature);
            }
        }
        "reasoning" => {
            let idx = partial.content.len();
            partial
                .content
                .push(ContentBlock::Thinking(ThinkingContent::default()));
            remember_item_index(item, output_index, idx, state);
            sender.push(AssistantMessageEvent::ThinkingStart {
                content_index: idx,
                partial: partial.clone(),
            });
        }
        _ => {}
    }
}

fn on_output_item_done(
    payload: &Value,
    partial: &mut AssistantMessage,
    state: &mut StreamState,
    sender: &mut AssistantMessageEventSender,
) {
    let item = &payload["item"];
    match item["type"].as_str().unwrap_or("") {
        "message" => on_message_item_done(payload, partial, state, sender),
        "reasoning" => {
            let Some(idx) = content_index_for_event(payload, state) else {
                return;
            };
            let summary = item["summary"]
                .as_array()
                .map(|parts| {
                    parts
                        .iter()
                        .filter_map(|p| p["text"].as_str())
                        .collect::<Vec<_>>()
                        .join("\n\n")
                })
                .unwrap_or_default();
            let content = item["content"]
                .as_array()
                .map(|parts| {
                    parts
                        .iter()
                        .filter_map(|p| p["text"].as_str())
                        .collect::<Vec<_>>()
                        .join("\n\n")
                })
                .unwrap_or_default();
            let mut final_text = None;
            if let Some(ContentBlock::Thinking(tc)) = partial.content.get_mut(idx) {
                if !summary.is_empty() || !content.is_empty() {
                    tc.thinking = if summary.is_empty() { content } else { summary };
                }
                tc.thinking_signature = Some(item.to_string());
                final_text = Some(tc.thinking.clone());
            }
            if let Some(content) = final_text
                && state.ended_content.insert(idx)
            {
                sender.push(AssistantMessageEvent::ThinkingEnd {
                    content_index: idx,
                    content,
                    partial: partial.clone(),
                });
            }
        }
        _ => {}
    }
}

fn on_message_item_done(
    payload: &Value,
    partial: &mut AssistantMessage,
    state: &mut StreamState,
    sender: &mut AssistantMessageEventSender,
) {
    let Some(output_index) = payload["output_index"].as_u64().map(|n| n as usize) else {
        return;
    };
    let item = &payload["item"];
    let signature = text_signature_for_item(item);
    if let Some(signature) = &signature {
        state
            .output_message_signatures
            .insert(output_index, signature.clone());
    }
    let Some(parts) = item["content"].as_array() else {
        return;
    };

    for (part_index, part) in parts.iter().enumerate() {
        let final_text = match part["type"].as_str() {
            Some("output_text") => part["text"].as_str(),
            Some("refusal") => part["refusal"].as_str(),
            _ => None,
        };
        let Some(final_text) = final_text else {
            continue;
        };
        let identity = (output_index, part_index);
        let idx = match state.output_content_to_content.get(&identity).copied() {
            Some(idx) => idx,
            None => {
                let idx = partial.content.len();
                partial.content.push(ContentBlock::Text(TextContent {
                    text: String::new(),
                    text_signature: signature.clone(),
                }));
                state.output_content_to_content.insert(identity, idx);
                sender.push(AssistantMessageEvent::TextStart {
                    content_index: idx,
                    partial: partial.clone(),
                });
                idx
            }
        };

        let Some(ContentBlock::Text(text)) = partial.content.get_mut(idx) else {
            continue;
        };
        text.text = final_text.to_string();
        if signature.is_some() {
            text.text_signature.clone_from(&signature);
        }
        let content = text.text.clone();
        if state.ended_content.insert(idx) {
            sender.push(AssistantMessageEvent::TextEnd {
                content_index: idx,
                content,
                partial: partial.clone(),
            });
        }
    }
}

fn remember_item_index(
    item: &Value,
    output_index: Option<usize>,
    content_index: usize,
    state: &mut StreamState,
) {
    if let Some(id) = item["id"].as_str().filter(|s| !s.is_empty()) {
        state.item_to_content.insert(id.to_string(), content_index);
    }
    if let Some(index) = output_index {
        state.output_to_content.insert(index, content_index);
    }
}

fn content_index_for_event(payload: &Value, state: &StreamState) -> Option<usize> {
    payload["item_id"]
        .as_str()
        .and_then(|id| state.item_to_content.get(id).copied())
        .or_else(|| {
            payload["output_index"]
                .as_u64()
                .and_then(|n| state.output_to_content.get(&(n as usize)).copied())
        })
        .or_else(|| {
            payload["item"]["id"]
                .as_str()
                .and_then(|id| state.item_to_content.get(id).copied())
        })
}

fn content_event_identity(payload: &Value) -> Option<(usize, usize)> {
    let output_index = payload["output_index"].as_u64()? as usize;
    let content_index = payload["content_index"].as_u64()? as usize;
    Some((output_index, content_index))
}

fn content_index_for_content_event(payload: &Value, state: &StreamState) -> Option<usize> {
    let (output_index, content_index) = content_event_identity(payload)?;
    state
        .output_content_to_content
        .get(&(output_index, content_index))
        .copied()
}

fn remember_content_event_index(payload: &Value, content_index: usize, state: &mut StreamState) {
    let Some((output_index, part_index)) = content_event_identity(payload) else {
        return;
    };
    state
        .output_content_to_content
        .insert((output_index, part_index), content_index);
}

fn responses_tool_call_id(call_id: &str, item_id: Option<&str>) -> String {
    match item_id.filter(|id| !id.is_empty()) {
        Some(item_id) => format!("{call_id}|{item_id}"),
        None => call_id.to_string(),
    }
}

fn text_signature_for_item(item: &Value) -> Option<String> {
    let id = item["id"].as_str().filter(|id| !id.is_empty())?;
    let phase = match item["phase"].as_str() {
        Some("commentary") => Some(TextSignaturePhase::Commentary),
        Some("final_answer") => Some(TextSignaturePhase::FinalAnswer),
        _ => None,
    };
    serde_json::to_string(&TextSignatureV1 {
        v: 1,
        id: id.to_string(),
        phase,
    })
    .ok()
}

fn parse_text_signature(signature: Option<&str>) -> Option<(String, Option<TextSignaturePhase>)> {
    let signature = signature.filter(|signature| !signature.is_empty())?;
    if signature.starts_with('{')
        && let Ok(value) = serde_json::from_str::<Value>(signature)
        && value["v"].as_u64() == Some(1)
        && let Some(id) = value["id"].as_str()
    {
        let phase = match value["phase"].as_str() {
            Some("commentary") => Some(TextSignaturePhase::Commentary),
            Some("final_answer") => Some(TextSignaturePhase::FinalAnswer),
            _ => None,
        };
        return Some((id.to_string(), phase));
    }
    Some((signature.to_string(), None))
}

fn on_content_part_added(
    payload: &Value,
    partial: &mut AssistantMessage,
    state: &mut StreamState,
    sender: &mut AssistantMessageEventSender,
) {
    let Some(text) = content_part_text(&payload["part"]) else {
        return;
    };
    let _ = ensure_content_part_text(payload, text, partial, state, sender);
}

fn on_content_part_done(
    payload: &Value,
    partial: &mut AssistantMessage,
    state: &mut StreamState,
    sender: &mut AssistantMessageEventSender,
) {
    let Some(text) = content_part_text(&payload["part"]) else {
        return;
    };
    let Some(idx) = ensure_content_part_text(payload, text, partial, state, sender) else {
        return;
    };
    end_text_content(idx, text, partial, state, sender);
}

fn content_part_text(part: &Value) -> Option<&str> {
    match part["type"].as_str() {
        Some("output_text") => part["text"].as_str(),
        Some("refusal") => part["refusal"].as_str(),
        _ => None,
    }
}

fn ensure_content_part_text(
    payload: &Value,
    initial_text: &str,
    partial: &mut AssistantMessage,
    state: &mut StreamState,
    sender: &mut AssistantMessageEventSender,
) -> Option<usize> {
    let identity = content_event_identity(payload)?;
    if let Some(idx) = state.output_content_to_content.get(&identity).copied() {
        return Some(idx);
    }

    let text_signature = state
        .output_message_signatures
        .get(&identity.0)
        .cloned()
        .or_else(|| {
            payload["item_id"]
                .as_str()
                .filter(|id| !id.is_empty())
                .and_then(|id| {
                    serde_json::to_string(&TextSignatureV1 {
                        v: 1,
                        id: id.to_string(),
                        phase: None,
                    })
                    .ok()
                })
        });
    let idx = partial.content.len();
    partial.content.push(ContentBlock::Text(TextContent {
        text: initial_text.to_string(),
        text_signature,
    }));
    remember_content_event_index(payload, idx, state);
    sender.push(AssistantMessageEvent::TextStart {
        content_index: idx,
        partial: partial.clone(),
    });
    Some(idx)
}

fn end_text_content(
    idx: usize,
    final_text: &str,
    partial: &mut AssistantMessage,
    state: &mut StreamState,
    sender: &mut AssistantMessageEventSender,
) {
    if state.ended_content.contains(&idx) {
        return;
    }
    let Some(ContentBlock::Text(text)) = partial.content.get_mut(idx) else {
        return;
    };
    text.text = final_text.to_string();
    let content = text.text.clone();
    state.ended_content.insert(idx);
    sender.push(AssistantMessageEvent::TextEnd {
        content_index: idx,
        content,
        partial: partial.clone(),
    });
}

fn on_text_delta(
    payload: &Value,
    partial: &mut AssistantMessage,
    state: &mut StreamState,
    sender: &mut AssistantMessageEventSender,
) {
    let delta = payload["delta"].as_str().unwrap_or("").to_string();
    let idx = match content_index_for_content_event(payload, state) {
        Some(idx) => idx,
        None => {
            let Some(idx) = ensure_content_part_text(payload, "", partial, state, sender) else {
                return;
            };
            idx
        }
    };
    if state.ended_content.contains(&idx) {
        return;
    }
    if let Some(ContentBlock::Text(tc)) = partial.content.get_mut(idx) {
        tc.text.push_str(&delta);
    } else {
        return;
    }
    sender.push(AssistantMessageEvent::TextDelta {
        content_index: idx,
        delta,
        partial: partial.clone(),
    });
}

fn on_text_done(
    payload: &Value,
    final_text_field: &str,
    partial: &mut AssistantMessage,
    state: &mut StreamState,
    sender: &mut AssistantMessageEventSender,
) {
    let Some(idx) = content_index_for_content_event(payload, state) else {
        return;
    };
    let final_text = payload[final_text_field]
        .as_str()
        .map(str::to_string)
        .or_else(|| match partial.content.get(idx) {
            Some(ContentBlock::Text(text)) => Some(text.text.clone()),
            _ => None,
        });
    if let Some(final_text) = final_text {
        end_text_content(idx, &final_text, partial, state, sender);
    }
}

fn on_thinking_delta(
    payload: &Value,
    partial: &mut AssistantMessage,
    state: &mut StreamState,
    sender: &mut AssistantMessageEventSender,
) {
    let delta = payload["delta"].as_str().unwrap_or("").to_string();
    let idx = match content_index_for_event(payload, state) {
        Some(i) => i,
        None => {
            let item_id = payload["item_id"].as_str().filter(|id| !id.is_empty());
            let output_index = payload["output_index"].as_u64();
            if item_id.is_none() && output_index.is_none() {
                return;
            }
            let i = partial.content.len();
            partial
                .content
                .push(ContentBlock::Thinking(ThinkingContent::default()));
            if let Some(item_id) = item_id {
                state.item_to_content.insert(item_id.to_string(), i);
            }
            if let Some(output_index) = output_index {
                state.output_to_content.insert(output_index as usize, i);
            }
            sender.push(AssistantMessageEvent::ThinkingStart {
                content_index: i,
                partial: partial.clone(),
            });
            i
        }
    };
    if let Some(ContentBlock::Thinking(tc)) = partial.content.get_mut(idx) {
        tc.thinking.push_str(&delta);
    }
    sender.push(AssistantMessageEvent::ThinkingDelta {
        content_index: idx,
        delta,
        partial: partial.clone(),
    });
}

fn on_thinking_done(payload: &Value, partial: &mut AssistantMessage, state: &StreamState) {
    if let Some(idx) = content_index_for_event(payload, state) {
        let content = payload["text"]
            .as_str()
            .map(|s| s.to_string())
            .unwrap_or_default();
        if let Some(ContentBlock::Thinking(tc)) = partial.content.get_mut(idx) {
            tc.thinking = content;
        }
    }
}

fn openai_stop_reason(payload: &Value) -> StopReason {
    if let Some(items) = payload
        .pointer("/response/output")
        .and_then(|v| v.as_array())
    {
        if items.iter().any(|i| i["type"] == "function_call") {
            return StopReason::ToolUse;
        }
    }
    match payload
        .pointer("/response/status")
        .and_then(|v| v.as_str())
        .unwrap_or("")
    {
        "incomplete" => StopReason::Length,
        _ => StopReason::Stop,
    }
}

fn finish_usage(model: &Model, usage: &mut Usage, payload: &Value) {
    let Some(u) = payload.pointer("/response/usage") else {
        return calculate_usage_cost(model, usage);
    };
    update_usage(usage, u);
    let long = u
        .pointer("/input_tokens_details/cache_write_tokens_details/ttl_12h_tokens")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    calculate_usage_cost_with_long_writes(model, usage, long);
}

fn update_usage(usage: &mut Usage, val: &Value) {
    let cached = val
        .pointer("/input_tokens_details/cached_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    // Sol and some local inference servers report new writes separately from hits.
    let cache_write = val
        .pointer("/input_tokens_details/cache_write_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    usage.input = val
        .get("input_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0)
        .saturating_sub(cached.saturating_add(cache_write));
    usage.output = val
        .get("output_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    usage.cache_read = cached;
    usage.cache_write = cache_write;
    usage.total_tokens = usage
        .input
        .saturating_add(usage.output)
        .saturating_add(usage.cache_read)
        .saturating_add(usage.cache_write);
}

// ────────────────────────────────────────────────────────────────────────────────────────────
// Request body construction
// ────────────────────────────────────────────────────────────────────────────────────────────

pub(crate) fn build_request_body(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
    compat: &Compat,
) -> Result<Value, String> {
    let messages = convert_messages(
        &context.messages,
        context.system_prompt.as_deref(),
        compat.replay_reasoning_content,
    );
    let mut body = json!({
        "model": model.id,
        "input": messages,
        "stream": true,
        "store": false,
    });

    let retention = options.cache_retention.unwrap_or(CacheRetention::Short);
    if matches!(retention, CacheRetention::None) {
        // Implicit caching is on by default. Explicit mode without any
        // breakpoints disables both reads and writes on capable models.
        if compat.supports_explicit_prompt_cache_mode {
            body["prompt_cache_options"] = json!({"mode": "explicit"});
        }
    } else {
        if let Some(sid) = &options.session_id {
            body["prompt_cache_key"] = json!(sid);
        }
        if matches!(retention, CacheRetention::Long) && compat.supports_long_cache_retention {
            if compat.supports_explicit_prompt_cache_mode {
                body["prompt_cache_options"] = json!({"mode": "implicit", "ttl": "12h"});
            } else {
                body["prompt_cache_retention"] = json!("24h");
            }
        }
    }

    if let Some(max) = options.max_tokens {
        body["max_output_tokens"] = json!(max);
    }
    if compat.supports_temperature
        && let Some(t) = options.temperature
    {
        body["temperature"] = json!(t);
    }
    if let Some(tier) = options.provider_extras.get("service_tier") {
        body["service_tier"] = tier.clone();
    }

    if let Some(tools) = &context.tools {
        body["tools"] = json!(serialize_tools(tools));
    }

    if let Some(effort) = options.provider_extras.get("reasoning_effort") {
        let effort = effort.as_str().ok_or("reasoning_effort must be a string")?;
        if let Some(mapped) = resolve_reasoning_effort(model, effort)? {
            body["reasoning"] = json!({
                "effort": mapped,
                "summary": options
                    .provider_extras
                    .get("reasoning_summary")
                    .and_then(|v| v.as_str())
                    .unwrap_or("auto"),
            });
            body["include"] = json!(["reasoning.encrypted_content"]);
        }
    }

    Ok(body)
}

pub(crate) fn serialize_tools(tools: &[Tool]) -> Vec<Value> {
    tools
        .iter()
        .map(|t| {
            // Responses can normalize an omitted strict flag by making every
            // property required. Some calls must omit fields (e.g. a new
            // file must have no expected_version, even an empty string).
            json!({
                "type": "function",
                "strict": false,
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            })
        })
        .collect()
}

pub(crate) fn convert_messages(
    msgs: &[Message],
    system_prompt: Option<&str>,
    replay_reasoning: bool,
) -> Vec<Value> {
    let mut out = Vec::with_capacity(msgs.len() + 1);
    if let Some(sys) = system_prompt {
        out.push(json!({
            "role": "system",
            "content": [{ "type": "input_text", "text": sys }],
        }));
    }
    for m in msgs {
        match m {
            Message::User(u) => {
                let content = user_content_to_value(&u.content);
                out.push(json!({ "role": "user", "content": content }));
            }
            Message::Assistant(a) => {
                let replays_responses_metadata = [
                    KnownApi::OpenAIResponses,
                    KnownApi::AzureOpenAIResponses,
                    KnownApi::OpenAICodexResponses,
                ]
                .iter()
                .any(|api| a.api.0 == api.as_str());
                for b in &a.content {
                    match b {
                        ContentBlock::Text(t) => {
                            let mut message = json!({
                                "type": "message",
                                "role": "assistant",
                                "content": [{
                                    "type": "output_text",
                                    "text": t.text,
                                    "annotations": [],
                                }],
                                "status": "completed",
                            });
                            if replays_responses_metadata
                                && let Some((id, phase)) =
                                    parse_text_signature(t.text_signature.as_deref())
                            {
                                message["id"] = json!(id);
                                if let Some(phase) = phase {
                                    message["phase"] = json!(match phase {
                                        TextSignaturePhase::Commentary => "commentary",
                                        TextSignaturePhase::FinalAnswer => "final_answer",
                                    });
                                }
                            }
                            out.push(message);
                        }
                        ContentBlock::Thinking(th) => {
                            let raw = th
                                .thinking_signature
                                .as_ref()
                                .and_then(|sig| serde_json::from_str::<Value>(sig).ok())
                                .filter(|value| value["type"] == "reasoning");
                            if let Some(raw) = raw {
                                out.push(raw);
                            } else if replay_reasoning && !th.thinking.is_empty() {
                                out.push(json!({
                                    "type": "reasoning",
                                    "summary": [{ "type": "summary_text", "text": th.thinking }],
                                }));
                            }
                        }
                        ContentBlock::ToolCall(tc) => {
                            let (call_id, item_id) = split_responses_tool_call_id(&tc.id);
                            let mut call = json!({
                                "type": "function_call",
                                "call_id": call_id,
                                "name": tc.name,
                                "arguments": serde_json::to_string(&tc.arguments).unwrap_or_default(),
                            });
                            if let Some(item_id) = item_id {
                                call["id"] = json!(item_id);
                            }
                            out.push(call);
                        }
                        ContentBlock::Image(_) => {}
                    }
                }
            }
            Message::ToolResult(tr) => {
                let text_parts: Vec<String> = tr
                    .content
                    .iter()
                    .filter_map(|b| match b {
                        UserContentBlock::Text(t) => Some(t.text.clone()),
                        _ => None,
                    })
                    .collect();
                out.push(json!({
                    "type": "function_call_output",
                    "call_id": split_responses_tool_call_id(&tr.tool_call_id).0,
                    "output": text_parts.join("\n"),
                }));
            }
        }
    }
    out
}

fn split_responses_tool_call_id(id: &str) -> (&str, Option<&str>) {
    match id.split_once('|') {
        Some((call_id, item_id)) => (call_id, Some(item_id)),
        None => (id, None),
    }
}

fn user_content_to_value(content: &UserContent) -> Value {
    match content {
        UserContent::Text(s) => json!([{ "type": "input_text", "text": s }]),
        UserContent::Blocks(blocks) => {
            let arr: Vec<Value> = blocks
                .iter()
                .map(|b| match b {
                    UserContentBlock::Text(t) => json!({ "type": "input_text", "text": t.text }),
                    UserContentBlock::Image(i) => json!({
                        "type": "input_image",
                        "image_url": format!("data:{};base64,{}", i.mime_type, i.data),
                    }),
                })
                .collect();
            Value::Array(arr)
        }
    }
}

fn resolve_openai_compatible_api_key(model: &Model, options: &StreamOptions) -> Option<String> {
    options
        .api_key
        .clone()
        .or_else(|| crate::env_api_keys::get_env_api_key(&model.provider.0))
        .or_else(|| {
            if model.provider.0 == "openai" {
                crate::env_api_keys::get_env_api_key("openai")
            } else {
                None
            }
        })
}

fn missing_openai_compatible_api_key_message(model: &Model) -> String {
    let vars = crate::env_api_keys::env_var_names(&model.provider.0);
    if vars.is_empty() {
        format!(
            "no API key for provider: {}; pass options.api_key or configure a provider-specific credential",
            model.provider.0
        )
    } else {
        format!(
            "no API key for provider: {}; set {} or pass options.api_key",
            model.provider.0,
            vars.join(" or ")
        )
    }
}

pub(crate) fn empty_partial(model: &Model) -> AssistantMessage {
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

pub(crate) fn push_error(sender: &mut AssistantMessageEventSender, model: &Model, msg: String) {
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
    use futures::StreamExt;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn mk_model() -> Model {
        Model {
            id: "gpt-5".into(),
            name: "GPT-5".into(),
            api: Api::known(KnownApi::OpenAIResponses),
            provider: Provider::from("openai"),
            base_url: "https://api.openai.com".into(),
            reasoning: true,
            thinking_level_map: None,
            input: vec![],
            cost: ModelCost::default(),
            context_window: 200_000,
            max_tokens: 16_384,
            headers: None,
            compat: None,
        }
    }

    #[test]
    fn body_includes_system_prompt() {
        let m = mk_model();
        let ctx = Context {
            system_prompt: Some("be helpful".into()),
            messages: vec![Message::User(UserMessage {
                role: UserRole::User,
                content: UserContent::Text("hi".into()),
                timestamp: 0,
            })],
            tools: None,
        };
        let body = build_request_body(&m, &ctx, &Default::default(), &resolve_compat(&m)).unwrap();
        let input = body["input"].as_array().unwrap();
        assert_eq!(input[0]["role"], "system");
        assert_eq!(input[0]["content"][0]["type"], "input_text");
    }

    #[test]
    fn responses_keeps_creation_and_overwrite_arguments_distinct() {
        let model = mk_model();
        let parameters = json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "overwrite": {"type": "boolean"},
                "expected_version": {"type": "string"}
            },
            "required": ["path", "content"],
            "additionalProperties": false
        });
        let ctx = Context {
            tools: Some(vec![Tool {
                name: "write_file".into(),
                description: "Omit expected_version for creation".into(),
                parameters: parameters.clone(),
            }]),
            ..Context::default()
        };
        let body =
            build_request_body(&model, &ctx, &Default::default(), &resolve_compat(&model)).unwrap();
        let tool = &body["tools"][0];
        assert_eq!(tool["strict"], false);
        assert_eq!(tool["parameters"], parameters);
    }

    #[test]
    fn sol_omits_unsupported_temperature_without_changing_other_responses_models() {
        let opts = StreamOptions {
            temperature: Some(0.25),
            provider_extras: [("reasoning_effort".into(), json!("high"))].into(),
            ..Default::default()
        };
        let body = |m: &Model| {
            build_request_body(m, &Context::default(), &opts, &resolve_compat(m)).unwrap()
        };
        let mut sol = crate::get_model(&"openai".into(), "gpt-6.2-sol").unwrap();
        let request = body(&sol);
        assert!(request.get("temperature").is_none());
        assert_eq!(request["reasoning"]["effort"], "high");
        assert_eq!(body(&mk_model())["temperature"], 0.25);
        sol.provider = Provider::from("custom");
        assert_eq!(body(&sol)["temperature"], 0.25);
        sol.compat = Some(json!({"supportsTemperature": false}));
        assert!(body(&sol).get("temperature").is_none());
    }

    #[test]
    fn explicit_cache_models_honor_disabled_and_long_retention() {
        let sol = crate::get_model(&"openai".into(), "gpt-6.2-sol").unwrap();
        let body = |model: &Model, retention| {
            let opts = StreamOptions {
                cache_retention: retention,
                session_id: Some("cache-test".into()),
                ..Default::default()
            };
            build_request_body(model, &Context::default(), &opts, &resolve_compat(model)).unwrap()
        };
        let disabled = body(&sol, Some(CacheRetention::None));
        assert_eq!(disabled["prompt_cache_options"], json!({"mode":"explicit"}));
        assert!(disabled.get("prompt_cache_key").is_none());
        assert!(disabled.get("prompt_cache_retention").is_none());

        let long = body(&sol, Some(CacheRetention::Long));
        assert_eq!(long["prompt_cache_key"], "cache-test");
        assert_eq!(
            long["prompt_cache_options"],
            json!({"mode":"implicit","ttl":"12h"})
        );
        assert!(long.get("prompt_cache_retention").is_none());
        let short = body(&sol, Some(CacheRetention::Short));
        assert_eq!(short, body(&sol, None));
        assert_eq!(short["prompt_cache_key"], "cache-test");
        assert!(short.get("prompt_cache_options").is_none());
        assert!(short.get("prompt_cache_retention").is_none());

        let mut custom = sol;
        custom.compat = Some(json!({
            "supportsExplicitPromptCacheMode": true,
            "supportsLongCacheRetention": false
        }));
        assert_eq!(body(&custom, Some(CacheRetention::Long)), short);
        custom.compat = Some(json!({"supportsExplicitPromptCacheMode": false}));
        let legacy = body(&custom, Some(CacheRetention::Long));
        assert_eq!(legacy["prompt_cache_retention"], "24h");
        assert!(legacy.get("prompt_cache_options").is_none());
        assert!(
            body(&custom, Some(CacheRetention::None))
                .get("prompt_cache_options")
                .is_none()
        );
    }

    #[test]
    fn long_retention_sets_24h_and_cache_key() {
        let m = mk_model();
        let ctx = Context {
            system_prompt: None,
            messages: vec![Message::User(UserMessage {
                role: UserRole::User,
                content: UserContent::Text("hi".into()),
                timestamp: 0,
            })],
            tools: None,
        };
        let opts = StreamOptions {
            cache_retention: Some(CacheRetention::Long),
            session_id: Some("sess-1".into()),
            ..Default::default()
        };
        let body = build_request_body(&m, &ctx, &opts, &resolve_compat(&m)).unwrap();
        assert_eq!(body["prompt_cache_key"], "sess-1");
        assert_eq!(body["prompt_cache_retention"], "24h");
    }

    #[test]
    fn reasoning_block_emitted_when_effort_set() {
        let m = mk_model();
        let ctx = Context {
            system_prompt: None,
            messages: vec![Message::User(UserMessage {
                role: UserRole::User,
                content: UserContent::Text("hi".into()),
                timestamp: 0,
            })],
            tools: None,
        };
        let mut opts = StreamOptions::default();
        opts.provider_extras
            .insert("reasoning_effort".into(), json!("high"));
        let body = build_request_body(&m, &ctx, &opts, &resolve_compat(&m)).unwrap();
        assert_eq!(body["reasoning"]["effort"], "high");
        assert_eq!(body["reasoning"]["summary"], "auto");
        assert_eq!(body["include"], json!(["reasoning.encrypted_content"]));
    }

    fn assistant_msg_with_thinking() -> Message {
        Message::Assistant(AssistantMessage {
            role: AssistantRole::Assistant,
            content: vec![
                ContentBlock::Thinking(ThinkingContent {
                    thinking: "let me check".into(),
                    thinking_signature: None,
                    redacted: false,
                }),
                ContentBlock::Text(TextContent {
                    text: "done".into(),
                    text_signature: None,
                }),
            ],
            api: Api::known(KnownApi::OpenAIResponses),
            provider: Provider::from("openai"),
            model: "gpt-5".into(),
            response_model: None,
            response_id: None,
            diagnostics: None,
            usage: Usage::default(),
            stop_reason: StopReason::Stop,
            error_message: None,
            timestamp: 0,
        })
    }

    fn sse_event(kind: &str, payload: Value) -> crate::utils::sse::SseEvent {
        crate::utils::sse::SseEvent {
            event: Some(kind.into()),
            data: payload.to_string(),
        }
    }

    fn assistant_message(content: Vec<ContentBlock>) -> Message {
        Message::Assistant(AssistantMessage {
            role: AssistantRole::Assistant,
            content,
            api: Api::known(KnownApi::OpenAIResponses),
            provider: Provider::from("openai"),
            model: "gpt-5".into(),
            response_model: None,
            response_id: None,
            diagnostics: None,
            usage: Usage::default(),
            stop_reason: StopReason::Stop,
            error_message: None,
            timestamp: 0,
        })
    }

    #[tokio::test]
    async fn refusal_lifecycle_uses_text_events_and_reconciles_output_item_done() {
        let m = mk_model();
        let (mut stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&m);
        let mut state = StreamState::default();

        for (kind, payload) in [
            (
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "type": "message",
                        "id": "msg_refusal",
                        "phase": "final_answer",
                        "content": [],
                    },
                }),
            ),
            (
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": "msg_refusal",
                    "output_index": 0,
                    "content_index": 0,
                    "part": { "type": "refusal", "refusal": "" },
                }),
            ),
            (
                "response.refusal.delta",
                json!({
                    "type": "response.refusal.delta",
                    "item_id": "msg_refusal",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": "cannot",
                }),
            ),
            (
                "response.refusal.done",
                json!({
                    "type": "response.refusal.done",
                    "item_id": "msg_refusal",
                    "output_index": 0,
                    "content_index": 0,
                    "refusal": "cannot comply",
                }),
            ),
            (
                "response.output_item.done",
                json!({
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {
                        "type": "message",
                        "id": "msg_refusal",
                        "phase": "final_answer",
                        "content": [{ "type": "refusal", "refusal": "cannot comply" }],
                    },
                }),
            ),
            (
                "response.completed",
                json!({
                    "type": "response.completed",
                    "response": { "status": "completed", "output": [] },
                }),
            ),
        ] {
            handle_event(
                &sse_event(kind, payload),
                &m,
                &mut partial,
                &mut state,
                &mut sender,
            );
        }
        drop(sender);

        let mut starts = Vec::new();
        let mut deltas = Vec::new();
        let mut ends = Vec::new();
        let mut done = None;
        while let Some(event) = stream.next().await {
            match event {
                AssistantMessageEvent::TextStart {
                    content_index,
                    partial,
                } => starts.push((content_index, partial)),
                AssistantMessageEvent::TextDelta {
                    content_index,
                    delta,
                    partial,
                } => deltas.push((content_index, delta, partial)),
                AssistantMessageEvent::TextEnd {
                    content_index,
                    content,
                    partial,
                } => ends.push((content_index, content, partial)),
                AssistantMessageEvent::Done { message, .. } => done = Some(message),
                _ => {}
            }
        }

        assert_eq!(starts.len(), 1);
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].1, "cannot");
        assert_eq!(ends.len(), 1);
        assert_eq!(ends[0].1, "cannot comply");
        for message in [
            &partial,
            &starts[0].1,
            &deltas[0].2,
            &ends[0].2,
            done.as_ref().unwrap(),
        ] {
            let Some(ContentBlock::Text(text)) = message.content.first() else {
                panic!("expected refusal represented by a Text block");
            };
            let signature: Value = serde_json::from_str(text.text_signature.as_deref().unwrap())
                .expect("TextSignatureV1 JSON");
            assert_eq!(
                signature,
                json!({ "v": 1, "id": "msg_refusal", "phase": "final_answer" })
            );
        }
        assert!(matches!(
            done.unwrap().content.first(),
            Some(ContentBlock::Text(text)) if text.text == "cannot comply"
        ));
    }

    #[tokio::test]
    async fn message_output_item_done_finalizes_unfinished_refusal() {
        let m = mk_model();
        let (mut stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&m);
        let mut state = StreamState::default();

        for (kind, payload) in [
            (
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": { "type": "message", "id": "msg_refusal", "content": [] },
                }),
            ),
            (
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": "msg_refusal",
                    "output_index": 0,
                    "content_index": 0,
                    "part": { "type": "refusal", "refusal": "" },
                }),
            ),
            (
                "response.refusal.delta",
                json!({
                    "type": "response.refusal.delta",
                    "item_id": "msg_refusal",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": "partial",
                }),
            ),
            (
                "response.output_item.done",
                json!({
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {
                        "type": "message",
                        "id": "msg_refusal",
                        "content": [{ "type": "refusal", "refusal": "final refusal" }],
                    },
                }),
            ),
        ] {
            handle_event(
                &sse_event(kind, payload),
                &m,
                &mut partial,
                &mut state,
                &mut sender,
            );
        }
        drop(sender);

        let mut ends = Vec::new();
        while let Some(event) = stream.next().await {
            if let AssistantMessageEvent::TextEnd {
                content, partial, ..
            } = event
            {
                ends.push((content, partial));
            }
        }
        assert_eq!(ends.len(), 1);
        assert_eq!(ends[0].0, "final refusal");
        assert!(matches!(
            ends[0].1.content.first(),
            Some(ContentBlock::Text(text)) if text.text == "final refusal"
        ));
    }

    #[test]
    fn content_part_added_ignores_non_text_and_non_refusal_parts() {
        let m = mk_model();
        let (_stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&m);
        let mut state = StreamState::default();

        handle_event(
            &sse_event(
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": "rs_1",
                    "output_index": 0,
                    "content_index": 0,
                    "part": { "type": "reasoning_text", "text": "private" },
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );

        assert!(partial.content.is_empty());
    }

    #[test]
    fn responses_replay_preserves_interleaved_output_items_and_message_identity() {
        let reasoning = json!({
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "encrypted",
            "summary": [],
        });
        let commentary_signature = serde_json::to_string(&TextSignatureV1 {
            v: 1,
            id: "msg_commentary".into(),
            phase: Some(TextSignaturePhase::Commentary),
        })
        .unwrap();
        let final_signature = serde_json::to_string(&TextSignatureV1 {
            v: 1,
            id: "msg_final".into(),
            phase: Some(TextSignaturePhase::FinalAnswer),
        })
        .unwrap();
        let mut arguments = Map::new();
        arguments.insert("path".into(), json!("README.md"));

        let input = convert_messages(
            &[assistant_message(vec![
                ContentBlock::Thinking(ThinkingContent {
                    thinking: String::new(),
                    thinking_signature: Some(reasoning.to_string()),
                    redacted: false,
                }),
                ContentBlock::Text(TextContent {
                    text: "checking".into(),
                    text_signature: Some(commentary_signature),
                }),
                ContentBlock::ToolCall(ToolCall {
                    id: "call_1|fc_1".into(),
                    name: "read".into(),
                    arguments,
                    thought_signature: None,
                }),
                ContentBlock::Text(TextContent {
                    text: "finished".into(),
                    text_signature: Some(final_signature),
                }),
            ])],
            None,
            false,
        );

        assert_eq!(
            input
                .iter()
                .map(|item| item["type"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["reasoning", "message", "function_call", "message"]
        );
        assert_eq!(input[1]["id"], "msg_commentary");
        assert_eq!(input[1]["phase"], "commentary");
        assert_eq!(input[1]["content"][0]["text"], "checking");
        assert_eq!(input[3]["id"], "msg_final");
        assert_eq!(input[3]["phase"], "final_answer");
        assert_eq!(input[3]["content"][0]["text"], "finished");
    }

    #[test]
    fn responses_replay_does_not_treat_google_thought_signature_as_message_id() {
        let mut message = assistant_message(vec![ContentBlock::Text(TextContent {
            text: "answer".into(),
            text_signature: Some("dGV4dA==".into()),
        })]);
        let Message::Assistant(assistant) = &mut message else {
            unreachable!("assistant_message always returns an assistant message");
        };
        assistant.api = Api::known(KnownApi::GoogleGenerativeAi);
        assistant.provider = Provider::from("google");
        assistant.model = "gemini-3-pro".into();

        let input = convert_messages(&[message], None, false);

        assert_eq!(input[0]["type"], "message");
        assert_eq!(input[0]["content"][0]["text"], "answer");
        assert!(input[0].get("id").is_none());
    }

    #[test]
    fn responses_replay_preserves_legacy_plain_message_id() {
        let input = convert_messages(
            &[assistant_message(vec![ContentBlock::Text(TextContent {
                text: "answer".into(),
                text_signature: Some("msg_legacy".into()),
            })])],
            None,
            false,
        );

        assert_eq!(input[0]["id"], "msg_legacy");
        assert!(input[0].get("phase").is_none());
    }

    #[test]
    fn thinking_replayed_as_reasoning_item_when_compat_requires() {
        // ds4 (DeepSeek V4 local server) does byte-exact KV prefix matching on
        // the rendered history; it accepts `{"type":"reasoning"}` input items
        // and merges them into the following assistant message. Replaying the
        // thinking text keeps the rendered prefix identical to what the server
        // sampled, so disk KV checkpoints stay valid after eviction/restart.
        let mut m = mk_model();
        m.compat = Some(json!({ "requiresReasoningContentOnAssistantMessages": true }));
        let ctx = Context {
            system_prompt: None,
            messages: vec![assistant_msg_with_thinking()],
            tools: None,
        };
        let body = build_request_body(&m, &ctx, &Default::default(), &resolve_compat(&m)).unwrap();
        let input = body["input"].as_array().unwrap();
        let reasoning_idx = input
            .iter()
            .position(|v| v["type"] == "reasoning")
            .expect("reasoning input item");
        assert_eq!(
            input[reasoning_idx]["summary"],
            json!([{ "type": "summary_text", "text": "let me check" }])
        );
        let assistant_idx = input
            .iter()
            .position(|v| v["role"] == "assistant")
            .expect("assistant message item");
        assert!(
            reasoning_idx < assistant_idx,
            "reasoning item must precede the assistant message it belongs to"
        );
    }

    #[test]
    fn reasoning_item_done_is_captured_and_replayed() {
        let m = mk_model();
        let (_stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&m);
        let mut state = StreamState::default();

        handle_event(
            &sse_event(
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": { "type": "reasoning", "id": "rs_1", "summary": [] },
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );
        handle_event(
            &sse_event(
                "response.output_item.done",
                json!({
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {
                        "type": "reasoning",
                        "id": "rs_1",
                        "summary": [{ "type": "summary_text", "text": "checked" }],
                        "encrypted_content": "enc",
                    },
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );

        let Some(ContentBlock::Thinking(thinking)) = partial.content.first() else {
            panic!("expected thinking block");
        };
        assert_eq!(thinking.thinking, "checked");
        assert_eq!(
            serde_json::from_str::<Value>(thinking.thinking_signature.as_deref().unwrap()).unwrap()
                ["encrypted_content"],
            "enc"
        );

        let input = convert_messages(
            &[assistant_message(vec![ContentBlock::Thinking(
                thinking.clone(),
            )])],
            None,
            true,
        );
        assert_eq!(input[0]["type"], "reasoning");
        assert_eq!(input[0]["id"], "rs_1");
        assert_eq!(input[0]["encrypted_content"], "enc");
    }

    #[tokio::test]
    async fn text_done_routes_by_output_index_not_last_block() {
        let m = mk_model();
        let (mut stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&m);
        let mut state = StreamState::default();

        handle_event(
            &sse_event(
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": "msg_1",
                    "output_index": 0,
                    "content_index": 0,
                    "part": { "type": "output_text", "text": "answer" },
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );
        handle_event(
            &sse_event(
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "output_index": 1,
                    "item": { "type": "reasoning", "id": "rs_1", "summary": [] },
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );
        handle_event(
            &sse_event(
                "response.output_text.done",
                json!({
                    "type": "response.output_text.done",
                    "item_id": "msg_1",
                    "output_index": 0,
                    "content_index": 0,
                    "text": "answer",
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );
        drop(sender);

        let mut ended_text_blocks = Vec::new();
        while let Some(event) = stream.next().await {
            if let AssistantMessageEvent::TextEnd {
                content_index,
                content,
                ..
            } = event
            {
                ended_text_blocks.push((content_index, content));
            }
        }
        assert_eq!(ended_text_blocks, vec![(0, "answer".into())]);
    }

    #[tokio::test]
    async fn content_part_added_then_text_done_without_delta_preserves_lifecycle() {
        let m = mk_model();
        let (mut stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&m);
        let mut state = StreamState::default();

        handle_event(
            &sse_event(
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": "msg_1",
                    "output_index": 0,
                    "content_index": 0,
                    "part": { "type": "output_text", "text": "" },
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );
        for _ in 0..2 {
            handle_event(
                &sse_event(
                    "response.output_text.done",
                    json!({
                        "type": "response.output_text.done",
                        "item_id": "msg_1",
                        "output_index": 0,
                        "content_index": 0,
                        "text": "complete",
                    }),
                ),
                &m,
                &mut partial,
                &mut state,
                &mut sender,
            );
        }
        drop(sender);

        let mut starts = Vec::new();
        let mut ends = Vec::new();
        while let Some(event) = stream.next().await {
            match event {
                AssistantMessageEvent::TextStart { content_index, .. } => {
                    starts.push(content_index)
                }
                AssistantMessageEvent::TextEnd {
                    content_index,
                    content,
                    ..
                } => ends.push((content_index, content)),
                _ => {}
            }
        }

        assert_eq!(starts, vec![0]);
        assert_eq!(ends, vec![(0, "complete".into())]);
        assert!(matches!(
            partial.content.first(),
            Some(ContentBlock::Text(text)) if text.text == "complete"
        ));
    }

    #[tokio::test]
    async fn identified_text_delta_without_content_part_added_starts_text_block() {
        let m = mk_model();
        let (mut stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&m);
        let mut state = StreamState::default();

        handle_event(
            &sse_event(
                "response.output_text.delta",
                json!({
                    "type": "response.output_text.delta",
                    "item_id": "msg_1",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": "answer",
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );
        drop(sender);

        let mut starts = Vec::new();
        let mut deltas = Vec::new();
        while let Some(event) = stream.next().await {
            match event {
                AssistantMessageEvent::TextStart { content_index, .. } => {
                    starts.push(content_index)
                }
                AssistantMessageEvent::TextDelta {
                    content_index,
                    delta,
                    ..
                } => deltas.push((content_index, delta)),
                _ => {}
            }
        }

        assert_eq!(starts, vec![0]);
        assert_eq!(deltas, vec![(0, "answer".into())]);
        assert!(matches!(
            partial.content.first(),
            Some(ContentBlock::Text(text)) if text.text == "answer"
        ));
    }

    #[tokio::test]
    async fn identityless_text_delta_does_not_create_orphan_block() {
        let m = mk_model();
        let (mut stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&m);
        let mut state = StreamState::default();

        handle_event(
            &sse_event(
                "response.output_text.delta",
                json!({
                    "type": "response.output_text.delta",
                    "delta": "orphan",
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );
        drop(sender);

        assert!(partial.content.is_empty());
        while let Some(event) = stream.next().await {
            assert!(!matches!(
                event,
                AssistantMessageEvent::TextStart { .. } | AssistantMessageEvent::TextDelta { .. }
            ));
        }
    }

    #[tokio::test]
    async fn text_done_updates_partial_and_terminal_content() {
        let m = mk_model();
        let (mut stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&m);
        let mut state = StreamState::default();

        for (kind, payload) in [
            (
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": "msg_1",
                    "output_index": 0,
                    "content_index": 0,
                    "part": { "type": "output_text", "text": "seed" },
                }),
            ),
            (
                "response.output_text.delta",
                json!({
                    "type": "response.output_text.delta",
                    "item_id": "msg_1",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": " draft",
                }),
            ),
            (
                "response.output_text.done",
                json!({
                    "type": "response.output_text.done",
                    "item_id": "msg_1",
                    "output_index": 0,
                    "content_index": 0,
                    "text": "final",
                }),
            ),
            (
                "response.completed",
                json!({ "type": "response.completed", "response": { "status": "completed", "output": [] } }),
            ),
        ] {
            handle_event(
                &sse_event(kind, payload),
                &m,
                &mut partial,
                &mut state,
                &mut sender,
            );
        }
        drop(sender);

        let mut end_partial = None;
        let mut terminal = None;
        while let Some(event) = stream.next().await {
            match event {
                AssistantMessageEvent::TextEnd {
                    content, partial, ..
                } => {
                    assert_eq!(content, "final");
                    end_partial = Some(partial);
                }
                AssistantMessageEvent::Done { message, .. } => terminal = Some(message),
                _ => {}
            }
        }

        for message in [
            &partial,
            end_partial.as_ref().unwrap(),
            terminal.as_ref().unwrap(),
        ] {
            assert!(matches!(
                message.content.first(),
                Some(ContentBlock::Text(text)) if text.text == "final"
            ));
        }
    }

    #[tokio::test]
    async fn interleaved_text_parts_route_start_delta_end_by_tuple_identity() {
        let m = mk_model();
        let (mut stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&m);
        let mut state = StreamState::default();

        for (kind, payload) in [
            (
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": "msg_left",
                    "output_index": 0,
                    "content_index": 0,
                    "part": { "type": "output_text", "text": "left" },
                }),
            ),
            (
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": "msg_right",
                    "output_index": 1,
                    "content_index": 0,
                    "part": { "type": "output_text", "text": "right" },
                }),
            ),
            (
                "response.output_text.delta",
                json!({
                    "type": "response.output_text.delta",
                    "item_id": "msg_left",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": " +",
                }),
            ),
            (
                "response.output_text.delta",
                json!({
                    "type": "response.output_text.delta",
                    "item_id": "msg_right",
                    "output_index": 1,
                    "content_index": 0,
                    "delta": " +",
                }),
            ),
            (
                "response.output_text.done",
                json!({
                    "type": "response.output_text.done",
                    "item_id": "msg_right",
                    "output_index": 1,
                    "content_index": 0,
                    "text": "RIGHT",
                }),
            ),
            (
                "response.output_text.done",
                json!({
                    "type": "response.output_text.done",
                    "item_id": "msg_left",
                    "output_index": 0,
                    "content_index": 0,
                    "text": "LEFT",
                }),
            ),
        ] {
            handle_event(
                &sse_event(kind, payload),
                &m,
                &mut partial,
                &mut state,
                &mut sender,
            );
        }
        drop(sender);

        let mut starts = Vec::new();
        let mut deltas = Vec::new();
        let mut ends = Vec::new();
        while let Some(event) = stream.next().await {
            match event {
                AssistantMessageEvent::TextStart { content_index, .. } => {
                    starts.push(content_index)
                }
                AssistantMessageEvent::TextDelta {
                    content_index,
                    delta,
                    ..
                } => deltas.push((content_index, delta)),
                AssistantMessageEvent::TextEnd {
                    content_index,
                    content,
                    ..
                } => ends.push((content_index, content)),
                _ => {}
            }
        }

        assert_eq!(starts, vec![0, 1]);
        assert_eq!(deltas, vec![(0, " +".into()), (1, " +".into())]);
        assert_eq!(ends, vec![(1, "RIGHT".into()), (0, "LEFT".into())]);
        assert!(matches!(
            partial.content.as_slice(),
            [ContentBlock::Text(left), ContentBlock::Text(right)]
                if left.text == "LEFT" && right.text == "RIGHT"
        ));
    }

    #[tokio::test]
    async fn reasoning_output_item_done_emits_one_thinking_end_with_matching_partial() {
        let m = mk_model();
        let (mut stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&m);
        let mut state = StreamState::default();

        handle_event(
            &sse_event(
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": { "type": "reasoning", "id": "rs_1", "summary": [] },
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );
        for _ in 0..2 {
            handle_event(
                &sse_event(
                    "response.output_item.done",
                    json!({
                        "type": "response.output_item.done",
                        "output_index": 0,
                        "item": {
                            "type": "reasoning",
                            "id": "rs_1",
                            "summary": [{ "type": "summary_text", "text": "settled" }],
                        },
                    }),
                ),
                &m,
                &mut partial,
                &mut state,
                &mut sender,
            );
        }
        drop(sender);

        let mut ends = Vec::new();
        while let Some(event) = stream.next().await {
            if let AssistantMessageEvent::ThinkingEnd {
                content_index,
                content,
                partial,
            } = event
            {
                ends.push((content_index, content, partial));
            }
        }

        assert_eq!(ends.len(), 1);
        assert_eq!(ends[0].0, 0);
        assert_eq!(ends[0].1, "settled");
        assert!(matches!(
            ends[0].2.content.first(),
            Some(ContentBlock::Thinking(thinking)) if thinking.thinking == "settled"
        ));
    }

    #[tokio::test]
    async fn identityless_reasoning_delta_does_not_create_orphan_block() {
        let m = mk_model();
        let (mut stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&m);
        let mut state = StreamState::default();

        handle_event(
            &sse_event(
                "response.reasoning_summary_text.delta",
                json!({
                    "type": "response.reasoning_summary_text.delta",
                    "delta": "orphan",
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );
        drop(sender);

        assert!(partial.content.is_empty());
        while let Some(event) = stream.next().await {
            assert!(!matches!(
                event,
                AssistantMessageEvent::ThinkingStart { .. }
                    | AssistantMessageEvent::ThinkingDelta { .. }
            ));
        }
    }

    #[tokio::test]
    async fn function_call_output_item_done_emits_one_tool_call_end_with_matching_partial() {
        let m = mk_model();
        let (mut stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&m);
        let mut state = StreamState::default();

        handle_event(
            &sse_event(
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "calc",
                        "arguments": "",
                    },
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );
        for _ in 0..2 {
            handle_event(
                &sse_event(
                    "response.output_item.done",
                    json!({
                        "type": "response.output_item.done",
                        "output_index": 0,
                        "item": {
                            "type": "function_call",
                            "id": "fc_1",
                            "call_id": "call_1",
                            "name": "calc",
                            "arguments": "{\"x\":1}",
                        },
                    }),
                ),
                &m,
                &mut partial,
                &mut state,
                &mut sender,
            );
        }
        drop(sender);

        let mut ends = Vec::new();
        while let Some(event) = stream.next().await {
            if let AssistantMessageEvent::ToolCallEnd {
                content_index,
                tool_call,
                partial,
            } = event
            {
                ends.push((content_index, tool_call, partial));
            }
        }

        assert_eq!(ends.len(), 1);
        assert_eq!(ends[0].0, 0);
        assert_eq!(ends[0].1.arguments["x"], 1);
        assert!(matches!(
            ends[0].2.content.first(),
            Some(ContentBlock::ToolCall(tool_call)) if tool_call.arguments["x"] == 1
        ));
    }

    #[test]
    fn reasoning_done_routes_by_output_index_not_last_same_type_block() {
        let m = mk_model();
        let (_stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&m);
        let mut state = StreamState::default();

        for (output_index, item_id) in [(0, "rs_1"), (2, "rs_2")] {
            handle_event(
                &sse_event(
                    "response.output_item.added",
                    json!({
                        "type": "response.output_item.added",
                        "output_index": output_index,
                        "item": { "type": "reasoning", "id": item_id, "summary": [] },
                    }),
                ),
                &m,
                &mut partial,
                &mut state,
                &mut sender,
            );
        }
        if let Some(ContentBlock::Thinking(thinking)) = partial.content.get_mut(1) {
            thinking.thinking = "second reasoning".into();
        }

        handle_event(
            &sse_event(
                "response.reasoning_summary_text.done",
                json!({
                    "type": "response.reasoning_summary_text.done",
                    "item_id": "rs_1",
                    "output_index": 0,
                    "summary_index": 0,
                    "text": "first reasoning",
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );

        let thinking: Vec<_> = partial
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Thinking(thinking) => Some(thinking.thinking.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(thinking, vec!["first reasoning", "second reasoning"]);
    }

    #[test]
    fn empty_summary_reasoning_signature_is_replayed() {
        let raw = json!({
            "type": "reasoning",
            "id": "rs_empty",
            "summary": [],
            "encrypted_content": "enc",
        });
        let input = convert_messages(
            &[assistant_message(vec![ContentBlock::Thinking(
                ThinkingContent {
                    thinking: String::new(),
                    thinking_signature: Some(raw.to_string()),
                    redacted: false,
                },
            )])],
            None,
            true,
        );

        assert_eq!(input, vec![raw]);
    }

    #[test]
    fn thinking_dropped_without_compat_flag() {
        let m = mk_model();
        let ctx = Context {
            system_prompt: None,
            messages: vec![assistant_msg_with_thinking()],
            tools: None,
        };
        let body = build_request_body(&m, &ctx, &Default::default(), &resolve_compat(&m)).unwrap();
        let input = body["input"].as_array().unwrap();
        assert!(input.iter().all(|v| v["type"] != "reasoning"));
    }

    #[test]
    fn responses_usage_subtracts_cache_write_tokens() {
        // ds4 reports both cached_tokens (KV prefix hits) and cache_write_tokens
        // (new suffix written into the live KV) under input_tokens_details.
        let mut usage = Usage::default();
        update_usage(
            &mut usage,
            &json!({
                "input_tokens": 100,
                "output_tokens": 10,
                "input_tokens_details": {
                    "cached_tokens": 80,
                    "cache_write_tokens": 20,
                },
            }),
        );
        assert_eq!(usage.input, 0);
        assert_eq!(usage.output, 10);
        assert_eq!(usage.cache_read, 80);
        assert_eq!(usage.cache_write, 20);
        assert_eq!(usage.total_tokens, 110);
    }

    #[test]
    fn responses_usage_subtracts_cached_tokens_from_input_tokens() {
        let mut usage = Usage {
            input: 5,
            cache_read: 2,
            total_tokens: 7,
            ..Default::default()
        };
        update_usage(
            &mut usage,
            &json!({
                "input_tokens": 100,
                "output_tokens": 10,
                "input_tokens_details": { "cached_tokens": 80 },
            }),
        );

        assert_eq!(usage.input, 20);
        assert_eq!(usage.output, 10);
        assert_eq!(usage.cache_read, 80);
        assert_eq!(usage.total_tokens, 110);

        let mut underflow = Usage::default();
        update_usage(
            &mut underflow,
            &json!({
                "input_tokens": 10,
                "input_tokens_details": { "cached_tokens": 20 },
            }),
        );
        assert_eq!(underflow.input, 0);
    }

    #[test]
    fn responses_repeated_usage_snapshot_does_not_accumulate() {
        let mut usage = Usage::default();
        update_usage(
            &mut usage,
            &json!({
                "input_tokens": 100,
                "output_tokens": 10,
                "input_tokens_details": { "cached_tokens": 80 },
            }),
        );
        update_usage(
            &mut usage,
            &json!({
                "input_tokens": 50,
                "output_tokens": 5,
                "input_tokens_details": {
                    "cached_tokens": 20,
                    "cache_write_tokens": 10,
                },
            }),
        );

        assert_eq!(usage.input, 20);
        assert_eq!(usage.output, 5);
        assert_eq!(usage.cache_read, 20);
        assert_eq!(usage.cache_write, 10);
        assert_eq!(usage.total_tokens, 55);
    }

    #[test]
    fn tool_call_serializes_as_function_call() {
        let m = mk_model();
        let mut args = Map::new();
        args.insert("x".into(), json!(1));
        let ctx = Context {
            system_prompt: None,
            messages: vec![Message::Assistant(AssistantMessage {
                role: AssistantRole::Assistant,
                content: vec![ContentBlock::ToolCall(ToolCall {
                    id: "call_123".into(),
                    name: "calc".into(),
                    arguments: args,
                    thought_signature: None,
                })],
                api: Api::known(KnownApi::OpenAIResponses),
                provider: Provider::from("openai"),
                model: "gpt-5".into(),
                response_model: None,
                response_id: None,
                diagnostics: None,
                usage: Usage::default(),
                stop_reason: StopReason::ToolUse,
                error_message: None,
                timestamp: 0,
            })],
            tools: None,
        };
        let body = build_request_body(&m, &ctx, &Default::default(), &resolve_compat(&m)).unwrap();
        let input = body["input"].as_array().unwrap();
        let fc = input
            .iter()
            .find(|v| v["type"] == "function_call")
            .expect("function_call output item");
        assert_eq!(fc["call_id"], "call_123");
        assert_eq!(fc["name"], "calc");
        assert!(fc["arguments"].as_str().unwrap().contains("\"x\":1"));
    }

    #[test]
    fn tool_call_id_preserves_response_item_id_for_replay() {
        let m = mk_model();
        let (_stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&m);
        let mut state = StreamState::default();

        handle_event(
            &sse_event(
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "calc",
                        "arguments": "",
                    },
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );

        let Some(ContentBlock::ToolCall(tool_call)) = partial.content.first() else {
            panic!("expected tool call block");
        };
        assert_eq!(tool_call.id, "call_1|fc_1");

        let input = convert_messages(
            &[assistant_message(vec![ContentBlock::ToolCall(
                tool_call.clone(),
            )])],
            None,
            false,
        );
        assert_eq!(input[0]["type"], "function_call");
        assert_eq!(input[0]["call_id"], "call_1");
        assert_eq!(input[0]["id"], "fc_1");
    }

    // Exercise the real event consumer through the first terminal, including
    // the sender's terminal count. All fields except the one under test agree.
    async fn check_batch(events: Vec<Value>, expected: StopReason) -> AssistantMessage {
        let model = mk_model();
        let (mut stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&model);
        let mut state = StreamState::default();
        for event in events {
            let kind = event["type"].as_str().unwrap().to_owned();
            if !handle_event(
                &sse_event(&kind, event),
                &model,
                &mut partial,
                &mut state,
                &mut sender,
            ) {
                break;
            }
        }
        drop(sender);
        let mut terminal = None;
        while let Some(ev) = stream.next().await {
            let message = match ev {
                AssistantMessageEvent::Error { error, .. } => {
                    assert_eq!(error.stop_reason, StopReason::Error);
                    error
                }
                AssistantMessageEvent::Done { message, .. } => {
                    assert_ne!(message.stop_reason, StopReason::Error);
                    message
                }
                _ => continue,
            };
            assert!(terminal.replace(message).is_none());
        }
        let message = terminal.expect("missing terminal");
        assert_eq!(message.stop_reason, expected);
        message
    }

    fn function(index: usize, call: &str) -> [Value; 2] {
        let mut item = json!({"type":"function_call","name":"counter","id":format!("fc_{index}"),"call_id":call,"arguments":""});
        let start = json!({"type":"response.output_item.added","output_index":index,"item":item});
        item["arguments"] = json!(r#"{"x":"a"}"#);
        [
            start,
            json!({"type":"response.output_item.done","output_index":index,"item":item}),
        ]
    }

    #[tokio::test]
    async fn output_limit_in_function_arguments_preserves_usage_and_discards_the_batch() {
        let [first, closed] = function(0, "a");
        let [second, mut cut] = function(1, "b");
        let prefix = r#"{"x":"part"#;
        let delta = json!({"type":"response.function_call_arguments.delta", "item_id":"fc_1","delta":prefix});
        let args = json!({"type":"response.function_call_arguments.done", "item_id":"fc_1","arguments":prefix});
        cut["item"]["status"] = json!("incomplete");
        cut["item"]["arguments"] = json!(prefix);
        let end = json!({"type":"response.incomplete","response":{
            "status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},
            "output":[closed["item"],cut["item"]],
            "usage":{"input_tokens":118616,"input_tokens_details":{"cached_tokens":118510,"cache_write_tokens":103},"output_tokens":64}
        }});
        let batch = vec![first, closed, second, delta, args, cut, end];
        let message = check_batch(batch.clone(), StopReason::Length).await;
        assert!(message.content.is_empty());
        assert_eq!(message.usage.cache_read, 118510);
        assert_eq!(message.usage.cache_write, 103);
        assert_eq!(message.usage.total_tokens, 118680);

        // Sol may send the argument snapshot without any deltas.
        let mut no_deltas = batch.clone();
        no_deltas.remove(3);
        let message = check_batch(no_deltas, StopReason::Length).await;
        assert!(message.content.is_empty());
        assert_eq!(message.usage.total_tokens, 118680);

        for (i, path, replacement) in [
            (3, "/delta", "other"),
            (4, "/arguments", "{}"),
            (5, "/item/status", "completed"),
            (5, "/item/call_id", "wrong"),
            (6, "/response/output/1/arguments", "{}"),
            (6, "/response/output/1/name", "wrong"),
            (6, "/response/incomplete_details/reason", "content_filter"),
            (6, "/response/status", "completed"),
            (6, "/type", "response.completed"),
        ] {
            let mut wrong = batch.clone();
            *wrong[i].pointer_mut(path).unwrap() = json!(replacement);
            check_batch(wrong, StopReason::Error).await;
        }
        let mut misleading = batch.clone();
        misleading[6] = json!({"type":"response.completed","response":{"status":"completed"}});
        check_batch(misleading, StopReason::Error).await;
        for i in [4, 5] {
            let mut missing = batch.clone();
            missing.remove(i);
            check_batch(missing, StopReason::Error).await;
        }
    }

    #[tokio::test]
    async fn omitted_arguments_done_is_distinct_from_invalid_evidence() {
        let [start, end] = function(0, "a");
        let delta = json!({"type":"response.function_call_arguments.delta","item_id":"fc_0","output_index":0,"delta":r#"{"x":"a"}"#});
        let done = json!({"type":"response.completed","response":{"output":[end["item"]]}});
        check_batch(
            vec![start.clone(), delta.clone(), end.clone(), done.clone()],
            StopReason::ToolUse,
        )
        .await;
        for raw in [
            None,
            Some(Value::Null),
            Some(json!(1)),
            Some(json!({})),
            Some(json!("")),
            Some(json!(r#"{"x":"b"}"#)),
            Some(json!(r#"{"x":"a"}"#)),
        ] {
            let mut args = json!({"type":"response.function_call_arguments.done","item_id":"fc_0","output_index":0});
            if let Some(raw) = raw {
                args["arguments"] = raw;
            }
            let expected = if args["arguments"] == end["item"]["arguments"] {
                StopReason::ToolUse
            } else {
                StopReason::Error
            };
            check_batch(
                vec![
                    start.clone(),
                    delta.clone(),
                    args,
                    end.clone(),
                    done.clone(),
                ],
                expected,
            )
            .await;
        }
        let mut bad = delta;
        bad["delta"] = json!("{");
        check_batch(vec![start, bad, end, done], StopReason::Error).await;
    }

    #[tokio::test]
    async fn tool_batch_checks_identity_snapshot_and_response_completion() {
        let [a, end] = function(0, "a");
        let [b, finish] = function(1, "b");
        let snapshot = json!([end["item"], finish["item"]]);
        let complete = json!({"type":"response.completed","response":{"output":snapshot}});
        check_batch(
            vec![
                a.clone(),
                b.clone(),
                finish.clone(),
                end.clone(),
                complete.clone(),
            ],
            StopReason::ToolUse,
        )
        .await;
        for (key, value) in [("id", "fc_0"), ("call_id", "a")] {
            let mut events = vec![
                a.clone(),
                b.clone(),
                finish.clone(),
                end.clone(),
                complete.clone(),
            ];
            for i in [1, 2] {
                events[i]["item"][key] = json!(value);
            }
            events[4]["response"]["output"][1][key] = json!(value);
            check_batch(events, StopReason::Error).await;
        }
        let mut wrong = end["item"].clone();
        wrong["arguments"] = json!("{}");
        for output in [json!([]), json!([wrong]), snapshot] {
            check_batch(
                vec![
                    a.clone(),
                    end.clone(),
                    json!({"type":"response.completed","response":{"output":output}}),
                ],
                StopReason::Error,
            )
            .await;
        }
        let incomplete = json!({"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[end["item"],{"type":"message","status":"incomplete"}]}});
        check_batch(vec![incomplete.clone()], StopReason::Error).await;
        check_batch(vec![a, end, incomplete], StopReason::Error).await;
        check_batch(
            vec![json!({"type":"response.incomplete","response":{"output":[]}})],
            StopReason::Length,
        )
        .await;
    }

    #[test]
    fn tool_argument_deltas_route_by_item_id() {
        let m = mk_model();
        let (_stream, mut sender) = AssistantMessageEventStream::new();
        let mut partial = empty_partial(&m);
        let mut state = StreamState::default();

        for (output_index, item_id, call_id, name) in [
            (0, "fc_1", "call_1", "first"),
            (1, "fc_2", "call_2", "second"),
        ] {
            handle_event(
                &sse_event(
                    "response.output_item.added",
                    json!({
                        "type": "response.output_item.added",
                        "output_index": output_index,
                        "item": {
                            "type": "function_call",
                            "id": item_id,
                            "call_id": call_id,
                            "name": name,
                            "arguments": "",
                        },
                    }),
                ),
                &m,
                &mut partial,
                &mut state,
                &mut sender,
            );
        }

        handle_event(
            &sse_event(
                "response.function_call_arguments.delta",
                json!({
                    "type": "response.function_call_arguments.delta",
                    "item_id": "fc_1",
                    "delta": "{\"x\":1}",
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );
        handle_event(
            &sse_event(
                "response.function_call_arguments.delta",
                json!({
                    "type": "response.function_call_arguments.delta",
                    "item_id": "fc_2",
                    "delta": "{\"y\":2}",
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );
        handle_event(
            &sse_event(
                "response.function_call_arguments.done",
                json!({
                    "type": "response.function_call_arguments.done",
                    "item_id": "fc_1",
                    "arguments": "{\"x\":1}",
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );
        handle_event(
            &sse_event(
                "response.function_call_arguments.done",
                json!({
                    "type": "response.function_call_arguments.done",
                    "item_id": "fc_2",
                    "arguments": "{\"y\":2}",
                }),
            ),
            &m,
            &mut partial,
            &mut state,
            &mut sender,
        );

        let args: Vec<_> = partial
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::ToolCall(tc) => Some(tc.arguments.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(args[0]["x"], 1);
        assert_eq!(args[1]["y"], 2);
    }

    async fn serve_once(body: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = socket.read(&mut buf).await;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            socket.write_all(response.as_bytes()).await.unwrap();
            socket.flush().await.unwrap();
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn eof_before_terminal_event_emits_error() {
        let body = "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n";
        let url = serve_once(body).await;
        let resp = reqwest::Client::new().get(url).send().await.unwrap();
        let m = mk_model();
        let (mut stream, mut sender) = AssistantMessageEventStream::new();

        consume_responses_sse(resp, &m, &mut sender, None).await;
        drop(sender);

        let mut saw_error = false;
        while let Some(event) = stream.next().await {
            if let AssistantMessageEvent::Error { error, .. } = event {
                saw_error = true;
                assert_eq!(error.stop_reason, StopReason::Error);
                assert!(error.error_message.unwrap().contains("terminal event"));
            }
        }
        assert!(saw_error);
    }
}
