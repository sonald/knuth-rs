//! OpenAI Chat Completions provider. Partial 1:1 port of
//! `packages/ai/src/providers/openai-completions.ts` (~1.1k lines). This is the catch-all wire
//! protocol — most OpenAI-compatible vendors (groq, cerebras, deepseek, together, openrouter,
//! fireworks, ...) ride on it.
//!
//! Implemented:
//! - Provider trait + registration
//! - `OpenAICompletionsOptions` (tool_choice, reasoning_effort)
//! - HTTP request shape (POST /v1/chat/completions, streaming, `[DONE]` sentinel)
//! - Streaming chunk handling: content deltas, reasoning_content/reasoning/reasoning_text,
//!   index-keyed tool_calls (parallel tool streaming), finish_reason mapping
//! - usage via `stream_options.include_usage`
//! - message conversion (system/user/assistant/tool roles, image_url parts)
//! - reasoning_effort knob
//!
//! TODO:
//! - cacheControlFormat: "anthropic" markers + thinkingFormat negotiation (deepseek/qwen/zai)
//! - baseUrl auto-detection of compat flags (store/developer-role/max_tokens field)
//! - GitHub Copilot dynamic headers
//! - tool-result `name` field for providers that require it
//! - requiresAssistantAfterToolResult message massaging

use std::collections::BTreeMap;

use async_trait::async_trait;
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::api_registry::ApiProvider;
use crate::models::calculate_usage_cost;
use crate::types::*;
use crate::utils::abort::{self as abort_utils, AbortErrorOrReqwest, AbortableNext};
use crate::utils::event_stream::{AssistantMessageEventSender, AssistantMessageEventStream};
use crate::utils::sse::SseStream;

const OPENAI_BASE_URL: &str = "https://api.openai.com";

#[derive(Clone, Debug, Default, Serialize)]
pub struct OpenAICompletionsOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
}

#[derive(Default)]
pub struct OpenAICompletionsProvider {}

#[async_trait]
impl ApiProvider for OpenAICompletionsProvider {
    fn api(&self) -> &str {
        KnownApi::OpenAICompletions.as_str()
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
        let translated = options
            .map(|o| {
                let mut base = o.base.clone();
                if let Some(level) = o.reasoning {
                    base.provider_extras.insert(
                        "reasoning_effort".to_string(),
                        json!(reasoning_effort(level)),
                    );
                }
                base
            })
            .unwrap_or_default();
        self.stream(model, context, Some(&translated))
    }
}

fn reasoning_effort(level: ThinkingLevel) -> &'static str {
    match level {
        ThinkingLevel::Minimal => "minimal",
        ThinkingLevel::Low => "low",
        ThinkingLevel::Medium => "medium",
        ThinkingLevel::High | ThinkingLevel::Xhigh | ThinkingLevel::Max => "high",
    }
}

// ────────────────────────────────────────────────────────────────────────────────────────────
// Streaming accumulator
// ────────────────────────────────────────────────────────────────────────────────────────────

/// Per-tool-call accumulator. Completions streams tool calls keyed by `index`; we map each index
/// to its content-block position so we can emit `ToolCall*` events in order.
#[derive(Default)]
struct ToolAccum {
    content_index: usize,
    id: String,
    name: String,
    args: String,
}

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

    let body = build_request_body(&model, &context, &options);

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
    let url = crate::utils::openai_compat_url::build_chat_completions_url(&base);
    let mut req = client
        .post(&url)
        .bearer_auth(api_key)
        .header("content-type", "application/json")
        .header("accept", "text/event-stream");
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

    let mut partial = empty_partial(&model);
    sender.push(AssistantMessageEvent::Start {
        partial: partial.clone(),
    });

    // Streaming accumulation state.
    let mut text_index: Option<usize> = None;
    let mut thinking_index: Option<usize> = None;
    let mut tools: BTreeMap<u64, ToolAccum> = BTreeMap::new();
    let mut finish_reason: Option<String> = None;
    let mut saw_done = false;

    let mut sse = SseStream::new(resp.bytes_stream());
    loop {
        if sender.is_closed() {
            return;
        }
        let item = match abort_utils::next_or_abort(&mut sse, options.abort.as_ref()).await {
            AbortableNext::Item(item) => item,
            AbortableNext::Eof => break,
            AbortableNext::Aborted => {
                abort_utils::push_aborted(&mut sender, &model);
                return;
            }
        };
        let ev = match item {
            Ok(ev) => ev,
            Err(e) => {
                push_error(&mut sender, &model, format!("sse: {e}"));
                return;
            }
        };
        if ev.data.trim() == "[DONE]" {
            saw_done = true;
            break;
        }
        let Ok(chunk): Result<Value, _> = serde_json::from_str(&ev.data) else {
            continue;
        };

        if partial.response_id.is_none() {
            if let Some(id) = chunk.get("id").and_then(|v| v.as_str()) {
                partial.response_id = Some(id.to_string());
            }
        }
        if let Some(m) = chunk.get("model").and_then(|v| v.as_str()) {
            if !m.is_empty() && m != model.id && partial.response_model.is_none() {
                partial.response_model = Some(m.to_string());
            }
        }
        if let Some(u) = chunk.get("usage").filter(|v| !v.is_null()) {
            update_usage(&mut partial.usage, u);
        }

        let Some(choice) = chunk
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|c| c.first())
        else {
            continue;
        };
        if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
            finish_reason = Some(fr.to_string());
        }
        let Some(delta) = choice.get("delta") else {
            continue;
        };

        // Text content.
        if let Some(content) = delta.get("content").and_then(|v| v.as_str()) {
            if !content.is_empty() {
                let idx = *text_index.get_or_insert_with(|| {
                    let i = partial.content.len();
                    partial.content.push(ContentBlock::text(""));
                    i
                });
                let is_first = matches!(
                    partial.content.get(idx),
                    Some(ContentBlock::Text(tc)) if tc.text.is_empty()
                );
                if is_first {
                    sender.push(AssistantMessageEvent::TextStart {
                        content_index: idx,
                        partial: partial.clone(),
                    });
                }
                if let Some(ContentBlock::Text(tc)) = partial.content.get_mut(idx) {
                    tc.text.push_str(content);
                }
                sender.push(AssistantMessageEvent::TextDelta {
                    content_index: idx,
                    delta: content.to_string(),
                    partial: partial.clone(),
                });
            }
        }

        // Reasoning content (vendors differ on field name).
        for field in ["reasoning_content", "reasoning", "reasoning_text"] {
            if let Some(r) = delta.get(field).and_then(|v| v.as_str()) {
                if !r.is_empty() {
                    let idx = *thinking_index.get_or_insert_with(|| {
                        let i = partial.content.len();
                        partial
                            .content
                            .push(ContentBlock::Thinking(ThinkingContent::default()));
                        i
                    });
                    let is_first = matches!(
                        partial.content.get(idx),
                        Some(ContentBlock::Thinking(tc)) if tc.thinking.is_empty()
                    );
                    if is_first {
                        sender.push(AssistantMessageEvent::ThinkingStart {
                            content_index: idx,
                            partial: partial.clone(),
                        });
                    }
                    if let Some(ContentBlock::Thinking(tc)) = partial.content.get_mut(idx) {
                        tc.thinking.push_str(r);
                    }
                    sender.push(AssistantMessageEvent::ThinkingDelta {
                        content_index: idx,
                        delta: r.to_string(),
                        partial: partial.clone(),
                    });
                    break;
                }
            }
        }

        // Tool calls (index-keyed; can stream in parallel).
        if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in tcs {
                let index = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0);
                let entry = tools.entry(index).or_insert_with(|| {
                    let content_index = partial.content.len();
                    partial.content.push(ContentBlock::ToolCall(ToolCall {
                        id: String::new(),
                        name: String::new(),
                        arguments: Map::new(),
                        thought_signature: None,
                    }));
                    ToolAccum {
                        content_index,
                        ..Default::default()
                    }
                });
                let is_new = entry.id.is_empty() && entry.name.is_empty() && entry.args.is_empty();
                if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                    if !id.is_empty() {
                        entry.id = id.to_string();
                    }
                }
                if let Some(name) = tc.pointer("/function/name").and_then(|v| v.as_str()) {
                    if !name.is_empty() {
                        entry.name = name.to_string();
                    }
                }
                if is_new {
                    if let Some(ContentBlock::ToolCall(b)) =
                        partial.content.get_mut(entry.content_index)
                    {
                        b.id = entry.id.clone();
                        b.name = entry.name.clone();
                    }
                    sender.push(AssistantMessageEvent::ToolCallStart {
                        content_index: entry.content_index,
                        partial: partial.clone(),
                    });
                }
                if let Some(args) = tc.pointer("/function/arguments").and_then(|v| v.as_str()) {
                    if !args.is_empty() {
                        entry.args.push_str(args);
                        sender.push(AssistantMessageEvent::ToolCallDelta {
                            content_index: entry.content_index,
                            delta: args.to_string(),
                            partial: partial.clone(),
                        });
                    }
                }
            }
        }
    }

    // Finalize text/thinking.
    if let Some(idx) = text_index {
        if let Some(ContentBlock::Text(tc)) = partial.content.get(idx).cloned() {
            sender.push(AssistantMessageEvent::TextEnd {
                content_index: idx,
                content: tc.text,
                partial: partial.clone(),
            });
        }
    }
    if let Some(idx) = thinking_index {
        if let Some(ContentBlock::Thinking(tc)) = partial.content.get(idx).cloned() {
            sender.push(AssistantMessageEvent::ThinkingEnd {
                content_index: idx,
                content: tc.thinking,
                partial: partial.clone(),
            });
        }
    }
    // Finalize tool calls — parse accumulated args.
    for accum in tools.values() {
        if let Ok(Value::Object(map)) = crate::utils::json_parse::parse_partial_json(&accum.args) {
            if let Some(ContentBlock::ToolCall(b)) = partial.content.get_mut(accum.content_index) {
                b.arguments = map;
            }
        }
        if let Some(ContentBlock::ToolCall(b)) = partial.content.get(accum.content_index).cloned() {
            sender.push(AssistantMessageEvent::ToolCallEnd {
                content_index: accum.content_index,
                tool_call: b,
                partial: partial.clone(),
            });
        }
    }

    calculate_usage_cost(&model, &mut partial.usage);

    if !saw_done && finish_reason.is_none() {
        partial.stop_reason = StopReason::Error;
        partial.error_message =
            Some("openai-completions stream ended before terminal event".into());
        sender.push(AssistantMessageEvent::Error {
            reason: ErrorReason::Error,
            error: partial,
        });
        return;
    }

    let stop = finish_reason
        .as_deref()
        .map(map_stop_reason)
        .unwrap_or(StopReason::Stop);
    partial.stop_reason = stop;
    match stop {
        StopReason::Error => {
            partial.error_message = Some(format!(
                "Provider finish_reason: {}",
                finish_reason.unwrap_or_default()
            ));
            sender.push(AssistantMessageEvent::Error {
                reason: ErrorReason::Error,
                error: partial,
            });
        }
        other => {
            let reason = match other {
                StopReason::ToolUse => DoneReason::ToolUse,
                StopReason::Length => DoneReason::Length,
                _ => DoneReason::Stop,
            };
            sender.push(AssistantMessageEvent::Done {
                reason,
                message: partial,
            });
        }
    }
}

fn map_stop_reason(reason: &str) -> StopReason {
    match reason {
        "stop" => StopReason::Stop,
        "length" => StopReason::Length,
        "tool_calls" | "function_call" => StopReason::ToolUse,
        "content_filter" | "network_error" => StopReason::Error,
        _ => StopReason::Stop,
    }
}

fn update_usage(usage: &mut Usage, val: &Value) {
    if let Some(n) = val
        .pointer("/prompt_tokens_details/cached_tokens")
        .and_then(|v| v.as_u64())
    {
        usage.cache_read = n;
    }
    if let Some(n) = val.get("prompt_tokens").and_then(|v| v.as_u64()) {
        usage.input = n.saturating_sub(usage.cache_read);
    }
    if let Some(n) = val.get("completion_tokens").and_then(|v| v.as_u64()) {
        usage.output = n;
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

fn build_request_body(model: &Model, context: &Context, options: &StreamOptions) -> Value {
    let mut messages = Vec::new();
    if let Some(sys) = &context.system_prompt {
        messages.push(json!({ "role": "system", "content": sys }));
    }
    messages.extend(convert_messages(&context.messages));

    let mut body = json!({
        "model": model.id,
        "messages": messages,
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if let Some(max) = options.max_tokens {
        if uses_max_tokens_field(model) {
            body["max_tokens"] = json!(max);
        } else {
            body["max_completion_tokens"] = json!(max);
        }
    }
    if let Some(t) = options.temperature {
        body["temperature"] = json!(t);
    }
    if let Some(tools) = &context.tools {
        if !tools.is_empty() {
            body["tools"] = json!(serialize_tools(tools));
        }
    }
    if let Some(effort) = options.provider_extras.get("reasoning_effort") {
        body["reasoning_effort"] = effort.clone();
    }
    body
}

fn uses_max_tokens_field(model: &Model) -> bool {
    match model
        .compat
        .as_ref()
        .and_then(|compat| compat.get("maxTokensField"))
        .and_then(|field| field.as_str())
    {
        Some("max_tokens") => true,
        Some("max_completion_tokens") => false,
        _ => !model.reasoning && !model.id.starts_with('o'),
    }
}

fn serialize_tools(tools: &[Tool]) -> Vec<Value> {
    tools
        .iter()
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            })
        })
        .collect()
}

fn convert_messages(msgs: &[Message]) -> Vec<Value> {
    let mut out = Vec::with_capacity(msgs.len());
    for m in msgs {
        match m {
            Message::User(u) => out.push(json!({
                "role": "user",
                "content": user_content_to_value(&u.content),
            })),
            Message::Assistant(a) => {
                let mut text = String::new();
                let mut tool_calls = Vec::new();
                for b in &a.content {
                    match b {
                        ContentBlock::Text(t) => {
                            if !text.is_empty() {
                                text.push('\n');
                            }
                            text.push_str(&t.text);
                        }
                        ContentBlock::ToolCall(tc) => tool_calls.push(json!({
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": serde_json::to_string(&tc.arguments).unwrap_or_default(),
                            },
                        })),
                        _ => {}
                    }
                }
                let mut msg = json!({ "role": "assistant" });
                msg["content"] = if text.is_empty() {
                    Value::Null
                } else {
                    json!(text)
                };
                if !tool_calls.is_empty() {
                    msg["tool_calls"] = json!(tool_calls);
                }
                out.push(msg);
            }
            Message::ToolResult(tr) => {
                let text: String = tr
                    .content
                    .iter()
                    .filter_map(|b| match b {
                        UserContentBlock::Text(t) => Some(t.text.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                out.push(json!({
                    "role": "tool",
                    "tool_call_id": tr.tool_call_id,
                    "content": text,
                }));
            }
        }
    }
    out
}

fn user_content_to_value(content: &UserContent) -> Value {
    match content {
        UserContent::Text(s) => json!(s),
        UserContent::Blocks(blocks) => {
            // If there are no images, collapse to a plain string.
            let has_image = blocks
                .iter()
                .any(|b| matches!(b, UserContentBlock::Image(_)));
            if !has_image {
                let text: String = blocks
                    .iter()
                    .filter_map(|b| match b {
                        UserContentBlock::Text(t) => Some(t.text.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                return json!(text);
            }
            let arr: Vec<Value> = blocks
                .iter()
                .map(|b| match b {
                    UserContentBlock::Text(t) => json!({ "type": "text", "text": t.text }),
                    UserContentBlock::Image(i) => json!({
                        "type": "image_url",
                        "image_url": { "url": format!("data:{};base64,{}", i.mime_type, i.data) },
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
            id: "gpt-4o".into(),
            name: "GPT-4o".into(),
            api: Api::known(KnownApi::OpenAICompletions),
            provider: Provider::from("openai"),
            base_url: "https://api.openai.com".into(),
            reasoning: false,
            thinking_level_map: None,
            input: vec![],
            cost: ModelCost::default(),
            context_window: 128_000,
            max_tokens: 16_384,
            headers: None,
            compat: None,
        }
    }

    #[test]
    fn reasoning_models_use_max_completion_tokens() {
        let mut m = mk_model();
        m.id = "o3-mini".into();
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
        let opts = StreamOptions {
            max_tokens: Some(123),
            ..Default::default()
        };
        let body = build_request_body(&m, &ctx, &opts);

        assert_eq!(body["max_completion_tokens"], 123);
        assert!(body.get("max_tokens").is_none());
    }

    #[test]
    fn o_series_models_use_max_completion_tokens() {
        let mut m = mk_model();
        m.id = "o3-mini".into();
        m.reasoning = false;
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
            max_tokens: Some(123),
            ..Default::default()
        };
        let body = build_request_body(&m, &ctx, &opts);

        assert_eq!(body["max_completion_tokens"], 123);
        assert!(body.get("max_tokens").is_none());
    }

    #[test]
    fn compat_can_force_legacy_max_tokens_field() {
        let mut m = mk_model();
        m.reasoning = true;
        m.compat = Some(json!({ "maxTokensField": "max_tokens" }));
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
            max_tokens: Some(123),
            ..Default::default()
        };
        let body = build_request_body(&m, &ctx, &opts);

        assert_eq!(body["max_tokens"], 123);
        assert!(body.get("max_completion_tokens").is_none());
    }

    #[test]
    fn body_has_messages_and_stream_options() {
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
        let body = build_request_body(&m, &ctx, &Default::default());
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][1]["role"], "user");
        assert_eq!(body["stream_options"]["include_usage"], true);
    }

    #[test]
    fn assistant_tool_calls_serialize() {
        let m = mk_model();
        let mut args = Map::new();
        args.insert("q".into(), json!("x"));
        let ctx = Context {
            system_prompt: None,
            messages: vec![
                Message::Assistant(AssistantMessage {
                    role: AssistantRole::Assistant,
                    content: vec![ContentBlock::ToolCall(ToolCall {
                        id: "call_1".into(),
                        name: "search".into(),
                        arguments: args,
                        thought_signature: None,
                    })],
                    api: Api::known(KnownApi::OpenAICompletions),
                    provider: Provider::from("openai"),
                    model: "gpt-4o".into(),
                    response_model: None,
                    response_id: None,
                    diagnostics: None,
                    usage: Usage::default(),
                    stop_reason: StopReason::ToolUse,
                    error_message: None,
                    timestamp: 0,
                }),
                Message::ToolResult(ToolResultMessage {
                    role: ToolResultRole::ToolResult,
                    tool_call_id: "call_1".into(),
                    tool_name: "search".into(),
                    content: vec![UserContentBlock::text("result")],
                    details: None,
                    is_error: false,
                    timestamp: 0,
                }),
            ],
            tools: None,
        };
        let body = build_request_body(&m, &ctx, &Default::default());
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "assistant");
        assert_eq!(msgs[0]["tool_calls"][0]["id"], "call_1");
        assert_eq!(msgs[0]["tool_calls"][0]["function"]["name"], "search");
        assert_eq!(msgs[1]["role"], "tool");
        assert_eq!(msgs[1]["tool_call_id"], "call_1");
        assert_eq!(msgs[1]["content"], "result");
    }

    #[test]
    fn finish_reason_mapping() {
        assert_eq!(map_stop_reason("stop"), StopReason::Stop);
        assert_eq!(map_stop_reason("length"), StopReason::Length);
        assert_eq!(map_stop_reason("tool_calls"), StopReason::ToolUse);
        assert_eq!(map_stop_reason("content_filter"), StopReason::Error);
    }

    #[test]
    fn usage_subtracts_cached_tokens_from_openai_prompt_tokens() {
        let mut usage = Usage::default();
        update_usage(
            &mut usage,
            &json!({
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "prompt_tokens_details": { "cached_tokens": 80 },
            }),
        );

        assert_eq!(usage.input, 20);
        assert_eq!(usage.output, 10);
        assert_eq!(usage.cache_read, 80);
        assert_eq!(usage.total_tokens, 110);

        update_usage(
            &mut usage,
            &json!({
                "prompt_tokens": 10,
                "prompt_tokens_details": { "cached_tokens": 20 },
            }),
        );
        assert_eq!(usage.input, 0);
    }

    #[test]
    fn image_user_content_uses_image_url() {
        let v = user_content_to_value(&UserContent::Blocks(vec![
            UserContentBlock::text("look"),
            UserContentBlock::Image(ImageContent {
                data: "abc".into(),
                mime_type: "image/png".into(),
            }),
        ]));
        let arr = v.as_array().unwrap();
        assert_eq!(arr[0]["type"], "text");
        assert_eq!(arr[1]["type"], "image_url");
        assert!(
            arr[1]["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,")
        );
    }
}
