//! End-to-end test of the Anthropic provider's HTTP → SSE → event pipeline against a local
//! mock server. No network or API key required. Validates the event ordering contract:
//!   Start → TextStart → TextDelta* → TextEnd → (ToolCall*) → Done
//!
//! This exercises the same SSE machinery every provider shares, so a regression here would also
//! affect OpenAI Responses / Completions.
#![cfg(feature = "anthropic")]

use ai::{
    Api, AssistantMessageEvent, ContentBlock, Context, ErrorReason, KnownApi, Message, Model,
    ModelCost, Provider, StopReason, StreamOptions, UserContent, UserMessage, UserRole, stream,
};
use futures::StreamExt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

/// Serve one canned HTTP/1.1 response carrying the given SSE body, then exit.
async fn serve_once(body: impl AsRef<[u8]>) -> String {
    let body = body.as_ref().to_vec();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        // Drain the request headers (we don't care about the content).
        let mut buf = [0u8; 4096];
        let _ = socket.read(&mut buf).await;
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        socket.write_all(response.as_bytes()).await.unwrap();
        socket.write_all(&body).await.unwrap();
        socket.flush().await.unwrap();
    });
    format!("http://{addr}")
}

fn anthropic_model(base_url: String) -> Model {
    Model {
        id: "claude-test".into(),
        name: "Claude Test".into(),
        api: Api::known(KnownApi::AnthropicMessages),
        provider: Provider::from("anthropic"),
        base_url,
        reasoning: false,
        thinking_level_map: None,
        input: vec![],
        cost: ModelCost::default(),
        context_window: 200_000,
        max_tokens: 1024,
        headers: None,
        compat: None,
    }
}

fn user_ctx(text: &str) -> Context {
    Context {
        system_prompt: None,
        messages: vec![Message::User(UserMessage {
            role: UserRole::User,
            content: UserContent::Text(text.into()),
            timestamp: 0,
        })],
        tools: None,
    }
}

#[tokio::test]
async fn text_stream_produces_ordered_events() {
    // Canonical Anthropic SSE for a short text response.
    let body = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n\
event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\"}}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\" world\"}}\n\n\
event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n\
event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";

    let base = serve_once(body).await;
    let model = anthropic_model(base);
    let opts = StreamOptions {
        api_key: Some("test-key".into()),
        ..Default::default()
    };

    let mut s = stream(&model, &user_ctx("hi"), Some(&opts));
    let mut kinds = Vec::new();
    let mut text = String::new();
    let mut final_msg = None;
    while let Some(ev) = s.next().await {
        match ev {
            AssistantMessageEvent::Start { .. } => kinds.push("start"),
            AssistantMessageEvent::TextStart { .. } => kinds.push("text_start"),
            AssistantMessageEvent::TextDelta { delta, .. } => {
                kinds.push("text_delta");
                text.push_str(&delta);
            }
            AssistantMessageEvent::TextEnd { .. } => kinds.push("text_end"),
            AssistantMessageEvent::Done { message, .. } => {
                kinds.push("done");
                final_msg = Some(message);
            }
            AssistantMessageEvent::Error { error, .. } => {
                panic!("unexpected error: {:?}", error.error_message);
            }
            _ => {}
        }
    }

    assert_eq!(text, "Hello world");
    assert_eq!(kinds.first(), Some(&"start"));
    assert_eq!(kinds.last(), Some(&"done"));
    // start precedes text_start precedes first text_delta.
    let p_start = kinds.iter().position(|k| *k == "text_start").unwrap();
    let p_delta = kinds.iter().position(|k| *k == "text_delta").unwrap();
    let p_end = kinds.iter().position(|k| *k == "text_end").unwrap();
    assert!(p_start < p_delta && p_delta < p_end);

    let msg = final_msg.expect("final message");
    assert_eq!(msg.usage.input, 10);
    assert_eq!(msg.usage.output, 2);
    assert_eq!(msg.response_id.as_deref(), Some("msg_1"));
}

#[tokio::test]
async fn tool_use_sets_tooluse_stop_reason() {
    let body = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_2\",\"usage\":{\"input_tokens\":5,\"output_tokens\":0}}}\n\n\
event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"get_weather\"}}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"city\\\":\"}}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"sf\\\"}\"}}\n\n\
event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":8}}\n\n\
event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";

    let base = serve_once(body).await;
    let model = anthropic_model(base);
    let opts = StreamOptions {
        api_key: Some("test-key".into()),
        ..Default::default()
    };

    let mut s = stream(&model, &user_ctx("weather?"), Some(&opts));
    let mut saw_tool_start = false;
    let mut tool_end_args = None;
    let mut done_reason = None;
    let mut done_args = None;
    while let Some(ev) = s.next().await {
        match ev {
            AssistantMessageEvent::ToolCallStart { .. } => saw_tool_start = true,
            AssistantMessageEvent::ToolCallEnd { tool_call, .. } => {
                tool_end_args = Some(tool_call.arguments);
            }
            AssistantMessageEvent::Done { reason, message } => {
                done_reason = Some(reason);
                done_args = message.content.iter().find_map(|block| match block {
                    ContentBlock::ToolCall(tc) => Some(tc.arguments.clone()),
                    _ => None,
                });
            }
            AssistantMessageEvent::Error { error, .. } => {
                panic!("unexpected error: {:?}", error.error_message)
            }
            _ => {}
        }
    }
    assert!(saw_tool_start, "expected a ToolCallStart event");
    assert_eq!(
        tool_end_args
            .as_ref()
            .and_then(|args| args.get("city"))
            .and_then(|v| v.as_str()),
        Some("sf")
    );
    assert_eq!(
        done_args
            .as_ref()
            .and_then(|args| args.get("city"))
            .and_then(|v| v.as_str()),
        Some("sf")
    );
    assert_eq!(done_reason, Some(ai::DoneReason::ToolUse));
}

#[tokio::test]
async fn http_error_becomes_error_event() {
    // Server returns a 200 but with an SSE `error` event.
    let body =
        "event: error\ndata: {\"type\":\"error\",\"error\":{\"message\":\"overloaded\"}}\n\n";
    let base = serve_once(body).await;
    let model = anthropic_model(base);
    let opts = StreamOptions {
        api_key: Some("test-key".into()),
        ..Default::default()
    };

    let mut s = stream(&model, &user_ctx("hi"), Some(&opts));
    let mut error_msg = None;
    while let Some(ev) = s.next().await {
        if let AssistantMessageEvent::Error { error, .. } = ev {
            error_msg = error.error_message.clone();
        }
    }
    assert_eq!(error_msg.as_deref(), Some("overloaded"));
}

#[tokio::test]
async fn refusal_stop_reason_becomes_error_event() {
    let body = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_refusal\",\"usage\":{\"input_tokens\":4,\"output_tokens\":0}}}\n\n\
event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\"},\"usage\":{\"output_tokens\":1}}\n\n\
event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";

    let base = serve_once(body).await;
    let model = anthropic_model(base);
    let opts = StreamOptions {
        api_key: Some("test-key".into()),
        ..Default::default()
    };

    let mut s = stream(&model, &user_ctx("nope"), Some(&opts));
    let mut saw_error = false;
    let mut saw_done = false;
    while let Some(ev) = s.next().await {
        match ev {
            AssistantMessageEvent::Error { error, .. } => {
                saw_error = true;
                assert_eq!(error.stop_reason, StopReason::Error);
                assert!(
                    error
                        .error_message
                        .as_deref()
                        .unwrap_or("")
                        .contains("refusal")
                );
            }
            AssistantMessageEvent::Done { .. } => saw_done = true,
            _ => {}
        }
    }

    assert!(saw_error, "refusal should emit an error event");
    assert!(!saw_done, "refusal must not be reported as Done");
}

#[tokio::test]
async fn retries_on_503_then_succeeds() {
    use tokio::net::TcpListener;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let success_body = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_r\",\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n\
event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\"}}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n\
event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n\
event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";

    tokio::spawn(async move {
        // First request: 503 with retry-after: 0
        let (mut s, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 4096];
        let _ = s.read(&mut buf).await;
        let resp = "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        s.write_all(resp.as_bytes()).await.unwrap();
        // Second request: 200 with the canned SSE body.
        let (mut s, _) = listener.accept().await.unwrap();
        let _ = s.read(&mut buf).await;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            success_body.len(),
            success_body
        );
        s.write_all(resp.as_bytes()).await.unwrap();
    });
    let base = format!("http://{addr}");
    let model = anthropic_model(base);
    let opts = StreamOptions {
        api_key: Some("test-key".into()),
        max_retries: Some(2),
        max_retry_delay_ms: Some(5_000),
        ..Default::default()
    };
    let mut s = stream(&model, &user_ctx("retry-me"), Some(&opts));
    let mut text = String::new();
    let mut done = false;
    while let Some(ev) = s.next().await {
        match ev {
            AssistantMessageEvent::TextDelta { delta, .. } => text.push_str(&delta),
            AssistantMessageEvent::Done { .. } => done = true,
            AssistantMessageEvent::Error { error, .. } => {
                panic!("unexpected error: {:?}", error.error_message)
            }
            _ => {}
        }
    }
    assert!(done);
    assert_eq!(text, "ok");
}

#[tokio::test]
async fn abort_cancels_retry_sleep_before_second_request() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let token = CancellationToken::new();
    let aborter = token.clone();

    let server = tokio::spawn(async move {
        let (mut s, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 4096];
        let _ = s.read(&mut buf).await;
        let resp = "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 60\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        s.write_all(resp.as_bytes()).await.unwrap();
        aborter.cancel();
        tokio::time::timeout(std::time::Duration::from_millis(200), listener.accept())
            .await
            .is_ok()
    });

    let base = format!("http://{addr}");
    let model = anthropic_model(base);
    let opts = StreamOptions {
        api_key: Some("test-key".into()),
        max_retries: Some(2),
        max_retry_delay_ms: Some(120_000),
        abort: Some(token),
        ..Default::default()
    };

    let mut s = stream(&model, &user_ctx("retry-me"), Some(&opts));
    let mut aborted = false;
    // Bounded well below the server's Retry-After: if the abort fails to cancel
    // the retry sleep, this times out instead of silently waiting 60s.
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while let Some(ev) = s.next().await {
            if let AssistantMessageEvent::Error { reason, error } = ev {
                aborted = reason == ErrorReason::Aborted
                    && error.stop_reason == StopReason::Aborted
                    && error.error_message.as_deref() == Some("aborted");
            }
        }
    })
    .await
    .expect("abort should cancel the retry sleep promptly");

    assert!(aborted, "expected aborted error event");
    assert!(
        !server.await.unwrap(),
        "aborted retry sleep should not send a second request"
    );
}

#[tokio::test]
async fn abort_cancels_pending_sse_drain() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let token = CancellationToken::new();
    let wrote_prefix = Arc::new(AtomicBool::new(false));
    let server_wrote_prefix = wrote_prefix.clone();

    tokio::spawn(async move {
        let (mut s, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 4096];
        let _ = s.read(&mut buf).await;
        let prefix = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_abort\",\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n";
        let headers =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        s.write_all(headers.as_bytes()).await.unwrap();
        s.write_all(prefix.as_bytes()).await.unwrap();
        s.flush().await.unwrap();
        server_wrote_prefix.store(true, Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_secs(30)).await;
    });

    let base = format!("http://{addr}");
    let model = anthropic_model(base);
    let opts = StreamOptions {
        api_key: Some("test-key".into()),
        abort: Some(token.clone()),
        ..Default::default()
    };

    let mut s = stream(&model, &user_ctx("stream-me"), Some(&opts));
    let mut aborted = false;
    while !wrote_prefix.load(Ordering::SeqCst) {
        tokio::task::yield_now().await;
    }
    token.cancel();
    while let Some(ev) = s.next().await {
        if let AssistantMessageEvent::Error { reason, error } = ev {
            aborted = reason == ErrorReason::Aborted
                && error.stop_reason == StopReason::Aborted
                && error.error_message.as_deref() == Some("aborted");
        }
    }

    assert!(aborted, "expected SSE drain to stop on abort");
}

#[tokio::test]
async fn sonnet_empty_input_delta_is_distinct_from_a_missing_or_partial_object() {
    use serde_json::json;

    let mut ctx = user_ctx("list files");
    ctx.tools = Some(vec![ai::Tool {
        name: "list_dir".into(),
        description: "List the current directory by default".into(),
        parameters: json!({
            "type":"object", "properties":{"path":{"type":"string"}}, "required":[]
        }),
    }]);
    let options = StreamOptions {
        api_key: Some("local".into()),
        ..Default::default()
    };
    let start = r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","name":"list_dir","id":"a","input":{}}}"#;
    let delta = |s: &str| {
        let d = json!({"type":"input_json_delta","partial_json":s});
        format!("data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{d}}}\n\n")
    };
    let empty = delta("");
    let end = "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
        data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}\n\n\
        data: {\"type\":\"message_stop\"}\n\n";
    let wire = format!("{start}\n\n{empty}{end}");
    let mut required = ctx.clone();
    required.tools.as_mut().unwrap()[0].parameters["required"] = json!(["path"]);
    for (context, body, valid) in [
        (&ctx, wire.clone(), true),
        (&required, wire.clone(), false),
        (&ctx, wire.replace("list_dir", "unknown"), false),
        (&ctx, wire.replace(",\"input\":{}", ""), false),
        (&ctx, wire.replace(&empty, ""), false),
        (&ctx, wire.replace(&empty, &delta(" ")), false),
        (
            &ctx,
            format!("{start}\n\n{empty}{}{end}", delta("{")),
            false,
        ),
        (
            &ctx,
            wire.replace("stop_reason\":\"tool_use", "stop_reason\":\"max_tokens"),
            false,
        ),
    ] {
        let model = anthropic_model(serve_once(&body).await);
        let message = stream(&model, context, Some(&options))
            .result()
            .await
            .unwrap();
        if valid {
            assert_eq!(message.stop_reason, StopReason::ToolUse);
            assert!(
                matches!(&message.content[..], [ContentBlock::ToolCall(t)] if t.arguments.is_empty())
            );
        } else {
            assert_eq!(message.stop_reason, StopReason::Error, "{body}");
        }
    }
}

#[tokio::test]
async fn tool_batches_require_complete_objects_and_an_unambiguous_terminal() {
    use serde_json::json;

    let start = "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"a\",\"name\":\"counter\",\"input\":{}}}\n\n";
    let delta = |s: &str| {
        format!(
            "data: {}\n\n",
            json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":s}})
        )
    };
    let close = "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n";
    let reason = |s: &str| {
        format!(
            "data: {}\n\n",
            json!({"type":"message_delta","delta":{"stop_reason":s}})
        )
    };
    let stop = "data: {\"type\":\"message_stop\"}\n\n";
    let valid = format!("{start}{}{close}", delta("{}"));
    let second = valid.replace("\"index\":0", "\"index\":1");
    let oversized = valid.replace("\"index\":0", "\"index\":18446744073709551615");
    let missing_index = valid.replace("\"index\":0,", "");
    let end = reason("tool_use");
    let header = "data: {\"type\":\"message_start\",\"message\":{\"id\":\"A\"}}\n\n";
    let next = header.replace("\"A\"", "\"B\"");
    let usage =
        "data: {\"type\":\"message_delta\",\"delta\":{},\"usage\":{\"output_tokens\":7}}\n\n";
    let ping = "data: {\"type\":\"ping\"}\n\n";
    let text = "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\"}}\n\n";
    let unknown = text.replace("\"text\"", "\"future_block\"");
    let prefix = delta(r#"{"x":"a"#);
    let suffix = delta("c\"}");
    let cut = format!("{start}{prefix}");
    let limit = reason("max_tokens");
    let later_cut = cut
        .replace("\"index\":0", "\"index\":1")
        .replace("\"id\":\"a\"", "\"id\":\"b\"");
    let broken = format!("{start}{prefix}data: !\n\n{suffix}{close}{end}{stop}");
    let mut bytes = broken.as_bytes().to_vec();
    bytes[broken.find('!').unwrap()] = 0xff;
    let opts = StreamOptions {
        api_key: Some("test-key".into()),
        ..Default::default()
    };
    let ctx = user_ctx("test");
    for (wire, expected) in [
        (format!("{valid}{end}{stop}"), StopReason::ToolUse),
        (format!("{cut}{limit}{usage}{stop}"), StopReason::Length),
        (
            format!("{valid}{later_cut}{limit}{usage}{stop}"),
            StopReason::Length,
        ),
        (format!("{cut}{limit}"), StopReason::Error),
        (format!("{cut}{limit}{close}{stop}"), StopReason::Error),
        (format!("{cut}{limit}{end}{stop}"), StopReason::Error),
        (format!("{cut}{close}{limit}{stop}"), StopReason::Error),
        (
            format!("{start}{prefix}data:\n\n{suffix}{close}{end}{stop}"),
            StopReason::Error,
        ),
        (
            format!("{start}{prefix}data\n\n{suffix}{close}{end}{stop}"),
            StopReason::Error,
        ),
        (
            format!("{valid}{end}{}", stop.trim_end()),
            StopReason::Error,
        ),
        (
            format!("{valid}{end}{}\n", stop.trim_end()),
            StopReason::Error,
        ),
        (format!("{second}{end}{stop}"), StopReason::Error),
        (
            format!("{unknown}{close}{second}{end}{stop}"),
            StopReason::Error,
        ),
        (
            format!("{text}{close}{second}{end}{stop}"),
            StopReason::ToolUse,
        ),
        (
            format!("{header}{start}{prefix}{next}{suffix}{close}{end}{stop}"),
            StopReason::Error,
        ),
        (
            format!("{start}{header}{}{close}{end}{stop}", delta("{}")),
            StopReason::Error,
        ),
        (
            format!("{start}{}{end}{close}{stop}", delta("{}")),
            StopReason::Error,
        ),
        (format!("{end}{valid}{stop}"), StopReason::Error),
        (format!("{end}{header}{stop}"), StopReason::Error),
        (
            format!("{ping}{header}{valid}{end}{usage}{ping}{stop}"),
            StopReason::ToolUse,
        ),
        (format!("{second}{valid}{end}{stop}"), StopReason::ToolUse),
        (format!("{oversized}{end}{stop}"), StopReason::Error),
        (format!("{missing_index}{end}{stop}"), StopReason::Error),
        (
            format!("event: ping\n{valid}{end}{stop}"),
            StopReason::Error,
        ),
        (
            format!("{start}{prefix}{suffix}{close}{end}{stop}"),
            StopReason::ToolUse,
        ),
        (
            format!("{}{stop}", reason("max_tokens")),
            StopReason::Length,
        ),
        (format!("{start}{close}{end}{stop}"), StopReason::Error),
        (
            format!("{start}{prefix}{close}{end}{stop}"),
            StopReason::Error,
        ),
        (
            format!("{start}{}{close}{end}{stop}", delta("[]")),
            StopReason::Error,
        ),
        (
            format!("{start}{}{end}{stop}", delta("{}")),
            StopReason::Error,
        ),
        (format!("{start}{valid}{end}{stop}"), StopReason::Error),
        (format!("{valid}{close}{end}{stop}"), StopReason::Error),
        (
            format!("{valid}{}{end}{stop}", delta(" ")),
            StopReason::Error,
        ),
        (format!("{valid}{end}"), StopReason::Error),
        (format!("{valid}{stop}"), StopReason::Error),
        (
            format!("{valid}{}{stop}", reason("max_tokens")),
            StopReason::Error,
        ),
        (
            format!("{valid}{}{stop}", reason("end_turn")),
            StopReason::Error,
        ),
        (
            format!("{valid}{}{stop}", reason("future")),
            StopReason::Error,
        ),
        (
            format!("{valid}{}{end}{stop}", reason("max_tokens")),
            StopReason::Error,
        ),
        (
            format!("{}{stop}", reason("schema_enforcement_failed")),
            StopReason::Error,
        ),
        (broken, StopReason::Error),
    ]
    .into_iter()
    .map(|(s, r)| (s.into_bytes(), r))
    .chain([(bytes, StopReason::Error)])
    {
        let model = anthropic_model(serve_once(&wire).await);
        let mut s = stream(&model, &ctx, Some(&opts));
        let mut terminals = Vec::new();
        while let Some(event) = s.next().await {
            match event {
                AssistantMessageEvent::Done { message, .. } => {
                    assert_ne!(expected, StopReason::Error);
                    if expected == StopReason::Length {
                        assert!(message.content.is_empty(), "no partial batch may run");
                    }
                    if wire.starts_with(second.as_bytes()) {
                        assert_eq!(message.content.len(), 2);
                        assert!(
                            message
                                .content
                                .iter()
                                .all(|b| matches!(b, ContentBlock::ToolCall(_)))
                        );
                    }
                    terminals.push(message.stop_reason);
                }
                AssistantMessageEvent::Error { error, .. } => {
                    assert_eq!(expected, StopReason::Error);
                    terminals.push(error.stop_reason);
                }
                _ => {}
            }
        }
        assert_eq!(terminals, [expected], "{}", String::from_utf8_lossy(&wire));
        let model = anthropic_model(serve_once(&wire).await);
        assert_eq!(
            stream(&model, &ctx, Some(&opts))
                .result()
                .await
                .unwrap()
                .stop_reason,
            expected
        );
    }
}

#[tokio::test]
async fn a_tool_batch_requires_each_non_tool_block_to_close_exactly_once() {
    use serde_json::json;
    let frame = |v: serde_json::Value| format!("data: {v}\n\n");
    let close = |i| frame(json!({"type":"content_block_stop","index":i}));
    let tool = frame(json!({"type":"content_block_start","index":1,
        "content_block":{"type":"tool_use","name":"counter","id":"b","input":{}}}))
        + &frame(json!({"type":"content_block_delta","index":1,
            "delta":{"type":"input_json_delta","partial_json":"{}"}}))
        + &close(1);
    let end = frame(json!({"type":"message_delta","delta":{"stop_reason":"tool_use"}}))
        + &frame(json!({"type":"message_stop"}));
    let opts = StreamOptions {
        api_key: Some("local".into()),
        ..Default::default()
    };
    let ctx = user_ctx("test");
    let stop = close(0);
    for kind in ["text", "thinking"] {
        let start = frame(json!({"type":"content_block_start","index":0,
            "content_block":{"type":kind,(kind):""}}));
        let delta = |s| {
            frame(json!({"type":"content_block_delta","index":0,
            "delta":{"type":format!("{kind}_delta"),(kind):s}}))
        };
        let (a, b, empty) = (delta("a"), delta("b"), delta(""));
        for (body, expected) in [
            (format!("{start}{a}{tool}"), None),
            (format!("{start}{a}{stop}{stop}{tool}"), None),
            (format!("{tool}{start}{a}{stop}{b}"), None),
            (format!("{start}{stop}{empty}{stop}{tool}"), None),
            (format!("{tool}{start}{stop}"), Some("")),
            (format!("{start}{empty}{stop}{tool}"), Some("")),
            (format!("{start}{a}{tool}{b}{stop}"), Some("ab")),
        ] {
            let model = anthropic_model(serve_once(format!("{body}{end}")).await);
            let mut events = stream(&model, &ctx, Some(&opts));
            let mut terminals = 0;
            while let Some(event) = events.next().await {
                match event {
                    AssistantMessageEvent::Done { message, .. } => {
                        let text = expected.expect("invalid batch reached Done");
                        assert_eq!(message.stop_reason, StopReason::ToolUse);
                        assert_eq!(json!(message.content[0]), json!({"type":kind,(kind):text}));
                        assert!(matches!(message.content[1], ContentBlock::ToolCall(_)));
                    }
                    AssistantMessageEvent::Error { .. } => assert!(expected.is_none(), "{body}"),
                    _ => continue,
                }
                terminals += 1;
            }
            assert_eq!(terminals, 1, "{body}");
        }
    }
}
