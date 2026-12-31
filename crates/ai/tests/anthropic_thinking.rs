#![cfg(feature = "anthropic")]
mod support;

use ai::{
    AssistantMessageEvent, Context, Provider, SimpleStreamOptions, StreamOptions, ThinkingLevel,
    get_model, stream, stream_simple,
};
use futures::StreamExt;
use serde_json::{Value, json};
use std::time::Duration;

const SSE: &[u8] = br#"event: message_start
data: {"type":"message_start","message":{"id":"msg_1","usage":{}}}

event: message_stop
data: {"type":"message_stop"}

"#;
const NEW_MODELS: &[&str] = &[
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-sonnet-5-6",
    "claude-haiku-5-5",
];

fn options(extras: Value) -> StreamOptions {
    StreamOptions {
        api_key: Some("local-test-key".into()),
        temperature: Some(0.7),
        provider_extras: serde_json::from_value(extras).unwrap(),
        ..Default::default()
    }
}

async fn capture(
    id: &str,
    base: StreamOptions,
    reasoning: Option<ThinkingLevel>,
    simple: bool,
) -> Value {
    let (url, captured) = support::serve_capture_once(SSE, "text/event-stream").await;
    let mut model = get_model(&Provider::from("anthropic"), id).unwrap();
    model.base_url = url;
    let context = Context {
        system_prompt: None,
        messages: vec![],
        tools: None,
    };
    let simple_options = SimpleStreamOptions {
        base: base.clone(),
        reasoning,
        ..Default::default()
    };
    let mut events = if simple {
        stream_simple(&model, &context, Some(&simple_options))
    } else {
        stream(&model, &context, Some(&base))
    };
    let mut done = false;
    while let Some(event) = tokio::time::timeout(Duration::from_secs(5), events.next())
        .await
        .unwrap()
    {
        match event {
            AssistantMessageEvent::Error { error, .. } => {
                panic!("{}: {:?}", id, error.error_message)
            }
            AssistantMessageEvent::Done { .. } => done = true,
            _ => {}
        }
    }
    assert!(done);
    let request = captured.await.unwrap().request;
    serde_json::from_str(request.split_once("\r\n\r\n").unwrap().1).unwrap()
}

async fn rejected(id: &str, extras: Value, reasoning: Option<ThinkingLevel>) {
    rejected_options(id, options(extras), reasoning).await;
}

async fn rejected_options(id: &str, base: StreamOptions, reasoning: Option<ThinkingLevel>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut model = get_model(&Provider::from("anthropic"), id).unwrap();
    model.base_url = format!("http://{}", listener.local_addr().unwrap());
    let context = Context {
        system_prompt: None,
        messages: vec![],
        tools: None,
    };
    let options = SimpleStreamOptions {
        base,
        reasoning,
        ..Default::default()
    };
    let mut events = stream_simple(&model, &context, Some(&options));
    tokio::select! {
        _ = listener.accept() => panic!("invalid options sent a request"),
        result = tokio::time::timeout(Duration::from_secs(5), events.next()) => {
            match result.unwrap().unwrap() {
                AssistantMessageEvent::Error { error, .. } => assert!(!error.error_message.unwrap().is_empty()),
                event => panic!("expected Error, got {event:?}"),
            }
        }
    }
    assert!(events.next().await.is_none());
}

#[tokio::test]
async fn new_models_default_to_adaptive_without_forcing_effort() {
    for id in NEW_MODELS {
        for simple in [false, true] {
            let body = capture(id, options(json!({})), None, simple).await;
            assert_eq!(body["thinking"]["type"], "adaptive", "{id}");
            assert!(body["thinking"].get("budget_tokens").is_none());
            assert!(body.get("output_config").is_none());
            assert!(body.get("temperature").is_none());
        }
    }
}

#[tokio::test]
async fn new_models_map_simple_and_direct_effort() {
    for id in NEW_MODELS {
        for (level, expected) in [
            (ThinkingLevel::Minimal, "low"),
            (ThinkingLevel::High, "high"),
            (ThinkingLevel::Xhigh, "xhigh"),
            (ThinkingLevel::Max, "max"),
        ] {
            let body = capture(id, options(json!({})), Some(level), true).await;
            assert_eq!(body["thinking"]["type"], "adaptive");
            assert_eq!(body["output_config"]["effort"], expected, "{id}");
            assert!(body["thinking"].get("budget_tokens").is_none());
            let body = capture(id, options(json!({"reasoning_effort": level})), None, false).await;
            assert_eq!(body["output_config"]["effort"], expected);
        }
    }
}

#[tokio::test]
async fn explicit_thinking_is_preserved_and_simple_effort_takes_precedence() {
    let body = capture(
        "claude-haiku-5-5",
        options(
            json!({"thinking":{"type":"adaptive","display":"omitted"},"reasoning_effort":"low"}),
        ),
        Some(ThinkingLevel::High),
        true,
    )
    .await;
    assert_eq!(
        body["thinking"],
        json!({"type":"adaptive","display":"omitted"})
    );
    assert_eq!(body["output_config"]["effort"], "high");
    let body = capture(
        "claude-haiku-5-5",
        options(json!({"thinking":{"type":"disabled"},"reasoning_effort":"low"})),
        None,
        false,
    )
    .await;
    assert_eq!(body["thinking"]["type"], "disabled");
    assert_eq!(body["output_config"]["effort"], "low");
    assert!(body.get("temperature").is_none());
    let body = capture(
        "claude-haiku-5-5",
        options(json!({"reasoning_effort":"off"})),
        None,
        false,
    )
    .await;
    assert_eq!(body["thinking"]["type"], "disabled");
    assert!(body.get("output_config").is_none());
}

#[tokio::test]
async fn legacy_models_keep_budget_thinking_and_explicit_disabled() {
    let body = capture(
        "claude-sonnet-4-5",
        options(json!({})),
        Some(ThinkingLevel::High),
        true,
    )
    .await;
    assert_eq!(
        body["thinking"],
        json!({"type":"enabled","budget_tokens":16384})
    );
    assert!(body.get("output_config").is_none());
    assert!(body.get("temperature").is_none());
    let body = capture(
        "claude-sonnet-4-5",
        options(json!({"thinking":{"type":"disabled"}})),
        None,
        true,
    )
    .await;
    assert_eq!(body["thinking"]["type"], "disabled");
    assert!((body["temperature"].as_f64().unwrap() - 0.7).abs() < 1e-6);
}

#[tokio::test]
async fn invalid_thinking_and_effort_fail_before_http() {
    for &id in NEW_MODELS.iter().filter(|&&id| id != "claude-haiku-5-5") {
        rejected(id, json!({"thinking":{"type":"disabled"}}), None).await;
        rejected(id, json!({"reasoning_effort":"off"}), None).await;
    }
    for extras in [
        json!({"reasoning_effort":"turbo"}),
        json!({"reasoning_effort":42}),
        json!({"thinking":{"type":"bogus"}}),
        json!({"thinking":"adaptive"}),
        json!({"thinking":{"type":"adaptive","budget_tokens":4096}}),
        json!({"thinking":{"type":"disabled"},"reasoning_effort":"max"}),
        json!({"thinking":{"type":"enabled","budget_tokens":"bad"}}),
    ] {
        rejected("claude-haiku-5-5", extras, None).await;
    }
    rejected(
        "claude-haiku-5-5",
        json!({"thinking":{"type":"disabled"}}),
        Some(ThinkingLevel::High),
    )
    .await;
}

#[tokio::test]
async fn legacy_enabled_shape_is_normalized_on_adaptive_models() {
    for id in NEW_MODELS {
        let body = capture(id, options(json!({"thinking":{"type":"enabled","budget_tokens":4096},"reasoning_effort":"high"})), None, false).await;
        assert_eq!(body["thinking"], json!({"type":"adaptive"}));
        assert_eq!(body["output_config"]["effort"], "high");
    }
}

#[tokio::test]
async fn legacy_explicit_budget_is_preserved() {
    let body = capture(
        "claude-sonnet-4-5",
        options(json!({"thinking":{"type":"enabled","budget_tokens":2048}})),
        Some(ThinkingLevel::High),
        true,
    )
    .await;
    assert_eq!(
        body["thinking"],
        json!({"type":"enabled","budget_tokens":2048})
    );
}

#[tokio::test]
async fn legacy_models_ignore_effort_in_raw_and_simple_calls() {
    for id in ["claude-sonnet-4-5", "claude-haiku-4-5"] {
        for simple in [false, true] {
            let body = capture(
                id,
                options(json!({"reasoning_effort":"high"})),
                Some(ThinkingLevel::Low),
                simple,
            )
            .await;
            assert!(body.get("output_config").is_none(), "{id}: {body}");
            if simple {
                assert_eq!(body["thinking"]["budget_tokens"], 4096);
            }
        }
    }
}

#[tokio::test]
async fn simple_budgets_fit_the_model_and_user_output_caps() {
    for id in ["claude-opus-4-0", "claude-opus-4-1"] {
        let body = capture(id, options(json!({})), Some(ThinkingLevel::Max), true).await;
        assert_eq!(body["max_tokens"], 32000);
        assert_eq!(body["thinking"]["budget_tokens"], 30976);
    }
    for (cap, budget) in [(4096, 3072), (2048, 1024)] {
        let mut base = options(json!({}));
        base.max_tokens = Some(cap);
        let body = capture("claude-sonnet-4-5", base, Some(ThinkingLevel::High), true).await;
        assert_eq!(body["max_tokens"], cap);
        assert_eq!(body["thinking"]["budget_tokens"], budget);
    }
}

#[tokio::test]
async fn impossible_and_explicit_excessive_budgets_fail_before_http() {
    for cap in [0, 1024, 2047] {
        let mut base = options(json!({}));
        base.max_tokens = Some(cap);
        rejected_options("claude-sonnet-4-5", base, Some(ThinkingLevel::High)).await;
    }
    for budget in [64000, 64001] {
        rejected(
            "claude-sonnet-4-5",
            json!({"thinking":{"type":"enabled","budget_tokens":budget}}),
            None,
        )
        .await;
    }
}

#[tokio::test]
async fn nonreasoning_models_do_not_receive_simple_thinking_or_effort() {
    for id in ["claude-3-haiku-20240307", "claude-3-opus-20240229"] {
        let body = capture(
            id,
            options(json!({"reasoning_effort":"high"})),
            Some(ThinkingLevel::High),
            true,
        )
        .await;
        assert!(body.get("thinking").is_none());
        assert!(body.get("output_config").is_none());
        assert!(body.get("temperature").is_some());
    }
}

#[tokio::test]
async fn adaptive_conversion_does_not_constrain_unused_budget() {
    let mut base = options(json!({"thinking":{"type":"enabled","budget_tokens":32768}}));
    base.max_tokens = Some(2048);
    let body = capture("claude-opus-5-5", base, None, false).await;
    assert_eq!(body["thinking"], json!({"type":"adaptive"}));
    assert_eq!(body["max_tokens"], 2048);
}
