#![cfg(all(feature = "openai-responses", feature = "openai-codex-responses"))]

mod support;

use ai::{
    AssistantMessageEvent, Context, KnownApi, Model, ModelThinkingLevel, SimpleStreamOptions,
    StreamOptions, stream, stream_simple,
};
use futures::StreamExt;
use serde_json::{Value, json};

const RESPONSE: &[u8] = br#"event: response.completed
data: {"type":"response.completed","response":{"id":"resp_test","status":"completed","output":[],"usage":{}}}

"#;

fn models() -> Vec<Model> {
    [
        (KnownApi::OpenAIResponses, "openai"),
        (KnownApi::OpenAICodexResponses, "openai-codex"),
        #[cfg(feature = "azure-openai-responses")]
        (KnownApi::AzureOpenAIResponses, "azure-openai-responses"),
    ]
    .into_iter()
    .map(|(api, provider)| {
        let mut model = support::model(api, provider, "reasoning-test", String::new());
        model.reasoning = true;
        model
    })
    .collect()
}

async fn capture(mut model: Model, effort: Option<&str>, simple: bool) -> Value {
    let (url, captured) = support::serve_capture_once(RESPONSE, "text/event-stream").await;
    model.base_url = url;
    let mut options = StreamOptions {
        api_key: Some("test-key".into()),
        ..Default::default()
    };
    let mut events = if simple {
        stream_simple(
            &model,
            &Context::default(),
            Some(&SimpleStreamOptions {
                base: options,
                reasoning: effort.map(|value| serde_json::from_value(json!(value)).unwrap()),
                ..Default::default()
            }),
        )
    } else {
        if let Some(effort) = effort {
            options
                .provider_extras
                .insert("reasoning_effort".into(), json!(effort));
        }
        stream(&model, &Context::default(), Some(&options))
    };
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        let mut done = false;
        while let Some(event) = events.next().await {
            match event {
                AssistantMessageEvent::Done { .. } => done = true,
                AssistantMessageEvent::Error { error, .. } => {
                    panic!("{}: {:?}", model.provider.0, error.error_message)
                }
                _ => {}
            }
        }
        assert!(done);
        let request = captured.await.unwrap().request;
        serde_json::from_str(request.split_once("\r\n\r\n").unwrap().1).unwrap()
    })
    .await
    .expect("request must complete")
}

#[tokio::test]
async fn direct_and_simple_map_minimal_once() {
    for mut model in models() {
        model.thinking_level_map = Some(
            [
                (ModelThinkingLevel::Minimal, Some("low".into())),
                (ModelThinkingLevel::Low, Some("medium".into())),
            ]
            .into(),
        );
        for simple in [false, true] {
            let body = capture(model.clone(), Some("minimal"), simple).await;
            assert_eq!(
                body["reasoning"]["effort"], "low",
                "{} simple={simple}",
                model.provider.0
            );
        }
    }
}

#[tokio::test]
async fn catalog_models_keep_supported_xhigh_and_max_and_clamp_minimal() {
    for provider in ["openai", "openai-codex"] {
        for id in [
            "gpt-5.6-luna",
            "gpt-5.6-sol",
            "gpt-5.6-terra",
            "gpt-6-astra",
        ] {
            let model = ai::get_model(&provider.into(), id).unwrap();
            for (level, expected) in [("minimal", "low"), ("xhigh", "xhigh"), ("max", "max")] {
                for simple in [false, true] {
                    if provider == "openai" && level == "minimal" && !simple {
                        continue;
                    }
                    let body = capture(model.clone(), Some(level), simple).await;
                    assert_eq!(
                        body["reasoning"]["effort"], expected,
                        "{provider}/{id} simple={simple}"
                    );
                }
            }
        }
    }
}

#[tokio::test]
async fn unsupported_levels_clamp_up_before_down() {
    for mut model in models() {
        model.thinking_level_map = Some(
            [
                (ModelThinkingLevel::Medium, None),
                (ModelThinkingLevel::High, Some("high".into())),
                (ModelThinkingLevel::Xhigh, None),
                (ModelThinkingLevel::Max, None),
            ]
            .into(),
        );
        for level in ["medium", "xhigh", "max"] {
            let body = capture(model.clone(), Some(level), true).await;
            assert_eq!(body["reasoning"]["effort"], "high");
        }
    }
}

#[tokio::test]
async fn raw_extended_levels_pass_through_while_simple_clamps() {
    for model in models() {
        for level in ["xhigh", "max"] {
            for simple in [false, true] {
                let body = capture(model.clone(), Some(level), simple).await;
                assert_eq!(
                    body["reasoning"]["effort"],
                    if simple { "high" } else { level }
                );
            }
        }
    }
}

#[tokio::test]
async fn native_none_and_off_use_the_models_off_value() {
    for mut model in models() {
        for effort in ["none", "off"] {
            assert_eq!(
                capture(model.clone(), Some(effort), false).await["reasoning"]["effort"],
                "none"
            );
            model.thinking_level_map = Some([(ModelThinkingLevel::Off, Some("low".into()))].into());
            assert_eq!(
                capture(model.clone(), Some(effort), false).await["reasoning"]["effort"],
                "low"
            );
            model.thinking_level_map = None;
        }
    }
}

#[tokio::test]
async fn omitted_effort_and_non_reasoning_models_do_not_send_reasoning() {
    for mut model in models() {
        for simple in [false, true] {
            assert!(
                capture(model.clone(), None, simple)
                    .await
                    .get("reasoning")
                    .is_none()
            );
        }
        model.reasoning = false;
        for simple in [false, true] {
            assert!(
                capture(model.clone(), Some("high"), simple)
                    .await
                    .get("reasoning")
                    .is_none()
            );
        }
    }
}

#[tokio::test]
async fn invalid_native_effort_and_forbidden_off_emit_public_errors_without_requests() {
    for mut model in models() {
        model.thinking_level_map = Some(
            [
                (ModelThinkingLevel::Off, None),
                (ModelThinkingLevel::Medium, None),
            ]
            .into(),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        model.base_url = format!("http://{}", listener.local_addr().unwrap());
        for (effort, message) in [
            (json!("none"), "does not support disabling reasoning"),
            (json!("off"), "does not support disabling reasoning"),
            (json!("medium"), "does not support reasoning effort medium"),
            (json!("typo"), "Invalid reasoning effort"),
            (json!(1), "reasoning_effort must be a string"),
            (Value::Null, "reasoning_effort must be a string"),
        ] {
            let options = StreamOptions {
                api_key: Some("test-key".into()),
                provider_extras: [("reasoning_effort".into(), effort)].into(),
                ..Default::default()
            };
            let mut events = stream(&model, &Context::default(), Some(&options));
            let event = tokio::time::timeout(std::time::Duration::from_secs(5), events.next())
                .await
                .unwrap();
            let Some(AssistantMessageEvent::Error { error, .. }) = event else {
                panic!("expected public error, got {event:?}");
            };
            assert!(error.error_message.unwrap().contains(message));
            assert!(events.next().await.is_none());
        }
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(10), listener.accept())
                .await
                .is_err()
        );
    }
}

#[tokio::test]
async fn legacy_gpt52_preserves_raw_max_and_simple_uses_catalog_xhigh() {
    for provider in ["openai", "openai-codex", "azure-openai-responses"] {
        if provider == "azure-openai-responses" && !cfg!(feature = "azure-openai-responses") {
            continue;
        }
        let model = ai::get_model(&provider.into(), "gpt-5.2").unwrap();
        for level in ["xhigh", "max"] {
            for simple in [false, true] {
                let body = capture(model.clone(), Some(level), simple).await;
                assert_eq!(
                    body["reasoning"]["effort"],
                    if simple { "xhigh" } else { level }
                );
            }
        }
    }
}

#[tokio::test]
async fn native_catalog_minimal_is_rejected_when_explicitly_unsupported() {
    for id in [
        "gpt-5.6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-6-astra",
        "gpt-6.2-sol",
    ] {
        let mut model = ai::get_model(&"openai".into(), id).unwrap();
        model.base_url = "http://127.0.0.1:1".into();
        let options = StreamOptions {
            api_key: Some("test-key".into()),
            provider_extras: [("reasoning_effort".into(), json!("minimal"))].into(),
            ..Default::default()
        };
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            stream(&model, &Context::default(), Some(&options)).result(),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(
            result
                .error_message
                .unwrap()
                .contains("does not support reasoning effort minimal")
        );
    }
}
