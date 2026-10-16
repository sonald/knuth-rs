//! Smoke test for `models_generated.rs`. Validates the JSON catalog parses, the loader
//! produces a non-empty list, and a handful of well-known models resolve through `get_model`.

use ai::{Provider, get_model, list_apis, list_models};

#[test]
fn catalog_is_populated() {
    let all = list_models();
    assert!(
        all.len() > 100,
        "catalog has {} entries — expected hundreds",
        all.len()
    );
}

#[test]
fn known_anthropic_model_resolves() {
    let p = Provider::from("anthropic");
    let names: Vec<String> = list_models()
        .into_iter()
        .filter(|m| m.provider == p)
        .map(|m| m.id)
        .collect();
    assert!(!names.is_empty(), "anthropic provider has no models");
    // Pick the first one and round-trip it through get_model.
    let first = names.first().expect("at least one anthropic model");
    let m = get_model(&p, first).expect("get_model round-trip");
    assert_eq!(m.provider, p);
    assert_eq!(&m.id, first);
}

#[test]
fn apis_include_anthropic_messages() {
    let apis: Vec<String> = list_apis().into_iter().map(|a| a.0).collect();
    assert!(
        apis.iter().any(|a| a == "anthropic-messages"),
        "expected anthropic-messages api in {apis:?}"
    );
}

#[test]
fn unknown_model_returns_none() {
    let p = Provider::from("anthropic");
    assert!(get_model(&p, "does-not-exist-xyz").is_none());
}

#[test]
fn pinned_models_resolve() {
    let pin: serde_json::Value =
        serde_json::from_str(include_str!("../models.upstream.json")).unwrap();
    for (provider, ids) in pin["models"].as_object().unwrap() {
        for id in ids.as_array().unwrap() {
            let id = id.as_str().unwrap();
            let model = get_model(&Provider::from(provider.as_str()), id).unwrap_or_else(|| {
                panic!("pinned model missing from Rust catalog: {provider}/{id}")
            });
            assert_eq!(model.id, id);
            assert_eq!(model.provider, Provider::from(provider.as_str()));
        }
    }
}

#[test]
fn max_reasoning_and_unsupported_levels_survive_catalog_loading() {
    let level: ai::ThinkingLevel = serde_json::from_str("\"max\"").unwrap();
    assert_eq!(serde_json::to_value(level).unwrap(), "max");
    let model = get_model(&Provider::from("openai"), "gpt-6-astra").unwrap();
    let levels = serde_json::to_value(model.thinking_level_map.unwrap()).unwrap();
    assert_eq!(levels["max"], "max");
    assert_eq!(levels.get("off"), Some(&serde_json::Value::Null));
}
