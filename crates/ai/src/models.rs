//! Model registry backed by the embedded catalog in `models_generated.rs`, with
//! custom-model registration and OpenAI-compat overrides.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::models_generated::BUILTIN_MODELS;
use crate::types::{Api, Model, Provider, Usage};

fn custom_registry() -> &'static Mutex<HashMap<String, Model>> {
    static CELL: OnceLock<Mutex<HashMap<String, Model>>> = OnceLock::new();
    CELL.get_or_init(|| Mutex::new(HashMap::new()))
}

fn key(provider: &Provider, id: &str) -> String {
    format!("{}/{}", provider.0, id)
}

pub fn get_model(provider: &Provider, id: &str) -> Option<Model> {
    let custom = custom_registry().lock().expect("registry poisoned");
    if let Some(m) = custom.get(&key(provider, id)) {
        return Some(m.clone());
    }
    BUILTIN_MODELS
        .iter()
        .find(|m| m.provider == *provider && m.id == id)
        .cloned()
}

pub fn list_models() -> Vec<Model> {
    let custom = custom_registry().lock().expect("registry poisoned");
    let mut out: Vec<Model> = BUILTIN_MODELS.iter().cloned().collect();
    out.extend(custom.values().cloned());
    out
}

pub fn register_custom_model(model: Model) {
    let k = key(&model.provider, &model.id);
    let mut reg = custom_registry().lock().expect("registry poisoned");
    reg.insert(k, model);
}

pub fn unregister_custom_model(provider: &Provider, id: &str) {
    let mut reg = custom_registry().lock().expect("registry poisoned");
    reg.remove(&key(provider, id));
}

pub fn list_apis() -> Vec<Api> {
    let mut out = std::collections::HashSet::new();
    for m in BUILTIN_MODELS.iter() {
        out.insert(m.api.clone());
    }
    out.into_iter().collect()
}

pub(crate) fn calculate_usage_cost(model: &Model, usage: &mut Usage) {
    calculate_usage_cost_with_long_writes(model, usage, 0);
}

/// The wire breakdown is a subset of cache_write, not additional input.
/// Preserve explicit custom prices and never infer a write from a requested TTL.
pub(crate) fn calculate_usage_cost_with_long_writes(
    model: &Model,
    usage: &mut Usage,
    long_writes: u64,
) {
    let input_tokens = usage
        .input
        .saturating_add(usage.cache_read)
        .saturating_add(usage.cache_write);
    usage.total_tokens = input_tokens.saturating_add(usage.output);
    usage.cost.input = usage.input as f64 * model.cost.input / 1_000_000.0;
    usage.cost.output = usage.output as f64 * model.cost.output / 1_000_000.0;
    usage.cost.cache_read = usage.cache_read as f64 * model.cost.cache_read / 1_000_000.0;
    let long_price = match (
        model.provider.0.as_str(),
        model.id.as_str(),
        model.cost.cache_write,
    ) {
        ("openai", "gpt-6.2-sol", 2.5) => 5.0,
        ("anthropic", "claude-sonnet-5-6", 2.5) => 4.0,
        _ => model.cost.cache_write,
    };
    let long = long_writes.min(usage.cache_write);
    usage.cost.cache_write = ((usage.cache_write - long) as f64 * model.cost.cache_write
        + long as f64 * long_price)
        / 1_000_000.0;
    // Direct Sol bills the entire request at the higher tier, including
    // both cache lifetimes. Leave custom rate cards and other routes alone.
    let cost = &model.cost;
    let rates = (cost.input, cost.output, cost.cache_read, cost.cache_write);
    if input_tokens > 272_000
        && model.provider.0 == "openai"
        && model.id == "gpt-6.2-sol"
        && model.api.0 == crate::types::KnownApi::OpenAIResponses.as_str()
        && rates == (2.0, 10.0, 0.1, 2.5)
    {
        usage.cost.input *= 2.0;
        usage.cost.cache_read *= 2.0;
        usage.cost.cache_write *= 2.0;
        usage.cost.output *= 1.5;
    }
    usage.cost.total =
        usage.cost.input + usage.cost.output + usage.cost.cache_read + usage.cost.cache_write;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{KnownApi, ModelCost, Usage};

    #[test]
    fn sol_context_window_is_not_the_short_input_price_threshold() {
        let sol = get_model(&"openai".into(), "gpt-6.2-sol").unwrap();
        assert_eq!(sol.context_window, 1_050_000);
        assert_eq!(sol.max_tokens, 128_000);
        let listed = list_models()
            .into_iter()
            .find(|model| model.provider == sol.provider && model.id == sol.id)
            .unwrap();
        assert_eq!(listed.context_window, sol.context_window);
    }

    #[test]
    fn sol_prices_long_input_only_above_threshold_and_keeps_custom_rates() {
        let mut sol = get_model(&"openai".into(), "gpt-6.2-sol").unwrap();
        let mut usage = Usage {
            input: 100,
            cache_read: 271_800,
            cache_write: 100,
            output: 1_000,
            ..Default::default()
        };
        // Output does not count toward the threshold. Forty of the writes
        // have a 12-hour TTL, the other sixty have a 30-minute TTL.
        calculate_usage_cost_with_long_writes(&sol, &mut usage, 40);
        assert!((usage.cost.total - 0.037_73).abs() < 1e-12);
        usage.cache_read += 1;
        calculate_usage_cost_with_long_writes(&sol, &mut usage, 40);
        assert_eq!(usage.cost.input, 0.000_4);
        assert_eq!(usage.cost.output, 0.015);
        assert!((usage.cost.cache_read - 0.054_360_2).abs() < 1e-12);
        assert!((usage.cost.cache_write - 0.000_7).abs() < 1e-12);
        assert!((usage.cost.total - 0.070_460_2).abs() < 1e-12);
        // A repeated calculation must not apply the multipliers twice.
        calculate_usage_cost_with_long_writes(&sol, &mut usage, 40);
        assert!((usage.cost.total - 0.070_460_2).abs() < 1e-12);
        sol.cost.cache_write = 1.0;
        calculate_usage_cost_with_long_writes(&sol, &mut usage, 40);
        assert!((usage.cost.total - 0.037_480_1).abs() < 1e-12);
        sol.cost.cache_write = 2.5;
        sol.provider = "custom".into();
        calculate_usage_cost(&sol, &mut usage);
        assert!((usage.cost.total - 0.037_630_1).abs() < 1e-12);
    }

    #[test]
    fn long_writes_are_bounded_and_respect_custom_prices() {
        let mut sol = get_model(&"openai".into(), "gpt-6.2-sol").unwrap();
        let mut usage = Usage {
            cache_write: 100,
            ..Default::default()
        };
        calculate_usage_cost_with_long_writes(&sol, &mut usage, 200);
        assert_eq!(usage.cost.total, 500.0 / 1e6);
        sol.cost.cache_write = 1.0;
        calculate_usage_cost_with_long_writes(&sol, &mut usage, 100);
        assert_eq!(usage.cost.total, 100.0 / 1e6);
        sol.provider = "custom".into();
        sol.cost.cache_write = 2.5;
        calculate_usage_cost_with_long_writes(&sol, &mut usage, 100);
        assert_eq!(usage.cost.total, 250.0 / 1e6);
    }

    #[test]
    fn calculate_usage_cost_uses_per_million_prices() {
        let model = Model {
            id: "priced-model".into(),
            name: "Priced Model".into(),
            api: Api::known(KnownApi::OpenAICompletions),
            provider: Provider::from("openai"),
            base_url: String::new(),
            reasoning: false,
            thinking_level_map: None,
            input: vec![],
            cost: ModelCost {
                input: 2.0,
                output: 4.0,
                cache_read: 0.5,
                cache_write: 1.5,
            },
            context_window: 128_000,
            max_tokens: 4096,
            headers: None,
            compat: None,
        };
        let mut usage = Usage {
            input: 500_000,
            output: 250_000,
            cache_read: 2_000_000,
            cache_write: 1_000_000,
            ..Default::default()
        };

        calculate_usage_cost(&model, &mut usage);

        assert_eq!(usage.cost.input, 1.0);
        assert_eq!(usage.cost.output, 1.0);
        assert_eq!(usage.cost.cache_read, 1.0);
        assert_eq!(usage.cost.cache_write, 1.5);
        assert_eq!(usage.cost.total, 4.5);
    }
}
