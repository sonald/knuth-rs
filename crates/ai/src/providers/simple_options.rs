//! Shared translation of reasoning levels and base stream options.

use crate::types::{Model, SimpleStreamOptions, StreamOptions};

/// Translate a `SimpleStreamOptions` into the lowest-common-denominator `StreamOptions`. The
/// `reasoning` and `thinking_budgets` fields are dropped here; concrete providers add their own
/// translators to read them off the simple shape and inject the right provider extras.
pub fn translate_base(_model: &Model, options: &SimpleStreamOptions) -> StreamOptions {
    options.base.clone()
}

#[cfg(any(
    feature = "anthropic",
    feature = "openai-responses",
    feature = "openai-codex-responses",
    feature = "azure-openai-responses",
    test
))]
const REASONING_LEVELS: [(crate::types::ModelThinkingLevel, &str); 7] = {
    use crate::types::ModelThinkingLevel::*;
    [
        (Off, "none"),
        (Minimal, "minimal"),
        (Low, "low"),
        (Medium, "medium"),
        (High, "high"),
        (Xhigh, "xhigh"),
        (Max, "max"),
    ]
};

/// Choose a supported universal level before converting it to a provider value.
#[cfg(any(
    feature = "anthropic",
    feature = "openai-responses",
    feature = "openai-codex-responses",
    feature = "azure-openai-responses",
    test
))]
pub(crate) fn clamp_reasoning_effort(
    model: &Model,
    effort: &str,
) -> Result<Option<&'static str>, String> {
    use crate::types::ModelThinkingLevel::*;
    let requested = if effort == "off" { "none" } else { effort };
    let index = REASONING_LEVELS
        .iter()
        .position(|(_, name)| *name == requested)
        .ok_or_else(|| format!("Invalid reasoning effort: {effort}"))?;
    if !model.reasoning {
        return Ok(None);
    }
    let supported = |level| match model
        .thinking_level_map
        .as_ref()
        .and_then(|m| m.get(&level))
    {
        Some(None) => false,
        Some(Some(_)) => true,
        None => !matches!(level, Xhigh | Max),
    };
    if index == 0 && !supported(Off) {
        return Err(format!(
            "Model {} does not support disabling reasoning",
            model.id
        ));
    }
    // Match upstream clamping: prefer the next supported level, then a lower one.
    (index..REASONING_LEVELS.len())
        .chain((0..index).rev())
        .map(|i| REASONING_LEVELS[i])
        .find(|(level, _)| supported(*level))
        .map(|(_, name)| Some(name))
        .ok_or_else(|| format!("Model {} has no supported reasoning level", model.id))
}

/// Map once at the request boundary. Native options keep unmapped provider levels.
#[cfg(any(
    feature = "anthropic",
    feature = "openai-responses",
    feature = "openai-codex-responses",
    feature = "azure-openai-responses",
    test
))]
pub(crate) fn resolve_reasoning_effort(
    model: &Model,
    effort: &str,
) -> Result<Option<String>, String> {
    let requested = if effort == "off" { "none" } else { effort };
    let (level, _) = REASONING_LEVELS
        .iter()
        .find(|(_, name)| *name == requested)
        .ok_or_else(|| format!("Invalid reasoning effort: {effort}"))?;
    if !model.reasoning {
        return Ok(None);
    }
    match model.thinking_level_map.as_ref().and_then(|m| m.get(level)) {
        Some(Some(mapped)) => Ok(Some(mapped.clone())),
        Some(None) if requested == "none" => Err(format!(
            "Model {} does not support disabling reasoning",
            model.id
        )),
        Some(None) => Err(format!(
            "Model {} does not support reasoning effort {effort}",
            model.id
        )),
        None => Ok(Some(requested.into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::get_model;
    use crate::types::Provider;

    #[test]
    fn reasoning_map_distinguishes_missing_null_and_provider_values() {
        use crate::types::ModelThinkingLevel::*;
        let mut model = get_model(&Provider::from("openai"), "gpt-6-astra").unwrap();
        model.thinking_level_map = Some(
            [
                (Off, None),
                (Minimal, None),
                (Low, Some("medium".into())),
                (Medium, Some("high".into())),
                (High, Some("provider-high".into())),
            ]
            .into(),
        );
        assert_eq!(
            clamp_reasoning_effort(&model, "minimal").unwrap(),
            Some("low")
        );
        assert_eq!(
            resolve_reasoning_effort(&model, "low").unwrap().as_deref(),
            Some("medium")
        );
        assert!(resolve_reasoning_effort(&model, "minimal").is_err());
        assert_eq!(clamp_reasoning_effort(&model, "max").unwrap(), Some("high"));
        assert_eq!(
            resolve_reasoning_effort(&model, "max").unwrap().as_deref(),
            Some("max")
        );
        assert!(resolve_reasoning_effort(&model, "none").is_err());
        assert!(resolve_reasoning_effort(&model, "unexpected").is_err());

        model.thinking_level_map = Some([(High, None), (Xhigh, Some("max".into()))].into());
        assert_eq!(
            clamp_reasoning_effort(&model, "high").unwrap(),
            Some("xhigh")
        );
        assert_eq!(
            resolve_reasoning_effort(&model, "xhigh")
                .unwrap()
                .as_deref(),
            Some("max")
        );
        assert!(resolve_reasoning_effort(&model, "high").is_err());
        assert_eq!(
            resolve_reasoning_effort(&model, "low").unwrap().as_deref(),
            Some("low")
        );
        model.reasoning = false;
        assert_eq!(resolve_reasoning_effort(&model, "max").unwrap(), None);
    }

    #[test]
    fn no_supported_reasoning_level_is_an_error() {
        use crate::types::ModelThinkingLevel::*;
        let mut model = get_model(&Provider::from("openai"), "gpt-6-astra").unwrap();
        model.thinking_level_map = Some(
            [Off, Minimal, Low, Medium, High, Xhigh, Max]
                .into_iter()
                .map(|level| (level, None))
                .collect(),
        );
        assert!(resolve_reasoning_effort(&model, "high").is_err());
        assert!(clamp_reasoning_effort(&model, "high").is_err());
    }
}
