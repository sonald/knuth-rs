//! Shared /usage output for terminal and editor clients.
use knuth_agent::SessionUsage;
use knuth_core::RebuildReason;
use std::fmt::Write;

pub fn session_usage(usage: SessionUsage) -> String {
    let mut text = if usage.reported == 0 {
        format!(
            "Session tokens unavailable · {} finished steps",
            usage.steps
        )
    } else {
        format!(
            "Session tokens {} · reported for {}/{} finished steps\nInput {} · Output {} · Cache read {} · Cache write {}",
            usage.total,
            usage.reported,
            usage.steps,
            usage.input,
            usage.output,
            usage.cache_read,
            usage.cache_write,
        )
    };
    text.push_str("\nInput cache hit rate ");
    if let Some(rate) = usage.cache_hit_rate() {
        let input = usage.input_tokens();
        write!(
            text,
            "{:.2}% · {}/{input} tokens · {} misses",
            100.0 * rate,
            usage.cache_read,
            input - u128::from(usage.cache_read)
        )
        .unwrap();
    } else {
        text.push_str("N/A");
    }
    write!(
        text,
        " · Steps without input data {}",
        usage.steps.saturating_sub(usage.with_input)
    )
    .unwrap();

    let prefix = usage.prefix;
    text.push_str("\nHarness prefix retention ");
    if prefix.previous_messages == 0 {
        text.push_str("N/A");
    } else {
        write!(
            text,
            "{:.2}% · {}/{} messages · {}/{} intact prefixes",
            100.0 * prefix.retained_messages as f64 / prefix.previous_messages as f64,
            prefix.retained_messages,
            prefix.previous_messages,
            prefix.intact,
            prefix.comparisons
        )
        .unwrap();
    }
    if let Some(rebuild) = prefix.last_rebuild {
        let reason = match rebuild.reason {
            RebuildReason::ToolSchemas => "tool declarations changed",
            RebuildReason::SystemPrompt => "system prompt changed",
            RebuildReason::ProjectionVersion => "projection version changed",
            RebuildReason::ProjectInstructions => "project instructions changed",
            RebuildReason::InvalidHistory => "invalid history",
            RebuildReason::Cancelled => "cancelled turn",
            RebuildReason::Failed => "failed request",
            RebuildReason::Truncated => "truncated reply",
        };
        write!(
            text,
            "\nLast rebuild from message {} (zero-based) · {reason}",
            rebuild.from
        )
        .unwrap();
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use ai::providers::faux::{faux_assistant_message, faux_text};
    use knuth_core::{AgentEvent, ModelStepEndReason};

    #[test]
    fn cache_rate_weights_input_tokens_and_separates_missing_steps() {
        let mut usage = SessionUsage::default();
        assert!(session_usage(usage).contains("Input cache hit rate N/A"));
        assert!(session_usage(usage).contains("Harness prefix retention N/A"));
        for (input, read, write) in [(0, 0, 0), (10, 0, 0), (0, 80, 10)] {
            let mut reply = faux_assistant_message(vec![faux_text("ok")]);
            reply.usage = ai::Usage {
                input,
                output: 1000,
                cache_read: read,
                cache_write: write,
                ..Default::default()
            };
            usage.observe(&AgentEvent::ModelStepEnded {
                step_id: Default::default(),
                reason: ModelStepEndReason::Success,
                assistant_message: Some(reply),
            });
            if input + read + write == 0 {
                assert_eq!(usage.cache_hit_rate(), None);
            }
        }
        usage.observe(&AgentEvent::ModelStepEnded {
            step_id: Default::default(),
            reason: ModelStepEndReason::Cancelled,
            assistant_message: None,
        });
        let text = session_usage(usage);
        assert!(text.contains("Input cache hit rate 80.00% · 80/100 tokens · 20 misses"));
        assert!(text.contains("Steps without input data 2"));
        assert!(text.contains("reported for 3/4 finished steps"));
    }
}
