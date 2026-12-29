//! One-shot display data. Never used as model context or execution state.
use super::PendingInput;
use ai::{ContentBlock, UserContent, UserContentBlock};
use knuth_core::{AgentEvent, ModelStepEndReason, ToolOutcome, ids::MessageId};
use std::collections::VecDeque;

#[derive(Default)]
pub struct ResumeTranscript {
    pub entries: Vec<TranscriptEntry>,
    /// Originals still waiting for a turn, in acceptance order. Not a dispatch queue.
    pub pending: Vec<InputEcho>,
}

pub struct InputEcho {
    pub id: MessageId,
    pub text: String,
}

#[derive(Debug, PartialEq)]
pub enum TranscriptEntry {
    User(String),
    Assistant {
        text: String,
        truncated: bool,
    },
    Tool {
        name: String,
        outcome: ToolOutcome,
        summary: String,
    },
}

fn input_text(content: &UserContent) -> String {
    match content {
        UserContent::Text(text) => text.clone(),
        UserContent::Blocks(blocks) => blocks
            .iter()
            .map(|block| match block {
                UserContentBlock::Text(t) => t.text.as_str(),
                UserContentBlock::Image(_) => "[image]",
            })
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

impl InputEcho {
    pub(super) fn from_pending(input: &PendingInput) -> Self {
        Self {
            id: input.message_id,
            text: input_text(&input.content),
        }
    }
}

impl ResumeTranscript {
    pub(super) fn observe(&mut self, event: &AgentEvent, pending: &VecDeque<PendingInput>) {
        match event {
            AgentEvent::AgentTurnStarted {
                trigger_message_ids,
                ..
            } => {
                // Match the TUI's acceptance order, including repeated identical text.
                for input in pending
                    .iter()
                    .filter(|p| trigger_message_ids.contains(&p.message_id))
                {
                    self.entries
                        .push(TranscriptEntry::User(input_text(&input.content)));
                }
            }
            AgentEvent::ModelStepEnded {
                reason:
                    reason @ (ModelStepEndReason::Success
                    | ModelStepEndReason::Length
                    | ModelStepEndReason::ToolUse),
                assistant_message: Some(message),
                ..
            } => {
                let text = message
                    .content
                    .iter()
                    .filter_map(|block| match block {
                        ContentBlock::Text(t) if !t.text.is_empty() => Some(t.text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                if !text.is_empty() {
                    self.entries.push(TranscriptEntry::Assistant {
                        text,
                        truncated: matches!(reason, ModelStepEndReason::Length),
                    });
                }
            }
            AgentEvent::ToolResultReceived {
                tool_name,
                outcome,
                content,
                ..
            } => {
                self.entries.push(TranscriptEntry::Tool {
                    name: tool_name.clone(),
                    outcome: outcome.clone(),
                    summary: summarize(content),
                });
            }
            _ => {}
        }
    }
}

fn summarize(content: &str) -> String {
    let mut summary = String::new();
    let mut lines = content.lines();
    for i in 0..3 {
        let Some(line) = lines.next() else { break };
        if i > 0 {
            summary.push('\n');
        }
        let mut chars = line.chars();
        summary.extend(chars.by_ref().take(119));
        let last = chars.next();
        if chars.next().is_some() || (i == 2 && lines.next().is_some()) {
            summary.push('…');
        } else {
            summary.extend(last);
        }
    }
    summary
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EventLog;
    use ai::providers::faux::{faux_assistant_message, faux_text, faux_thinking};
    use knuth_core::{
        InMemoryEventStore, UserMessageIntent,
        ids::{MessageId, StepId, TurnId},
    };

    #[tokio::test]
    async fn original_submissions_appear_at_turn_start_not_acceptance() {
        let mut log = EventLog::new(Box::new(InMemoryEventStore::new()));
        let [a, b, c, withdrawn] = [(); 4].map(|_| MessageId::new());
        let accept = |message_id, text: &str| AgentEvent::MessageAccepted {
            message_id,
            content: UserContent::Text(text.into()),
            intent: UserMessageIntent::Normal,
        };
        let start = |ids| AgentEvent::AgentTurnStarted {
            turn_id: TurnId::new(),
            trigger_message_ids: ids,
            content: UserContent::Text("merged".into()),
        };
        let step_id = StepId::new();
        let first = TurnId::new();
        for event in [
            accept(a, "<system-reminder>mine</system-reminder>"),
            AgentEvent::AgentTurnStarted {
                turn_id: first,
                trigger_message_ids: vec![a],
                content: UserContent::Text("effective".into()),
            },
            AgentEvent::ModelStepStarted { step_id },
            accept(b, "same"),
            accept(withdrawn, "never"),
            accept(c, "same"),
            AgentEvent::PendingInputWithdrawn {
                message_id: withdrawn,
            },
            AgentEvent::ModelStepEnded {
                step_id,
                reason: ModelStepEndReason::Length,
                assistant_message: Some(faux_assistant_message(vec![
                    faux_thinking("private"),
                    faux_text("reply"),
                ])),
            },
            AgentEvent::AgentTurnEnded { turn_id: first },
            start(vec![b, c]),
            AgentEvent::UserMessageCommitted {
                message_id: MessageId::new(),
                content: UserContent::Text("internal hint".into()),
                intent: UserMessageIntent::Normal,
            },
        ] {
            log.commit(event).await.unwrap();
        }
        let history = log.recover_with_transcript().await.unwrap();
        assert_eq!(
            history.entries,
            [
                TranscriptEntry::User("<system-reminder>mine</system-reminder>".into()),
                TranscriptEntry::Assistant {
                    text: "reply".into(),
                    truncated: true
                },
                TranscriptEntry::User("same".into()),
                TranscriptEntry::User("same".into()),
            ]
        );
        assert!(history.pending.is_empty());
    }

    #[test]
    fn tool_summary_limits_lines_and_unicode_scalars() {
        let wide = "界".repeat(119);
        assert_eq!(summarize(&format!("{wide}X")), format!("{wide}X"));
        assert_eq!(
            summarize(&format!("{wide}XY\n2\n{wide}XY\n4")),
            format!("{wide}…\n2\n{wide}…")
        );
        assert_eq!(summarize("1\n2\n3\n4"), "1\n2\n3…");
    }
}
