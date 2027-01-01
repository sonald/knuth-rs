//! One-shot display data. Never used as model context or execution state.
use super::PendingInput;
use ai::{ContentBlock, UserContent, UserContentBlock};
use knuth_core::{AgentEvent, ModelStepEndReason, StoredEvent, ToolOutcome, ids::MessageId};
use std::collections::{HashSet, VecDeque};

#[derive(Default)]
pub struct ResumeTranscript {
    pub entries: Vec<TranscriptEntry>,
    /// Turn start sequences from the admitted execution projection, not retry targets.
    pub unconfirmed_turn_starts: HashSet<u64>,
    /// Originals still waiting for a turn, in acceptance order. Not a dispatch queue.
    pub pending: Vec<InputEcho>,
}

pub struct InputEcho {
    pub id: MessageId,
    pub text: String,
}

#[derive(Debug, PartialEq)]
pub enum TranscriptEntry {
    TurnInputs {
        start_seq: u64,
        originals: Vec<String>,
    },
    ModelStepCancelled,
    ModelStepFailed,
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
    pub(super) fn observe(&mut self, stored: &StoredEvent, pending: &VecDeque<PendingInput>) {
        match &stored.event {
            AgentEvent::AgentTurnStarted {
                submission: Some(_),
                content,
                ..
            } => {
                self.entries.push(TranscriptEntry::TurnInputs {
                    start_seq: stored.stream_seq,
                    originals: vec![input_text(content)],
                });
            }
            AgentEvent::AgentTurnStarted {
                trigger_message_ids,
                ..
            } => {
                // Match the TUI's acceptance order, including repeated identical text.
                self.entries.push(TranscriptEntry::TurnInputs {
                    start_seq: stored.stream_seq,
                    originals: pending
                        .iter()
                        .filter(|p| trigger_message_ids.contains(&p.message_id))
                        .map(|p| input_text(&p.content))
                        .collect(),
                });
            }
            // Keep only the step outcome. Provider errors and partial messages can be sensitive.
            AgentEvent::ModelStepEnded {
                reason: ModelStepEndReason::Cancelled,
                ..
            } => self.entries.push(TranscriptEntry::ModelStepCancelled),
            AgentEvent::ModelStepEnded {
                reason: ModelStepEndReason::Error(_),
                ..
            } => self.entries.push(TranscriptEntry::ModelStepFailed),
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
                // Reasoning can consume the output budget before the first
                // visible token. Keep the truncation marker in that case.
                let truncated = matches!(reason, ModelStepEndReason::Length);
                if truncated || !text.is_empty() {
                    self.entries
                        .push(TranscriptEntry::Assistant { text, truncated });
                }
            }
            AgentEvent::ToolResultReceived {
                invocation_id,
                tool_name,
                outcome,
                content,
                ..
            } => {
                self.entries.push(TranscriptEntry::Tool {
                    name: tool_name.clone(),
                    outcome: outcome.clone(),
                    summary: committed_tool_summary(*invocation_id, tool_name, outcome, content)
                        .unwrap_or_else(|| history_summary(tool_name, content)),
                });
            }
            _ => {}
        }
    }
}

/// Tools whose final display comes from the committed receipt in every client.
pub fn committed_tool_summary(
    id: knuth_core::ids::ToolInvocationId,
    name: &str,
    outcome: &ToolOutcome,
    content: &str,
) -> Option<String> {
    if !matches!(name, "bash" | "python_exec") {
        return file_mutation_summary(name, outcome, content);
    }
    // Limit terminal display independently of the configured model budget.
    let text = if content.len() <= 4000 && content.lines().count() <= 76 {
        content.to_owned()
    } else {
        // Three leading lines can be just the status, notice and stdout label.
        // Keep the final diagnostics visible in both live and replayed output.
        let front = &content[..content.floor_char_boundary(1950)];
        let back = &content[content.ceil_char_boundary(content.len().saturating_sub(1950))..];
        let head = front.lines().take(32).collect::<Vec<_>>().join("\n");
        let mut tail = back.lines().rev().take(32).collect::<Vec<_>>();
        tail.reverse();
        format!("{head}\n…\n{}", tail.join("\n"))
    };
    Some(format!(
        "{} {}",
        id.short(),
        crate::tools::output::safe_display(&text)
    ))
}

pub fn is_file_mutation(name: &str) -> bool {
    matches!(name, "write_file" | "edit_file")
}

/// Shared by subscribers and replay. Only a committed success can carry a change.
pub fn file_mutation_summary(name: &str, outcome: &ToolOutcome, content: &str) -> Option<String> {
    const MAX_BYTES: usize = 4000;
    const MAX_LINES: usize = 40;
    if !is_file_mutation(name) {
        return None;
    }
    let versioned = content
        .lines()
        .nth(1)
        .is_some_and(|s| s.starts_with("Version: sha256:"));
    Some(if !outcome.is_success() && versioned {
        "Change unconfirmed. Read the file before retrying.".into()
    } else if outcome.is_success()
        && versioned
        && content.len() <= MAX_BYTES
        && content.lines().count() <= MAX_LINES
    {
        content.to_owned()
    } else if outcome.is_success()
        && versioned
        && let Some((at, _)) = content.match_indices('\n').nth(1)
        && let Some(diff) = super::diff_excerpt(
            &content[at + 1..],
            MAX_BYTES.saturating_sub(at + 128),
            MAX_LINES - 3,
        )
    {
        let note = output_notice(content).unwrap_or("[diff truncated: selected changes only]");
        format!("{}\n{diff}\n{note}", &content[..at])
    } else {
        summarize(content)
    })
}

fn output_notice(content: &str) -> Option<&str> {
    content.lines().rev().find(|s| {
        *s == "[truncated; full output unavailable]"
            || s.strip_prefix("[truncated; read_output output_id=")
                .and_then(|s| s.strip_suffix(']'))
                .is_some_and(|id| {
                    id.len() == 36 && id.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-')
                })
    })
}

/// Keep the retrieval hint when a client collapses an already budgeted receipt.
pub fn with_output_notice(content: &str, mut summary: String) -> String {
    if let Some(note) = output_notice(content)
        && !summary.contains(note)
    {
        summary.push('\n');
        summary.push_str(note);
    }
    summary
}

fn history_summary(name: &str, content: &str) -> String {
    // Keep the first body line in the three-line preview of a versioned read.
    if name == "read_file"
        && content
            .lines()
            .nth(1)
            .is_some_and(|s| s.starts_with("Version: sha256:"))
        && content
            .lines()
            .nth(2)
            .is_some_and(|s| s.starts_with("Encoding: "))
    {
        return with_output_notice(
            content,
            summarize_lines(content.lines().take(2).chain(content.lines().skip(3))),
        );
    }
    summarize(content)
}

fn summarize(content: &str) -> String {
    with_output_notice(content, summarize_lines(content.lines()))
}

fn summarize_lines<'a>(mut lines: impl Iterator<Item = &'a str>) -> String {
    let mut summary = String::new();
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

    #[test]
    fn command_summary_keeps_exit_status_and_last_error_after_many_short_lines() {
        let id = knuth_core::ids::ToolInvocationId::new();
        let receipt = format!(
            "Python exited with exit status: 7.\n[truncated; read_output output_id={id}]\nstdout:\n{}\nstderr:\ndetails",
            "line\n".repeat(150)
        );
        let summary =
            committed_tool_summary(id, "python_exec", &ToolOutcome::Error, &receipt).unwrap();
        assert!(summary.contains("exit status: 7.") && summary.contains(&id.to_string()));
        assert!(summary.ends_with("stderr:\ndetails") && summary.lines().count() < 76);
    }

    #[tokio::test]
    async fn truncated_thinking_only_reply_leaves_a_marker_without_private_content() {
        let mut log = EventLog::new(Box::new(InMemoryEventStore::new()));
        let step_id = StepId::new();
        log.commit(AgentEvent::ModelStepStarted {
            step_id,
            context: None,
        })
        .await
        .unwrap();
        log.commit(AgentEvent::ModelStepEnded {
            step_id,
            reason: ModelStepEndReason::Length,
            assistant_message: Some(faux_assistant_message(vec![faux_thinking("private")])),
        })
        .await
        .unwrap();
        let history = log.recover_with_transcript().await.unwrap();
        assert_eq!(
            history.entries,
            [TranscriptEntry::Assistant {
                text: String::new(),
                truncated: true
            }]
        );
    }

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
            submission: None,
            turn_id: TurnId::new(),
            trigger_message_ids: ids,
            content: UserContent::Text("merged".into()),
        };
        let step_id = StepId::new();
        let first = TurnId::new();
        for event in [
            AgentEvent::SessionStarted {
                session_id: knuth_core::ids::SessionId::new(),
            },
            accept(a, "<system-reminder>mine</system-reminder>"),
            AgentEvent::AgentTurnStarted {
                submission: None,
                turn_id: first,
                trigger_message_ids: vec![a],
                content: UserContent::Text("effective".into()),
            },
            AgentEvent::ModelStepStarted {
                step_id,
                context: None,
            },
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
                TranscriptEntry::TurnInputs {
                    start_seq: 2,
                    originals: vec!["<system-reminder>mine</system-reminder>".into()],
                },
                TranscriptEntry::Assistant {
                    text: "reply".into(),
                    truncated: true
                },
                TranscriptEntry::TurnInputs {
                    start_seq: 10,
                    originals: vec!["same".into(), "same".into()],
                },
            ]
        );
        assert_eq!(history.unconfirmed_turn_starts, HashSet::from([10]));
        assert!(history.pending.is_empty());
    }

    #[tokio::test]
    async fn step_notices_ignore_error_details_and_partial_messages() {
        let mut log = EventLog::new(Box::new(InMemoryEventStore::new()));
        let secret = "token=private /internal/path\x1b]52;c;payload\x07";
        for reason in [
            ModelStepEndReason::Error(secret.into()),
            ModelStepEndReason::Cancelled,
        ] {
            let step_id = StepId::new();
            log.commit(AgentEvent::ModelStepStarted {
                step_id,
                context: None,
            })
            .await
            .unwrap();
            log.commit(AgentEvent::ModelStepEnded {
                step_id,
                reason,
                assistant_message: Some(faux_assistant_message(vec![faux_text(secret)])),
            })
            .await
            .unwrap();
        }
        log.commit(AgentEvent::ErrorOccurred {
            message: secret.into(),
            details: Some(serde_json::json!({"token": secret})),
        })
        .await
        .unwrap();
        assert_eq!(
            log.recover_with_transcript().await.unwrap().entries,
            [
                TranscriptEntry::ModelStepFailed,
                TranscriptEntry::ModelStepCancelled,
            ]
        );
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
