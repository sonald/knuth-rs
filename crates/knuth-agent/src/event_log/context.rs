//! Only sparse, deterministic replacements are needed alongside the raw
//! conversation. A model request is the projection of a committed event prefix.
use super::ConversationState;
use ai::{Message, UserContent, UserContentBlock as Block, UserMessage, UserRole};
use knuth_core::{AgentEvent, ContextPrefix, ContextRebuild, RebuildReason, StepContext};
use std::sync::Arc;

// Bump when changing the rendering of previously committed messages.
const VERSION: u32 = 1;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct SentPrefix {
    version: u32,
    tools: String,
    system: Option<Arc<str>>,
    messages: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Replacement {
    Note(&'static str),
    DropBlankBlocks,
}

fn blank(part: &Block) -> bool {
    matches!(part, Block::Text(t) if t.text.trim().is_empty())
}

const OMIT: Replacement = Replacement::Note(
    "[Earlier input omitted because it was empty or contained an invalid image.]",
);

fn historical_replacement(content: &UserContent) -> Option<Replacement> {
    let parts = match content {
        UserContent::Text(text) => return text.trim().is_empty().then_some(OMIT),
        UserContent::Blocks(parts) => parts,
    };
    // Never reissue an old instruction that was rejected with its attachment.
    if parts.iter().all(blank) || parts.iter().any(|part| {
        matches!(part, Block::Image(image) if crate::validate_prompt_image(image).is_err())
    }) {
        return Some(OMIT);
    }
    parts
        .iter()
        .any(blank)
        .then_some(Replacement::DropBlankBlocks)
}

impl ConversationState {
    pub(crate) fn model_messages(&self) -> Vec<Message> {
        let mut messages = self.messages.clone();
        for (&index, &replacement) in &self.model_notes {
            match (&mut messages[index], replacement) {
                (Message::User(user), Replacement::Note(note)) => {
                    user.content = UserContent::Text(note.into())
                }
                (Message::Assistant(reply), Replacement::Note(note)) => {
                    reply.content = vec![ai::ContentBlock::text(note)]
                }
                (
                    Message::User(UserMessage {
                        content: UserContent::Blocks(blocks),
                        ..
                    }),
                    Replacement::DropBlankBlocks,
                ) => blocks.retain(|b| !blank(b)),
                _ => unreachable!("only prompt and reply slots can be replaced"),
            }
        }
        messages
    }

    // The sole write path for historical replacements. A change to a new,
    // unsent slot does not invalidate any part of the previous request.
    pub(super) fn replace(
        &mut self,
        index: usize,
        reason: RebuildReason,
        replacement: Replacement,
    ) {
        if self.model_notes.insert(index, replacement) == Some(replacement) {
            return;
        }
        if self.sent.as_ref().is_some_and(|s| index < s.messages)
            && self.rebuild.is_none_or(|r| index < r.from)
        {
            self.rebuild = Some(ContextRebuild {
                reason,
                from: index,
            });
        }
    }

    pub(super) fn stop_prompt(&mut self, reason: RebuildReason, note: &'static str) {
        if let Some((_, index)) = self.active_prompt.take() {
            self.replace(index, reason, Replacement::Note(note));
            // A hook can have quoted the now-withdrawn instruction.
            for reminder in std::mem::take(&mut self.turn_reminders) {
                self.replace(
                    reminder,
                    reason,
                    Replacement::Note("[Earlier reminder omitted.]"),
                );
                self.last_reminder = None;
            }
        }
    }

    // Inspect the previous input once, when a new input makes it history.
    // Keep decoding off the async executor and all awaits before append, so
    // cancellation cannot separate a committed event from its projection.
    pub(super) async fn prepare_history(
        &self,
        event: &AgentEvent,
    ) -> Result<Option<(usize, Replacement)>, tokio::task::JoinError> {
        if !matches!(
            event,
            AgentEvent::AgentTurnStarted { .. } | AgentEvent::UserMessageCommitted { .. }
        ) {
            return Ok(None);
        }
        let Some(index) = self.last_input else {
            return Ok(None);
        };
        if self.model_notes.contains_key(&index) {
            return Ok(None);
        }
        let Message::User(user) = &self.messages[index] else {
            return Ok(None);
        };
        let content = &user.content;
        let replacement = if matches!(content, UserContent::Blocks(parts) if parts.iter().any(|p| matches!(p, Block::Image(_))))
        {
            let owned = content.clone();
            tokio::task::spawn_blocking(move || historical_replacement(&owned)).await?
        } else {
            historical_replacement(content)
        };
        Ok(replacement.map(|r| (index, r)))
    }

    pub(crate) fn step_context(&self, tools: &str, append: Vec<String>) -> StepContext {
        let prefix = self.sent.as_ref().map(|sent| {
            let header = if sent.version != VERSION {
                Some(RebuildReason::ProjectionVersion)
            } else if sent.system.as_deref().unwrap_or_default()
                != self.system_prompt.as_deref().unwrap_or_default()
            {
                Some(RebuildReason::SystemPrompt)
            } else if sent.tools != tools {
                Some(RebuildReason::ToolSchemas)
            } else {
                None
            };
            ContextPrefix {
                previous_messages: sent.messages,
                rebuild: header
                    .map(|reason| ContextRebuild { reason, from: 0 })
                    .or(self.rebuild),
            }
        });
        let mut text = String::new();
        for part in append.into_iter().filter(|s| !s.trim().is_empty()) {
            text.push_str("<system-reminder>");
            text.push_str(&part);
            text.push_str("</system-reminder>");
        }
        let repeated = self.last_reminder.is_some_and(|i| {
            matches!(&self.messages[i], Message::User(user) if matches!(&user.content, UserContent::Text(previous) if previous == &text))
        });
        StepContext {
            version: VERSION,
            tools_sha256: tools.into(),
            prefix,
            reminder: (!text.is_empty() && !repeated).then_some(text),
            instructions: Default::default(),
        }
    }

    pub(super) fn start_step(&mut self, context: Option<&StepContext>, timestamp: i64) {
        self.rebuild = None;
        let Some(context) = context else {
            // A legacy step could have applied arbitrary transient edits.
            self.sent = None;
            return;
        };
        self.apply_instructions(&context.instructions, timestamp);
        self.rebuild = None; // the just-committed prefix already accounts for these replacements
        if let Some(content) = &context.reminder {
            self.turn_reminders.push(self.messages.len());
            self.last_reminder = Some(self.messages.len());
            self.add_message(Message::User(UserMessage {
                role: UserRole::User,
                content: UserContent::Text(content.clone()),
                timestamp,
            }));
        }
        self.sent = Some(SentPrefix {
            version: context.version,
            system: self.system_prompt.clone(),
            tools: context.tools_sha256.clone(),
            messages: self.messages.len(),
        });
    }
}

#[cfg(test)]
mod tests;
