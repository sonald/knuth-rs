//! A replayable view over runtime events. Durable records replace streamed
//! previews. Only the client-facing representation is retained for replay.
use super::{content, discovery, s};
use ai::ContentBlock;
use knuth_agent::SessionUsage;
use knuth_core::{
    AgentEvent, LiveEvent, ModelStepEndReason, StoredEvent, ToolOutcome,
    ids::{MessageId, StepId, ToolInvocationId},
};
use s::{SessionUpdate as Update, ToolCallStatus as Status};
use serde_json::{Map, Value};
use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
};

#[derive(Default)]
pub struct Projection {
    pub next_seq: u64,
    pub inserted: HashMap<String, s::MessageId>,
    pub reason: Option<s::StopReason>,
    pub outstanding: usize,
    pub title: Option<String>,
    pub updated: Option<String>,
    pub usage: SessionUsage,
    context_tokens: Option<u64>,
    history: Vec<Update>,
    // Snapshots of the currently streaming step for an active resume.
    partial: BTreeMap<(usize, bool), (StepId, String)>,
    tools: HashMap<ToolInvocationId, Tool>,
    queued: HashMap<MessageId, ai::UserContent>,
    unfinished: bool,
}

struct Tool {
    position: usize,
    change: Option<s::DiffChange>,
    requested: bool,
}

pub fn failure() -> s::StopReason {
    // Provider diagnostics can contain headers, response bodies or credentials.
    s::StopReason::Error(
        s::ErrorStopReason::new()
            .error(s::Error::new(-32603, "Knuth could not complete this turn")),
    )
}

fn message_id(step: StepId, index: usize) -> String {
    format!("{step}-{index}")
}

fn message(step: StepId, index: usize, thought: bool, block: s::ContentBlock) -> Update {
    let id = message_id(step, index);
    if thought {
        Update::AgentThought(s::AgentThought::new(id).content(vec![block]))
    } else {
        Update::AgentMessage(s::AgentMessage::new(id).content(vec![block]))
    }
}

impl Projection {
    pub fn replay(&self) -> impl Iterator<Item = Update> + '_ {
        self.history.iter().cloned().chain(self.partial.iter().map(
            |(&(index, thought), (step, text))| message(*step, index, thought, text.clone().into()),
        ))
    }

    pub fn info(&self, user_title: Option<&str>) -> Update {
        let mut info = s::SessionInfoUpdate::new();
        if let Some(title) = user_title.or(self.title.as_deref()) {
            info = info.title(title.to_owned());
        }
        if let Some(updated) = &self.updated {
            info = info.updated_at(updated.clone());
        }
        Update::SessionInfoUpdate(info)
    }

    // Preview reports the last measured context, never cumulative usage as
    // context size. An interrupted or incomplete step invalidates the count.
    pub fn context(&self, window: u32) -> Update {
        Update::UsageUpdate(
            s::UsageUpdate::new()
                .used(self.context_tokens)
                .size((window > 0).then_some(u64::from(window))),
        )
    }

    pub fn finish_recovery(&mut self) {
        if self.unfinished {
            self.reason = Some(failure());
        }
        self.unfinished = false;
        self.outstanding = 0;
        self.partial.clear();
        self.tools.clear();
    }

    fn record(&mut self, update: Update, outgoing: &mut Vec<Update>) {
        self.history.push(update.clone());
        outgoing.push(update);
    }

    fn user(
        &mut self,
        id: MessageId,
        content: &ai::UserContent,
        data: Option<&knuth_core::ClientSubmission>,
        outgoing: &mut Vec<Update>,
    ) {
        let (blocks, key) = content::original(content, data);
        let id = s::MessageId::new(id.to_string());
        if let Some(key) = key {
            self.inserted.insert(key, id.clone());
        }
        self.record(
            Update::UserMessage(s::UserMessage::new(id).content(blocks)),
            outgoing,
        );
    }

    pub fn observe(&mut self, stored: &StoredEvent, cwd: &Path) -> Vec<Update> {
        use AgentEvent::*;
        let mut outgoing = Vec::new();
        self.next_seq = stored.stream_seq + 1;
        if !matches!(
            stored.event,
            SessionStarted { .. } | SessionEnded { .. } | SystemPromptSet { .. }
        ) {
            self.updated = Some(stored.timestamp.to_rfc3339());
        }
        match &stored.event {
            SessionStarted { .. } => self.finish_recovery(),
            MessageAccepted {
                message_id,
                content,
                ..
            } => {
                if self.history.is_empty() && self.queued.is_empty() {
                    self.title = discovery::input_title(content);
                }
                self.queued.insert(*message_id, content.clone());
            }
            PendingInputWithdrawn { message_id } => {
                self.queued.remove(message_id);
            }
            AgentTurnStarted {
                trigger_message_ids,
                content,
                submission,
                ..
            } => {
                self.unfinished = true;
                self.reason = None;
                self.context_tokens = None;
                if self.history.is_empty() && submission.is_some() {
                    self.title = discovery::input_title(content);
                }
                for id in trigger_message_ids {
                    if let Some(input) = self.queued.remove(id) {
                        self.user(*id, &input, None, &mut outgoing);
                    } else {
                        self.user(*id, content, submission.as_ref(), &mut outgoing);
                    }
                }
            }
            ModelStepEnded {
                step_id,
                assistant_message,
                reason,
            } => {
                self.partial.clear();
                self.usage.observe(&stored.event);
                self.context_tokens = None;
                self.reason = Some(match reason {
                    ModelStepEndReason::Length => s::StopReason::MaxTokens,
                    ModelStepEndReason::Error(_) => failure(),
                    ModelStepEndReason::Cancelled => s::StopReason::Cancelled,
                    _ => s::StopReason::EndTurn,
                });
                if let Some(msg) = assistant_message
                    && !matches!(
                        reason,
                        ModelStepEndReason::Error(_) | ModelStepEndReason::Cancelled
                    )
                {
                    if msg.usage.total_tokens > 0 {
                        self.context_tokens = Some(msg.usage.total_tokens);
                    }
                    for (index, block) in msg.content.iter().enumerate() {
                        let (thought, block) = match block {
                            ContentBlock::Text(text) => (false, text.text.clone().into()),
                            ContentBlock::Thinking(t) if !t.redacted => {
                                (true, t.thinking.clone().into())
                            }
                            ContentBlock::Thinking(_) => continue,
                            ContentBlock::Image(i) => (
                                false,
                                s::ContentBlock::Image(s::ImageContent::new(
                                    i.data.clone(),
                                    i.mime_type.clone(),
                                )),
                            ),
                            ContentBlock::ToolCall(_) => {
                                self.outstanding += 1;
                                // Still awaiting tools and a follow-up step.
                                self.reason = None;
                                self.context_tokens = None;
                                continue;
                            }
                        };
                        self.record(message(*step_id, index, thought, block), &mut outgoing);
                    }
                }
            }
            ToolCallProposed {
                invocation_id,
                tool_name,
                arguments,
                ..
            }
            | ToolExecutionRequested {
                invocation_id,
                tool_name,
                arguments,
                ..
            } => {
                let id = *invocation_id;
                let (call, change) = tool_call(id, cwd, tool_name, arguments);
                let position = self
                    .tools
                    .get(&id)
                    .map_or(self.history.len(), |t| t.position);
                let requested = matches!(stored.event, ToolExecutionRequested { .. });
                self.tools.insert(
                    id,
                    Tool {
                        position,
                        change,
                        requested,
                    },
                );
                let update = Update::ToolCallUpdate(call);
                if position == self.history.len() {
                    self.record(update, &mut outgoing);
                } else if self.history[position] != update {
                    self.history[position] = update.clone();
                    outgoing.push(update);
                }
            }
            ToolResultReceived {
                invocation_id,
                outcome,
                content,
                ..
            } => {
                self.outstanding = self.outstanding.saturating_sub(1);
                let status = match outcome {
                    ToolOutcome::ExecSuccess => Status::Completed,
                    ToolOutcome::Cancelled | ToolOutcome::Interrupted => Status::Cancelled,
                    _ => Status::Failed,
                };
                let mut blocks = vec![s::ToolCallContent::from(content.clone())];
                if outcome.is_success()
                    && let Some(change) = self
                        .tools
                        .get_mut(invocation_id)
                        .and_then(|t| t.change.take())
                {
                    // Knuth's receipt may be an excerpt. Report the path as a
                    // structured change and keep the excerpt out of patch.text.
                    blocks.push(s::Diff::new(vec![change]).into());
                }
                let patch = s::ToolCallUpdate::new(invocation_id.to_string())
                    .status(status)
                    .capabilities(s::ToolCallCapabilities::new())
                    .content(blocks)
                    .raw_output(Value::String(content.clone()));
                outgoing.push(self.patch(*invocation_id, patch));
                self.tools.remove(invocation_id);
            }
            // Failed and cancelled tools also emit diagnostics. Their
            // receipts, not the diagnostic, determine each tool's status.
            ErrorOccurred { .. } if self.outstanding == 0 => self.reason = Some(failure()),
            AgentTurnEnded { .. } => {
                // Context preparation and tool cancellation can end a turn
                // without a final model step. Preserve that result on replay.
                self.reason.get_or_insert(s::StopReason::Cancelled);
                self.unfinished = false;
                self.outstanding = 0;
                self.partial.clear();
            }
            _ => {}
        }
        outgoing
    }

    pub fn active_invocation(&self, call: &s::ToolCallId) -> Option<ToolInvocationId> {
        // Match the exact opaque ID advertised in this session, never the
        // provider's (possibly non-unique) tool use ID.
        self.tools
            .keys()
            .copied()
            .find(|id| id.to_string() == call.0.as_ref())
    }

    pub fn requested(&self, id: ToolInvocationId) -> Option<&s::ToolCallUpdate> {
        let tool = self.tools.get(&id).filter(|t| t.requested)?;
        match self.history.get(tool.position)? {
            Update::ToolCallUpdate(call) => Some(call),
            _ => None,
        }
    }

    fn patch(&mut self, id: ToolInvocationId, patch: s::ToolCallUpdate) -> Update {
        if let Some(tool) = self.tools.get(&id)
            && let Update::ToolCallUpdate(call) = &mut self.history[tool.position]
        {
            call.apply_update(patch.clone());
        }
        Update::ToolCallUpdate(patch)
    }

    pub fn status(&mut self, id: ToolInvocationId, status: Status) -> Update {
        self.patch(id, s::ToolCallUpdate::new(id.to_string()).status(status))
    }

    pub fn live(&mut self, event: LiveEvent) -> Option<Update> {
        use LiveEvent::*;
        let (step, index, thought, delta) = match event {
            AssistantMessageTextDelta {
                step_id,
                content_index,
                delta,
            } => (step_id, content_index, false, delta),
            AssistantMessageThinkingDelta {
                step_id,
                content_index,
                delta,
            } => (step_id, content_index, true, delta),
            ToolExecutionUpdated {
                invocation_id: id,
                snapshot,
                ..
            } if self.tools.contains_key(&id) => {
                let patch = s::ToolCallUpdate::new(id.to_string())
                    .status(Status::InProgress)
                    .content(vec![s::ToolCallContent::from(snapshot)]);
                return Some(self.patch(id, patch));
            }
            _ => return None,
        };
        self.partial
            .entry((index, thought))
            .or_insert_with(|| (step, String::new()))
            .1
            .push_str(&delta);
        let chunk = s::ContentChunk::new(delta.into(), message_id(step, index));
        Some(if thought {
            Update::AgentThoughtChunk(chunk)
        } else {
            Update::AgentMessageChunk(chunk)
        })
    }
}

fn tool_call(
    id: ToolInvocationId,
    cwd: &Path,
    name: &str,
    args: &Map<String, Value>,
) -> (s::ToolCallUpdate, Option<s::DiffChange>) {
    use s::ToolKind::*;
    let kind = match name {
        "read_file" | "read_output" | "skill" => Read,
        "grep" | "glob" | "list_dir" => Search,
        "write_file" | "edit_file" => Edit,
        "bash" | "python_exec" => Execute,
        _ => Other,
    };
    let path: Option<PathBuf> = args
        .get("path")
        .and_then(Value::as_str)
        .map(|p| cwd.join(p));
    let mut call = s::ToolCallUpdate::new(id.to_string())
        .name(name.to_owned())
        .title(name.to_owned())
        .kind(kind)
        .status(Status::Pending)
        .capabilities(s::ToolCallCapabilities::new().cancel(s::ToolCallCancelCapabilities::new()))
        .raw_input(Value::Object(args.clone()));
    if let Some(command) = args
        .get("command")
        .or_else(|| args.get("code"))
        .and_then(Value::as_str)
        .and_then(discovery::title)
    {
        call = call.title(format!("{name} {command}"));
    }
    let mut change = None;
    if let Some(path) = path {
        call = call
            .title(format!("{name} {}", path.display()))
            .locations(vec![s::ToolCallLocation::new(path.clone())]);
        change = match name {
            "write_file" if args.get("overwrite") != Some(&Value::Bool(true)) => {
                Some(s::DiffChange::add(path))
            }
            "write_file" | "edit_file" => Some(s::DiffChange::modify(path)),
            _ => None,
        };
    }
    (call, change)
}
