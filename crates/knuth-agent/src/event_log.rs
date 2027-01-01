mod context;
mod diff;
mod instructions;
pub use diff::diff_excerpt;
pub(crate) use instructions::ActiveInstructions;
pub(crate) mod execution;
mod recovery;
mod step_tools;
mod transcript;

pub use recovery::*;
pub use transcript::{
    InputEcho, ResumeTranscript, TranscriptEntry, committed_tool_summary, file_mutation_summary,
    is_file_mutation, with_output_notice,
};

use ai::{Message, ToolResultMessage, ToolResultRole, UserContentBlock, UserMessage, UserRole};
use context::{Replacement, SentPrefix};
use knuth_core::{
    AgentEvent, AgentSubscription, ContextRebuild, EventChain, EventStore, EventStoreError,
    LiveEvent, ModelStepEndReason, RebuildReason, SessionEvent, StoredEvent, UserMessageIntent,
    ids::{MessageId, TurnId},
};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    sync::Arc,
};
use tokio::sync::mpsc;
use tokio::sync::mpsc::error::TrySendError;
use tracing::debug;

/// Reserved when budgeting failed tool results for the model.
pub const TOOL_ERROR_PREFIX: &str = "Tool call failed with details: \n";

/// Append-only session log.
///
/// Owns the three things that must stay in sync on every durable event:
/// storage (`EventStore`), projected agent state, and fan-out to subscribers.
/// Only `commit` appends events. Recovery rebuilds state without publishing.
///
/// Live events take the separate, weaker [`EventLog::publish_live`] path: they
/// reach subscribers only, so they can never influence storage or the
/// conversation.
#[derive(Debug)]
pub struct EventLog {
    store: Box<dyn EventStore>,
    subscriptions: Vec<mpsc::Sender<SessionEvent>>,
    state: AgentState,
    #[cfg(test)]
    pub(crate) checked_prefixes: Option<mpsc::UnboundedSender<(u64, usize, bool)>>,
}

impl EventLog {
    pub fn new(store: Box<dyn EventStore>) -> Self {
        Self {
            store,
            subscriptions: Vec::new(),
            state: AgentState::default(),
            #[cfg(test)]
            checked_prefixes: None,
        }
    }

    /// Replay once into a fresh projection. A read or admission failure leaves the live state intact.
    pub(crate) async fn recover(&mut self) -> Result<(), EventStoreError> {
        let state = self.replay_candidate().await?;
        self.install_recovered(state)
    }

    pub(crate) async fn recover_observing(
        &mut self,
        mut observe: impl FnMut(&StoredEvent),
    ) -> Result<(), EventStoreError> {
        let state = self.replay_with(|event, _| observe(event)).await?;
        self.install_recovered(state)
    }

    pub(crate) async fn recover_with_transcript(
        &mut self,
    ) -> Result<ResumeTranscript, EventStoreError> {
        let mut transcript = ResumeTranscript::default();
        let state = self
            .replay_with(|stored, pending| transcript.observe(stored, pending))
            .await?;
        self.install_recovered(state)?;
        transcript.unconfirmed_turn_starts = self
            .state
            .execution
            .unresolved_turns()
            .map(|turn| turn.started)
            .collect();
        transcript.pending = self
            .pending_inputs()
            .iter()
            .map(InputEcho::from_pending)
            .collect();
        Ok(transcript)
    }

    fn install_recovered(&mut self, state: AgentState) -> Result<(), EventStoreError> {
        state
            .step_tools
            .check_recovery()
            .map_err(|block| EventStoreError::OpenFailed(block.to_string()))?;
        self.state = state;
        Ok(())
    }

    /// Build evidence even for a log that cannot be opened for execution.
    pub(crate) async fn replay_candidate(&self) -> Result<AgentState, EventStoreError> {
        self.replay_with(|_, _| {}).await
    }

    // Inspection also needs the positions of receipts rejected by the protocol reducer.
    async fn replay_with(
        &self,
        mut observe: impl FnMut(&StoredEvent, &VecDeque<PendingInput>),
    ) -> Result<AgentState, EventStoreError> {
        const PAGE_SIZE: usize = 128;
        let mut state = AgentState::default();
        let mut chain = EventChain::default();
        loop {
            let page = self.store.range(chain.next_seq(), PAGE_SIZE).await?;
            if page.is_empty() {
                break;
            }
            for stored in page {
                chain.verify_next(&stored)?;
                // The turn start consumes its original inputs during apply_event.
                observe(&stored, &state.pending.queue);
                let history = state
                    .conversation
                    .prepare_history(&stored.event)
                    .await
                    .map_err(|e| EventStoreError::OpenFailed(e.to_string()))?;
                state.apply_event(&stored, history);
            }
        }
        Ok(state)
    }

    pub async fn commit(&mut self, event: AgentEvent) -> Result<StoredEvent, EventStoreError> {
        let history = self
            .state
            .conversation
            .prepare_history(&event)
            .await
            .map_err(|e| EventStoreError::AppendFailed(e.to_string()))?;
        let stored = self.store.append(event).await?;
        self.state.apply_event(&stored, history);
        #[cfg(test)]
        if let Some(checked) = &self.checked_prefixes {
            checked
                .send(tests::check_prefix(self, stored.stream_seq).await)
                .unwrap();
        }
        self.notify_subscriptions(SessionEvent::Durable(stored.clone()));
        Ok(stored)
    }

    /// Fans a progress notification out to subscribers without persisting it.
    pub fn publish_live(&mut self, event: LiveEvent) {
        if matches!(
            event,
            LiveEvent::ToolArgumentPreviews { .. } | LiveEvent::ToolExecutionUpdated { .. }
        ) {
            self.subscriptions.retain(|tx| {
                if tx.capacity() == tx.max_capacity() {
                    let _ = tx.try_send(SessionEvent::Live(event.clone()));
                }
                !tx.is_closed()
            });
            return;
        }
        self.notify_subscriptions(SessionEvent::Live(event));
    }

    /// The actor cannot commit between reading the tail and installing the
    /// subscriber. Only durable events can be recovered after a slow consumer
    /// loses its live receiver. Never feed them into the live event budget.
    pub(crate) async fn subscribe_from(
        &mut self,
        buffer: usize,
        from_seq: Option<u64>,
    ) -> Result<AgentSubscription, EventStoreError> {
        let Some(mut next) = from_seq else {
            return Ok(self.subscribe(buffer));
        };
        let mut history = VecDeque::new();
        loop {
            let page = self.store.range(next, 128).await?;
            if page.is_empty() {
                break;
            }
            for event in page {
                if event.stream_seq != next {
                    return Err(EventStoreError::RangeFailed(format!(
                        "Expected event {next}"
                    )));
                }
                next = next.checked_add(1).ok_or_else(|| {
                    EventStoreError::RangeFailed("event sequence overflow".into())
                })?;
                history.push_back(event);
            }
        }
        Ok(self.subscribe(buffer).with_history(history))
    }

    pub fn subscribe(&mut self, buffer: usize) -> AgentSubscription {
        // Only enqueue previews on an empty channel. At most one can be
        // outstanding, so one extra slot preserves the original event budget.
        let (tx, rx) = mpsc::channel(buffer + 1);
        self.subscriptions.push(tx);
        AgentSubscription::new(rx)
    }

    pub fn system_prompt(&self) -> &str {
        self.committed_system_prompt().unwrap_or_default()
    }

    /// An explicitly empty prompt is distinct from a missing SystemPromptSet.
    pub(crate) fn committed_system_prompt(&self) -> Option<&str> {
        self.state.conversation.system_prompt.as_deref()
    }

    pub(crate) fn usage(&self) -> SessionUsage {
        self.state.usage
    }

    pub fn messages(&self) -> &[Message] {
        &self.state.conversation.messages
    }

    pub(crate) fn conversation(&self) -> &ConversationState {
        &self.state.conversation
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn step_tools(&self) -> &step_tools::StepToolProgressIndex {
        &self.state.step_tools
    }

    pub(crate) fn pending_inputs(&self) -> &VecDeque<PendingInput> {
        &self.state.pending.queue
    }

    fn notify_subscriptions(&mut self, event: SessionEvent) {
        self.subscriptions
            .retain_mut(|s| match s.try_send(event.clone()) {
                Ok(_) => true,
                Err(TrySendError::Full(e)) => {
                    debug!("EventLog: subscription is full, dropping it (event: {})", e);
                    false
                }
                Err(TrySendError::Closed(e)) => {
                    debug!("EventLog: subscription closed, dropping it (event: {})", e);
                    false
                }
            });
    }
}

/// Logical prefix comparisons at dispatch, independent of provider usage.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PrefixUsage {
    pub comparisons: u64,
    pub intact: u64,
    pub previous_messages: u64,
    pub retained_messages: u64,
    pub last_rebuild: Option<ContextRebuild>,
}

impl PrefixUsage {
    fn observe(&mut self, prefix: knuth_core::ContextPrefix) {
        self.comparisons += 1;
        let previous = prefix.previous_messages as u64;
        self.previous_messages = self.previous_messages.saturating_add(previous);
        let retained = if let Some(rebuild) = prefix.rebuild {
            self.last_rebuild = Some(rebuild);
            previous.min(rebuild.from as u64)
        } else {
            self.intact += 1;
            previous
        };
        self.retained_messages = self.retained_messages.saturating_add(retained);
    }
}

/// Cumulative provider-reported tokens, not a context-window or billing estimate.
/// A provider can omit usage, including when a stream fails.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SessionUsage {
    pub steps: u64,
    pub reported: u64,
    pub with_input: u64,
    pub prefix: PrefixUsage,
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub total: u64,
}

impl SessionUsage {
    pub fn input_tokens(&self) -> u128 {
        u128::from(self.input) + u128::from(self.cache_read) + u128::from(self.cache_write)
    }

    /// Token-weighted across completed steps. Writes are misses.
    pub fn cache_hit_rate(&self) -> Option<f64> {
        let input = self.input_tokens();
        if input == 0 {
            return None;
        }
        Some(self.cache_read as f64 / input as f64)
    }

    pub fn observe(&mut self, event: &AgentEvent) {
        if let AgentEvent::ModelStepStarted {
            context: Some(context),
            ..
        } = event
            && let Some(prefix) = context.prefix
        {
            self.prefix.observe(prefix);
        }
        let AgentEvent::ModelStepEnded {
            assistant_message, ..
        } = event
        else {
            return;
        };
        self.steps += 1;
        let Some(message) = assistant_message else {
            return;
        };
        let usage = &message.usage;
        if usage.input != 0 || usage.cache_read != 0 || usage.cache_write != 0 {
            self.with_input += 1;
        }
        let total = if usage.total_tokens != 0 {
            usage.total_tokens
        } else {
            usage
                .input
                .saturating_add(usage.output)
                .saturating_add(usage.cache_read)
                .saturating_add(usage.cache_write)
        };
        if total != 0 {
            self.reported += 1;
        }
        self.input = self.input.saturating_add(usage.input);
        self.output = self.output.saturating_add(usage.output);
        self.cache_read = self.cache_read.saturating_add(usage.cache_read);
        self.cache_write = self.cache_write.saturating_add(usage.cache_write);
        self.total = self.total.saturating_add(total);
    }
}

/// All state derived from the session stream. No I/O or runtime handles.
#[derive(Debug, Default)]
pub(crate) struct AgentState {
    pub(crate) step_tools: step_tools::StepToolProgressIndex,
    pub(crate) execution: execution::ExecutionProgress,
    usage: SessionUsage,
    conversation: ConversationState,
    pending: PendingInputs,
}

impl AgentState {
    fn apply_event(&mut self, stored: &StoredEvent, history: Option<(usize, Replacement)>) {
        if let Some((index, replacement)) = history {
            self.conversation
                .replace(index, RebuildReason::InvalidHistory, replacement);
        }
        self.usage.observe(&stored.event);
        self.conversation.apply_event(stored);
        self.pending.apply_event(stored);
        // Result evidence refers to the just-appended conversation message.
        self.step_tools
            .apply_event(stored, &self.conversation.messages);
        self.execution.apply_event(stored, &self.step_tools);
    }
}

#[derive(Debug, Clone)]
pub struct PendingInput {
    pub message_id: MessageId,
    pub content: ai::UserContent,
    pub intent: UserMessageIntent,
    pub accepted_at: chrono::DateTime<chrono::Utc>,
}

/// Typed details of an input dispatch error in `AgentEvent::ErrorOccurred`.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DispatchFailure {
    pub message_ids: Vec<MessageId>,
    pub turn_id: TurnId,
}

#[derive(Debug, Default)]
struct PendingInputs {
    queue: VecDeque<PendingInput>,
    // A duplicate acceptance must not resurrect an input that has left the queue.
    seen: HashSet<MessageId>,
}

impl PendingInputs {
    fn apply_event(&mut self, stored: &StoredEvent) {
        match &stored.event {
            AgentEvent::MessageAccepted {
                message_id,
                content,
                intent,
            } => {
                if self.seen.insert(*message_id) {
                    self.queue.push_back(PendingInput {
                        message_id: *message_id,
                        content: content.clone(),
                        intent: *intent,
                        accepted_at: stored.timestamp,
                    });
                }
            }
            AgentEvent::AgentTurnStarted {
                trigger_message_ids,
                ..
            } => {
                for &id in trigger_message_ids {
                    self.remove(id);
                }
            }
            AgentEvent::UserMessageCommitted { message_id, .. }
            | AgentEvent::PendingInputWithdrawn { message_id } => self.remove(*message_id),
            AgentEvent::ErrorOccurred {
                details: Some(details),
                ..
            } => {
                let Ok(failure) = DispatchFailure::deserialize(details) else {
                    return;
                };
                for id in failure.message_ids {
                    self.remove(id);
                }
            }
            _ => {}
        }
    }

    fn remove(&mut self, id: MessageId) {
        self.seen.insert(id);
        if let Some(index) = self.queue.iter().position(|input| input.message_id == id) {
            self.queue.remove(index);
        }
    }
}

/// Keep the full conversation for replay and tool evidence. An interrupted
/// request must not become an unanswered instruction in the next model step.
#[derive(Debug, Default)]
pub(crate) struct ConversationState {
    messages: Vec<Message>,
    system_prompt: Option<Arc<str>>,
    active_prompt: Option<(TurnId, usize)>,
    model_notes: BTreeMap<usize, Replacement>,
    pub(crate) instructions: ActiveInstructions,
    last_input: Option<usize>,
    last_reminder: Option<usize>,
    turn_reminders: Vec<usize>,
    sent: Option<SentPrefix>,
    rebuild: Option<ContextRebuild>,
    rebuilt_history: bool,
}

impl ConversationState {
    const CANCELLED: &str = "[Previous request cancelled. Do not continue it.]";
    const FAILED: &str = "[Previous request failed. Do not retry it.]";
    const FAILED_AFTER_TOOLS: &str = "[The model response failed after tool use. \
        This turn's user instruction was omitted, so requirements may have changed. \
        Do not retry it or undo completed work just because the instruction is missing. \
        If a decision depends on it, confirm the current requirement with the user.]";

    pub(crate) fn rebuilt_history(&self) -> bool {
        self.rebuilt_history || !self.model_notes.is_empty()
    }

    fn has_reply_or_call(message: &ai::AssistantMessage) -> bool {
        message.content.iter().any(|part| match part {
            ai::ContentBlock::Thinking(_) => false,
            ai::ContentBlock::Text(t) => !t.text.trim().is_empty(),
            ai::ContentBlock::Image(_) | ai::ContentBlock::ToolCall(_) => true,
        })
    }

    fn add_message(&mut self, message: Message) {
        self.messages.push(message);
    }

    fn apply_event(&mut self, event: &StoredEvent) {
        match &event.event {
            AgentEvent::SessionStarted { .. } => {
                // Recovery reconstructs the tools from today's registry. Their
                // original definitions are not part of the saved conversation.
                self.rebuilt_history |= !self.messages.is_empty();
                self.active_prompt = None;
            }
            AgentEvent::SessionEnded { .. } => {
                // An unconfirmed turn after process loss is not a cancellation.
                self.active_prompt = None;
            }
            AgentEvent::ErrorOccurred {
                details: Some(details),
                ..
            } if details["phase"] == "project_instructions"
                && self
                    .active_prompt
                    .is_some_and(|(id, _)| details["turn_id"] == serde_json::json!(id)) =>
            {
                // Failed preparation has no ModelStepStarted. Classify it before
                // AgentTurnEnded applies the default cancellation handling.
                self.stop_prompt(
                    RebuildReason::Failed,
                    "[Previous request failed while loading project instructions. Do not retry it or undo completed work. Check tool results before continuing.]",
                );
            }
            AgentEvent::ModelStepStarted { context, .. } => {
                self.start_step(context.as_ref(), event.timestamp.timestamp_millis());
            }
            AgentEvent::ModelStepEnded {
                reason,
                assistant_message,
                ..
            } => {
                match reason {
                    ModelStepEndReason::Cancelled => {
                        return self.stop_prompt(RebuildReason::Cancelled, Self::CANCELLED);
                    }
                    ModelStepEndReason::Error(_) => {
                        let used_tools = self.active_prompt.is_some_and(|(_, start)| {
                            self.messages[start..]
                                .iter()
                                .any(|message| matches!(message, Message::ToolResult(_)))
                        });
                        return self.stop_prompt(
                            RebuildReason::Failed,
                            if used_tools {
                                Self::FAILED_AFTER_TOOLS
                            } else {
                                Self::FAILED
                            },
                        );
                    }
                    ModelStepEndReason::Length
                        if !assistant_message
                            .as_ref()
                            .is_some_and(Self::has_reply_or_call) =>
                    {
                        // With no visible reply, even a partial reasoning item can
                        // carry the abandoned plan forward. Keep both slots stable.
                        self.stop_prompt(
                            RebuildReason::Truncated,
                            "[Previous request truncated. Do not retry it.]",
                        );
                        if assistant_message.is_some() {
                            self.replace(
                                self.messages.len(),
                                RebuildReason::Truncated,
                                Replacement::Note("[No answer was produced.]"),
                            );
                        }
                    }
                    ModelStepEndReason::Success | ModelStepEndReason::Length => {
                        self.active_prompt = None;
                    }
                    ModelStepEndReason::ToolUse => {}
                }
                if let Some(message) = assistant_message {
                    self.add_message(Message::Assistant(message.clone()));
                }
            }
            AgentEvent::AgentTurnEnded { turn_id } => {
                // Stopping during context preparation or a tool batch ends the
                // turn without a final model step. Individual tool cancellations
                // still continue to a model step before the turn ends.
                if self
                    .active_prompt
                    .is_some_and(|(active, _)| active == *turn_id)
                {
                    self.stop_prompt(RebuildReason::Cancelled, Self::CANCELLED);
                }
            }
            AgentEvent::AgentTurnStarted { content, .. }
            | AgentEvent::UserMessageCommitted { content, .. } => {
                if let AgentEvent::AgentTurnStarted { turn_id, .. } = &event.event {
                    self.turn_reminders.clear();
                    self.active_prompt = Some((*turn_id, self.messages.len()));
                }
                self.last_input = Some(self.messages.len());
                self.add_message(Message::User(UserMessage {
                    role: UserRole::User,
                    content: content.clone(),
                    timestamp: event.timestamp.timestamp_millis(),
                }));
            }
            AgentEvent::ToolResultReceived {
                tool_call_id,
                tool_name,
                outcome,
                content,
                ..
            } => {
                // Error details go into the content so every provider sees them,
                // and the flag is set too for providers that carry it natively
                // (e.g. Anthropic's tool_result.is_error).
                let is_error = !outcome.is_success();
                let result_text = if is_error {
                    format!("{TOOL_ERROR_PREFIX}{content}")
                } else {
                    content.clone()
                };

                let content = vec![UserContentBlock::text(result_text)];
                self.add_message(Message::ToolResult(ToolResultMessage {
                    role: ToolResultRole::ToolResult,
                    tool_call_id: tool_call_id.clone(),
                    tool_name: tool_name.clone(),
                    content,
                    details: None,
                    is_error,
                    timestamp: event.timestamp.timestamp_millis(),
                }));
            }
            AgentEvent::SystemPromptSet { prompt } => {
                self.rebuilt_history |=
                    !self.messages.is_empty() && self.system_prompt.as_deref() != Some(prompt);
                self.system_prompt = Some(Arc::from(prompt.as_str()));
            }
            _ => {}
        }
    }
}

impl std::fmt::Display for ConversationState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ConversationState (system_prompt: {} chars, {} messages)",
            self.system_prompt.as_deref().map_or(0, str::len),
            self.messages.len()
        )?;
        for (i, message) in self.messages.iter().enumerate() {
            write!(f, "\n  [{i}] {message}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;
    use knuth_core::{
        InMemoryEventStore, ToolOutcome,
        ids::{StepId, ToolInvocationId},
    };

    fn mk_log() -> EventLog {
        EventLog::new(Box::new(InMemoryEventStore::new()))
    }

    #[tokio::test]
    async fn session_usage_counts_each_committed_step_once_including_on_replay() {
        use ai::providers::faux::{faux_assistant_message, faux_text};
        let mut log = mk_log();
        let mut subscriber = log.subscribe(10);
        let mut visible = SessionUsage::default();
        for total in [Some(20), Some(0), None] {
            let step_id = StepId::new();
            let assistant_message = total.map(|total_tokens| {
                let mut msg = faux_assistant_message(vec![faux_text("ok")]);
                msg.usage = ai::Usage {
                    input: 8,
                    output: 6,
                    cache_read: 4,
                    cache_write: 2,
                    total_tokens,
                    ..Default::default()
                };
                msg
            });
            log.commit(AgentEvent::ModelStepStarted {
                step_id,
                context: None,
            })
            .await
            .unwrap();
            log.commit(AgentEvent::ModelStepEnded {
                step_id,
                reason: if assistant_message.is_some() {
                    ModelStepEndReason::Success
                } else {
                    ModelStepEndReason::Cancelled
                },
                assistant_message,
            })
            .await
            .unwrap();
            for _ in 0..2 {
                visible.observe(&subscriber.next().await.unwrap().as_durable().unwrap().event);
            }
        }
        assert_eq!(
            visible,
            SessionUsage {
                steps: 3,
                reported: 2,
                with_input: 2,
                prefix: PrefixUsage::default(),
                input: 16,
                output: 12,
                cache_read: 8,
                cache_write: 4,
                total: 40
            }
        );
        assert_eq!(visible.input_tokens(), 28);
        assert_eq!(visible.cache_hit_rate(), Some(8.0 / 28.0));
        assert_eq!(log.usage(), visible);
        assert_eq!(log.replay_candidate().await.unwrap().usage, visible);
    }

    pub(super) async fn check_prefix(log: &EventLog, seq: u64) -> (u64, usize, bool) {
        use serde_json::to_value;

        // The sole writer is still in commit, after apply. Verify the tail as well.
        let live = &log.state;
        let mut tail = None;
        let replay = log
            .replay_with(|e, _| tail = Some(e.stream_seq))
            .await
            .unwrap();
        assert_eq!(tail, Some(seq));
        assert_eq!(
            live.conversation.system_prompt,
            replay.conversation.system_prompt
        );
        assert_eq!(
            to_value(&live.conversation.messages).unwrap(),
            to_value(&replay.conversation.messages).unwrap()
        );
        assert_eq!(
            live.conversation.active_prompt,
            replay.conversation.active_prompt
        );
        assert_eq!(
            live.conversation.model_notes,
            replay.conversation.model_notes
        );
        assert_eq!(
            live.conversation.rebuilt_history(),
            replay.conversation.rebuilt_history()
        );
        assert_eq!(
            live.conversation.instructions,
            replay.conversation.instructions
        );
        assert_eq!(live.conversation.sent, replay.conversation.sent);
        assert_eq!(live.conversation.rebuild, replay.conversation.rebuild);
        assert_eq!(live.conversation.last_input, replay.conversation.last_input);
        assert_eq!(
            live.conversation.last_reminder,
            replay.conversation.last_reminder
        );
        assert_eq!(
            live.conversation.turn_reminders,
            replay.conversation.turn_reminders
        );
        assert_eq!(
            to_value(live.conversation.model_messages()).unwrap(),
            to_value(replay.conversation.model_messages()).unwrap()
        );
        assert_eq!(live.usage, replay.usage);
        assert_eq!(live.pending.seen, replay.pending.seen);
        assert_eq!(live.pending.queue.len(), replay.pending.queue.len());
        for (a, b) in live.pending.queue.iter().zip(&replay.pending.queue) {
            assert_eq!(a.message_id, b.message_id);
            assert_eq!(a.intent, b.intent);
            assert_eq!(a.accepted_at, b.accepted_at);
            assert_eq!(to_value(&a.content).unwrap(), to_value(&b.content).unwrap());
        }
        assert_eq!(live.step_tools, replay.step_tools);
        assert_eq!(live.execution, replay.execution);
        // Observe what reopening would do, without applying the gate to live work.
        (
            seq,
            live.pending.queue.len(),
            replay.step_tools.check_recovery().is_ok(),
        )
    }

    #[tokio::test]
    async fn stopped_before_the_first_step_is_distinct_from_a_lost_process() {
        let mut log = mk_log();
        for (text, stopped) in [
            ("lost work", false),
            ("withdrawn task", true),
            ("current", false),
        ] {
            log.commit(AgentEvent::SessionStarted {
                session_id: Default::default(),
            })
            .await
            .unwrap();
            let turn_id = TurnId::new();
            log.commit(AgentEvent::AgentTurnStarted {
                turn_id,
                trigger_message_ids: vec![MessageId::new()],
                content: ai::UserContent::Text(text.into()),
                submission: None,
            })
            .await
            .unwrap();
            if stopped {
                log.commit(AgentEvent::AgentTurnEnded { turn_id })
                    .await
                    .unwrap();
            }
        }
        let sent = serde_json::to_value(log.conversation().model_messages()).unwrap();
        assert_eq!(sent[0]["content"], "lost work");
        assert_ne!(sent[1]["content"], "withdrawn task");
        assert_eq!(sent[2]["content"], "current");
        log.recover().await.unwrap();
        assert_eq!(
            serde_json::to_value(log.conversation().model_messages()).unwrap(),
            sent
        );
        assert_eq!(
            serde_json::to_value(log.messages()).unwrap()[1]["content"],
            "withdrawn task"
        );
    }

    #[tokio::test]
    async fn truncation_before_visible_output_does_not_reissue_unanswered_instructions() {
        use ai::providers::faux::{faux_assistant_message, faux_text, faux_thinking};

        let mut log = mk_log();
        for (input, blocks) in [
            (
                "create old.txt",
                vec![faux_thinking("abandoned plan"), faux_text(" \n")],
            ),
            ("write a poem", vec![faux_text("the first line")]),
        ] {
            let turn_id = TurnId::new();
            let step_id = StepId::new();
            log.commit(AgentEvent::AgentTurnStarted {
                turn_id,
                trigger_message_ids: vec![MessageId::new()],
                content: ai::UserContent::Text(input.into()),
                submission: None,
            })
            .await
            .unwrap();
            log.commit(AgentEvent::ModelStepStarted {
                step_id,
                context: None,
            })
            .await
            .unwrap();
            let mut reply = faux_assistant_message(blocks);
            reply.stop_reason = ai::StopReason::Length;
            log.commit(AgentEvent::ModelStepEnded {
                step_id,
                reason: ModelStepEndReason::Length,
                assistant_message: Some(reply),
            })
            .await
            .unwrap();
            log.commit(AgentEvent::AgentTurnEnded { turn_id })
                .await
                .unwrap();
        }
        let sent = serde_json::to_string(&log.conversation().model_messages()).unwrap();
        assert!(!sent.contains("old.txt") && !sent.contains("abandoned plan"));
        assert!(sent.contains("write a poem") && sent.contains("the first line"));
        log.recover().await.unwrap();
        assert_eq!(
            serde_json::to_string(&log.conversation().model_messages()).unwrap(),
            sent
        );
        let original = serde_json::to_string(log.messages()).unwrap();
        assert!(original.contains("old.txt") && original.contains("abandoned plan"));
        assert_eq!(log.usage().steps, 2);
    }

    #[tokio::test]
    async fn prompt_presence_and_last_value_survive_replay() {
        let mut log = mk_log();
        log.recover().await.unwrap();
        assert_eq!(log.committed_system_prompt(), None);
        assert_eq!(log.system_prompt(), "");
        for prompt in ["P0", "P1", ""] {
            log.commit(AgentEvent::SystemPromptSet {
                prompt: prompt.into(),
            })
            .await
            .unwrap();
            assert_eq!(log.committed_system_prompt(), Some(prompt));
            log.recover().await.unwrap();
            assert_eq!(log.committed_system_prompt(), Some(prompt));
        }
    }

    #[derive(Debug, Default)]
    struct PagedStore {
        inner: InMemoryEventStore,
        reads: std::sync::Arc<std::sync::Mutex<Vec<u64>>>,
        fail_second_page: bool,
    }

    #[async_trait::async_trait]
    impl EventStore for PagedStore {
        async fn append(&self, event: AgentEvent) -> Result<StoredEvent, EventStoreError> {
            self.inner.append(event).await
        }

        async fn range(
            &self,
            from: u64,
            limit: usize,
        ) -> Result<Vec<StoredEvent>, EventStoreError> {
            self.reads.lock().unwrap().push(from);
            if self.fail_second_page && from > 0 {
                return Err(EventStoreError::RangeFailed("second page".into()));
            }
            // A store may return fewer records than requested.
            self.inner.range(from, limit.min(2)).await
        }
    }

    #[tokio::test]
    async fn recovery_projects_every_page_once_without_publishing_or_appending() {
        use futures::FutureExt;

        let store = PagedStore::default();
        let reads = store.reads.clone();
        let mut log = EventLog::new(Box::new(store));
        let done = MessageId::new();
        let pending = MessageId::new();
        let accept = |message_id| AgentEvent::MessageAccepted {
            message_id,
            content: ai::UserContent::Text("input".into()),
            intent: UserMessageIntent::Normal,
        };
        for event in [
            AgentEvent::SystemPromptSet {
                prompt: "brief".into(),
            },
            accept(done),
            accept(pending),
            AgentEvent::UserMessageCommitted {
                message_id: done,
                content: ai::UserContent::Text("input".into()),
                intent: UserMessageIntent::Normal,
            },
            accept(done),
        ] {
            log.commit(event).await.unwrap();
        }

        let live = std::mem::take(&mut log.state);
        assert_eq!(live.pending.queue.len(), 1);
        assert_eq!(live.pending.queue[0].message_id, pending);
        let mut sub = log.subscribe(4);
        for with_history in [false, true] {
            if with_history {
                let history = log.recover_with_transcript().await.unwrap();
                assert!(history.entries.is_empty());
                assert_eq!(history.pending.len(), 1);
            } else {
                log.recover().await.unwrap();
            }
            assert_eq!(*reads.lock().unwrap(), [0, 2, 4, 5]);
            reads.lock().unwrap().clear();
            assert_eq!(log.system_prompt(), "brief");
            assert_eq!(
                serde_json::to_value(log.messages()).unwrap(),
                serde_json::to_value(&live.conversation.messages).unwrap()
            );
            assert_eq!(log.pending_inputs().len(), 1);
            assert_eq!(log.pending_inputs()[0].message_id, pending);
            assert_eq!(log.state.pending.seen, live.pending.seen);
            assert!(sub.next().now_or_never().is_none());
        }
        let next = log.commit(accept(done)).await.unwrap();
        assert_eq!(next.stream_seq, 5);
        assert_eq!(log.pending_inputs().len(), 1);
    }

    #[tokio::test]
    async fn recovery_failure_on_later_page_keeps_the_entire_live_state() {
        let mut log = EventLog::new(Box::new(PagedStore {
            fail_second_page: true,
            ..Default::default()
        }));
        let id = MessageId::new();
        let step_id = knuth_core::ids::StepId::new();
        for event in [
            AgentEvent::SystemPromptSet {
                prompt: "early".into(),
            },
            AgentEvent::MessageAccepted {
                message_id: id,
                content: ai::UserContent::Text("queued".into()),
                intent: UserMessageIntent::Normal,
            },
            AgentEvent::PendingInputWithdrawn { message_id: id },
            AgentEvent::ModelStepStarted {
                step_id,
                context: None,
            },
            AgentEvent::SystemPromptSet {
                prompt: "latest".into(),
            },
        ] {
            log.commit(event).await.unwrap();
        }
        assert!(matches!(
            log.recover().await,
            Err(EventStoreError::RangeFailed(_))
        ));
        assert!(log.pending_inputs().is_empty());
        assert_eq!(log.system_prompt(), "latest");
        assert!(log.step_tools().step(step_id).is_some());
    }

    #[tokio::test]
    async fn commit_projects_into_conversation() {
        let mut log = mk_log();

        log.commit(AgentEvent::SystemPromptSet {
            prompt: "be brief".to_string(),
        })
        .await
        .unwrap();
        log.commit(AgentEvent::UserMessageCommitted {
            message_id: MessageId::new(),
            content: ai::UserContent::Blocks(vec![UserContentBlock::text("hi")]),
            intent: UserMessageIntent::Normal,
        })
        .await
        .unwrap();

        assert_eq!(log.system_prompt(), "be brief");
        assert_eq!(log.messages().len(), 1);
    }

    #[tokio::test]
    async fn commit_fans_out_to_subscribers() {
        let mut log = mk_log();
        let mut sub = log.subscribe(4);

        let stored = log
            .commit(AgentEvent::SystemPromptSet {
                prompt: "p".to_string(),
            })
            .await
            .unwrap();

        let received = sub.next().await.expect("subscriber should receive event");
        let received = received.as_durable().expect("committed events are durable");
        assert_eq!(received.stream_seq, stored.stream_seq);
        assert_eq!(received.hash, stored.hash);
    }

    #[tokio::test]
    async fn tool_progress_cannot_crowd_out_the_receipt() {
        let mut log = mk_log();
        let mut slow = log.subscribe(1);
        let step_id = StepId::new();
        let invocation_id = knuth_core::ids::ToolInvocationId::new();
        for _ in 0..1000 {
            log.publish_live(LiveEvent::ToolExecutionUpdated {
                step_id,
                invocation_id,
                tool_call_id: "x".into(),
                snapshot: "noise".into(),
            });
        }
        log.commit(AgentEvent::ToolResultReceived {
            invocation_id,
            tool_call_id: "x".into(),
            tool_name: "bash".into(),
            outcome: knuth_core::ToolOutcome::ExecSuccess,
            content: "done".into(),
        })
        .await
        .unwrap();
        assert!(slow.next().await.unwrap().as_live().is_some());
        assert!(
            matches!(&slow.next().await.unwrap().as_durable().unwrap().event,AgentEvent::ToolResultReceived{content,..} if content=="done")
        );
        assert_eq!(log.subscriptions.len(), 1);
        assert_eq!(log.store.range(0, 5).await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn preview_bursts_preserve_the_full_subscription_budget() {
        let mut log = mk_log();
        let mut slow = log.subscribe(2);
        let step_id = StepId::new();
        let burst = |log: &mut EventLog| {
            for _ in 0..1000 {
                log.publish_live(LiveEvent::ToolArgumentPreviews {
                    step_id,
                    previews: vec![],
                });
            }
        };
        burst(&mut log);
        log.commit(AgentEvent::ModelStepStarted {
            step_id,
            context: None,
        })
        .await
        .unwrap();
        burst(&mut log);
        log.commit(AgentEvent::ModelStepEnded {
            step_id,
            reason: knuth_core::ModelStepEndReason::Cancelled,
            assistant_message: None,
        })
        .await
        .unwrap();
        burst(&mut log);

        assert!(slow.next().await.unwrap().as_live().is_some());
        let stored_events = log.store.range(0, 3).await.unwrap();
        assert_eq!(stored_events.len(), 2);
        for stored in stored_events {
            assert_eq!(
                slow.next().await.unwrap().as_durable().unwrap().hash,
                stored.hash
            );
        }
        assert_eq!(log.subscriptions.len(), 1);
        burst(&mut log);
        assert!(slow.next().await.unwrap().as_live().is_some());
    }

    #[tokio::test]
    async fn live_events_reach_subscribers_without_touching_the_log() {
        let mut log = mk_log();
        let mut sub = log.subscribe(4);

        log.publish_live(LiveEvent::AssistantMessageTextDelta {
            step_id: StepId::new(),
            content_index: 0,
            delta: "partial".to_string(),
        });

        let received = sub.next().await.expect("subscriber should receive event");
        assert!(matches!(
            received.as_live(),
            Some(LiveEvent::AssistantMessageTextDelta { delta, .. }) if delta == "partial"
        ));
        assert!(
            log.messages().is_empty(),
            "live events must not enter the conversation"
        );
        assert!(
            log.store.range(0, 16).await.unwrap().is_empty(),
            "live events must not be persisted"
        );
    }

    #[tokio::test]
    async fn tool_result_projects_into_conversation_with_error_flag() {
        let mut log = mk_log();

        log.commit(AgentEvent::ToolResultReceived {
            invocation_id: ToolInvocationId::new(),
            tool_call_id: "call-1".to_string(),
            tool_name: "bash".to_string(),
            outcome: ToolOutcome::Error,
            content: "boom".to_string(),
        })
        .await
        .unwrap();

        match log.messages() {
            [Message::ToolResult(message)] => {
                assert_eq!(message.tool_call_id, "call-1");
                assert!(message.is_error);
                match &message.content[0] {
                    UserContentBlock::Text(text) => assert!(
                        text.text.contains("boom"),
                        "error details should stay in the content, got {:?}",
                        text.text
                    ),
                    other => panic!("expected a text content block, got {other:?}"),
                }
            }
            other => panic!("expected a single tool result message, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn successful_tool_result_projects_without_error_prefix() {
        let mut log = mk_log();

        log.commit(AgentEvent::ToolResultReceived {
            invocation_id: ToolInvocationId::new(),
            tool_call_id: "call-1".to_string(),
            tool_name: "bash".to_string(),
            outcome: ToolOutcome::ExecSuccess,
            content: "ok".to_string(),
        })
        .await
        .unwrap();

        match log.messages() {
            [Message::ToolResult(message)] => {
                assert!(!message.is_error);
                match &message.content[0] {
                    UserContentBlock::Text(text) => assert_eq!(text.text, "ok"),
                    other => panic!("expected a text content block, got {other:?}"),
                }
            }
            other => panic!("expected a single tool result message, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn policy_denied_tool_result_is_projected_as_error() {
        let mut log = mk_log();

        log.commit(AgentEvent::ToolResultReceived {
            invocation_id: ToolInvocationId::new(),
            tool_call_id: "call-1".to_string(),
            tool_name: "write_file".to_string(),
            outcome: ToolOutcome::PolicyDenied,
            content: "read-only mode".to_string(),
        })
        .await
        .unwrap();

        match log.messages() {
            [Message::ToolResult(message)] => {
                assert!(message.is_error);
                match &message.content[0] {
                    UserContentBlock::Text(text) => {
                        assert!(text.text.contains("read-only mode"), "got {:?}", text.text)
                    }
                    other => panic!("expected a text content block, got {other:?}"),
                }
            }
            other => panic!("expected a single tool result message, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn proposed_and_observed_tool_events_do_not_enter_conversation() {
        let mut log = mk_log();
        let invocation_id = ToolInvocationId::new();

        log.commit(AgentEvent::ToolCallProposed {
            invocation_id,
            step_id: StepId::new(),
            tool_call_id: "call-1".to_string(),
            tool_name: "bash".to_string(),
            arguments: serde_json::Map::new(),
        })
        .await
        .unwrap();
        log.commit(AgentEvent::ToolExecutionObserved {
            invocation_id,
            tool_call_id: "call-1".to_string(),
        })
        .await
        .unwrap();

        assert!(
            log.messages().is_empty(),
            "pipeline bookkeeping events must not become model messages"
        );
    }

    #[tokio::test]
    async fn dropped_subscriber_is_pruned() {
        let mut log = mk_log();
        let sub = log.subscribe(4);
        drop(sub);

        log.commit(AgentEvent::SystemPromptSet {
            prompt: "p".to_string(),
        })
        .await
        .unwrap();

        assert!(log.subscriptions.is_empty());
    }
}
