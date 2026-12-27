use ai::{Message, ToolResultMessage, ToolResultRole, UserContentBlock, UserMessage, UserRole};
use knuth_core::{
    AgentEvent, AgentSubscription, EventStore, EventStoreError, LiveEvent, ModelStepEndReason,
    SessionEvent, StoredEvent, UserMessageIntent,
    ids::{MessageId, TurnId},
};
use serde::Deserialize;
use std::collections::{HashSet, VecDeque};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use tokio::sync::mpsc;
use tokio::sync::mpsc::error::TrySendError;
use tracing::debug;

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
    history: Option<History>,
}

// messages.jsonl contains finished conversations from before this in-memory stream.
#[derive(Debug)]
struct History {
    file: File,
    prefix_len: usize,
    saved: usize,
}

impl EventLog {
    pub fn new(store: Box<dyn EventStore>) -> Self {
        Self {
            store,
            subscriptions: Vec::new(),
            state: AgentState::default(),
            history: None,
        }
    }

    /// The first line binds the session to its workspace. Each later line
    /// contains the model messages from one finished turn.
    pub(crate) fn open_history(
        &mut self,
        dir: &Path,
        workspace: &Path,
        resume: bool,
    ) -> io::Result<()> {
        let mut options = File::options();
        options.read(true).write(true).create_new(!resume);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(dir.join("messages.jsonl"))?;
        file.try_lock()?;
        if resume {
            let mut reader = BufReader::new(&file);
            let mut line = Vec::new();
            reader.read_until(b'\n', &mut line)?;
            if !line.ends_with(b"\n") || serde_json::from_slice::<PathBuf>(&line)? != workspace {
                return Err(io::Error::other("invalid session or different workspace"));
            }
            let mut end = line.len() as u64;
            loop {
                line.clear();
                if reader.read_until(b'\n', &mut line)? == 0 {
                    break;
                }
                if !line.ends_with(b"\n") {
                    // A crash during append can leave an incomplete final turn.
                    file.set_len(end)?;
                    file.seek(SeekFrom::Start(end))?;
                    break;
                }
                self.state
                    .conversation
                    .messages
                    .extend(serde_json::from_slice::<Vec<Message>>(&line)?);
                end += line.len() as u64;
            }
        } else {
            writeln!(file, "{}", serde_json::to_string(workspace)?)?;
        }
        let prefix_len = self.messages().len();
        self.history = Some(History {
            file,
            prefix_len,
            saved: prefix_len,
        });
        Ok(())
    }

    /// Replay once into a fresh projection. A read failure leaves the live state intact.
    pub(crate) async fn recover(&mut self) -> Result<(), EventStoreError> {
        const PAGE_SIZE: usize = 128;
        let mut state = AgentState::default();
        if let Some(history) = &self.history {
            state.conversation.messages = self.messages()[..history.prefix_len].to_vec();
        }
        let mut from = 0;
        loop {
            let page = self.store.range(from, PAGE_SIZE).await?;
            if page.is_empty() {
                break;
            }
            for stored in page {
                if stored.stream_seq < from {
                    return Err(EventStoreError::RangeFailed("out-of-order event".into()));
                }
                from = stored.stream_seq.checked_add(1).ok_or_else(|| {
                    EventStoreError::RangeFailed("event sequence overflow".into())
                })?;
                state.apply_event(&stored);
            }
        }
        self.state = state;
        Ok(())
    }

    pub async fn commit(&mut self, event: AgentEvent) -> Result<StoredEvent, EventStoreError> {
        if matches!(event, AgentEvent::AgentTurnEnded { .. })
            && let Some(History { file, saved, .. }) = &mut self.history
        {
            let messages = &self.state.conversation.messages;
            let mut line = serde_json::to_vec(&messages[*saved..])?;
            line.push(b'\n');
            file.write_all(&line)
                .map_err(|e| EventStoreError::AppendFailed(e.to_string()))?;
            *saved = messages.len();
        }
        let stored = self.store.append(event).await?;
        self.state.apply_event(&stored);
        self.notify_subscriptions(SessionEvent::Durable(stored.clone()));
        Ok(stored)
    }

    /// Fans a progress notification out to subscribers without persisting it.
    pub fn publish_live(&mut self, event: LiveEvent) {
        self.notify_subscriptions(SessionEvent::Live(event));
    }

    pub fn subscribe(&mut self, buffer: usize) -> AgentSubscription {
        let (tx, rx) = mpsc::channel(buffer);
        self.subscriptions.push(tx);
        AgentSubscription::new(rx)
    }

    pub fn system_prompt(&self) -> &str {
        &self.state.conversation.system_prompt
    }

    pub fn messages(&self) -> &[Message] {
        &self.state.conversation.messages
    }

    pub(crate) fn conversation(&self) -> &ConversationState {
        &self.state.conversation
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

/// All state derived from the session stream. No I/O or runtime handles.
#[derive(Debug, Default)]
struct AgentState {
    conversation: ConversationState,
    pending: PendingInputs,
}

impl AgentState {
    fn apply_event(&mut self, stored: &StoredEvent) {
        self.conversation.apply_event(stored);
        self.pending.apply_event(stored);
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

/// Conversation projection rebuilt by replaying events; the messages sent to
/// the model on the next step are exactly what this projection contains.
#[derive(Debug, Default)]
pub(crate) struct ConversationState {
    messages: Vec<Message>,
    system_prompt: String,
}

impl ConversationState {
    fn add_message(&mut self, message: Message) {
        self.messages.push(message);
    }

    fn apply_event(&mut self, event: &StoredEvent) {
        match &event.event {
            AgentEvent::ModelStepEnded {
                reason:
                    ModelStepEndReason::Success
                    | ModelStepEndReason::Length
                    | ModelStepEndReason::ToolUse,
                assistant_message: Some(assistant_message),
                ..
            } => {
                self.add_message(Message::Assistant(assistant_message.clone()));
            }
            AgentEvent::AgentTurnStarted { content, .. }
            | AgentEvent::UserMessageCommitted { content, .. } => {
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
                    format!("Tool call failed with details: \n{}", content)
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
                self.system_prompt.clone_from(prompt);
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
            self.system_prompt.len(),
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
    async fn resume_recovers_finished_turns_and_excludes_concurrent_writers() {
        let dir = std::env::temp_dir().join(uuid::Uuid::now_v7().to_string());
        std::fs::create_dir(&dir).unwrap();
        let mut expected = Vec::new();
        for turn in 0..3 {
            let mut log = mk_log();
            log.open_history(&dir, &dir, turn > 0).unwrap();
            log.recover().await.unwrap();
            assert_eq!(
                serde_json::to_value(log.messages()).unwrap(),
                serde_json::Value::Array(expected.clone())
            );
            assert!(mk_log().open_history(&dir, &dir, true).is_err());

            let user = AgentEvent::UserMessageCommitted {
                message_id: MessageId::new(),
                content: ai::UserContent::Blocks(vec![UserContentBlock::text(turn.to_string())]),
                intent: UserMessageIntent::Normal,
            };
            log.commit(user.clone()).await.unwrap();
            log.commit(AgentEvent::AgentTurnEnded {
                turn_id: knuth_core::ids::TurnId::new(),
            })
            .await
            .unwrap();
            expected.push(serde_json::to_value(log.messages().last().unwrap()).unwrap());
            let path = dir.join("messages.jsonl");
            let before = std::fs::read(&path).unwrap();
            log.recover().await.unwrap();
            assert_eq!(std::fs::read(&path).unwrap(), before);
            assert_eq!(
                serde_json::to_value(log.messages()).unwrap(),
                serde_json::Value::Array(expected.clone())
            );
            log.commit(user).await.unwrap();
            log.history.as_mut().unwrap().file.write_all(b"[").unwrap();
        }
        assert!(
            mk_log()
                .open_history(&dir, Path::new("elsewhere"), true)
                .is_err()
        );
        std::fs::remove_dir_all(dir).unwrap();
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
        for _ in 0..2 {
            log.recover().await.unwrap();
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
