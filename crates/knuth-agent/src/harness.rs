use async_trait::async_trait;
use chrono::Utc;
use knuth_core::{ToolOutcome, ids::*};
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::Arc;

use crate::ToolResult;
use crate::event_log::{DispatchFailure, ResumeTranscript};
use crate::hooks::{
    AfterToolUseData, BeforeToolUseData, ContextEditData, ContextPatch, ContextView, HookContext,
    HookError, HookRegistry, ToolCallDecision,
};
use crate::{
    Actor, ActorContext, ActorRuntime, AgentStepRunner, AskError, EventLog, spawn_actor,
    tools::policy::{PolicyContext, PolicyEngineTrait},
};
use ai::{
    AssistantMessage, ContentBlock, ImageContent, Message, Model, StreamOptions, ToolCall,
    UserContent, UserContentBlock, UserMessage, UserRole,
};
use knuth_core::{
    AgentEvent, AgentSubscription, ClientSubmission, EventStoreError, InMemoryEventStore,
    LiveEvent, ModelStepEndReason, SessionEndReason, SqliteEventStore, UserMessageIntent,
};
use tokio::sync::mpsc::error::SendError;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use tracing::debug;

const SUBSCRIPTION_BUFFER: usize = 100;

pub struct AgentConfig {
    pub model: Model,
    pub options: StreamOptions,
    pub policy_engine: Arc<dyn PolicyEngineTrait>,
    pub policy_context: PolicyContext,
    pub hooks: Arc<HookRegistry>,
    pub workspace: PathBuf,
    pub session_dir: PathBuf,
}

#[derive(Debug, thiserror::Error)]
pub enum AgentSessionError {
    #[error("Invalid config: {0}")]
    InvalidConfig(String),

    #[error("Agent is already running")]
    AgentIsRunning,

    #[error("Invalid state: {0}")]
    InvalidState(String),

    #[error("Store error: {0}")]
    StoreError(#[from] EventStoreError),

    #[error("Failed to send event to store: {0}")]
    ChannelSendError(#[source] Box<SendError<AgentEvent>>),

    #[error("Actor task failed: {0}")]
    ActorTaskFailed(#[from] tokio::task::JoinError),

    #[error("Failed to load image '{path}': {source}")]
    ImageLoadFailed {
        path: String,
        source: std::io::Error,
    },

    #[error("command failed: {0}")]
    AskError(#[from] AskError),

    #[error("Hook error: {0}")]
    HookError(#[from] HookError),
}

// SendError owns the entire undelivered event. Keep it recoverable without
// making every actor reply reserve space for the largest event variant.
impl From<SendError<AgentEvent>> for AgentSessionError {
    fn from(error: SendError<AgentEvent>) -> Self {
        Self::ChannelSendError(Box::new(error))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolInvocationKey {
    pub turn_id: TurnId,
    pub step_id: StepId,
    pub invocation_id: ToolInvocationId,
    pub generation: Generation,
}

#[derive(Debug, Clone)]
enum InvocationState {
    Proposing { proposed: ToolCall },
    Executing { effective: ToolCall },
    Finalized { effective: ToolCall },
}

#[derive(Debug, Clone)]
struct PendingInvocation {
    key: ToolInvocationKey,
    // Cancelling this call must not cancel its siblings or end the turn.
    cancel: CancellationToken,
    state: InvocationState,
}

/// Best-effort snapshots only. This handle cannot send commands or commit results.
pub struct ToolProgress {
    key: ToolInvocationKey,
    mailbox: tokio::sync::mpsc::WeakSender<AgentActorMessage>,
}

impl ToolProgress {
    pub fn report(&self, mut snapshot: String) {
        let Some(tx) = self.mailbox.upgrade() else {
            return;
        };
        // Reserve without waiting. Check *after* reservation so parallel tools
        // cannot collectively fill the mailbox, even if they observed it empty.
        let Ok(permit) = tx.try_reserve() else { return };
        if tx.capacity() + 1 != tx.max_capacity() {
            return;
        }
        snapshot.truncate(snapshot.floor_char_boundary(1024));
        permit.send(AgentActorMessage::ToolProgress {
            key: self.key,
            snapshot,
        });
    }
}

pub enum AgentActorMessage {
    Command(AgentCommand),
    /// Streaming progress from a model step. Fanned out to subscribers and
    /// then dropped; never persisted and never drives the state machine.
    Live(LiveEvent),
    ContextPrepared {
        turn_id: TurnId,
        context: ai::Context,
        hints: Vec<UserContent>,
    },
    /// Control signal from a step runner: the step is over. The actor derives
    /// and commits the `ModelStepEnded` domain event itself, then advances the
    /// turn state machine.
    StepFinished {
        step_id: StepId,
        generation: Generation,
        reason: ModelStepEndReason,
        assistant_message: Option<AssistantMessage>,
    },
    ToolInputPrepared {
        key: ToolInvocationKey,
        data: Result<BeforeToolUseData, HookError>,
    },
    ToolProgress {
        key: ToolInvocationKey,
        snapshot: String,
    },
    ToolFinished {
        key: ToolInvocationKey,
        result: ToolResult,
    },
    ToolResultFinalized {
        key: ToolInvocationKey,
        data: Result<AfterToolUseData, HookError>,
    },
}

type InsertionReply = oneshot::Sender<Result<(MessageId, TurnId), AgentSessionError>>;

pub enum AgentCommand {
    SetSystemPrompt {
        prompt: String,
        reply: oneshot::Sender<Result<(), AgentSessionError>>,
    },
    SubmitInput {
        intent: UserMessageIntent,
        input: String,
        images: Vec<ImageContent>, // save for later use
        reply: oneshot::Sender<Result<MessageId, AgentSessionError>>,
    },
    InsertInput {
        content: UserContent,
        submission: ClientSubmission,
        reply: InsertionReply,
    },
    WithdrawPendingInput {
        message_id: MessageId,
        reply: oneshot::Sender<Result<bool, AgentSessionError>>,
    },
    Subscribe {
        from_seq: Option<u64>,
        reply: oneshot::Sender<Result<AgentSubscription, EventStoreError>>,
    },
    Interrupt {
        turn_id: TurnId,
        pending_ids: Vec<MessageId>,
        reply: oneshot::Sender<Result<bool, AgentSessionError>>,
    },
    CancelTool {
        invocation_id: ToolInvocationId,
        reply: oneshot::Sender<bool>,
    },
    CloseAfterTurn {
        reply: oneshot::Sender<Result<(), AgentSessionError>>,
    },
    Cancel {},
}

impl std::fmt::Display for AgentCommand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AgentCommand::SetSystemPrompt { .. } => write!(f, "SetSystemPrompt"),
            AgentCommand::InsertInput { .. } => write!(f, "InsertInput"),
            AgentCommand::SubmitInput { .. } => write!(f, "SubmitInput"),
            AgentCommand::WithdrawPendingInput { message_id, .. } => {
                write!(f, "WithdrawPendingInput(message_id={})", message_id.short())
            }
            AgentCommand::Subscribe { .. } => write!(f, "Subscribe"),
            AgentCommand::Interrupt { turn_id, .. } => write!(f, "Interrupt({turn_id})"),
            AgentCommand::CancelTool { invocation_id, .. } => {
                write!(f, "CancelTool({invocation_id})")
            }
            AgentCommand::Cancel {} => write!(f, "Cancel"),
            AgentCommand::CloseAfterTurn { .. } => write!(f, "CloseAfterTurn"),
        }
    }
}

/// Lifecycle of the turn currently being processed. `turn_id` is minted when
/// an input is dispatched and carried through every phase, so
/// `AgentTurnStarted`/`AgentTurnEnded` always refer to the same turn.
#[derive(Debug)]
enum TurnState {
    Idle,
    /// Context hooks are running; `ContextPrepared` starts the model step.
    PreparingContext {
        turn_id: TurnId,
        cancel: CancellationToken,
    },
    /// A model step is streaming.
    Streaming {
        turn_id: TurnId,
        step_id: StepId,
        generation: Generation,
        step: AgentStepRunner,
    },
    /// Tool calls from the last step are executing in background tasks;
    /// `pending` holds the tool_call_ids we are still waiting on.
    RunningTools {
        turn_id: TurnId,
        pending: HashMap<ToolInvocationId, PendingInvocation>,
        cancel: CancellationToken,
        hints: Vec<UserContent>,
    },
}

impl TurnState {
    fn id(&self) -> Option<TurnId> {
        match self {
            Self::Idle => None,
            Self::PreparingContext { turn_id, .. }
            | Self::Streaming { turn_id, .. }
            | Self::RunningTools { turn_id, .. } => Some(*turn_id),
        }
    }

    async fn cancel(&self) {
        match self {
            Self::Idle => {}
            Self::PreparingContext { cancel, .. } | Self::RunningTools { cancel, .. } => {
                cancel.cancel()
            }
            Self::Streaming { step, .. } => step.cancel().await,
        }
    }
}

/// Internal actor for the agent session.
///
/// Owns turn orchestration only: queueing inputs, driving the
/// idle → streaming → running-tools state machine, and reacting to step/tool
/// completion. Persistence + projection + fan-out live in [`EventLog`]; tool
/// lookup lives in [`AgentToolRegistry`]; model streaming lives in
/// [`AgentStepRunner`].
pub(crate) struct AgentActor {
    id: SessionId,
    config: AgentConfig,
    // Only the model-facing declarations are frozen. Execution always goes
    // through the live policy engine, including approvals and cancellation.
    tools: Vec<ai::Tool>,

    log: EventLog,

    generation: Generation,

    turn: TurnState,
    end_reason: SessionEndReason,
    closing: Option<oneshot::Sender<Result<(), AgentSessionError>>>,
}

#[async_trait]
impl Actor for AgentActor {
    type Message = AgentActorMessage;

    async fn handle(
        &mut self,
        message: Self::Message,
        ctx: &mut ActorContext<Self::Message>,
    ) -> ControlFlow<()> {
        match message {
            AgentActorMessage::Command(command) => {
                debug!("Handling command: {}", command);
                if let Err(e) = self.handle_command(command, ctx).await {
                    let _ = self.handle_session_error(e).await;
                    return ControlFlow::Break(());
                }
            }

            AgentActorMessage::Live(event) => self.log.publish_live(event),

            AgentActorMessage::ContextPrepared {
                turn_id,
                context,
                hints,
            } => {
                if let Err(e) = self
                    .handle_context_prepared(turn_id, context, hints, ctx)
                    .await
                {
                    let _ = self.handle_session_error(e).await;
                    return ControlFlow::Break(());
                }
            }

            AgentActorMessage::StepFinished {
                step_id,
                generation,
                reason,
                assistant_message,
            } => {
                if let Err(e) = self
                    .handle_step_ended(step_id, generation, reason, assistant_message, ctx)
                    .await
                {
                    let _ = self.handle_session_error(e).await;
                    return ControlFlow::Break(());
                }
            }

            AgentActorMessage::ToolInputPrepared { key, data } => {
                if let Err(e) = self.handle_tool_input_prepared(key, data, ctx).await {
                    let _ = self.handle_session_error(e).await;
                    return ControlFlow::Break(());
                }
            }

            AgentActorMessage::ToolProgress { key, snapshot } => {
                if let TurnState::RunningTools { pending, .. } = &self.turn
                    && let Some(invocation) = pending.get(&key.invocation_id)
                    && invocation.key == key
                    && !invocation.cancel.is_cancelled()
                    && let InvocationState::Executing { effective } = &invocation.state
                {
                    self.log.publish_live(LiveEvent::ToolExecutionUpdated {
                        step_id: key.step_id,
                        invocation_id: key.invocation_id,
                        tool_call_id: effective.id.clone(),
                        snapshot,
                    });
                }
            }

            AgentActorMessage::ToolFinished { key, result } => {
                if let Err(e) = self.handle_tool_finished(key, result, ctx).await {
                    let _ = self.handle_session_error(e).await;
                    return ControlFlow::Break(());
                }
            }

            AgentActorMessage::ToolResultFinalized { key, data } => {
                if let Err(e) = self.handle_tool_result_finalized(key, data, ctx).await {
                    let _ = self.handle_session_error(e).await;
                    return ControlFlow::Break(());
                }
            }
        }
        if self.closing.is_some() && matches!(self.turn, TurnState::Idle) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }

    async fn on_stop(&mut self, _ctx: &mut ActorContext<Self::Message>) {
        let unfinished = self.closing.is_some() && !matches!(self.turn, TurnState::Idle);
        if unfinished {
            self.end_reason = SessionEndReason::Error;
        }
        let result = self
            .log
            .commit(AgentEvent::SessionEnded {
                reason: self.end_reason.clone(),
            })
            .await;
        if let Err(e) = &result {
            debug!("Failed to end session: {:?}", e);
        }
        if let Some(reply) = self.closing.take() {
            let result = result.map_err(AgentSessionError::from).and_then(|_| {
                if unfinished {
                    Err(AgentSessionError::InvalidState(
                        "Active turn did not finish".into(),
                    ))
                } else {
                    Ok(())
                }
            });
            let _ = reply.send(result);
        }
    }
}

impl AgentActor {
    pub fn new(session_id: SessionId, config: AgentConfig) -> Self {
        Self::with_log(
            session_id,
            config,
            EventLog::new(Box::new(InMemoryEventStore::new())),
        )
    }

    fn with_log(id: SessionId, config: AgentConfig, log: EventLog) -> Self {
        Self {
            id,
            tools: config.policy_engine.schemas(),
            config,
            log,
            generation: Generation::new(),
            turn: TurnState::Idle,
            end_reason: SessionEndReason::Success,
            closing: None,
        }
    }

    // Complete recovery before spawning: on_stop must never append to a rejected log.
    async fn initialize(&mut self, mode: OpenMode) -> Result<(), EventStoreError> {
        self.log.recover().await?;
        self.finish_initialization(mode).await
    }

    async fn finish_initialization(&mut self, mode: OpenMode) -> Result<(), EventStoreError> {
        if matches!(mode, OpenMode::ResumeWithRequiredSystemPrompt)
            && self.log.committed_system_prompt().is_none()
        {
            return Err(EventStoreError::OpenFailed(
                "session initialization incomplete: no committed system prompt".into(),
            ));
        }
        self.log
            .commit(AgentEvent::SessionStarted {
                session_id: self.id,
            })
            .await?;
        Ok(())
    }

    fn hook_context(
        &self,
        invocation_id: Option<ToolInvocationId>,
        cancel: CancellationToken,
    ) -> HookContext {
        HookContext {
            session_id: self.id,
            invocation_id,
            workspace: self.config.workspace.clone(),
            cancel,
            session_dir: self.config.session_dir.clone(),
        }
    }

    async fn handle_session_error(&mut self, error: AgentSessionError) -> ControlFlow<()> {
        match error {
            AgentSessionError::StoreError(_) => ControlFlow::Break(()),
            e => {
                let _ = self
                    .log
                    .commit(AgentEvent::ErrorOccurred {
                        message: e.to_string(),
                        details: None,
                    })
                    .await;
                ControlFlow::Continue(())
            }
        }
    }

    async fn handle_command(
        &mut self,
        command: AgentCommand,
        ctx: &mut ActorContext<AgentActorMessage>,
    ) -> Result<(), AgentSessionError> {
        match command {
            AgentCommand::SubmitInput {
                intent,
                input,
                images,
                reply,
            } => {
                let result = self.accept_input(input, images, intent).await;
                let accepted = result.is_ok();
                let _ = reply.send(result);
                if accepted {
                    self.try_dispatch_next_input(ctx).await?;
                }
            }
            AgentCommand::InsertInput {
                content,
                submission,
                reply,
            } => {
                if !matches!(self.turn, TurnState::Idle) {
                    let _ = reply.send(Err(AgentSessionError::AgentIsRunning));
                } else if !self.log.pending_inputs().is_empty() {
                    let _ = reply.send(Err(AgentSessionError::InvalidState(
                        "Cannot bypass queued input".into(),
                    )));
                } else {
                    let id = MessageId::new();
                    self.start_turn_from_input(vec![id], content, Some((submission, reply)), ctx)
                        .await?;
                }
            }
            AgentCommand::WithdrawPendingInput { message_id, reply } => {
                let result = self.withdraw_pending_input(message_id).await;
                let _ = reply.send(result);
            }
            AgentCommand::Subscribe { reply, from_seq } => {
                let _ = reply.send(self.log.subscribe_from(SUBSCRIPTION_BUFFER, from_seq).await);
            }
            AgentCommand::SetSystemPrompt { prompt, reply } => {
                let result = self
                    .log
                    .commit(AgentEvent::SystemPromptSet { prompt })
                    .await;
                if result.is_err() {
                    // A failed write is fatal even if the caller dropped the receiver.
                    self.end_reason = SessionEndReason::Error;
                    ctx.shutdown.cancel();
                }
                let _ = reply.send(result.map(|_| ()).map_err(AgentSessionError::from));
            }
            AgentCommand::Interrupt {
                turn_id,
                pending_ids,
                reply,
            } => {
                let _ = reply.send(self.interrupt(turn_id, pending_ids).await);
            }
            AgentCommand::CancelTool {
                invocation_id,
                reply,
            } => {
                let accepted = if let TurnState::RunningTools { pending, .. } = &self.turn
                    && let Some(invocation) = pending.get(&invocation_id)
                    && !invocation.cancel.is_cancelled()
                {
                    invocation.cancel.cancel();
                    true
                } else {
                    false
                };
                let _ = reply.send(accepted);
            }
            AgentCommand::CloseAfterTurn { reply } => {
                // Cancel inside the mailbox so a natural completion cannot
                // dispatch another queued turn after the close request.
                self.closing = Some(reply);
                self.turn.cancel().await;
            }
            AgentCommand::Cancel {} => self.turn.cancel().await,
        }

        Ok(())
    }

    async fn accept_input(
        &mut self,
        input: String,
        images: Vec<ImageContent>,
        intent: UserMessageIntent,
    ) -> Result<MessageId, AgentSessionError> {
        let content = {
            let mut v = vec![];
            if !input.trim().is_empty() {
                v.push(UserContentBlock::text(input));
            }
            for image in images {
                v.push(UserContentBlock::Image(image));
            }
            UserContent::Blocks(v)
        };
        let message_id = MessageId::new();
        self.log
            .commit(AgentEvent::MessageAccepted {
                message_id,
                content,
                intent,
            })
            .await?;
        Ok(message_id)
    }

    async fn withdraw_pending_input(
        &mut self,
        message_id: MessageId,
    ) -> Result<bool, AgentSessionError> {
        if !self
            .log
            .pending_inputs()
            .iter()
            .any(|input| input.message_id == message_id)
        {
            return Ok(false);
        }

        self.log
            .commit(AgentEvent::PendingInputWithdrawn { message_id })
            .await?;
        Ok(true)
    }

    async fn interrupt(
        &mut self,
        turn_id: TurnId,
        pending_ids: Vec<MessageId>,
    ) -> Result<bool, AgentSessionError> {
        // One mailbox command: a step completion cannot dispatch between withdrawals.
        // A failed write leaves the remaining inputs visible and the turn untouched.
        for id in pending_ids {
            self.withdraw_pending_input(id).await?;
        }
        // The observed turn may already have ended and dispatched its successor.
        if self.turn.id() != Some(turn_id) {
            return Ok(false);
        }
        self.turn.cancel().await;
        Ok(true)
    }

    async fn try_dispatch_next_input(
        &mut self,
        ctx: &mut ActorContext<AgentActorMessage>,
    ) -> Result<(), AgentSessionError> {
        while matches!(self.turn, TurnState::Idle) {
            let Some((ids, content)) = self.config.hooks.prepare_input(self.log.pending_inputs())
            else {
                break;
            };
            self.start_turn_from_input(ids, content, None, ctx).await?;
            // A lost mailbox would make every remaining input fail in prepare_context.
            if ctx.upgrade().is_none() {
                break;
            }
        }
        Ok(())
    }

    async fn start_turn_from_input(
        &mut self,
        message_ids: Vec<MessageId>,
        content: UserContent,
        direct: Option<(ClientSubmission, InsertionReply)>,
        ctx: &mut ActorContext<AgentActorMessage>,
    ) -> Result<(), AgentSessionError> {
        let turn_id = TurnId::new();
        let (submission, reply) = direct.unzip();
        // A single event consumes the batch and adds its effective message to history.
        let start = self
            .log
            .commit(AgentEvent::AgentTurnStarted {
                submission,
                turn_id,
                trigger_message_ids: message_ids.clone(),
                content,
            })
            .await;
        // A direct submission has no durable pending state. An append failure
        // leaves it uninserted. All later failures are turn outcomes.
        if let Some(reply) = reply {
            if let Err(error) = start {
                let _ = reply.send(Err(error.into()));
                return Ok(());
            }
            let _ = reply.send(Ok((message_ids[0], turn_id)));
        }
        let started = start.is_ok();
        let result = match start {
            Ok(_) => self.continue_step(turn_id, ctx).await,
            Err(error) => Err(error.into()),
        };
        if let Err(error) = result {
            self.log
                .commit(AgentEvent::ErrorOccurred {
                    message: error.to_string(),
                    details: Some(serde_json::json!(DispatchFailure {
                        message_ids,
                        turn_id
                    })),
                })
                .await?;
            if started {
                self.close_turn_without_dispatch(turn_id).await?;
            }
        }
        Ok(())
    }

    fn assemble_context(&self) -> ai::Context {
        ai::Context {
            system_prompt: Some(self.log.system_prompt().to_string()),
            messages: self.log.conversation().model_messages(),
            tools: Some(self.tools.clone()),
        }
    }

    async fn prepare_context(
        &mut self,
        turn_id: TurnId,
        ctx: &mut ActorContext<AgentActorMessage>,
    ) -> Result<(), AgentSessionError> {
        let context = self.assemble_context();
        let hooks = Arc::clone(&self.config.hooks);
        let cancel = ctx.shutdown.child_token();
        let hook_ctx = self.hook_context(None, cancel.clone());
        let Some(mailbox) = ctx.upgrade() else {
            return Err(AgentSessionError::InvalidState(
                "actor mailbox is gone".to_string(),
            ));
        };

        self.turn = TurnState::PreparingContext { turn_id, cancel };

        tokio::spawn(async move {
            let context_view = ContextView { snapshot: &context };

            let patch = hooks.context(&hook_ctx, &context_view).await;
            let result = match patch {
                Ok(patch) => apply_patch(context, &patch),
                Err(_) => (context, vec![]),
            };

            let _ = mailbox
                .send(AgentActorMessage::ContextPrepared {
                    turn_id,
                    context: result.0,
                    hints: result.1,
                })
                .await;
        });

        Ok(())
    }

    fn next_step_id(&mut self) -> (StepId, Generation) {
        self.generation = self.generation.next();
        (StepId::new(), self.generation)
    }

    async fn handle_context_prepared(
        &mut self,
        turn_id: TurnId,
        mut context: ai::Context,
        hints: Vec<UserContent>,
        ctx: &mut ActorContext<AgentActorMessage>,
    ) -> Result<(), AgentSessionError> {
        let cancelled = match &self.turn {
            TurnState::PreparingContext {
                turn_id: current,
                cancel,
            } if *current == turn_id => cancel.is_cancelled(),
            _ => {
                debug!("ignoring stale ContextPrepared for {turn_id}");
                return Ok(());
            }
        };

        if cancelled {
            return self.end_turn(turn_id, ctx).await;
        }

        let Some(mailbox) = ctx.upgrade() else {
            return Err(AgentSessionError::InvalidState(
                "actor mailbox is gone".to_string(),
            ));
        };

        // A SetSystemPrompt command can commit while the async hooks run.
        // Discard both the obsolete snapshot and anything derived from it.
        if context.system_prompt.as_deref() != Some(self.log.system_prompt()) {
            return self.prepare_context(turn_id, ctx).await;
        }

        let (step_id, generation) = self.next_step_id();

        if let Some(content) = build_message_from_hints(hints) {
            context.messages.push(Message::User(UserMessage {
                role: UserRole::User,
                content,
                timestamp: Utc::now().timestamp_millis(),
            }));
        }

        let mut options = self.config.options.clone();
        if self.log.conversation().rebuilt_history() {
            options
                .provider_extras
                .insert("rebuilt_history".into(), true.into());
        }
        // A failed append must never leave a running, unrecorded request.
        self.log
            .commit(AgentEvent::ModelStepStarted { step_id })
            .await?;
        let step = AgentStepRunner::new(
            step_id,
            generation,
            self.config.model.clone(),
            options,
            mailbox,
            context,
        )
        .await;
        self.turn = TurnState::Streaming {
            turn_id,
            step_id: step.step_id(),
            generation: step.generation(),
            step,
        };
        Ok(())
    }

    /// Runs the next model step of `turn_id` against the current conversation.
    async fn continue_step(
        &mut self,
        turn_id: TurnId,
        ctx: &mut ActorContext<AgentActorMessage>,
    ) -> Result<(), AgentSessionError> {
        self.prepare_context(turn_id, ctx).await
    }

    async fn end_turn(
        &mut self,
        turn_id: TurnId,
        ctx: &mut ActorContext<AgentActorMessage>,
    ) -> Result<(), AgentSessionError> {
        self.close_turn_without_dispatch(turn_id).await?;
        if self.closing.is_some() {
            return Ok(());
        }
        self.try_dispatch_next_input(ctx).await
    }

    async fn close_turn_without_dispatch(
        &mut self,
        turn_id: TurnId,
    ) -> Result<(), AgentSessionError> {
        self.log
            .commit(AgentEvent::AgentTurnEnded { turn_id })
            .await?;
        self.turn = TurnState::Idle;
        Ok(())
    }

    async fn handle_step_ended(
        &mut self,
        step_id: StepId,
        generation: Generation,
        reason: ModelStepEndReason,
        assistant_message: Option<AssistantMessage>,
        ctx: &mut ActorContext<AgentActorMessage>,
    ) -> Result<(), AgentSessionError> {
        debug!("Model step ended, reason: {:?}", reason);
        let (turn_id, cancelled) = match &self.turn {
            TurnState::Streaming {
                turn_id,
                step_id: current,
                generation: active,
                step,
            } if *current == step_id && *active == generation => {
                (*turn_id, step.cancellation_requested())
            }
            _ => {
                debug!("StepFinished for stale step {step_id}");
                return Ok(());
            }
        };
        self.turn = TurnState::Idle;
        // The step can have finished before the actor processed a cancellation
        // that was ahead of StepFinished in its mailbox. Never commit those
        // tool calls as obligations or dispatch them after accepting the stop.
        let (reason, assistant_message) = if cancelled {
            (ModelStepEndReason::Cancelled, None)
        } else {
            (reason, assistant_message)
        };

        let tool_calls: Vec<ToolCall> = assistant_message
            .as_ref()
            .map(|msg| {
                msg.content
                    .iter()
                    .filter_map(|content| match content {
                        ContentBlock::ToolCall(tool_call) => Some(tool_call.clone()),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();

        // Sonnet can finish with tool_use but no content blocks. Keep the
        // provider's message and usage, but never report success or leave an
        // active prompt that replay would mistake for a cancelled turn.
        let reason = match reason {
            ModelStepEndReason::ToolUse if tool_calls.is_empty() => {
                ModelStepEndReason::Error("Model reported tool use without a tool call".into())
            }
            reason => reason,
        };
        self.log
            .commit(AgentEvent::ModelStepEnded {
                step_id,
                reason: reason.clone(),
                assistant_message,
            })
            .await?;

        match reason {
            ModelStepEndReason::Error(error) => {
                self.log
                    .commit(AgentEvent::ErrorOccurred {
                        message: error,
                        details: None,
                    })
                    .await?;
                self.end_turn(turn_id, ctx).await
            }
            ModelStepEndReason::Cancelled => self.end_turn(turn_id, ctx).await,
            _ if !tool_calls.is_empty() => {
                self.dispatch_tool_calls(turn_id, step_id, generation, tool_calls, ctx)
                    .await
            }
            _ => self.end_turn(turn_id, ctx).await,
        }
    }

    async fn prepare_tool_calls(
        &mut self,
        ctx: &mut ActorContext<AgentActorMessage>,
    ) -> Result<(), AgentSessionError> {
        let Some(mailbox) = ctx.upgrade() else {
            return Err(AgentSessionError::InvalidState(
                "actor mailbox is gone".to_string(),
            ));
        };

        let TurnState::RunningTools { pending, .. } = &self.turn else {
            unreachable!("not in RunningTools state");
        };

        for (invocation_id, pending) in pending.iter() {
            let key = pending.key;
            let InvocationState::Proposing { proposed } = &pending.state else {
                unreachable!("not in Proposing state");
            };

            let hook_ctx = self.hook_context(Some(*invocation_id), pending.cancel.clone());

            let hooks = Arc::clone(&self.config.hooks);
            let proposed = proposed.clone();
            let mailbox = mailbox.clone();

            tokio::spawn(async move {
                let result = hooks.before_tool_use(&hook_ctx, proposed).await;
                let _ = mailbox
                    .send(AgentActorMessage::ToolInputPrepared { key, data: result })
                    .await;
            });
        }

        Ok(())
    }

    /// Spawns one background task per tool call; each reports back with a
    /// `ToolFinished` message so the actor stays responsive (e.g. to `Cancel`)
    /// while tools run.
    async fn dispatch_tool_calls(
        &mut self,
        turn_id: TurnId,
        step_id: StepId,
        generation: Generation,
        tool_calls: Vec<ToolCall>,
        ctx: &mut ActorContext<AgentActorMessage>,
    ) -> Result<(), AgentSessionError> {
        let batch_cancel = ctx.shutdown.child_token();
        let mut pending = HashMap::new();

        for call in tool_calls {
            let invocation_id = ToolInvocationId::new();

            let key = ToolInvocationKey {
                turn_id,
                step_id,
                invocation_id,
                generation,
            };

            self.log
                .commit(AgentEvent::ToolCallProposed {
                    invocation_id,
                    step_id: key.step_id,
                    tool_call_id: call.id.clone(),
                    tool_name: call.name.clone(),
                    arguments: call.arguments.clone(),
                })
                .await?;

            pending.insert(
                invocation_id,
                PendingInvocation {
                    key,
                    cancel: batch_cancel.child_token(),
                    state: InvocationState::Proposing { proposed: call },
                },
            );
        }

        self.turn = TurnState::RunningTools {
            turn_id,
            pending,
            cancel: batch_cancel,
            hints: Vec::new(),
        };

        self.prepare_tool_calls(ctx).await?;

        Ok(())
    }

    async fn commit_invocation_result(
        &mut self,
        key: ToolInvocationKey,
        call: ToolCall,
        result: ToolResult,
        ctx: &mut ActorContext<AgentActorMessage>,
    ) -> Result<(), AgentSessionError> {
        self.log
            .commit(AgentEvent::ToolResultReceived {
                invocation_id: key.invocation_id,
                tool_call_id: call.id.clone(),
                tool_name: call.name.clone(),
                outcome: result.outcome.clone(),
                content: result.content.clone(),
            })
            .await?;

        self.log.publish_live(LiveEvent::ToolExecutionEnded {
            step_id: key.step_id,
            tool_call_id: call.id.clone(),
            tool_name: call.name.clone(),
            result: result.content.clone(),
        });

        let (is_last, cancelled, hints) = match &mut self.turn {
            TurnState::RunningTools {
                turn_id: current_turn,
                pending,
                cancel,
                hints,
                ..
            } => {
                if *current_turn == key.turn_id && pending.remove(&key.invocation_id).is_some() {
                    (pending.is_empty(), cancel.is_cancelled(), hints.clone())
                } else {
                    return Ok(());
                }
            }
            _ => {
                return Err(AgentSessionError::InvalidState(
                    "tool batch disappeared during result commit".to_string(),
                ));
            }
        };

        if !is_last {
            return Ok(());
        }

        if cancelled {
            self.end_turn(key.turn_id, ctx).await
        } else {
            if let Some(message) = build_message_from_hints(hints) {
                self.log
                    .commit(AgentEvent::UserMessageCommitted {
                        message_id: MessageId::new(),
                        content: message,
                        intent: UserMessageIntent::Normal,
                    })
                    .await?;
            }

            self.continue_step(key.turn_id, ctx).await
        }
    }

    async fn update_invocation_state(
        &mut self,
        key: ToolInvocationKey,
        state: InvocationState,
    ) -> Result<(), AgentSessionError> {
        let TurnState::RunningTools { pending, .. } = &mut self.turn else {
            return Err(AgentSessionError::InvalidState(
                "not in RunningTools state".to_string(),
            ));
        };

        pending
            .entry(key.invocation_id)
            .and_modify(|p| p.state = state);
        Ok(())
    }

    fn append_additional_hints(&mut self, new_hints: Vec<UserContent>) {
        if let TurnState::RunningTools { hints, .. } = &mut self.turn {
            hints.extend(new_hints);
        };
    }

    fn running_invocation(
        &self,
        key: &ToolInvocationKey,
    ) -> Option<(InvocationState, CancellationToken)> {
        match &self.turn {
            TurnState::RunningTools {
                turn_id, pending, ..
            } if *turn_id == key.turn_id => pending.get(&key.invocation_id).and_then(|inv| {
                if inv.key.generation == key.generation && inv.key.step_id == key.step_id {
                    Some((inv.state.clone(), inv.cancel.clone()))
                } else {
                    None
                }
            }),
            _ => None,
        }
    }

    async fn handle_tool_input_prepared(
        &mut self,
        key: ToolInvocationKey,
        data: Result<BeforeToolUseData, HookError>,
        ctx: &mut ActorContext<AgentActorMessage>,
    ) -> Result<(), AgentSessionError> {
        let Some((state, cancel)) = self.running_invocation(&key) else {
            debug!("ignoring stale ToolInputPrepared for {}", key.invocation_id);
            return Ok(());
        };
        let InvocationState::Proposing { proposed } = state else {
            debug!(
                "ignoring ToolInputPrepared for non-proposing invocation {}",
                key.invocation_id
            );
            return Ok(());
        };

        if cancel.is_cancelled() {
            return self
                .commit_invocation_result(
                    key,
                    proposed,
                    ToolResult::new(
                        ToolOutcome::Cancelled,
                        "Tool pre processing cancelled".to_string(),
                    ),
                    ctx,
                )
                .await;
        }

        let data = match data {
            Ok(data) => data,
            Err(e) => {
                return self
                    .commit_invocation_result(
                        key,
                        proposed,
                        ToolResult::new(
                            match e {
                                HookError::Cancelled => ToolOutcome::Cancelled,
                                _ => ToolOutcome::Error,
                            },
                            e.to_string(),
                        ),
                        ctx,
                    )
                    .await;
            }
        };

        if let ToolCallDecision::Deny { reason } = data.permission {
            return self
                .commit_invocation_result(
                    key,
                    proposed.clone(),
                    ToolResult::new(ToolOutcome::PolicyDenied, reason),
                    ctx,
                )
                .await;
        }

        if !data.additional_hints.is_empty() {
            self.append_additional_hints(data.additional_hints);
        }

        let Some(mailbox) = ctx.upgrade() else {
            return Err(AgentSessionError::InvalidState(
                "actor mailbox is gone".to_string(),
            ));
        };

        let prepared_call = data.tool_call;
        let cancel = cancel.clone();

        self.log
            .commit(AgentEvent::ToolExecutionRequested {
                invocation_id: key.invocation_id,
                step_id: key.step_id,
                tool_call_id: prepared_call.id.clone(),
                tool_name: prepared_call.name.clone(),
                arguments: prepared_call.arguments.clone(),
            })
            .await?;

        self.log.publish_live(LiveEvent::ToolExecutionStarted {
            step_id: key.step_id,
            tool_call_id: prepared_call.id.clone(),
            tool_name: prepared_call.name.clone(),
            arguments: prepared_call.arguments.clone(),
        });

        self.update_invocation_state(
            key,
            InvocationState::Executing {
                effective: prepared_call.clone(),
            },
        )
        .await?;

        let policy_engine = Arc::clone(&self.config.policy_engine);
        let mut policy_context = self.config.policy_context.clone();
        policy_context.invocation = Some(key);
        policy_context.workspace = Some(self.config.workspace.clone());

        tokio::spawn(async move {
            let progress = ToolProgress {
                key,
                mailbox: mailbox.downgrade(),
            };
            let result = policy_engine
                .execute_with_progress(&prepared_call, cancel, &policy_context, Some(&progress))
                .await;
            let _ = mailbox
                .send(AgentActorMessage::ToolFinished { key, result })
                .await;
        });

        Ok(())
    }

    async fn handle_tool_result_finalized(
        &mut self,
        key: ToolInvocationKey,
        data: Result<AfterToolUseData, HookError>,
        ctx: &mut ActorContext<AgentActorMessage>,
    ) -> Result<(), AgentSessionError> {
        let Some((state, cancel)) = self.running_invocation(&key) else {
            debug!(
                "ignoring stale ToolResultFinalized for {}",
                key.invocation_id
            );
            return Ok(());
        };
        let InvocationState::Finalized { effective } = state else {
            debug!(
                "ignoring ToolResultFinalized for non-finalized invocation {}",
                key.invocation_id
            );
            return Ok(());
        };

        let (result, additional_content) = if cancel.is_cancelled() {
            (
                ToolResult::new(
                    ToolOutcome::Cancelled,
                    if matches!(effective.name.as_str(), "bash" | "python_exec") {
                        "Command cancelled. Side effects may have occurred.".into()
                    } else {
                        "Tool post processing cancelled".into()
                    },
                ),
                vec![],
            )
        } else {
            match data {
                Ok(data) => (data.modified, data.additional_hints),
                Err(e) => (ToolResult::new(ToolOutcome::Error, e.to_string()), vec![]),
            }
        };

        if !additional_content.is_empty() {
            self.append_additional_hints(additional_content);
        }

        self.commit_finalized_result(key, effective, result, ctx)
            .await
    }

    async fn commit_finalized_result(
        &mut self,
        key: ToolInvocationKey,
        effective: ToolCall,
        result: ToolResult,
        ctx: &mut ActorContext<AgentActorMessage>,
    ) -> Result<(), AgentSessionError> {
        if !result.outcome.is_success() {
            self.log
                .commit(AgentEvent::ErrorOccurred {
                    message: result.content.clone(),
                    details: Some(serde_json::json!({
                        "invocation_id": key.invocation_id,
                        "phase": "after_tool_use",
                        "tool_call_id": effective.id,
                        "tool_name": effective.name,
                    })),
                })
                .await?;
        }

        self.commit_invocation_result(key, effective, result, ctx)
            .await
    }

    async fn handle_tool_finished(
        &mut self,
        key: ToolInvocationKey,
        result: ToolResult,
        ctx: &mut ActorContext<AgentActorMessage>,
    ) -> Result<(), AgentSessionError> {
        let Some((state, cancel)) = self.running_invocation(&key) else {
            debug!("ignoring stale ToolFinished for {}", key.invocation_id);
            return Ok(());
        };
        let InvocationState::Executing { effective } = state else {
            debug!(
                "ignoring ToolFinished for non-executing invocation {}",
                key.invocation_id
            );
            return Ok(());
        };

        self.log
            .commit(AgentEvent::ToolExecutionObserved {
                invocation_id: key.invocation_id,
                tool_call_id: effective.id.clone(),
            })
            .await?;

        self.update_invocation_state(
            key,
            InvocationState::Finalized {
                effective: effective.clone(),
            },
        )
        .await?;

        if cancel.is_cancelled() {
            // Keep a known pre-dispatch cancellation distinct from a late
            // result. Never forward arbitrary output that bypassed the hooks.
            if result.cancelled_before_execution {
                return self
                    .commit_finalized_result(
                        key,
                        effective,
                        ToolResult::cancelled_before_execution(),
                        ctx,
                    )
                    .await;
            }
            let data = Err(HookError::Cancelled);
            return self.handle_tool_result_finalized(key, data, ctx).await;
        }

        let Some(mailbox) = ctx.upgrade() else {
            return Err(AgentSessionError::InvalidState(
                "actor mailbox is gone".to_string(),
            ));
        };
        let hooks = Arc::clone(&self.config.hooks);
        let tool_call = effective.clone();
        let hook_ctx = self.hook_context(Some(key.invocation_id), cancel);

        tokio::spawn(async move {
            let data = hooks.after_tool_use(&hook_ctx, tool_call, result).await;
            let _ = mailbox
                .send(AgentActorMessage::ToolResultFinalized { key, data })
                .await;
        });
        Ok(())
    }
}

/// Wrap hook-provided hints in `<system-reminder>` blocks. Returns `None` when the
/// hints carry no blocks at all, so an empty user message (`"content": []`) never
/// enters the conversation.
fn build_message_from_hints(hints: Vec<UserContent>) -> Option<UserContent> {
    let v: Vec<UserContentBlock> = hints
        .into_iter()
        .flat_map(|h| match h {
            UserContent::Text(text) => vec![UserContentBlock::text(text)],
            UserContent::Blocks(blocks) => blocks,
        })
        .map(|b| match b {
            UserContentBlock::Text(text) => {
                UserContentBlock::text(format!("<system-reminder>{}</system-reminder>", text.text))
            }
            _ => unreachable!("unexpected hint type"),
        })
        .collect();
    if v.is_empty() {
        None
    } else {
        Some(UserContent::Blocks(v))
    }
}

#[derive(Clone, Copy)]
enum OpenMode {
    Create,
    Resume,
    ResumeWithRequiredSystemPrompt,
}

pub struct AgentSession {
    pub id: SessionId,
    pub name: String,
    pub description: String,
    /// Initial usage snapshot. Clients add subsequent committed events once.
    pub usage_at_open: crate::SessionUsage,
    runtime: ActorRuntime<AgentActorMessage>,
}

impl AgentSession {
    pub async fn build(name: String, description: String, config: AgentConfig) -> Self {
        Self::build_with_id(SessionId::new(), name, description, config).await
    }

    pub async fn build_with_id(
        id: SessionId,
        name: String,
        description: String,
        config: AgentConfig,
    ) -> Self {
        Self::start(
            AgentActor::new(id, config),
            name,
            description,
            OpenMode::Create,
        )
        .await
        .expect("a fresh in-memory session has an empty, writable event log")
    }

    /// Open a session bound to its workspace. Recovery projects the SQLite stream
    /// without dispatching pending inputs, rerunning hooks, or executing tools.
    pub async fn open(
        id: SessionId,
        name: String,
        description: String,
        config: AgentConfig,
        resume: bool,
    ) -> std::io::Result<Self> {
        let mode = if resume {
            OpenMode::Resume
        } else {
            OpenMode::Create
        };
        Self::open_sqlite(id, name, description, config, mode).await
    }

    /// Require a previously committed prompt before recording a new SessionStarted.
    /// Recovery never dispatches queued inputs.
    pub async fn resume_with_required_system_prompt(
        id: SessionId,
        name: String,
        description: String,
        config: AgentConfig,
    ) -> std::io::Result<Self> {
        Self::open_sqlite(
            id,
            name,
            description,
            config,
            OpenMode::ResumeWithRequiredSystemPrompt,
        )
        .await
    }

    /// Restore a client-owned input FIFO (such as an editor connection).
    /// The observer builds a private projection during the single verification
    /// pass. Discard it on error. Never run or silently skip old queued work.
    pub async fn resume_for_insertion(
        id: SessionId,
        config: AgentConfig,
        observe: impl FnMut(&knuth_core::StoredEvent),
    ) -> std::io::Result<(Self, AgentSubscription)> {
        let mut actor = Self::sqlite_actor(id, config, true).await?;
        actor
            .log
            .recover_observing(observe)
            .await
            .map_err(std::io::Error::other)?;
        if !actor.log.pending_inputs().is_empty() {
            return Err(std::io::Error::other(
                "Session has queued input from another client",
            ));
        }
        actor
            .finish_initialization(OpenMode::ResumeWithRequiredSystemPrompt)
            .await
            .map_err(std::io::Error::other)?;
        let subscription = actor.log.subscribe(SUBSCRIPTION_BUFFER);
        let session = Self::spawn_initialized(actor, String::new(), String::new()).await;
        Ok((session, subscription))
    }

    /// Strictly resume with the verified history and a subscription to subsequent events.
    /// The snapshot is never published into the bounded live channel.
    pub async fn resume_with_transcript(
        id: SessionId,
        name: String,
        description: String,
        config: AgentConfig,
    ) -> std::io::Result<(Self, AgentSubscription, ResumeTranscript)> {
        let mut actor = Self::sqlite_actor(id, config, true).await?;
        let transcript = actor
            .log
            .recover_with_transcript()
            .await
            .map_err(std::io::Error::other)?;
        actor
            .finish_initialization(OpenMode::ResumeWithRequiredSystemPrompt)
            .await
            .map_err(std::io::Error::other)?;
        let subscription = actor.log.subscribe(SUBSCRIPTION_BUFFER);
        let session = Self::spawn_initialized(actor, name, description).await;
        Ok((session, subscription, transcript))
    }

    async fn sqlite_actor(
        id: SessionId,
        config: AgentConfig,
        resume: bool,
    ) -> std::io::Result<AgentActor> {
        let store = SqliteEventStore::open(id, &config.session_dir, &config.workspace, resume)
            .await
            .map_err(std::io::Error::other)?;
        Ok(AgentActor::with_log(
            id,
            config,
            EventLog::new(Box::new(store)),
        ))
    }

    async fn open_sqlite(
        id: SessionId,
        name: String,
        description: String,
        config: AgentConfig,
        mode: OpenMode,
    ) -> std::io::Result<Self> {
        let resume = !matches!(mode, OpenMode::Create);
        let actor = Self::sqlite_actor(id, config, resume).await?;
        Self::start(actor, name, description, mode)
            .await
            .map_err(std::io::Error::other)
    }

    async fn start(
        mut actor: AgentActor,
        name: String,
        description: String,
        mode: OpenMode,
    ) -> Result<Self, EventStoreError> {
        actor.initialize(mode).await?;
        Ok(Self::spawn_initialized(actor, name, description).await)
    }

    async fn spawn_initialized(actor: AgentActor, name: String, description: String) -> Self {
        let id = actor.id;
        let usage_at_open = actor.log.usage();
        // Keep the original 100 slots available alongside one optional snapshot.
        let runtime = spawn_actor(actor, 100 + 1).await;

        Self {
            id,
            name,
            description,
            usage_at_open,
            runtime,
        }
    }

    async fn load_images(
        &self,
        images: Vec<String>,
    ) -> Result<Vec<ImageContent>, AgentSessionError> {
        let mut image_contents = vec![];
        for path in images {
            let image = tokio::task::spawn_blocking(move || {
                crate::images::from_file(&path)
                    .map_err(|source| AgentSessionError::ImageLoadFailed { path, source })
            })
            .await??;
            image_contents.push(image);
        }
        Ok(image_contents)
    }

    /// Acknowledges the input after recording and enqueueing it, before dispatch.
    /// The returned ID does not guarantee that a turn will start or complete.
    pub async fn submit_input(
        &mut self,
        input: String,
        images: Vec<String>,
    ) -> Result<MessageId, AgentSessionError> {
        if input.trim().is_empty() && images.is_empty() {
            return Err(AgentSessionError::InvalidState("empty prompt".into()));
        }
        let images = self.load_images(images).await?;
        self.runtime
            .handle()
            .ask(|reply| {
                AgentActorMessage::Command(AgentCommand::SubmitInput {
                    intent: UserMessageIntent::Normal,
                    reply,
                    input,
                    images,
                })
            })
            .await?
    }

    /// Insert one message directly into an idle conversation. Use this for a
    /// client that owns its FIFO and retry index. Unlike submit_input, success
    /// confirms insertion, and no pending entry survives a failed insertion.
    /// A lost reply is ambiguous: recover the submission before retrying it.
    pub async fn insert_input(
        &mut self,
        content: UserContent,
        submission: ClientSubmission,
    ) -> Result<(MessageId, TurnId), AgentSessionError> {
        self.runtime
            .handle()
            .ask(|reply| {
                AgentActorMessage::Command(AgentCommand::InsertInput {
                    content,
                    submission,
                    reply,
                })
            })
            .await?
    }

    /// Returns true only if the input was still queued when the actor handled
    /// the request and was withdrawn. Never cancels a running turn.
    pub async fn withdraw_pending_input(
        &mut self,
        message_id: MessageId,
    ) -> Result<bool, AgentSessionError> {
        self.runtime
            .handle()
            .ask(|reply| {
                AgentActorMessage::Command(AgentCommand::WithdrawPendingInput { message_id, reply })
            })
            .await?
    }

    /// Request cancellation of one active invocation. A true reply means the
    /// actor signalled its token. Wait for ToolResultReceived for completion.
    pub async fn cancel_tool(
        &mut self,
        invocation_id: ToolInvocationId,
    ) -> Result<bool, AgentSessionError> {
        Ok(self
            .runtime
            .handle()
            .ask(|reply| {
                AgentActorMessage::Command(AgentCommand::CancelTool {
                    invocation_id,
                    reply,
                })
            })
            .await?)
    }

    /// None follows live events. Some(n) first returns retained durable
    /// events starting at n (inclusive), including across a subscription gap.
    pub async fn subscribe(
        &mut self,
        from_seq: Option<u64>,
    ) -> Result<AgentSubscription, AgentSessionError> {
        Ok(self
            .runtime
            .handle()
            .ask(move |reply| {
                AgentActorMessage::Command(AgentCommand::Subscribe { reply, from_seq })
            })
            .await??)
    }

    /// Success confirms both append and projection. Losing the reply does not undo a commit.
    pub async fn set_system_prompt(&mut self, prompt: String) -> Result<(), AgentSessionError> {
        self.runtime
            .handle()
            .ask(|reply| {
                AgentActorMessage::Command(AgentCommand::SetSystemPrompt { prompt, reply })
            })
            .await?
    }

    pub async fn close(self) -> Result<(), AgentSessionError> {
        self.runtime.shutdown().await;
        Ok(())
    }

    /// Cancel any active turn and wait for its tool receipts and the session
    /// end event. Unstarted inputs stay pending and are never dispatched here.
    pub async fn close_gracefully(self) -> Result<(), AgentSessionError> {
        let result = self
            .runtime
            .handle()
            .ask(|reply| AgentActorMessage::Command(AgentCommand::CloseAfterTurn { reply }))
            .await;
        self.runtime.shutdown().await;
        result?
    }

    /// Withdraw the specified still-pending inputs, then request cancellation
    /// only if the observed turn is still active. Returns whether it matched.
    /// Successful withdrawals are recorded individually, even if a later one fails.
    pub async fn interrupt(
        &mut self,
        turn_id: TurnId,
        pending_ids: Vec<MessageId>,
    ) -> Result<bool, AgentSessionError> {
        self.runtime
            .handle()
            .ask(|reply| {
                AgentActorMessage::Command(AgentCommand::Interrupt {
                    turn_id,
                    pending_ids,
                    reply,
                })
            })
            .await?
    }

    pub async fn cancel_current_turn(&mut self) -> Result<(), AgentSessionError> {
        self.runtime
            .handle()
            .send(AgentActorMessage::Command(AgentCommand::Cancel {}))
            .await?;
        Ok(())
    }
}

fn apply_patch(mut context: ai::Context, patch: &ContextPatch) -> (ai::Context, Vec<UserContent>) {
    for edit in &patch.edits {
        let Some(message) = context.messages.get_mut(edit.message_id) else {
            debug!(
                message_id = edit.message_id,
                "skipping context edit: index out of range"
            );
            continue;
        };

        match (&edit.edit, message) {
            (ContextEditData::ToolResultEdit(content), Message::ToolResult(msg)) => {
                msg.content = content.clone();
            }
            (ContextEditData::UserMessageEdit(content), Message::User(msg)) => {
                msg.content = content.clone();
            }
            _ => {
                debug!(
                    message_id = edit.message_id,
                    "skipping context edit: message kind does not match edit"
                );
            }
        }
    }

    (context, patch.hints.clone())
}

#[cfg(test)]
mod tests {
    mod execution;
    mod sqlite;
    use super::*;

    #[test]
    fn send_failure_keeps_the_event_outside_the_command_reply() {
        let id = SessionId::new();
        let error: AgentSessionError =
            SendError(AgentEvent::SessionStarted { session_id: id }).into();
        let AgentSessionError::ChannelSendError(undelivered) = error else {
            panic!("missing undelivered event");
        };
        assert!(
            matches!(undelivered.0, AgentEvent::SessionStarted { session_id } if session_id == id)
        );
        assert!(size_of::<Result<bool, AgentSessionError>>() < size_of::<AgentEvent>());
    }

    #[test]
    fn hints_without_blocks_yield_no_message() {
        assert!(build_message_from_hints(vec![]).is_none());
        assert!(build_message_from_hints(vec![UserContent::Blocks(vec![])]).is_none());
        assert!(build_message_from_hints(vec![UserContent::Text("hi".into())]).is_some());
    }
    use crate::hooks::{
        AfterToolUseData, AfterToolUseHook, AfterToolUseResult, BeforeToolUseData,
        BeforeToolUseHook, BeforeToolUseResult, ContextEdit, ContextEditData, ContextPatch, Hook,
        HookContext, HookError, ToolCallDecision, ToolResultView,
    };
    use crate::test_support::faux_lock;
    use crate::tools::policy::{PolicyContext, PolicyEngineTrait};
    use crate::{AgentToolRegistry, ToolError, ToolResult};
    use ai::providers::faux::{
        clear_faux_responses, faux_assistant_message, faux_text, faux_tool_call, set_faux_responses,
    };
    use ai::{Api, ModelCost, Provider, ToolCall};
    use async_trait::async_trait;
    use futures::StreamExt;
    use knuth_core::{SessionEvent, ToolOutcome, ids::HookId};
    use serde_json::Map;
    use std::collections::HashSet;
    use std::sync::Mutex;
    use std::time::Duration;
    use tokio::time::timeout;
    use tokio_util::sync::CancellationToken;

    struct RegistryPolicyEngine {
        registry: AgentToolRegistry,
    }

    #[async_trait]
    impl PolicyEngineTrait for RegistryPolicyEngine {
        fn schemas(&self) -> Vec<ai::Tool> {
            self.registry.schemas()
        }

        async fn execute(
            &self,
            tool_call: &ToolCall,
            cancel: CancellationToken,
            _ctx: &PolicyContext,
        ) -> ToolResult {
            let Some(tool) = self.registry.get(tool_call.name.as_str()) else {
                return ToolResult::new(
                    ToolOutcome::Error,
                    ToolError::InvalidTool(tool_call.name.clone()).to_string(),
                );
            };
            match tool.execute(tool_call.arguments.clone(), cancel).await {
                Ok(result) => result,
                Err(error) => ToolResult::new(ToolOutcome::Error, error.to_string()),
            }
        }
    }

    struct DenyAllEngine;

    #[async_trait]
    impl PolicyEngineTrait for DenyAllEngine {
        fn schemas(&self) -> Vec<ai::Tool> {
            Vec::new()
        }

        async fn execute(
            &self,
            _tool_call: &ToolCall,
            _cancel: CancellationToken,
            _ctx: &PolicyContext,
        ) -> ToolResult {
            ToolResult::new(ToolOutcome::PolicyDenied, "denied".to_string())
        }
    }

    struct EchoArgsEngine {
        executed: Arc<Mutex<Vec<String>>>,
    }

    impl EchoArgsEngine {
        fn new() -> Self {
            Self {
                executed: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    #[async_trait]
    impl PolicyEngineTrait for EchoArgsEngine {
        fn schemas(&self) -> Vec<ai::Tool> {
            Vec::new()
        }

        async fn execute(
            &self,
            tool_call: &ToolCall,
            _cancel: CancellationToken,
            _ctx: &PolicyContext,
        ) -> ToolResult {
            self.executed.lock().unwrap().push(tool_call.name.clone());
            ToolResult::new(
                ToolOutcome::ExecSuccess,
                serde_json::to_string(&tool_call.arguments).unwrap(),
            )
        }
    }

    struct DenyNamedHook {
        id: HookId,
        name: String,
        reason: String,
    }

    #[async_trait]
    impl BeforeToolUseHook for DenyNamedHook {
        fn id(&self) -> HookId {
            self.id
        }

        async fn transform(
            &self,
            _ctx: &HookContext,
            tool_call: &ToolCall,
        ) -> Result<BeforeToolUseResult, HookError> {
            if tool_call.name == self.name {
                Ok(BeforeToolUseResult {
                    modified_arguments: None,
                    permission: ToolCallDecision::Deny {
                        reason: self.reason.clone(),
                    },
                    additional_content: None,
                })
            } else {
                Ok(BeforeToolUseResult {
                    modified_arguments: None,
                    permission: ToolCallDecision::Allow,
                    additional_content: None,
                })
            }
        }
    }

    struct RewriteCommandHook {
        id: HookId,
        to: String,
    }

    #[async_trait]
    impl BeforeToolUseHook for RewriteCommandHook {
        fn id(&self) -> HookId {
            self.id
        }

        async fn transform(
            &self,
            _ctx: &HookContext,
            _tool_call: &ToolCall,
        ) -> Result<BeforeToolUseResult, HookError> {
            let mut arguments = Map::new();
            arguments.insert("command".into(), serde_json::Value::String(self.to.clone()));
            Ok(BeforeToolUseResult {
                modified_arguments: Some(arguments),
                permission: ToolCallDecision::Allow,
                additional_content: None,
            })
        }
    }

    struct CaptureWorkspaceHook {
        id: HookId,
        seen: Arc<Mutex<PathBuf>>,
    }

    #[async_trait]
    impl AfterToolUseHook for CaptureWorkspaceHook {
        fn id(&self) -> HookId {
            self.id
        }

        async fn transform(
            &self,
            ctx: &HookContext,
            _current: &ToolResultView,
        ) -> Result<AfterToolUseResult, HookError> {
            *self.seen.lock().unwrap() = ctx.workspace.clone();
            Ok(AfterToolUseResult {
                modified: None,
                additional_content: None,
            })
        }
    }

    struct PrefixByToolNameHook {
        id: HookId,
    }

    #[async_trait]
    impl AfterToolUseHook for PrefixByToolNameHook {
        fn id(&self) -> HookId {
            self.id
        }

        async fn transform(
            &self,
            _ctx: &HookContext,
            current: &ToolResultView,
        ) -> Result<AfterToolUseResult, HookError> {
            Ok(AfterToolUseResult {
                modified: Some(ToolResult::new(
                    current.result.outcome.clone(),
                    format!("{}:{}", current.tool_call.name, current.result.content),
                )),
                additional_content: None,
            })
        }
    }

    struct PrefixResultHook {
        id: HookId,
        prefix: String,
    }

    #[async_trait]
    impl AfterToolUseHook for PrefixResultHook {
        fn id(&self) -> HookId {
            self.id
        }

        async fn transform(
            &self,
            _ctx: &HookContext,
            current: &ToolResultView,
        ) -> Result<AfterToolUseResult, HookError> {
            Ok(AfterToolUseResult {
                modified: Some(ToolResult::new(
                    current.result.outcome.clone(),
                    format!("{}{}", self.prefix, current.result.content),
                )),
                additional_content: None,
            })
        }
    }

    struct TimeoutAfterHook {
        id: HookId,
    }

    #[async_trait]
    impl AfterToolUseHook for TimeoutAfterHook {
        fn id(&self) -> HookId {
            self.id
        }

        async fn transform(
            &self,
            _ctx: &HookContext,
            _current: &ToolResultView,
        ) -> Result<AfterToolUseResult, HookError> {
            Err(HookError::Timeout)
        }
    }

    fn default_tool_registry() -> AgentToolRegistry {
        let mut registry = AgentToolRegistry::new();
        registry.load_default();
        registry
    }

    fn passthrough_engine() -> Arc<dyn PolicyEngineTrait> {
        Arc::new(RegistryPolicyEngine {
            registry: default_tool_registry(),
        })
    }

    fn faux_model() -> Model {
        Model {
            id: "faux".into(),
            name: "Faux".into(),
            api: Api::from("faux"),
            provider: Provider::from("faux"),
            base_url: String::new(),
            reasoning: false,
            thinking_level_map: None,
            input: vec![],
            cost: ModelCost::default(),
            context_window: 128_000,
            max_tokens: 4096,
            headers: None,
            compat: None,
        }
    }

    fn test_config(policy_engine: Arc<dyn PolicyEngineTrait>) -> AgentConfig {
        test_config_with_hooks(policy_engine, HookRegistry::new())
    }

    fn test_config_with_hooks(
        policy_engine: Arc<dyn PolicyEngineTrait>,
        hooks: HookRegistry,
    ) -> AgentConfig {
        AgentConfig {
            model: faux_model(),
            options: StreamOptions::default(),
            policy_engine,
            policy_context: PolicyContext::default(),
            hooks: Arc::new(hooks),
            workspace: PathBuf::from("/knuth-test-workspace"),
            session_dir: PathBuf::from("/knuth-test-workspace/.knuth/sessions/test"),
        }
    }

    fn dummy_tool_call() -> ToolCall {
        ToolCall {
            id: "stale-call".into(),
            name: "bash".into(),
            arguments: Map::new(),
            thought_signature: None,
        }
    }

    fn user_message(text: &str) -> Message {
        Message::User(ai::UserMessage {
            role: Default::default(),
            content: UserContent::Text(text.to_string()),
            timestamp: 0,
        })
    }

    fn tool_result_message(text: &str) -> Message {
        Message::ToolResult(ai::ToolResultMessage {
            role: Default::default(),
            tool_call_id: "call-1".into(),
            tool_name: "bash".into(),
            content: vec![UserContentBlock::text(text)],
            details: None,
            is_error: false,
            timestamp: 0,
        })
    }

    fn user_text(message: &Message) -> &str {
        match message {
            Message::User(msg) => match &msg.content {
                UserContent::Text(text) => text,
                UserContent::Blocks(_) => panic!("expected text user content"),
            },
            _ => panic!("expected user message"),
        }
    }

    fn tool_result_text(message: &Message) -> &str {
        match message {
            Message::ToolResult(msg) => match msg.content.as_slice() {
                [UserContentBlock::Text(text)] => &text.text,
                _ => panic!("expected a single text tool-result block"),
            },
            _ => panic!("expected tool result message"),
        }
    }

    #[test]
    fn apply_patch_rewrites_matching_messages_and_returns_hints() {
        let context = ai::Context {
            system_prompt: Some("sys".into()),
            messages: vec![
                user_message("hello"),
                tool_result_message("old output"),
                user_message("follow up"),
            ],
            tools: None,
        };
        let hint = UserContent::Text("remember this".into());
        let patch = ContextPatch {
            edits: vec![
                ContextEdit {
                    message_id: 0,
                    edit: ContextEditData::UserMessageEdit(UserContent::Text("rewritten".into())),
                },
                ContextEdit {
                    message_id: 1,
                    edit: ContextEditData::ToolResultEdit(vec![UserContentBlock::text(
                        "compacted",
                    )]),
                },
                ContextEdit {
                    message_id: 0,
                    edit: ContextEditData::UserMessageEdit(UserContent::Text("final".into())),
                },
            ],
            hints: vec![hint.clone()],
        };

        let (patched, hints) = apply_patch(context, &patch);

        assert_eq!(patched.system_prompt.as_deref(), Some("sys"));
        assert_eq!(user_text(&patched.messages[0]), "final");
        assert_eq!(tool_result_text(&patched.messages[1]), "compacted");
        assert_eq!(user_text(&patched.messages[2]), "follow up");
        assert_eq!(hints.len(), 1);
        assert!(matches!(&hints[0], UserContent::Text(text) if text == "remember this"));
    }

    #[test]
    fn apply_patch_skips_out_of_range_and_kind_mismatch_edits() {
        let context = ai::Context {
            system_prompt: None,
            messages: vec![user_message("keep me"), tool_result_message("keep tool")],
            tools: None,
        };
        let patch = ContextPatch {
            edits: vec![
                ContextEdit {
                    message_id: 9,
                    edit: ContextEditData::UserMessageEdit(UserContent::Text("gone".into())),
                },
                ContextEdit {
                    message_id: 0,
                    edit: ContextEditData::ToolResultEdit(vec![UserContentBlock::text("nope")]),
                },
                ContextEdit {
                    message_id: 1,
                    edit: ContextEditData::UserMessageEdit(UserContent::Text("nope".into())),
                },
            ],
            hints: vec![],
        };

        let (patched, hints) = apply_patch(context, &patch);

        assert_eq!(user_text(&patched.messages[0]), "keep me");
        assert_eq!(tool_result_text(&patched.messages[1]), "keep tool");
        assert!(hints.is_empty());
    }

    async fn mk_session() -> AgentSession {
        AgentSession::build(
            "test".to_string(),
            "".to_string(),
            test_config(passthrough_engine()),
        )
        .await
    }

    async fn next_session_event(sub: &mut AgentSubscription) -> SessionEvent {
        timeout(Duration::from_secs(5), sub.next())
            .await
            .expect("timed out waiting for event")
            .expect("subscription closed unexpectedly")
    }

    /// Skips live progress so assertions see only the replayable history.
    async fn next_durable_event(sub: &mut AgentSubscription) -> AgentEvent {
        loop {
            if let SessionEvent::Durable(stored) = next_session_event(sub).await {
                return stored.event;
            }
        }
    }

    #[tokio::test]
    async fn setting_prompt_waits_for_append_and_publication() {
        use knuth_core::{EventStore, StoredEvent};
        use tokio::sync::Notify;

        #[derive(Debug, Default)]
        struct Gate {
            store: InMemoryEventStore,
            entered: Arc<Notify>,
            release: Arc<Notify>,
        }

        #[async_trait]
        impl EventStore for Gate {
            async fn append(&self, event: AgentEvent) -> Result<StoredEvent, EventStoreError> {
                if matches!(event, AgentEvent::SystemPromptSet { .. }) {
                    self.entered.notify_one();
                    self.release.notified().await;
                }
                self.store.append(event).await
            }

            async fn range(
                &self,
                from: u64,
                limit: usize,
            ) -> Result<Vec<StoredEvent>, EventStoreError> {
                self.store.range(from, limit).await
            }
        }

        let gate = Gate::default();
        let entered = gate.entered.clone();
        let release = gate.release.clone();
        let actor = AgentActor::with_log(
            SessionId::new(),
            test_config(passthrough_engine()),
            EventLog::new(Box::new(gate)),
        );
        let mut session =
            AgentSession::start(actor, "test".into(), String::new(), OpenMode::Create)
                .await
                .unwrap();
        let mut sub = session.subscribe(None).await.unwrap();
        {
            let mut set = std::pin::pin!(session.set_system_prompt("P0".into()));
            assert!(futures::poll!(&mut set).is_pending());
            timeout(Duration::from_secs(5), entered.notified())
                .await
                .unwrap();
            assert!(futures::poll!(&mut set).is_pending());
            release.notify_one();
            timeout(Duration::from_secs(5), set).await.unwrap().unwrap();
        }
        // EventLog publishes after applying the prompt and before acknowledging.
        let std::task::Poll::Ready(Some(SessionEvent::Durable(stored))) =
            futures::poll!(sub.next())
        else {
            panic!("prompt was acknowledged before publication");
        };
        assert!(matches!(stored.event, AgentEvent::SystemPromptSet { prompt } if prompt == "P0"));
        session.close().await.unwrap();
    }

    #[tokio::test]
    async fn stale_step_completion_is_not_published() {
        let actor = AgentActor::new(SessionId::new(), test_config(passthrough_engine()));
        let runtime = spawn_actor(actor, 8).await;
        let mut sub = runtime
            .handle()
            .ask(|reply| {
                AgentActorMessage::Command(AgentCommand::Subscribe {
                    from_seq: None,
                    reply,
                })
            })
            .await
            .unwrap()
            .unwrap();

        runtime
            .handle()
            .send(AgentActorMessage::StepFinished {
                step_id: StepId::new(),
                generation: Generation::new(),
                reason: ModelStepEndReason::Success,
                assistant_message: None,
            })
            .await
            .unwrap();
        runtime
            .handle()
            .ask(|reply| {
                AgentActorMessage::Command(AgentCommand::SetSystemPrompt {
                    prompt: "after stale completion".to_string(),
                    reply,
                })
            })
            .await
            .unwrap()
            .unwrap();

        assert!(matches!(
            next_durable_event(&mut sub).await,
            AgentEvent::SystemPromptSet { prompt } if prompt == "after stale completion"
        ));
        runtime.shutdown().await;
    }

    #[tokio::test]
    async fn stale_tool_pipeline_messages_are_not_persisted() {
        let actor = AgentActor::new(SessionId::new(), test_config(passthrough_engine()));
        let runtime = spawn_actor(actor, 8).await;
        let mut sub = runtime
            .handle()
            .ask(|reply| {
                AgentActorMessage::Command(AgentCommand::Subscribe {
                    from_seq: None,
                    reply,
                })
            })
            .await
            .unwrap()
            .unwrap();

        let key = ToolInvocationKey {
            turn_id: TurnId::new(),
            step_id: StepId::new(),
            invocation_id: ToolInvocationId::new(),
            generation: Generation::new(),
        };
        runtime
            .handle()
            .send(AgentActorMessage::ToolInputPrepared {
                key,
                data: Ok(BeforeToolUseData {
                    tool_call: dummy_tool_call(),
                    permission: ToolCallDecision::Allow,
                    additional_hints: vec![],
                }),
            })
            .await
            .unwrap();
        runtime
            .handle()
            .send(AgentActorMessage::ToolFinished {
                key,
                result: ToolResult::new(ToolOutcome::Error, "stale result".to_string()),
            })
            .await
            .unwrap();
        runtime
            .handle()
            .send(AgentActorMessage::ToolResultFinalized {
                key,
                data: Ok(AfterToolUseData {
                    modified: ToolResult::new(ToolOutcome::Error, "stale finalized".to_string()),
                    additional_hints: vec![],
                }),
            })
            .await
            .unwrap();
        runtime
            .handle()
            .ask(|reply| {
                AgentActorMessage::Command(AgentCommand::SetSystemPrompt {
                    prompt: "after stale tool completion".to_string(),
                    reply,
                })
            })
            .await
            .unwrap()
            .unwrap();

        let event = next_durable_event(&mut sub).await;
        assert!(
            matches!(
                &event,
                AgentEvent::SystemPromptSet { prompt } if prompt == "after stale tool completion"
            ),
            "stale pipeline messages must not persist or kill the session, got {event:?}"
        );
        runtime.shutdown().await;
    }

    #[tokio::test]
    async fn turn_with_tool_call_keeps_turn_id_and_resumes_after_tools() {
        let _guard = faux_lock().await;
        clear_faux_responses();
        let mut args = Map::new();
        args.insert("command".into(), serde_json::json!("printf tool-ran"));
        set_faux_responses(vec![
            faux_assistant_message(vec![faux_tool_call("bash", args)]),
            faux_assistant_message(vec![faux_text("done")]),
        ]);

        let mut session = mk_session().await;
        let mut sub = session.subscribe(None).await.unwrap();
        session
            .submit_input("run it".to_string(), vec![])
            .await
            .unwrap();

        let mut turn_started = None;
        let mut requested = None;
        let mut received = None;
        let mut live_started_step = None;
        let mut live_ended = None;
        let mut step_ends = vec![];
        let mut tool_lifecycle = vec![];
        let turn_ended = loop {
            match next_session_event(&mut sub).await {
                SessionEvent::Durable(stored) => match stored.event {
                    AgentEvent::AgentTurnStarted { turn_id, .. } => turn_started = Some(turn_id),
                    AgentEvent::ToolCallProposed { invocation_id, .. } => {
                        tool_lifecycle.push(("proposed", invocation_id))
                    }
                    AgentEvent::ToolExecutionRequested {
                        invocation_id,
                        step_id,
                        ..
                    } => {
                        requested = Some((invocation_id, step_id));
                        tool_lifecycle.push(("requested", invocation_id));
                    }
                    AgentEvent::ToolExecutionObserved { invocation_id, .. } => {
                        tool_lifecycle.push(("observed", invocation_id))
                    }
                    AgentEvent::ToolResultReceived {
                        invocation_id,
                        outcome,
                        content,
                        ..
                    } => {
                        received = Some((invocation_id, outcome, content));
                        tool_lifecycle.push(("received", invocation_id));
                    }
                    AgentEvent::ModelStepEnded {
                        step_id, reason, ..
                    } => step_ends.push((step_id, reason)),
                    AgentEvent::AgentTurnEnded { turn_id } => break turn_id,
                    _ => {}
                },
                SessionEvent::Live(event) => match event {
                    LiveEvent::ToolExecutionStarted { step_id, .. } => {
                        live_started_step = Some(step_id)
                    }
                    LiveEvent::ToolExecutionEnded {
                        step_id, result, ..
                    } => live_ended = Some((step_id, result)),
                    _ => {}
                },
            }
        };
        clear_faux_responses();

        assert_eq!(
            turn_started.expect("turn should start"),
            turn_ended,
            "AgentTurnStarted and AgentTurnEnded must carry the same turn_id"
        );

        assert_eq!(
            tool_lifecycle
                .iter()
                .map(|(name, _)| *name)
                .collect::<Vec<_>>(),
            ["proposed", "requested", "observed", "received"]
        );
        assert!(
            tool_lifecycle.windows(2).all(|pair| pair[0].1 == pair[1].1),
            "the hook pipeline must keep one invocation_id, got {tool_lifecycle:?}"
        );

        let (requested_invocation, requested_step) = requested.expect("tool should be requested");
        let (received_invocation, outcome, content) =
            received.expect("tool should report a result");
        assert_eq!(
            requested_invocation, received_invocation,
            "the durable pair must share one invocation_id"
        );
        assert_eq!(outcome, ToolOutcome::ExecSuccess);
        assert!(
            content.contains("tool-ran"),
            "tool result should include command stdout, got {content:?}"
        );

        let (live_ended_step, live_result) =
            live_ended.expect("tool should report live completion");
        assert!(
            live_result.contains("tool-ran"),
            "live result should mirror the durable content, got {live_result:?}"
        );
        assert_eq!(requested_step, step_ends[0].0);
        assert_eq!(live_started_step, Some(step_ends[0].0));
        assert_eq!(live_ended_step, step_ends[0].0);
        assert_eq!(
            step_ends
                .into_iter()
                .map(|(_, reason)| reason)
                .collect::<Vec<_>>(),
            vec![ModelStepEndReason::ToolUse, ModelStepEndReason::Success]
        );

        session.close().await.unwrap();
    }

    #[tokio::test]
    async fn policy_denial_is_recorded_and_turn_resumes() {
        let _guard = faux_lock().await;
        clear_faux_responses();

        let mut args = Map::new();
        args.insert(
            "path".into(),
            serde_json::Value::String("/tmp/unused.txt".into()),
        );
        args.insert(
            "content".into(),
            serde_json::Value::String("must not be written".into()),
        );
        set_faux_responses(vec![
            faux_assistant_message(vec![faux_tool_call("write_file", args)]),
            faux_assistant_message(vec![faux_text("done")]),
        ]);

        let mut session = AgentSession::build(
            "test".to_string(),
            "".to_string(),
            test_config(Arc::new(DenyAllEngine)),
        )
        .await;
        let mut sub = session.subscribe(None).await.unwrap();
        session
            .submit_input("try writing".to_string(), vec![])
            .await
            .unwrap();

        let mut outcome = None;
        let mut requested = false;
        loop {
            match next_durable_event(&mut sub).await {
                AgentEvent::ToolExecutionRequested { .. } => requested = true,
                AgentEvent::ToolResultReceived {
                    outcome: tool_outcome,
                    ..
                } => outcome = Some(tool_outcome),
                AgentEvent::AgentTurnEnded { .. } => break,
                _ => {}
            }
        }
        clear_faux_responses();

        assert!(
            requested,
            "policy-engine denial happens after ToolExecutionRequested"
        );
        assert_eq!(outcome, Some(ToolOutcome::PolicyDenied));
        session.close().await.unwrap();
    }

    #[test]
    fn tool_progress_never_queues_behind_control_or_uses_its_budget() {
        let (tx, mut rx) = tokio::sync::mpsc::channel(3);
        let key = ToolInvocationKey {
            turn_id: TurnId::new(),
            step_id: StepId::new(),
            invocation_id: ToolInvocationId::new(),
            generation: Generation::new(),
        };
        let progress = ToolProgress {
            key,
            mailbox: tx.downgrade(),
        };
        for _ in 0..1000 {
            progress.report("中".repeat(500));
        }
        assert_eq!(tx.capacity(), 2);
        let control = || AgentActorMessage::Command(AgentCommand::Cancel {});
        assert!(tx.try_send(control()).is_ok());
        assert!(tx.try_send(control()).is_ok());
        progress.report("full".into());
        assert!(
            matches!(rx.try_recv(),Ok(AgentActorMessage::ToolProgress{snapshot,..}) if snapshot.len()<=1024)
        );
        progress.report("busy".into());
        assert_eq!(tx.capacity(), 1);
        drop(rx);
        progress.report("closed".into());
    }

    #[tokio::test]
    async fn duplicate_tool_call_ids_wait_for_both_invocations() {
        let _guard = faux_lock().await;
        clear_faux_responses();

        let mut slow_args = Map::new();
        slow_args.insert(
            "command".into(),
            serde_json::Value::String("sleep 0.25; printf slow".into()),
        );
        let mut fast_args = Map::new();
        fast_args.insert(
            "command".into(),
            serde_json::Value::String("printf fast".into()),
        );
        let duplicate_id = "duplicate-call-id".to_string();
        set_faux_responses(vec![
            faux_assistant_message(vec![
                ContentBlock::ToolCall(ToolCall {
                    id: duplicate_id.clone(),
                    name: "bash".into(),
                    arguments: slow_args,
                    thought_signature: None,
                }),
                ContentBlock::ToolCall(ToolCall {
                    id: duplicate_id,
                    name: "bash".into(),
                    arguments: fast_args,
                    thought_signature: None,
                }),
            ]),
            faux_assistant_message(vec![faux_text("done")]),
        ]);

        let mut session = mk_session().await;
        let mut sub = session.subscribe(None).await.unwrap();
        session
            .submit_input("run both".to_string(), vec![])
            .await
            .unwrap();

        let mut requested = HashSet::new();
        let mut received = HashSet::new();
        loop {
            match next_durable_event(&mut sub).await {
                AgentEvent::ToolExecutionRequested { invocation_id, .. } => {
                    requested.insert(invocation_id);
                }
                AgentEvent::ToolResultReceived { invocation_id, .. } => {
                    received.insert(invocation_id);
                }
                AgentEvent::AgentTurnEnded { .. } => break,
                _ => {}
            }
        }
        clear_faux_responses();

        assert_eq!(requested.len(), 2, "each call needs its own invocation");
        assert_eq!(
            received, requested,
            "turn ended before every invocation finished"
        );
        session.close().await.unwrap();
    }

    #[tokio::test]
    async fn input_policy_replay_uses_the_recorded_batch_and_effective_message() {
        use crate::{PendingInput, hooks::InputPolicy};

        struct RewritePair;
        impl InputPolicy for RewritePair {
            fn include_next(&self, selected: &[&PendingInput], _: &PendingInput) -> bool {
                selected.len() < 2
            }

            fn merge(&self, inputs: &[&PendingInput]) -> UserContent {
                assert_eq!(inputs.len(), 2);
                UserContent::Text("rewritten".into())
            }
        }

        let mut hooks = HookRegistry::new();
        hooks.set_input_policy(Arc::new(RewritePair));
        let mut actor = AgentActor::new(
            SessionId::new(),
            test_config_with_hooks(passthrough_engine(), hooks),
        );
        let mut events = actor.log.subscribe(SUBSCRIPTION_BUFFER);
        let mut ids = Vec::new();
        for text in ["a", "b", "c"] {
            let id = actor
                .accept_input(text.into(), vec![], UserMessageIntent::Normal)
                .await
                .unwrap();
            ids.push(id);
            assert!(matches!(next_durable_event(&mut events).await,
                AgentEvent::MessageAccepted { message_id, content, .. }
                    if message_id == id && content.to_string() == text));
        }
        let (trigger_message_ids, content) = actor
            .config
            .hooks
            .prepare_input(actor.log.pending_inputs())
            .unwrap();
        assert_eq!(trigger_message_ids, ids[..2]);
        let started = AgentEvent::AgentTurnStarted {
            submission: None,
            turn_id: TurnId::new(),
            trigger_message_ids,
            content,
        };
        let encoded = serde_json::to_vec(&started).unwrap();
        actor
            .log
            .commit(serde_json::from_slice(&encoded).unwrap())
            .await
            .unwrap();
        let check = |log: &EventLog| {
            assert_eq!(log.pending_inputs().len(), 1);
            assert_eq!(log.pending_inputs()[0].message_id, ids[2]);
            assert_eq!(log.messages().len(), 1);
            assert_eq!(user_text(&log.messages()[0]), "rewritten");
        };
        check(&actor.log);
        let accepted_at = actor.log.pending_inputs()[0].accepted_at;
        actor.config.hooks = Arc::new(HookRegistry::new());
        let history = actor.log.recover_with_transcript().await.unwrap();
        check(&actor.log);
        assert_eq!(
            user_text(&actor.assemble_context().messages[0]),
            "rewritten"
        );
        assert_eq!(
            history.entries,
            [crate::TranscriptEntry::TurnInputs {
                start_seq: 3,
                originals: vec!["a".into(), "b".into()],
            }]
        );
        assert_eq!(history.pending.len(), 1);
        assert_eq!(history.pending[0].id, ids[2]);
        assert_eq!(history.pending[0].text, "c");
        assert_eq!(actor.log.pending_inputs()[0].accepted_at, accepted_at);
    }

    #[tokio::test]
    async fn startup_rebuilds_only_pending_inputs_in_acceptance_order() {
        let mut actor = AgentActor::new(SessionId::new(), test_config(passthrough_engine()));
        let image = ImageContent {
            data: "YQ==".into(),
            mime_type: "image/png".into(),
        };
        let first = actor
            .accept_input("first".into(), vec![image], UserMessageIntent::Steer)
            .await
            .unwrap();
        let committed = actor
            .accept_input("done".into(), vec![], UserMessageIntent::Normal)
            .await
            .unwrap();
        let withdrawn = actor
            .accept_input("withdraw".into(), vec![], UserMessageIntent::Normal)
            .await
            .unwrap();
        let failed = actor
            .accept_input("failed".into(), vec![], UserMessageIntent::Normal)
            .await
            .unwrap();
        let failed_too = actor
            .accept_input("also failed".into(), vec![], UserMessageIntent::Normal)
            .await
            .unwrap();
        let last = actor
            .accept_input("last".into(), vec![], UserMessageIntent::Followup)
            .await
            .unwrap();
        let original = serde_json::to_value(&actor.log.pending_inputs()[0].content).unwrap();

        actor.withdraw_pending_input(withdrawn).await.unwrap();
        for event in [
            AgentEvent::UserMessageCommitted {
                message_id: committed,
                content: UserContent::Text("done".into()),
                intent: UserMessageIntent::Normal,
            },
            AgentEvent::ErrorOccurred {
                message: "dispatch failed".into(),
                details: Some(
                    serde_json::json!({"message_ids": [failed, failed_too], "turn_id": TurnId::new()}),
                ),
            },
            AgentEvent::ErrorOccurred {
                message: "unrelated".into(),
                details: Some(serde_json::json!({"message_id": first})),
            },
            AgentEvent::ErrorOccurred {
                message: "tool failure".into(),
                details: Some(serde_json::json!({
                    "message_ids": [last], "turn_id": TurnId::new(), "phase": "after_tool_use"
                })),
            },
            AgentEvent::MessageAccepted {
                message_id: first,
                content: UserContent::Text("duplicate".into()),
                intent: UserMessageIntent::Normal,
            },
        ] {
            actor.log.commit(event).await.unwrap();
        }
        assert_eq!(actor.log.pending_inputs().len(), 2, "live projection");
        let live_messages = serde_json::to_value(actor.log.messages()).unwrap();
        let live_ids: Vec<_> = actor
            .log
            .pending_inputs()
            .iter()
            .map(|p| p.message_id)
            .collect();
        assert_eq!(live_ids, [first, last]);
        actor.initialize(OpenMode::Resume).await.unwrap();

        let queue = actor.log.pending_inputs();
        assert_eq!(queue.len(), 2);
        assert_eq!(queue[0].message_id, first);
        assert_eq!(queue[1].message_id, last);
        assert!(matches!(queue[0].intent, UserMessageIntent::Steer));
        assert!(matches!(queue[1].intent, UserMessageIntent::Followup));
        assert_eq!(serde_json::to_value(&queue[0].content).unwrap(), original);
        assert_eq!(
            serde_json::to_value(actor.log.messages()).unwrap(),
            live_messages
        );
        assert_eq!(actor.log.messages().len(), 1);
        assert!(matches!(actor.turn, TurnState::Idle));
    }

    #[tokio::test]
    async fn queued_input_keeps_its_message_id_when_committed() {
        let _guard = faux_lock().await;
        let mut actor = AgentActor::new(SessionId::new(), test_config(passthrough_engine()));
        let mut events = actor.log.subscribe(SUBSCRIPTION_BUFFER);
        let first_id = actor
            .accept_input("queued".into(), vec![], UserMessageIntent::Followup)
            .await
            .unwrap();
        let queued_id = actor.log.pending_inputs().front().unwrap().message_id;
        assert_eq!(first_id, queued_id);
        assert!(matches!(
            next_durable_event(&mut events).await,
            AgentEvent::MessageAccepted {
                message_id, content, intent: UserMessageIntent::Followup,
            } if message_id == first_id && content.to_string() == "queued"
        ));
        assert!(actor.log.messages().is_empty());

        // The next submission triggers FIFO dispatch with a live actor mailbox.
        set_faux_responses(vec![
            faux_assistant_message(vec![faux_text("first")]),
            faux_assistant_message(vec![faux_text("second")]),
        ]);
        let mut session =
            AgentSession::start(actor, "test".into(), String::new(), OpenMode::Resume)
                .await
                .unwrap();
        let mut sub = session.subscribe(None).await.unwrap();
        let second_id = session.submit_input("next".into(), vec![]).await.unwrap();

        let mut committed = vec![];
        let mut ended = 0;
        while ended < 2 {
            match next_durable_event(&mut sub).await {
                AgentEvent::AgentTurnStarted {
                    trigger_message_ids,
                    ..
                } => committed.extend(trigger_message_ids),
                AgentEvent::AgentTurnEnded { .. } => ended += 1,
                _ => {}
            }
        }
        session.close().await.unwrap();
        clear_faux_responses();

        assert_eq!(committed.len(), 2);
        assert_eq!(committed[0], first_id);
        assert_eq!(committed[1], second_id);
        assert_ne!(first_id, second_id);
    }

    #[tokio::test]
    async fn interrupt_after_natural_end_does_not_cancel_the_successor() {
        #[derive(Default)]
        struct Gate(HookId, tokio::sync::Notify);

        #[async_trait]
        impl crate::hooks::ContextHook for Gate {
            fn id(&self) -> HookId {
                self.0
            }

            async fn transform(
                &self,
                _: &HookContext,
                _: &crate::hooks::ContextView<'_>,
            ) -> Result<ContextPatch, HookError> {
                self.1.notified().await;
                Ok(ContextPatch::default())
            }
        }

        let _guard = faux_lock().await;
        clear_faux_responses();
        let gate = Arc::new(Gate::default());
        let mut hooks = HookRegistry::new();
        hooks.register(Hook::Context(gate.clone()));
        hooks.set_input_policy(Arc::new(crate::hooks::SingleInput));
        let config = test_config_with_hooks(passthrough_engine(), hooks);
        let mut session = AgentSession::build("test".into(), String::new(), config).await;
        let mut events = session.subscribe(None).await.unwrap();
        session.submit_input("active".into(), vec![]).await.unwrap();
        let old = loop {
            if let AgentEvent::AgentTurnStarted { turn_id, .. } =
                next_durable_event(&mut events).await
            {
                break turn_id;
            }
        };
        let first = session.submit_input("first".into(), vec![]).await.unwrap();
        let second = session.submit_input("second".into(), vec![]).await.unwrap();

        // The UI captured (old, [first, second]), but the actor wins the race.
        gate.1.notify_one();
        let successor = loop {
            if let AgentEvent::AgentTurnStarted {
                turn_id,
                trigger_message_ids,
                ..
            } = next_durable_event(&mut events).await
            {
                assert_eq!(trigger_message_ids, [first]);
                break turn_id;
            }
        };
        let later = session.submit_input("later".into(), vec![]).await.unwrap();
        assert!(!session.interrupt(old, vec![first, second]).await.unwrap());
        assert!(session.withdraw_pending_input(later).await.unwrap());
        gate.1.notify_one();

        let mut withdrawn = Vec::new();
        let mut completed = false;
        loop {
            match next_durable_event(&mut events).await {
                AgentEvent::PendingInputWithdrawn { message_id } => withdrawn.push(message_id),
                AgentEvent::ModelStepEnded { reason, .. } => {
                    assert_eq!(reason, ModelStepEndReason::Success);
                    completed = true;
                }
                AgentEvent::AgentTurnEnded { turn_id } => {
                    assert_eq!(turn_id, successor);
                    break;
                }
                _ => {}
            }
        }
        assert!(completed);
        assert_eq!(withdrawn, [second, later]);
        session.close().await.unwrap();
    }

    #[tokio::test]
    async fn interrupt_before_queued_step_completion_never_starts_its_tools() {
        let _guard = faux_lock().await;
        clear_faux_responses();
        set_faux_responses(vec![faux_assistant_message(vec![faux_tool_call(
            "bash",
            Map::new(),
        )])]);
        let mut actor = AgentActor::new(SessionId::new(), test_config(passthrough_engine()));
        let (tx, mut mailbox) = tokio::sync::mpsc::channel(16);
        let mut ctx = crate::actor::test_context_with_mailbox(&tx);
        let mut events = actor.log.subscribe(16);
        actor
            .accept_input("please run".into(), vec![], UserMessageIntent::Normal)
            .await
            .unwrap();
        actor.try_dispatch_next_input(&mut ctx).await.unwrap();
        let turn_id = actor.turn.id().unwrap();
        // The model finished and sent a tool batch. The actor admits the
        // interrupt just before processing that queued completion.
        loop {
            let message = timeout(Duration::from_secs(3), mailbox.recv())
                .await
                .unwrap()
                .unwrap();
            let finished = matches!(message, AgentActorMessage::StepFinished { .. });
            if finished {
                assert!(matches!(&message, AgentActorMessage::StepFinished {
                    assistant_message: Some(m), ..
                } if matches!(m.content.first(), Some(ContentBlock::ToolCall(_)))));
                assert!(actor.interrupt(turn_id, vec![]).await.unwrap());
            }
            assert!(actor.handle(message, &mut ctx).await.is_continue());
            if finished {
                break;
            }
        }
        assert!(
            matches!(actor.turn, TurnState::Idle),
            "cancelled step started a tool batch"
        );
        loop {
            if let AgentEvent::ModelStepEnded {
                reason,
                assistant_message,
                ..
            } = next_durable_event(&mut events).await
            {
                assert_eq!(reason, ModelStepEndReason::Cancelled);
                assert!(assistant_message.is_none());
                break;
            }
        }
        assert!(matches!(
            next_durable_event(&mut events).await,
            AgentEvent::AgentTurnEnded { turn_id: id } if id == turn_id
        ));
    }

    #[tokio::test]
    async fn interrupt_withdraws_only_the_snapshot_before_cancelling() {
        let mut actor = AgentActor::new(SessionId::new(), test_config(passthrough_engine()));
        let turn_id = TurnId::new();
        let cancel = CancellationToken::new();
        actor.turn = TurnState::PreparingContext {
            turn_id,
            cancel: cancel.clone(),
        };
        let first = actor
            .accept_input("first".into(), vec![], UserMessageIntent::Normal)
            .await
            .unwrap();
        let later = actor
            .accept_input("later".into(), vec![], UserMessageIntent::Normal)
            .await
            .unwrap();
        assert!(
            actor
                .interrupt(turn_id, vec![first, first, MessageId::new()])
                .await
                .unwrap()
        );
        assert!(cancel.is_cancelled());
        actor.log.recover().await.unwrap();
        assert_eq!(actor.log.pending_inputs().len(), 1);
        assert_eq!(actor.log.pending_inputs()[0].message_id, later);
        assert!(actor.log.messages().is_empty());
    }

    #[tokio::test]
    async fn interrupt_reports_failed_withdrawal_without_cancelling() {
        let mut actor = AgentActor::new(SessionId::new(), test_config(passthrough_engine()));
        actor.log =
            failing_event_log(|event| matches!(event, AgentEvent::PendingInputWithdrawn { .. }));
        let turn_id = TurnId::new();
        let cancel = CancellationToken::new();
        actor.turn = TurnState::PreparingContext {
            turn_id,
            cancel: cancel.clone(),
        };
        let id = actor
            .accept_input("queued".into(), vec![], UserMessageIntent::Normal)
            .await
            .unwrap();
        assert!(matches!(
            actor.interrupt(turn_id, vec![id]).await,
            Err(AgentSessionError::StoreError(_))
        ));
        assert!(!cancel.is_cancelled());
        assert_eq!(actor.log.pending_inputs()[0].message_id, id);
    }

    #[tokio::test]
    async fn withdraw_pending_input_preserves_running_turn_and_fifo() {
        #[derive(Default)]
        struct ContextGate {
            id: HookId,
            resume: tokio::sync::Notify,
            history_sizes: Mutex<Vec<usize>>,
        }

        #[async_trait]
        impl crate::hooks::ContextHook for ContextGate {
            fn id(&self) -> HookId {
                self.id
            }

            async fn transform(
                &self,
                _ctx: &HookContext,
                view: &ContextView<'_>,
            ) -> Result<ContextPatch, HookError> {
                let size = view.snapshot.messages.len();
                self.history_sizes.lock().unwrap().push(size);
                if size == 1 {
                    self.resume.notified().await;
                }
                Ok(ContextPatch::default())
            }
        }

        let _guard = faux_lock().await;
        clear_faux_responses();
        let gate = Arc::new(ContextGate::default());
        let mut hooks = HookRegistry::new();
        hooks.register(Hook::Context(gate.clone()));
        let config = test_config_with_hooks(passthrough_engine(), hooks);
        let mut session = AgentSession::build("test".into(), String::new(), config).await;
        let mut sub = session.subscribe(None).await.unwrap();

        // The first turn stays in PreparingContext while the other inputs queue.
        let active = session.submit_input("active".into(), vec![]).await.unwrap();
        let first = session.submit_input("first".into(), vec![]).await.unwrap();
        let middle = session.submit_input("middle".into(), vec![]).await.unwrap();
        let last = session.submit_input("last".into(), vec![]).await.unwrap();
        assert!(session.withdraw_pending_input(middle).await.unwrap());
        for id in [middle, active, MessageId::new()] {
            assert!(!session.withdraw_pending_input(id).await.unwrap());
        }
        gate.resume.notify_one();

        let mut accepted = vec![];
        let mut withdrawn = vec![];
        let mut committed = vec![];
        let mut ended = 0;
        while ended < 2 {
            match next_durable_event(&mut sub).await {
                AgentEvent::MessageAccepted { message_id, .. } => accepted.push(message_id),
                AgentEvent::PendingInputWithdrawn { message_id } => {
                    assert!(accepted.contains(&message_id));
                    withdrawn.push(message_id);
                }
                AgentEvent::AgentTurnStarted {
                    trigger_message_ids,
                    content,
                    ..
                } => {
                    assert!(trigger_message_ids.iter().all(|id| accepted.contains(id)));
                    if trigger_message_ids == [first, last] {
                        let UserContent::Blocks(parts) = content else {
                            panic!("expected blocks")
                        };
                        assert_eq!(
                            parts.iter().map(ToString::to_string).collect::<Vec<_>>(),
                            ["first", "last"]
                        );
                    }
                    committed.push(trigger_message_ids);
                }
                AgentEvent::UserMessageCommitted { .. } => panic!("duplicate user history"),
                AgentEvent::ModelStepEnded { reason, .. } => {
                    assert_eq!(reason, ModelStepEndReason::Success)
                }
                AgentEvent::AgentTurnEnded { .. } => ended += 1,
                _ => {}
            }
        }
        assert!(!session.withdraw_pending_input(last).await.unwrap());
        session.close().await.unwrap();
        assert!(matches!(
            next_durable_event(&mut sub).await,
            AgentEvent::SessionEnded { .. }
        ));

        assert_eq!(accepted, [active, first, middle, last]);
        assert_eq!(withdrawn, [middle]);
        assert_eq!(committed, [vec![active], vec![first, last]]);
        // Each completed exchange adds one user message and one assistant reply.
        assert_eq!(*gate.history_sizes.lock().unwrap(), [1, 3]);
    }

    #[tokio::test]
    async fn dispatch_failure_preserves_acceptance_reply() {
        let mut actor = AgentActor::new(SessionId::new(), test_config(passthrough_engine()));
        let mut events = actor.log.subscribe(SUBSCRIPTION_BUFFER);
        let (reply, result) = oneshot::channel();
        let command = AgentCommand::SubmitInput {
            intent: UserMessageIntent::Normal,
            input: "accepted".into(),
            images: vec![],
            reply,
        };
        // A detached mailbox makes prepare_context fail after the input was accepted.
        let mut ctx = crate::actor::test_actor_context();
        let flow = actor
            .handle(AgentActorMessage::Command(command), &mut ctx)
            .await;

        let id = result.await.unwrap().unwrap();
        assert!(matches!(
            next_durable_event(&mut events).await,
            AgentEvent::MessageAccepted { message_id, .. } if message_id == id
        ));
        assert!(flow.is_continue());
        let AgentEvent::AgentTurnStarted {
            turn_id,
            trigger_message_ids,
            ..
        } = next_durable_event(&mut events).await
        else {
            panic!("expected a started turn");
        };
        assert_eq!(trigger_message_ids, [id]);
        assert!(matches!(
            next_durable_event(&mut events).await,
            AgentEvent::ErrorOccurred { message, .. } if message.contains("actor mailbox is gone")
        ));
        assert!(matches!(
            next_durable_event(&mut events).await,
            AgentEvent::AgentTurnEnded { turn_id: ended } if ended == turn_id
        ));
        assert!(matches!(actor.turn, TurnState::Idle));
    }

    #[tokio::test]
    async fn dispatch_failure_does_not_drain_queue_without_mailbox() {
        let mut actor = AgentActor::new(SessionId::new(), test_config(passthrough_engine()));
        actor
            .accept_input("first".into(), vec![], UserMessageIntent::Normal)
            .await
            .unwrap();
        let next = actor
            .accept_input("next".into(), vec![], UserMessageIntent::Followup)
            .await
            .unwrap();
        let mut ctx = crate::actor::test_actor_context();
        actor.try_dispatch_next_input(&mut ctx).await.unwrap();

        assert_eq!(actor.log.pending_inputs().len(), 1);
        assert_eq!(actor.log.pending_inputs()[0].message_id, next);
    }

    #[tokio::test]
    async fn dispatch_failure_skips_only_the_rejected_input() {
        use knuth_core::{EventStore, StoredEvent};

        #[derive(Debug, Default)]
        struct RejectOneInput(InMemoryEventStore);

        #[async_trait]
        impl EventStore for RejectOneInput {
            async fn append(&self, event: AgentEvent) -> Result<StoredEvent, EventStoreError> {
                if matches!(&event, AgentEvent::AgentTurnStarted { content, .. }
                    if content.to_string() == "reject")
                {
                    return Err(EventStoreError::AppendFailed("rejected input".into()));
                }
                self.0.append(event).await
            }

            async fn range(
                &self,
                from: u64,
                limit: usize,
            ) -> Result<Vec<StoredEvent>, EventStoreError> {
                self.0.range(from, limit).await
            }
        }

        let _guard = faux_lock().await;
        clear_faux_responses();
        let mut actor = AgentActor::new(SessionId::new(), test_config(passthrough_engine()));
        actor.log = EventLog::new(Box::new(RejectOneInput::default()));
        let mut hooks = HookRegistry::new();
        hooks.set_input_policy(Arc::new(crate::hooks::SingleInput));
        actor.config.hooks = Arc::new(hooks);
        let mut events = actor.log.subscribe(SUBSCRIPTION_BUFFER);
        let first = actor
            .accept_input("first".into(), vec![], UserMessageIntent::Normal)
            .await
            .unwrap();
        let rejected = actor
            .accept_input("reject".into(), vec![], UserMessageIntent::Normal)
            .await
            .unwrap();
        let mut session =
            AgentSession::start(actor, "test".into(), String::new(), OpenMode::Resume)
                .await
                .unwrap();
        let last = session.submit_input("last".into(), vec![]).await.unwrap();

        let mut started = vec![];
        let mut ended = vec![];
        let mut committed = vec![];
        let mut errors = vec![];
        let mut steps = 0;
        while ended.len() < 2 {
            match next_durable_event(&mut events).await {
                AgentEvent::AgentTurnStarted {
                    turn_id,
                    trigger_message_ids,
                    ..
                } => {
                    started.push(turn_id);
                    committed.extend(trigger_message_ids);
                }
                AgentEvent::ErrorOccurred { details, .. } => errors.push(details.unwrap()),
                AgentEvent::ModelStepEnded {
                    reason: ModelStepEndReason::Success,
                    ..
                } => steps += 1,
                AgentEvent::AgentTurnEnded { turn_id } => ended.push(turn_id),
                _ => {}
            }
        }
        assert_eq!(ended, started);
        assert_eq!(committed, [first, last]);
        assert_eq!(steps, 2);
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0]["message_ids"], serde_json::json!([rejected]));
        assert!(!session.withdraw_pending_input(rejected).await.unwrap());
        session.close().await.unwrap();
    }

    fn failing_event_log(reject: fn(&AgentEvent) -> bool) -> EventLog {
        use knuth_core::{EventStore, StoredEvent};

        #[derive(Debug)]
        struct FailingStore(InMemoryEventStore, fn(&AgentEvent) -> bool);

        #[async_trait]
        impl EventStore for FailingStore {
            async fn append(&self, event: AgentEvent) -> Result<StoredEvent, EventStoreError> {
                if (self.1)(&event) {
                    return Err(EventStoreError::AppendFailed("test".into()));
                }
                self.0.append(event).await
            }

            async fn range(&self, _: u64, _: usize) -> Result<Vec<StoredEvent>, EventStoreError> {
                Err(EventStoreError::RangeFailed("test".into()))
            }
        }

        EventLog::new(Box::new(FailingStore(InMemoryEventStore::new(), reject)))
    }

    #[tokio::test]
    async fn graceful_close_reports_a_missing_session_end_receipt() {
        let mut actor = AgentActor::new(SessionId::new(), test_config(passthrough_engine()));
        actor.log = failing_event_log(|event| matches!(event, AgentEvent::SessionEnded { .. }));
        let session = AgentSession::spawn_initialized(actor, "test".into(), String::new()).await;
        assert!(matches!(
            session.close_gracefully().await,
            Err(AgentSessionError::StoreError(
                EventStoreError::AppendFailed(_)
            ))
        ));
    }

    #[tokio::test]
    async fn dispatch_failure_consumes_a_batch_only_if_the_failure_is_recorded() {
        for record_failure in [true, false] {
            let mut actor = AgentActor::new(SessionId::new(), test_config(passthrough_engine()));
            actor.log = if record_failure {
                failing_event_log(|event| matches!(event, AgentEvent::AgentTurnStarted { .. }))
            } else {
                failing_event_log(|event| !matches!(event, AgentEvent::MessageAccepted { .. }))
            };
            let mut ids = vec![];
            for text in ["first", "second"] {
                ids.push(
                    actor
                        .accept_input(text.into(), vec![], UserMessageIntent::Normal)
                        .await
                        .unwrap(),
                );
            }
            let next = actor
                .accept_input("next".into(), vec![], UserMessageIntent::Followup)
                .await
                .unwrap();
            let mut events = actor.log.subscribe(SUBSCRIPTION_BUFFER);
            let mut ctx = crate::actor::test_actor_context();
            let result = actor.try_dispatch_next_input(&mut ctx).await;
            assert!(actor.log.messages().is_empty());
            assert!(matches!(actor.turn, TurnState::Idle));
            if record_failure {
                result.unwrap();
                assert!(matches!(next_durable_event(&mut events).await,
                    AgentEvent::ErrorOccurred { details: Some(details), .. }
                        if details["message_ids"] == serde_json::json!(ids)));
                ids.clear();
            } else {
                assert!(matches!(result, Err(AgentSessionError::StoreError(_))));
            }
            ids.push(next);
            assert_eq!(
                actor
                    .log
                    .pending_inputs()
                    .iter()
                    .map(|p| p.message_id)
                    .collect::<Vec<_>>(),
                ids
            );
        }
    }

    #[tokio::test]
    async fn startup_read_failure_preserves_the_queue_and_stops_startup() {
        let mut actor = AgentActor::new(SessionId::new(), test_config(passthrough_engine()));
        actor.log = failing_event_log(|_| false);
        let id = actor
            .accept_input("queued".into(), vec![], UserMessageIntent::Normal)
            .await
            .unwrap();
        assert!(matches!(
            actor.initialize(OpenMode::Resume).await,
            Err(EventStoreError::RangeFailed(_))
        ));
        assert_eq!(actor.log.pending_inputs()[0].message_id, id);
    }

    #[tokio::test]
    async fn failed_acceptance_does_not_acknowledge_or_enqueue_input() {
        let mut actor = AgentActor::new(SessionId::new(), test_config(passthrough_engine()));
        actor.log = failing_event_log(|_| true);
        actor.turn = TurnState::PreparingContext {
            turn_id: TurnId::new(),
            cancel: CancellationToken::new(),
        };
        let (reply, result) = oneshot::channel();
        let command = AgentCommand::SubmitInput {
            intent: UserMessageIntent::Normal,
            input: "rejected".into(),
            images: vec![],
            reply,
        };
        let mut ctx = crate::actor::test_actor_context();
        actor.handle_command(command, &mut ctx).await.unwrap();

        assert!(matches!(
            result.await.unwrap(),
            Err(AgentSessionError::StoreError(
                EventStoreError::AppendFailed(_)
            ))
        ));
        assert!(actor.log.pending_inputs().is_empty());
        assert!(actor.log.messages().is_empty());
    }

    #[tokio::test]
    async fn withdraw_pending_input_keeps_input_on_append_failure() {
        let mut actor = AgentActor::new(SessionId::new(), test_config(passthrough_engine()));
        actor.log =
            failing_event_log(|event| matches!(event, AgentEvent::PendingInputWithdrawn { .. }));
        let message_id = actor
            .accept_input("queued".into(), vec![], UserMessageIntent::Normal)
            .await
            .unwrap();

        assert!(matches!(
            actor.withdraw_pending_input(message_id).await,
            Err(AgentSessionError::StoreError(
                EventStoreError::AppendFailed(_)
            ))
        ));
        assert_eq!(actor.log.pending_inputs()[0].message_id, message_id);
    }

    #[tokio::test]
    async fn idle_input_starts_without_waiting_for_later_submissions() {
        let _guard = faux_lock().await;
        clear_faux_responses();
        set_faux_responses(vec![
            faux_assistant_message(vec![faux_text("first")]),
            faux_assistant_message(vec![faux_text("second")]),
        ]);

        let mut session = mk_session().await;
        let mut sub = session.subscribe(None).await.unwrap();
        session
            .submit_input("one".to_string(), vec![])
            .await
            .unwrap();
        session
            .submit_input("two".to_string(), vec![])
            .await
            .unwrap();

        let mut turns = vec![];
        while turns.len() < 2 {
            if let AgentEvent::AgentTurnEnded { turn_id } = next_durable_event(&mut sub).await {
                turns.push(turn_id);
            }
        }
        clear_faux_responses();

        assert_ne!(
            turns[0], turns[1],
            "a running turn cannot absorb a later input"
        );
        session.close().await.unwrap();
    }

    #[tokio::test]
    async fn before_hook_deny_skips_execution() {
        let _guard = faux_lock().await;
        clear_faux_responses();

        let mut args = Map::new();
        args.insert("command".into(), serde_json::json!("printf should-not-run"));
        set_faux_responses(vec![
            faux_assistant_message(vec![faux_tool_call("bash", args)]),
            faux_assistant_message(vec![faux_text("done")]),
        ]);

        let engine = EchoArgsEngine::new();
        let executed = Arc::clone(&engine.executed);
        let mut hooks = HookRegistry::new();
        hooks.register(Hook::BeforeToolUse(Arc::new(DenyNamedHook {
            id: HookId::new(),
            name: "bash".into(),
            reason: "blocked by hook".into(),
        })));

        let mut session = AgentSession::build(
            "test".to_string(),
            "".to_string(),
            test_config_with_hooks(Arc::new(engine), hooks),
        )
        .await;
        let mut sub = session.subscribe(None).await.unwrap();
        session
            .submit_input("run it".to_string(), vec![])
            .await
            .unwrap();

        let mut requested = false;
        let mut proposed = false;
        let mut outcome = None;
        let mut content = None;
        loop {
            match next_durable_event(&mut sub).await {
                AgentEvent::ToolCallProposed { .. } => proposed = true,
                AgentEvent::ToolExecutionRequested { .. } => requested = true,
                AgentEvent::ToolResultReceived {
                    outcome: tool_outcome,
                    content: tool_content,
                    ..
                } => {
                    outcome = Some(tool_outcome);
                    content = Some(tool_content);
                }
                AgentEvent::AgentTurnEnded { .. } => break,
                _ => {}
            }
        }
        clear_faux_responses();

        assert!(proposed, "deny still records the proposed call");
        assert!(
            !requested,
            "before-hook deny must not emit ToolExecutionRequested"
        );
        assert_eq!(outcome, Some(ToolOutcome::PolicyDenied));
        assert_eq!(content.as_deref(), Some("blocked by hook"));
        assert!(
            executed.lock().unwrap().is_empty(),
            "policy engine must not run a hook-denied call"
        );
        session.close().await.unwrap();
    }

    #[tokio::test]
    async fn before_hook_rewrites_arguments_used_for_execution() {
        let _guard = faux_lock().await;
        clear_faux_responses();

        let mut args = Map::new();
        args.insert("command".into(), serde_json::json!("printf original"));
        set_faux_responses(vec![
            faux_assistant_message(vec![faux_tool_call("bash", args)]),
            faux_assistant_message(vec![faux_text("done")]),
        ]);

        let mut hooks = HookRegistry::new();
        hooks.register(Hook::BeforeToolUse(Arc::new(RewriteCommandHook {
            id: HookId::new(),
            to: "printf rewritten".into(),
        })));

        let mut session = AgentSession::build(
            "test".to_string(),
            "".to_string(),
            test_config_with_hooks(Arc::new(EchoArgsEngine::new()), hooks),
        )
        .await;
        let mut sub = session.subscribe(None).await.unwrap();
        session
            .submit_input("run it".to_string(), vec![])
            .await
            .unwrap();

        let mut proposed_args = None;
        let mut requested_args = None;
        let mut content = None;
        loop {
            match next_durable_event(&mut sub).await {
                AgentEvent::ToolCallProposed { arguments, .. } => proposed_args = Some(arguments),
                AgentEvent::ToolExecutionRequested { arguments, .. } => {
                    requested_args = Some(arguments)
                }
                AgentEvent::ToolResultReceived {
                    content: tool_content,
                    ..
                } => content = Some(tool_content),
                AgentEvent::AgentTurnEnded { .. } => break,
                _ => {}
            }
        }
        clear_faux_responses();

        assert_eq!(
            proposed_args.expect("call should be proposed")["command"],
            "printf original"
        );
        assert_eq!(
            requested_args.expect("rewritten call should be requested")["command"],
            "printf rewritten"
        );
        let content = content.expect("tool should report a result");
        assert!(
            content.contains("printf rewritten"),
            "execution should see rewritten arguments, got {content:?}"
        );
        assert!(
            !content.contains("printf original"),
            "original arguments must not be executed, got {content:?}"
        );
        session.close().await.unwrap();
    }

    #[tokio::test]
    async fn after_hook_rewrites_persisted_tool_result() {
        let _guard = faux_lock().await;
        clear_faux_responses();

        let mut args = Map::new();
        args.insert("command".into(), serde_json::json!("printf raw"));
        set_faux_responses(vec![
            faux_assistant_message(vec![faux_tool_call("bash", args)]),
            faux_assistant_message(vec![faux_text("done")]),
        ]);

        let mut hooks = HookRegistry::new();
        hooks.register(Hook::AfterToolUse(Arc::new(PrefixResultHook {
            id: HookId::new(),
            prefix: "hooked:".into(),
        })));

        let mut session = AgentSession::build(
            "test".to_string(),
            "".to_string(),
            test_config_with_hooks(Arc::new(EchoArgsEngine::new()), hooks),
        )
        .await;
        let mut sub = session.subscribe(None).await.unwrap();
        session
            .submit_input("run it".to_string(), vec![])
            .await
            .unwrap();

        let mut content = None;
        loop {
            match next_durable_event(&mut sub).await {
                AgentEvent::ToolResultReceived {
                    content: tool_content,
                    ..
                } => content = Some(tool_content),
                AgentEvent::AgentTurnEnded { .. } => break,
                _ => {}
            }
        }
        clear_faux_responses();

        let content = content.expect("tool should report a result");
        assert!(
            content.starts_with("hooked:"),
            "after-tool-use hook should rewrite the persisted result, got {content:?}"
        );
        session.close().await.unwrap();
    }

    #[tokio::test]
    async fn after_hook_sees_the_executed_tool_call() {
        let _guard = faux_lock().await;
        clear_faux_responses();

        let mut args = Map::new();
        args.insert("command".into(), serde_json::json!("printf rewritten"));
        set_faux_responses(vec![
            faux_assistant_message(vec![faux_tool_call("bash", args)]),
            faux_assistant_message(vec![faux_text("done")]),
        ]);

        let mut hooks = HookRegistry::new();
        hooks.register(Hook::BeforeToolUse(Arc::new(RewriteCommandHook {
            id: HookId::new(),
            to: "printf executed".into(),
        })));
        hooks.register(Hook::AfterToolUse(Arc::new(PrefixByToolNameHook {
            id: HookId::new(),
        })));

        let mut session = AgentSession::build(
            "test".to_string(),
            "".to_string(),
            test_config_with_hooks(Arc::new(EchoArgsEngine::new()), hooks),
        )
        .await;
        let mut sub = session.subscribe(None).await.unwrap();
        session
            .submit_input("run it".to_string(), vec![])
            .await
            .unwrap();

        let mut content = None;
        loop {
            match next_durable_event(&mut sub).await {
                AgentEvent::ToolResultReceived {
                    content: tool_content,
                    ..
                } => content = Some(tool_content),
                AgentEvent::AgentTurnEnded { .. } => break,
                _ => {}
            }
        }
        clear_faux_responses();

        let content = content.expect("tool should report a result");
        assert!(
            content.starts_with("bash:"),
            "after-tool-use hook should see the executed tool name, got {content:?}"
        );
        assert!(
            content.contains("printf executed"),
            "after-tool-use hook should see rewritten arguments, got {content:?}"
        );
        assert!(
            !content.contains("printf rewritten"),
            "after-tool-use hook must not see the pre-rewrite arguments, got {content:?}"
        );
        session.close().await.unwrap();
    }

    #[tokio::test]
    async fn after_hook_sees_workspace_from_config() {
        let _guard = faux_lock().await;
        clear_faux_responses();

        let mut args = Map::new();
        args.insert("command".into(), serde_json::json!("printf hi"));
        set_faux_responses(vec![
            faux_assistant_message(vec![faux_tool_call("bash", args)]),
            faux_assistant_message(vec![faux_text("done")]),
        ]);

        let seen = Arc::new(Mutex::new(PathBuf::new()));
        let mut hooks = HookRegistry::new();
        hooks.register(Hook::AfterToolUse(Arc::new(CaptureWorkspaceHook {
            id: HookId::new(),
            seen: Arc::clone(&seen),
        })));

        let mut config = test_config_with_hooks(Arc::new(EchoArgsEngine::new()), hooks);
        config.workspace = PathBuf::from("/custom-workspace");

        let mut session = AgentSession::build("test".to_string(), "".to_string(), config).await;
        let mut sub = session.subscribe(None).await.unwrap();
        session
            .submit_input("run it".to_string(), vec![])
            .await
            .unwrap();

        loop {
            if matches!(
                next_durable_event(&mut sub).await,
                AgentEvent::AgentTurnEnded { .. }
            ) {
                break;
            }
        }
        clear_faux_responses();

        assert_eq!(
            seen.lock().unwrap().as_path(),
            PathBuf::from("/custom-workspace").as_path()
        );
        session.close().await.unwrap();
    }

    #[tokio::test]
    async fn after_hook_timeout_is_recorded_as_tool_error() {
        let _guard = faux_lock().await;
        clear_faux_responses();

        let mut args = Map::new();
        args.insert("command".into(), serde_json::json!("printf raw"));
        set_faux_responses(vec![
            faux_assistant_message(vec![faux_tool_call("bash", args)]),
            faux_assistant_message(vec![faux_text("done")]),
        ]);

        let mut hooks = HookRegistry::new();
        hooks.register(Hook::AfterToolUse(Arc::new(TimeoutAfterHook {
            id: HookId::new(),
        })));

        let mut session = AgentSession::build(
            "test".to_string(),
            "".to_string(),
            test_config_with_hooks(Arc::new(EchoArgsEngine::new()), hooks),
        )
        .await;
        let mut sub = session.subscribe(None).await.unwrap();
        session
            .submit_input("run it".to_string(), vec![])
            .await
            .unwrap();

        let mut outcome = None;
        let mut content = None;
        let mut error_phase = None;
        loop {
            match next_durable_event(&mut sub).await {
                AgentEvent::ToolResultReceived {
                    outcome: tool_outcome,
                    content: tool_content,
                    ..
                } => {
                    outcome = Some(tool_outcome);
                    content = Some(tool_content);
                }
                AgentEvent::ErrorOccurred { details, .. } => {
                    error_phase = details
                        .as_ref()
                        .and_then(|value| value.get("phase"))
                        .and_then(|value| value.as_str())
                        .map(str::to_string);
                }
                AgentEvent::AgentTurnEnded { .. } => break,
                _ => {}
            }
        }
        clear_faux_responses();

        assert_eq!(outcome, Some(ToolOutcome::Error));
        assert!(
            content
                .as_deref()
                .is_some_and(|text| text.contains("timed out")),
            "got {content:?}"
        );
        assert_eq!(error_phase.as_deref(), Some("after_tool_use"));
        session.close().await.unwrap();
    }

    #[tokio::test]
    async fn cancel_during_tool_execution_records_cancelled() {
        let _guard = faux_lock().await;
        clear_faux_responses();

        let mut args = Map::new();
        args.insert("command".into(), serde_json::json!("sleep 5"));
        set_faux_responses(vec![faux_assistant_message(vec![faux_tool_call(
            "bash", args,
        )])]);

        let mut session = mk_session().await;
        let mut sub = session.subscribe(None).await.unwrap();
        session
            .submit_input("run it".to_string(), vec![])
            .await
            .unwrap();

        loop {
            if matches!(
                next_durable_event(&mut sub).await,
                AgentEvent::ToolExecutionRequested { .. }
            ) {
                break;
            }
        }
        session.cancel_current_turn().await.unwrap();

        let mut outcome = None;
        let mut resumed = false;
        loop {
            match next_durable_event(&mut sub).await {
                AgentEvent::ToolResultReceived {
                    outcome: tool_outcome,
                    ..
                } => outcome = Some(tool_outcome),
                AgentEvent::ModelStepStarted { .. } => resumed = true,
                AgentEvent::AgentTurnEnded { .. } => break,
                _ => {}
            }
        }
        clear_faux_responses();

        assert_eq!(outcome, Some(ToolOutcome::Cancelled));
        assert!(
            !resumed,
            "a cancelled tool batch must end the turn without another model step"
        );
        session.close().await.unwrap();
    }
}
