use super::{
    Connection, Server,
    commands::{self, Catalog},
    content::{self, Input},
    discovery, internal, invalid, not_found, options,
    projection::{self, Projection},
    s,
};
use agent_client_protocol::{Error, Result, v2::Responder};
use futures::{FutureExt, StreamExt, future::BoxFuture, stream::FuturesUnordered};
use knuth_agent::AgentSession;
use knuth_core::{
    AgentEvent, AgentSubscription, SessionEvent,
    ids::{MessageId, ToolInvocationId, TurnId},
};
use knuth_kit::{
    policy::{DefaultPolicyEngine, ToolApproval, WorkspaceAccess},
    skill::SkillSet,
};
use s::{SessionUpdate as Update, StateUpdate as State};
use std::{
    collections::{HashMap, VecDeque},
    path::PathBuf,
    sync::Arc,
};
use tokio::sync::{mpsc, watch};

type PromptReply = Responder<s::PromptResponse>;
type CloseReply = Responder<s::CloseSessionResponse>;
type DeleteReply = Responder<s::DeleteSessionResponse>;
type Permission = BoxFuture<'static, (ToolApproval, Result<bool>)>;

pub(super) enum Setup {
    New(s::NewSessionRequest, Responder<s::NewSessionResponse>),
    Resume(s::ResumeSessionRequest, Responder<s::ResumeSessionResponse>),
}

struct SetupOptions {
    cwd: PathBuf,
    additional_directories: Vec<PathBuf>,
    read_only: Option<bool>,
    system: Option<String>,
}

impl Setup {
    fn validate(&self, server: &Server) -> Result<SetupOptions> {
        let (cwd, extra, mcp, system, options) = match self {
            Self::New(r, _) => (
                &r.cwd,
                &r.additional_directories,
                &r.mcp_servers,
                &r.system_prompt,
                &r.config_options,
            ),
            Self::Resume(r, _) => {
                if !matches!(r.replay_from, None | Some(s::ReplayFrom::Start(_))) {
                    return Err(invalid("Only replayFrom.type=start is supported"));
                }
                (
                    &r.cwd,
                    &r.additional_directories,
                    &r.mcp_servers,
                    &r.system_prompt,
                    &r.config_options,
                )
            }
        };
        if !mcp.is_empty() {
            return Err(invalid("MCP transports are not supported"));
        }
        let read_only = options::initial(options::startup(server), options)?;
        let (cwd, additional_directories) = discovery::roots(cwd, extra)?;
        // Assemble the supplied instructions afresh. Re-sending the same
        // append on resume must never concatenate it with its previous copy.
        let build = server.system_prompt;
        let system = match system {
            None if matches!(self, Self::New(..)) => Some(build(&cwd, None)),
            None => None, // retain the committed prompt
            Some(prompt) => {
                if prompt.content.is_empty() {
                    return Err(invalid("systemPrompt.content must contain text"));
                }
                let mut text = String::new();
                for block in &prompt.content {
                    let s::ContentBlock::Text(block) = block else {
                        return Err(invalid("Only text is supported in systemPrompt"));
                    };
                    text.push_str(&block.text);
                }
                Some(match prompt.mode {
                    s::SystemPromptMode::Append => format!("{}\n\n{text}", build(&cwd, None)),
                    s::SystemPromptMode::Override => build(&cwd, Some(&text)),
                    _ => return Err(invalid("Unknown systemPrompt mode")),
                })
            }
        };
        Ok(SetupOptions {
            cwd,
            additional_directories,
            read_only,
            system,
        })
    }

    fn reject(self, error: Error) -> Result<()> {
        match self {
            Self::New(_, reply) => reply.respond_with_error(error),
            Self::Resume(_, reply) => reply.respond_with_error(error),
        }
    }
}

pub(super) enum Command {
    Resume(Setup),
    Title(String, Responder<s::SetSessionTitleResponse>),
    Delete(DeleteReply),
    Set(
        s::SessionConfigId,
        s::SessionConfigOptionValue,
        Responder<s::SetSessionConfigOptionResponse>,
    ),
    Prompt(s::PromptRequest, PromptReply),
    CancelTool(s::ToolCallId, Responder<s::CancelToolCallResponse>),
    Cancel,
    Close(CloseReply),
}

impl Command {
    pub fn inactive(self, server: &Server, id: &s::SessionId) -> Result<()> {
        match self {
            // History management also works for a closed session. Never
            // activate it, append a session start, or dispatch an input.
            Self::Title(text, reply) => {
                let (root, id) = (server.root.clone(), id.clone());
                server.tasks.spawn(async move {
                    let _ = reply.respond_with_result(discovery::rename(&root, &id, &text).await);
                });
                Ok(())
            }
            Self::Delete(reply) => {
                let (root, id) = (server.root.clone(), id.clone());
                server.tasks.spawn(async move {
                    let _ = reply.respond_with_result(discovery::delete(&root, &id).await);
                });
                Ok(())
            }
            Self::Resume(setup) => setup.reject(not_found(id)),
            Self::Set(_, _, reply) => reply.respond_with_error(not_found(id)),
            Self::Prompt(_, reply) => reply.respond_with_error(not_found(id)),
            Self::CancelTool(_, reply) => reply.respond_with_error(not_found(id)),
            Self::Close(reply) => reply.respond(s::CloseSessionResponse::new()),
            Self::Cancel => Ok(()),
        }
    }
}

// A single submission may have multiple outstanding JSON-RPC requests.
struct Held {
    input: Input,
    local: Option<commands::Local>,
    replies: Vec<PromptReply>,
}

impl Held {
    fn answer(self, result: Result<s::PromptResponse>) {
        for reply in self.replies {
            let _ = reply.respond_with_result(result.clone());
        }
    }

    fn cancelled(&self) -> bool {
        self.replies
            .iter()
            .any(|reply| reply.cancellation().is_cancelled())
    }
}

fn withdrawn(queue: &VecDeque<Held>) -> impl Future<Output = usize> + use<> {
    let mut cancellations = FuturesUnordered::new();
    for (i, held) in queue.iter().enumerate() {
        for reply in &held.replies {
            let token = reply.cancellation();
            cancellations.push(async move {
                token.cancelled().await;
                i
            });
        }
    }
    async move {
        cancellations
            .next()
            .await
            .expect("held prompt has responders")
    }
}

struct Session {
    id: s::SessionId,
    cx: Connection,
    cwd: PathBuf,
    access: watch::Sender<WorkspaceAccess>,
    images: bool,
    context_window: u32,
    catalog: Catalog,
    startup_mode: &'static str,
    agent: AgentSession,
    events: AgentSubscription,
    approvals: mpsc::Receiver<ToolApproval>,
    permissions: HashMap<ToolInvocationId, Permission>,
    projection: Projection,
    user_title: Option<String>,
    held: VecDeque<Held>,
    turn: Option<TurnId>,
    blocked: bool,
    cancelling: bool,
    closing: bool,
    closes: Vec<CloseReply>,
    deletes: Vec<DeleteReply>,
}

pub(super) async fn drive(
    server: Arc<Server>,
    cx: Connection,
    id: &s::SessionId,
    mut setup: Setup,
    mut inbox: mpsc::UnboundedReceiver<Command>,
) {
    let mut session = match Session::open(&server, cx, id, &mut setup).await {
        Ok(session) => session,
        Err(error) => {
            inbox.close();
            let _ = setup.reject(error);
            while let Some(command) = inbox.recv().await {
                let _ = command.inactive(&server, id);
            }
            return;
        }
    };
    if let Some(active) = server.active.lock().unwrap().get_mut(id) {
        active.access = Some(session.access.subscribe());
    }
    if session.ready(setup).is_err() {
        session.closing = true;
    }
    session.run(&server, &mut inbox).await;
    // Release the SQLite owner lock before a client can reopen this ID.
    let result = session.agent.close().await;
    let deleted = match &result {
        Ok(()) if !session.deletes.is_empty() => discovery::delete(&server.root, id).await,
        Ok(()) => Ok(s::DeleteSessionResponse::new()),
        Err(_) => Err(internal("Cannot delete a session that failed to close")),
    };
    inbox.close();
    for reply in session.deletes {
        let _ = reply.respond_with_result(deleted.clone());
    }
    for reply in session.closes {
        let _ = reply.respond_with_result(match &result {
            Ok(()) => Ok(s::CloseSessionResponse::new()),
            Err(_) => Err(internal("Failed to close session")),
        });
    }
    while let Some(command) = inbox.recv().await {
        let _ = command.inactive(&server, id);
    }
}

impl Session {
    async fn open(
        server: &Server,
        cx: Connection,
        id: &s::SessionId,
        setup: &mut Setup,
    ) -> Result<Self> {
        let uuid = discovery::id(id)?;
        let SetupOptions {
            cwd,
            additional_directories,
            read_only,
            system,
        } = setup.validate(server)?;
        let dir = server.root.join(uuid.to_string());
        let user_title = if matches!(setup, Setup::Resume(..)) {
            discovery::check_workspace(server, id, &cwd).await?
        } else {
            None
        };
        let settings = server.settings.as_ref().ok_or_else(|| {
            internal("Configure KNUTH_MODEL and provider credentials before opening a session")
        })?;
        let skills = SkillSet::discover(&cwd);
        let names = skills.names().into_iter().map(str::to_owned).collect();
        let mut policy = DefaultPolicyEngine::with_skills(settings.policy_mode.clone(), skills);
        let approvals = policy.tool_approvals();
        let access = policy.workspace_access(WorkspaceAccess {
            additional_directories,
            read_only: read_only.unwrap_or_default(),
        });
        let config = settings.agent_config(cwd.clone(), dir.clone(), policy);
        let mut tools: Vec<_> = config
            .policy_engine
            .schemas()
            .into_iter()
            .map(|tool| tool.name)
            .collect();
        tools.sort();
        let catalog = Catalog {
            model: format!("{}/{}", settings.model.provider.0, settings.model.id),
            tools,
            skills: names,
        };
        let mut projection = Projection::default();
        let (mut agent, events) = match setup {
            Setup::New(..) => {
                tokio::fs::create_dir_all(&dir)
                    .await
                    .map_err(|_| internal("Cannot create session directory"))?;
                let mut agent =
                    AgentSession::open(uuid, String::new(), String::new(), config, false)
                        .await
                        .map_err(|_| internal("Cannot create session"))?;
                let events = agent
                    .subscribe(None)
                    .await
                    .map_err(|_| internal("Cannot follow session"))?;
                (agent, events)
            }
            Setup::Resume(..) => {
                let opened = AgentSession::resume_for_insertion(uuid, config, |event| {
                    projection.observe(event, &cwd);
                }).await.map_err(|err| {
                    tracing::warn!(%err, "Knuth session recovery failed");
                    internal("Cannot safely resume session. Check for another owner, queued work or missing tool receipts.")
                })?;
                projection.finish_recovery();
                opened
            }
        };
        if let Some(system) = system
            && agent.set_system_prompt(system).await.is_err()
        {
            let _ = agent.close().await;
            return Err(internal("Cannot initialize system prompt"));
        }
        Ok(Self {
            id: id.clone(),
            cx,
            cwd,
            access,
            images: server.images(),
            context_window: settings.model.context_window,
            catalog,
            startup_mode: options::startup(server),
            agent,
            events,
            approvals,
            permissions: HashMap::new(),
            projection,
            user_title,
            held: VecDeque::new(),
            turn: None,
            blocked: false,
            cancelling: false,
            closing: false,
            closes: vec![],
            deletes: vec![],
        })
    }

    fn emit(&self, update: Update) -> Result<()> {
        self.cx
            .send_notification(s::UpdateSessionNotification::new(self.id.clone(), update))
    }

    fn state(&self) -> State {
        if self.turn.is_none() {
            State::Idle(
                s::IdleStateUpdate::new()
                    .stop_reason(self.projection.reason.clone())
                    .background(vec![]),
            )
        } else if self.blocked {
            State::RequiresAction(s::RequiresActionStateUpdate::new().background(vec![]))
        } else {
            State::Running(s::RunningStateUpdate::new().background(vec![]))
        }
    }

    fn snapshot(&self) -> Result<()> {
        self.emit(self.projection.info(self.user_title.as_deref()))?;
        self.emit(self.projection.context(self.context_window))?;
        self.emit(Update::StateUpdate(self.state()))
    }

    fn config(&self) -> Vec<s::SessionConfigOption> {
        options::list(self.startup_mode, self.access.borrow().read_only)
    }

    fn set_read_only(&mut self, read_only: bool) -> bool {
        if read_only == self.access.borrow().read_only {
            return false;
        }
        self.access.send_modify(|a| a.read_only = read_only);
        if read_only {
            // Dismiss old permission dialogs. Policy rechecks any grant
            // already in flight before it lets an invocation execute.
            self.permissions.clear();
            while self.approvals.try_recv().is_ok() {}
            self.blocked = false;
        }
        true
    }

    fn ready(&self, setup: Setup) -> Result<()> {
        match setup {
            Setup::New(_, reply) => {
                reply.respond(
                    s::NewSessionResponse::new(self.id.clone())
                        .config_options(self.config())
                        .available_commands(commands::available()),
                )?;
                self.emit(Update::StateUpdate(self.state()))
            }
            Setup::Resume(request, reply) => {
                // No await in this section. The same worker processes live
                // updates after the snapshot and the response, in order.
                if request.replay_from.is_some() {
                    for update in self.projection.replay() {
                        self.emit(update)?;
                    }
                    self.emit(Update::ReplayComplete(s::ReplayComplete::new()))?;
                }
                self.snapshot()?;
                reply.respond(
                    s::ResumeSessionResponse::new()
                        .config_options(self.config())
                        .available_commands(commands::available()),
                )
            }
        }
    }

    async fn prompt(&mut self, request: s::PromptRequest, reply: PromptReply) -> Result<()> {
        // Look up receipts before model-dependent validation. A retry of an
        // image input stays valid if we reopened with a text-only model.
        if let Some(key) = request.idempotency_key.as_ref().map(|k| k.as_str()) {
            if let Some(id) = self.projection.inserted.get(key) {
                return reply.respond(s::PromptResponse::new(id.clone()));
            }
            if let Some(held) = self
                .held
                .iter_mut()
                .find(|held| held.input.submission.idempotency_key.as_deref() == Some(key))
            {
                held.replies.push(reply);
                return Ok(());
            }
        }
        let local = commands::recognize(&request.prompt);
        let input = match Input::parse(request, self.images).await {
            Ok(input) => input,
            Err(e) => return reply.respond_with_error(e),
        };
        self.held.push_back(Held {
            input,
            local,
            replies: vec![reply],
        });
        Ok(())
    }

    fn local(&mut self, command: commands::Local, held: Held) -> Result<()> {
        let (blocks, key) = content::original(&held.input.content, Some(&held.input.submission));
        let id = s::MessageId::new(MessageId::new().to_string());
        if let Some(key) = key {
            self.projection.inserted.insert(key, id.clone());
        }
        held.answer(Ok(s::PromptResponse::new(id.clone())));
        self.emit(Update::UserMessage(s::UserMessage::new(id).content(blocks)))?;
        self.emit(Update::StateUpdate(State::Running(
            s::RunningStateUpdate::new().background(vec![]),
        )))?;
        let answer = self.catalog.answer(
            command,
            &self.id,
            &self.cwd,
            options::selected(self.startup_mode, self.access.borrow().read_only),
            self.projection.usage,
        );
        self.emit(Update::AgentMessage(
            s::AgentMessage::new(MessageId::new().to_string()).content(vec![answer.into()]),
        ))?;
        self.projection.reason = Some(s::StopReason::EndTurn);
        self.emit(Update::StateUpdate(self.state()))
    }

    async fn dispatch(&mut self) {
        while self.turn.is_none()
            && !self.closing
            && let Some(held) = self.held.pop_front()
        {
            if held.cancelled() {
                held.answer(Err(Error::request_cancelled()));
                continue;
            }
            if let Some(command) = held.local {
                if self.local(command, held).is_err() {
                    self.closing = true;
                }
                continue;
            }
            let Held { input, replies, .. } = held;
            let inserted = self
                .agent
                .insert_input(input.content, input.submission)
                .await;
            let result = match inserted {
                Ok((id, turn)) => {
                    self.turn = Some(turn);
                    Ok(s::PromptResponse::new(id.to_string()))
                }
                Err(_) => Err(internal("Cannot insert message")),
            };
            for reply in replies {
                let _ = reply.respond_with_result(result.clone());
            }
            // The event was published before the insertion acknowledgement.
            // Apply it before admitting another request, including a retry.
            if self.turn.is_some() {
                self.next_insertion().await;
            }
        }
    }

    async fn next_insertion(&mut self) {
        while !self.closing {
            let Some(event) = self.events.next().await else {
                self.reconnect().await;
                continue;
            };
            let start = matches!(
                event.as_durable().map(|e| &e.event),
                Some(AgentEvent::AgentTurnStarted { .. })
            );
            self.event(event);
            if start {
                return;
            }
        }
    }

    async fn reconnect(&mut self) {
        match self.agent.subscribe(Some(self.projection.next_seq)).await {
            Ok(events) => self.events = events,
            Err(_) => self.broken(),
        }
    }

    fn broken(&mut self) {
        self.closing = true;
        self.permissions.clear();
        if self.turn.take().is_some() {
            self.projection.reason = Some(projection::failure());
            let _ = self.snapshot();
        }
    }

    async fn cancel(&mut self) {
        for held in self.held.drain(..) {
            held.answer(Err(Error::request_cancelled()));
        }
        if let Some(turn) = self.turn
            && !self.cancelling
        {
            self.cancelling = self
                .agent
                .interrupt(turn, Vec::new())
                .await
                .unwrap_or(false);
        }
        // Dropping the SDK response futures sends $/cancel_request. Interrupt
        // first so a dropped approval cannot race ahead of the cancel token.
        self.permissions.clear();
    }

    async fn command(&mut self, command: Command, server: &Server) -> Result<()> {
        if self.closing && !matches!(command, Command::Close(_) | Command::Delete(_)) {
            if !self.deletes.is_empty()
                && let Command::Title(_, reply) = command
            {
                return reply.respond_with_error(not_found(&self.id));
            }
            return command.inactive(server, &self.id);
        }
        match command {
            Command::Title(text, reply) => {
                let result = discovery::rename(&server.root, &self.id, &text).await;
                if let Ok(stored) = &result {
                    self.user_title = Some(stored.title.clone());
                    self.emit(self.projection.info(self.user_title.as_deref()))?;
                }
                reply.respond_with_result(result)?;
            }
            Command::Set(id, value, reply) => {
                let Some(read_only) = options::restriction(self.startup_mode, &id, &value) else {
                    return reply.respond_with_error(invalid("Unknown option or invalid value"));
                };
                let blocked = self.blocked;
                if self.set_read_only(read_only) {
                    if blocked && !self.blocked && !self.cancelling {
                        self.emit(Update::StateUpdate(self.state()))?;
                    }
                    self.emit(Update::ConfigOptionUpdate(s::ConfigOptionUpdate::new(
                        self.config(),
                    )))?;
                }
                reply.respond(s::SetSessionConfigOptionResponse::new(self.config()))?;
            }
            Command::Prompt(request, reply) => self.prompt(request, reply).await?,
            Command::CancelTool(call, reply) => {
                let Some(id) = self.projection.active_invocation(&call) else {
                    return reply.respond_with_error(invalid("Unknown or finished tool call"));
                };
                match self.agent.cancel_tool(id).await {
                    Ok(true) => {
                        // Signal the invocation before dismissing just its dialog.
                        self.permissions.remove(&id);
                        self.update_blocked();
                        reply.respond(s::CancelToolCallResponse::new())?;
                    }
                    Ok(false) => {
                        reply.respond_with_error(invalid("Tool call cannot be cancelled"))?
                    }
                    Err(_) => reply.respond_with_error(internal("Cannot reach the session"))?,
                }
            }
            Command::Cancel => self.cancel().await,
            Command::Delete(reply) => {
                self.deletes.push(reply);
                self.closing = true;
                self.cancel().await;
            }
            Command::Close(reply) => {
                self.closes.push(reply);
                self.closing = true;
                self.cancel().await;
            }
            Command::Resume(setup) => match setup.validate(server) {
                Err(e) => setup.reject(e)?,
                Ok(options) if options.cwd != self.cwd => {
                    setup.reject(invalid("Session belongs to another workspace"))?
                }
                Ok(options) => {
                    if let Some(system) = options.system
                        && self.agent.set_system_prompt(system).await.is_err()
                    {
                        return setup.reject(internal("Cannot update system prompt"));
                    }
                    self.access.send_modify(|access| {
                        access.additional_directories = options.additional_directories;
                    });
                    if let Some(read_only) = options.read_only {
                        self.set_read_only(read_only);
                    }
                    self.ready(setup)?;
                }
            },
        }
        Ok(())
    }

    fn event(&mut self, event: SessionEvent) {
        let stored = match event {
            SessionEvent::Live(live) => {
                if let Some(update) = self.projection.live(live) {
                    let _ = self.emit(update);
                }
                return;
            }
            SessionEvent::Durable(stored) => stored,
        };
        for update in self.projection.observe(&stored, &self.cwd) {
            let _ = self.emit(update);
        }
        match stored.event {
            AgentEvent::AgentTurnStarted { .. } => {
                let _ = self.emit(Update::StateUpdate(self.state()));
                let _ = self.emit(self.projection.info(self.user_title.as_deref()));
            }
            AgentEvent::AgentTurnEnded { turn_id } if self.turn == Some(turn_id) => {
                self.turn = None;
                if self.cancelling {
                    self.projection.reason = Some(s::StopReason::Cancelled);
                }
                self.cancelling = false;
                self.blocked = false;
                self.permissions.clear();
                let _ = self.snapshot();
            }
            AgentEvent::ToolResultReceived { .. } => self.update_blocked(),
            _ => {}
        }
    }

    fn update_blocked(&mut self) {
        let blocked =
            !self.permissions.is_empty() && self.permissions.len() == self.projection.outstanding;
        if !self.cancelling && blocked != self.blocked {
            self.blocked = blocked;
            let _ = self.emit(Update::StateUpdate(self.state()));
        }
    }

    async fn ask(&mut self, approval: ToolApproval) {
        if !approval.pending() || self.cancelling || self.closing {
            return;
        }
        let id = approval.key().invocation_id;
        // Policy runs only after the effective invocation was committed.
        // Its channel may win the select race against the event channel.
        // Never display the original proposal for a rewritten invocation.
        let call = loop {
            if self.closing || !approval.pending() || self.turn != Some(approval.key().turn_id) {
                return;
            }
            if let Some(call) = self.projection.requested(id) {
                break call.clone();
            }
            match self.events.next().await {
                Some(event) => self.event(event),
                None => self.reconnect().await,
            }
        };
        let grant = format!("allow-{id}");
        let options = vec![
            s::PermissionOption::new(
                grant.clone(),
                "Allow once",
                s::PermissionOptionKind::AllowOnce,
            ),
            s::PermissionOption::new(
                format!("deny-{id}"),
                "Reject",
                s::PermissionOptionKind::RejectOnce,
            ),
        ];
        let mut description =
            serde_json::to_string_pretty(&approval.call().arguments).expect("JSON argument map");
        if let Some(target) = approval.target() {
            description = format!(
                "Target {}\n\n{description}",
                target.display().to_string().escape_debug()
            );
        }
        let request = s::RequestPermissionRequest::new(
            self.id.clone(),
            format!(
                "Allow {} in {}?",
                approval.call().name,
                approval.cwd().display().to_string().escape_debug()
            ),
            options,
        )
        .description(description)
        .subject(s::RequestPermissionSubject::from(call));
        let response = self.cx.send_request(request);
        self.permissions.insert(id, async move {
            let allow = response.block_task().await.map(|answer| {
                matches!(answer.outcome, s::RequestPermissionOutcome::Selected(option) if option.option_id.0.as_ref() == grant)
            });
            (approval, allow)
        }.boxed());
        self.update_blocked();
    }

    async fn run(&mut self, server: &Server, inbox: &mut mpsc::UnboundedReceiver<Command>) {
        while !self.closing || self.turn.is_some() {
            tokio::select! {
                biased;
                _ = server.shutdown.cancelled(), if !self.closing => {
                    self.closing = true;
                    self.cancel().await;
                }
                Some(command) = inbox.recv() => {
                    if self.command(command, server).await.is_err() {
                        self.closing = true;
                        self.cancel().await;
                    }
                }
                i = withdrawn(&self.held), if !self.held.is_empty() => {
                    self.held.remove(i).unwrap().answer(Err(Error::request_cancelled()));
                }
                event = self.events.next() => match event {
                    Some(event) => self.event(event),
                    None => self.reconnect().await,
                },
                Some(approval) = self.approvals.recv() => self.ask(approval).await,
                (approval, decision) = async {
                    futures::future::select_all(self.permissions.values_mut()).await.0
                }, if !self.permissions.is_empty() => {
                    self.permissions.remove(&approval.key().invocation_id);
                    // The SDK fails pending requests before connect_to returns.
                    // Keep the approval alive until the actor knows the turn
                    // was interrupted. A peer-supplied error is just a denial.
                    if let Err(error) = &decision
                        && (agent_client_protocol::is_incoming_transport_closed(error)
                            || agent_client_protocol::is_connection_terminated(error))
                    {
                        self.closing = true;
                        self.cancel().await;
                        continue;
                    }
                    let allow = decision.unwrap_or(false);
                    self.update_blocked();
                    if allow && approval.pending() {
                        let update = self.projection.status(approval.key().invocation_id, s::ToolCallStatus::InProgress);
                        let _ = self.emit(update);
                    }
                    approval.respond(allow);
                }
            }
            if self.turn.is_none() && !self.held.is_empty() && inbox.is_empty() {
                self.dispatch().await;
            }
        }
        for held in self.held.drain(..) {
            held.answer(Err(Error::request_cancelled()));
        }
    }
}
