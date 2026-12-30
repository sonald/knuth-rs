//! ACP V2 over stdio. SDK callbacks route in wire order and never wait for
//! the model or a permission. One ordered worker owns each active session.
use agent_client_protocol::v2::{ConnectionTo, Responder, schema as s};
use agent_client_protocol::{Agent, Client, Error, Result, Stdio};
use knuth_kit::config::{Settings, default_config_dir};
use knuth_kit::policy::WorkspaceAccess;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};
use tokio::sync::{mpsc, watch};
use tokio_util::{sync::CancellationToken, task::TaskTracker};

mod commands;
mod content;
mod discovery;
mod options;
mod projection;
mod session;

use session::{Command, Setup};

type Connection = ConnectionTo<Client>;

struct Active {
    inbox: mpsc::UnboundedSender<Command>,
    access: Option<watch::Receiver<WorkspaceAccess>>,
}

struct Server {
    settings: Option<Settings>,
    system_prompt: fn(&Path, Option<&str>) -> String,
    root: PathBuf,
    active: Mutex<HashMap<s::SessionId, Active>>,
    tasks: TaskTracker,
    shutdown: CancellationToken,
}

fn invalid(reason: impl ToString) -> Error {
    Error::invalid_params().data(reason.to_string())
}

fn internal(reason: &str) -> Error {
    Error::internal_error().data(reason.to_owned())
}

fn not_found(id: &s::SessionId) -> Error {
    s::Error::session_not_found(id.clone()).into()
}

impl Server {
    fn images(&self) -> bool {
        self.settings
            .as_ref()
            .is_some_and(|cfg| cfg.model.input.contains(&ai::InputModality::Image))
    }

    fn setup(self: &Arc<Self>, cx: Connection, id: s::SessionId, setup: Setup) -> Result<()> {
        let mut active = self.active.lock().unwrap();
        active.retain(|_, session| !session.inbox.is_closed());
        if let Some(session) = active.get(&id) {
            return deliver(self, &session.inbox, Command::Resume(setup), &id);
        }
        let (tx, rx) = mpsc::unbounded_channel();
        active.insert(
            id.clone(),
            Active {
                inbox: tx,
                access: None,
            },
        );
        let server = self.clone();
        self.tasks.spawn(async move {
            session::drive(server.clone(), cx, &id, setup, rx).await;
            // A new resume may have installed a replacement after close.
            let mut active = server.active.lock().unwrap();
            if active.get(&id).is_some_and(|s| s.inbox.is_closed()) {
                active.remove(&id);
            }
        });
        Ok(())
    }

    fn send(&self, id: &s::SessionId, command: Command) -> Result<()> {
        match self.active.lock().unwrap().get(id) {
            Some(session) => deliver(self, &session.inbox, command, id),
            None => command.inactive(self, id),
        }
    }

    fn access(&self, id: &s::SessionId) -> Option<WorkspaceAccess> {
        let active = self.active.lock().unwrap();
        let session = active.get(id).filter(|s| !s.inbox.is_closed())?;
        Some(session.access.as_ref()?.borrow().clone())
    }
}

fn deliver(
    server: &Server,
    inbox: &mpsc::UnboundedSender<Command>,
    command: Command,
    id: &s::SessionId,
) -> Result<()> {
    match inbox.send(command) {
        Ok(()) => Ok(()),
        Err(e) => e.0.inactive(server, id),
    }
}

/// Serve one editor connection. Even without model credentials, negotiate the
/// protocol and allow read-only discovery. Never print diagnostics on stdout.
pub async fn serve(
    settings: anyhow::Result<Settings>,
    system_prompt: fn(&Path, Option<&str>) -> String,
) -> anyhow::Result<()> {
    let server = Arc::new(Server {
        settings: settings
            .inspect_err(|e| eprintln!("Knuth configuration: {e}"))
            .ok(),
        system_prompt,
        root: default_config_dir()?.join("sessions"),
        active: Mutex::default(),
        tasks: TaskTracker::new(),
        shutdown: CancellationToken::new(),
    });
    let mut prompt =
        s::PromptCapabilities::new().embedded_context(s::PromptEmbeddedContextCapabilities::new());
    if server.images() {
        prompt = prompt.image(s::PromptImageCapabilities::new());
    }
    let system_prompt = s::SessionSystemPromptCapabilities::new().mode(
        s::SessionSystemPromptModeCapabilities::new()
            .override_(s::SessionSystemPromptOverrideCapabilities::new()),
    );
    let capabilities = s::AgentCapabilities::new().session(
        s::SessionCapabilities::new()
            .prompt(prompt)
            .additional_directories(s::SessionAdditionalDirectoriesCapabilities::new())
            .title(s::SessionTitleCapabilities::new())
            .delete(s::SessionDeleteCapabilities::new())
            .options(s::SessionOptionsCapabilities::new())
            .system_prompt(system_prompt),
    );

    // The SDK owns framing, negotiation, request IDs, request cancellation
    // and the pre-initialization guard. Only advertise implemented extensions.
    let connection = Agent
        .v2()
        .name("knuth")
        .on_receive_request(
            async move |request: s::InitializeRequest,
                        reply: Responder<s::InitializeResponse>,
                        _: Connection| {
                reply.respond(
                    s::InitializeResponse::new(
                        request.protocol_version,
                        s::Implementation::new("knuth", env!("CARGO_PKG_VERSION")).title("Knuth"),
                    )
                    .capabilities(capabilities.clone()),
                )
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            {
                let server = server.clone();
                async move |request: s::NewSessionRequest,
                            reply: Responder<s::NewSessionResponse>,
                            cx: Connection| {
                    let id = knuth_core::ids::SessionId::new();
                    server.setup(cx, id.to_string().into(), Setup::New(request, reply))
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            {
                let server = server.clone();
                async move |request: s::ResumeSessionRequest,
                            reply: Responder<s::ResumeSessionResponse>,
                            cx: Connection| {
                    server.setup(
                        cx,
                        request.session_id.clone(),
                        Setup::Resume(request, reply),
                    )
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            {
                let server = server.clone();
                async move |request: s::ListSessionsRequest,
                            reply: Responder<s::ListSessionsResponse>,
                            cx: Connection| {
                    let server = server.clone();
                    cx.spawn(async move {
                        reply.respond_with_result(discovery::list(&server, request).await)
                    })
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            {
                let server = server.clone();
                async move |request: s::SetSessionTitleRequest,
                            reply: Responder<s::SetSessionTitleResponse>,
                            _: Connection| {
                    server.send(&request.session_id, Command::Title(request.title, reply))
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            {
                let server = server.clone();
                async move |request: s::DeleteSessionRequest,
                            reply: Responder<s::DeleteSessionResponse>,
                            _: Connection| {
                    server.send(&request.session_id, Command::Delete(reply))
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            {
                let server = server.clone();
                async move |request: s::SessionOptionsRequest,
                            reply: Responder<s::SessionOptionsResponse>,
                            cx: Connection| {
                    let server = server.clone();
                    cx.spawn(async move {
                        reply.respond_with_result(options::inspect(&server, request).await)
                    })
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            {
                let server = server.clone();
                async move |request: s::SetSessionConfigOptionRequest,
                            reply: Responder<s::SetSessionConfigOptionResponse>,
                            _: Connection| {
                    server.send(
                        &request.session_id,
                        Command::Set(request.config_id, request.value, reply),
                    )
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            {
                let server = server.clone();
                async move |request: s::PromptRequest,
                            reply: Responder<s::PromptResponse>,
                            _: Connection| {
                    server.send(&request.session_id.clone(), Command::Prompt(request, reply))
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            {
                let server = server.clone();
                async move |request: s::CancelToolCallRequest,
                            reply: Responder<s::CancelToolCallResponse>,
                            _: Connection| {
                    server.send(
                        &request.session_id,
                        Command::CancelTool(request.tool_call_id, reply),
                    )
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            {
                let server = server.clone();
                async move |request: s::CloseSessionRequest,
                            reply: Responder<s::CloseSessionResponse>,
                            _: Connection| {
                    server.send(&request.session_id, Command::Close(reply))
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_notification(
            {
                let server = server.clone();
                async move |cancel: s::CancelSessionNotification, _: Connection| {
                    server.send(&cancel.session_id, Command::Cancel)
                }
            },
            agent_client_protocol::on_receive_notification!(),
        )
        .connect_to(Stdio::new())
        .await;

    // The SDK drops connection-scoped tasks on EOF. Session workers are
    // intentionally tracked separately so tools can stop and commit receipts.
    server.shutdown.cancel();
    server.tasks.close();
    server.tasks.wait().await;
    connection?;
    Ok(())
}
