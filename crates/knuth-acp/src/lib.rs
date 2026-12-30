//! ACP V2 over stdio. SDK callbacks route in wire order and never wait for
//! the model or a permission. One ordered worker owns each active session.
use agent_client_protocol::v2::{ConnectionTo, Responder, schema as s};
use agent_client_protocol::{Agent, Client, Error, Result, Stdio};
use knuth_kit::config::{Settings, default_config_dir};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};
use tokio::sync::mpsc;
use tokio_util::{sync::CancellationToken, task::TaskTracker};

mod commands;
mod content;
mod discovery;
mod projection;
mod session;

use session::{Command, Setup};

type Connection = ConnectionTo<Client>;

struct Server {
    settings: Option<Settings>,
    system_prompt: fn(&Path, Option<&str>) -> String,
    root: PathBuf,
    inboxes: Mutex<HashMap<s::SessionId, mpsc::UnboundedSender<Command>>>,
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
        let mut inboxes = self.inboxes.lock().unwrap();
        inboxes.retain(|_, inbox| !inbox.is_closed());
        if let Some(inbox) = inboxes.get(&id) {
            return deliver(inbox, Command::Resume(setup), &id);
        }
        let (tx, rx) = mpsc::unbounded_channel();
        inboxes.insert(id.clone(), tx);
        let server = self.clone();
        self.tasks.spawn(async move {
            session::drive(server.clone(), cx, &id, setup, rx).await;
            // A new resume may have installed a replacement after close.
            let mut inboxes = server.inboxes.lock().unwrap();
            if inboxes.get(&id).is_some_and(|inbox| inbox.is_closed()) {
                inboxes.remove(&id);
            }
        });
        Ok(())
    }

    fn send(&self, id: &s::SessionId, command: Command) -> Result<()> {
        match self.inboxes.lock().unwrap().get(id) {
            Some(inbox) => deliver(inbox, command, id),
            None => command.inactive(id),
        }
    }
}

fn deliver(
    inbox: &mpsc::UnboundedSender<Command>,
    command: Command,
    id: &s::SessionId,
) -> Result<()> {
    match inbox.send(command) {
        Ok(()) => Ok(()),
        Err(e) => e.0.inactive(id),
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
        inboxes: Mutex::default(),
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
                    let root = server.root.clone();
                    cx.spawn(async move {
                        reply.respond_with_result(discovery::list(&root, request).await)
                    })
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
