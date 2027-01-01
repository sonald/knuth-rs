//! Real policy, SQLite and filesystem. Capture the actual Context passed to AI.
use ai::{
    ApiProvider, AssistantMessageEventStream, Context, ToolCall,
    providers::faux::{
        FauxProvider, faux_assistant_message as reply, faux_text, faux_tool_call,
        set_faux_responses,
    },
};
use futures::StreamExt;
use knuth_agent::{AgentConfig, AgentSession, hooks::*};
use knuth_core::{
    AgentEvent, AgentEvent::*, AgentSubscription, ProjectInstructions, RebuildReason, ToolOutcome,
    ids::*,
};
use knuth_kit::{
    hooks::AgentsMd,
    policy::{DefaultPolicyEngine, PolicyMode},
};
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::time::timeout;

// This binary owns its provider registry and Faux queue.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
const API: &str = "instruction-test";
const WAIT: Duration = Duration::from_secs(15);

#[derive(Default, Clone)]
struct Capture {
    requests: Arc<Mutex<Vec<Context>>>,
    probes: Arc<Mutex<Vec<usize>>>,
}

impl ApiProvider for Capture {
    fn api(&self) -> &str {
        API
    }
    fn stream(
        &self,
        model: &ai::Model,
        context: &Context,
        options: Option<&ai::StreamOptions>,
    ) -> AssistantMessageEventStream {
        self.requests.lock().unwrap().push(context.clone());
        FauxProvider::default().stream(model, context, options)
    }
    fn stream_simple(
        &self,
        _: &ai::Model,
        _: &Context,
        _: Option<&ai::SimpleStreamOptions>,
    ) -> AssistantMessageEventStream {
        unreachable!()
    }
}

impl ProjectInstructionHook for Capture {
    fn scan(&self, workspace: &Path, dirs: &[PathBuf]) -> Result<ProjectInstructions, String> {
        let observed = AgentsMd.scan(workspace, dirs)?;
        self.probes.lock().unwrap().push(observed.len());
        Ok(observed)
    }
}

fn config(root: &Path, capture: &Capture, policy: DefaultPolicyEngine) -> AgentConfig {
    ai::register_api_provider(Box::new(capture.clone()), Some(API.into()));
    let mut hooks = HookRegistry::new();
    hooks.set_project_instructions(Arc::new(capture.clone()));
    let mut model = ai::get_model(&"anthropic".into(), "claude-sonnet-5-6").unwrap();
    model.api = API.into();
    AgentConfig {
        model,
        options: Default::default(),
        policy_engine: Arc::new(policy),
        policy_context: Default::default(),
        hooks: Arc::new(hooks),
        workspace: root.to_owned(),
        session_dir: root.to_owned(),
    }
}

fn standard(root: &Path, capture: &Capture) -> AgentConfig {
    config(
        root,
        capture,
        DefaultPolicyEngine::with_default_tools(PolicyMode::AcceptEdits),
    )
}

async fn open(id: SessionId, cfg: AgentConfig, resume: bool) -> AgentSession {
    let mut session = AgentSession::open(id, "test".into(), String::new(), cfg, resume)
        .await
        .unwrap();
    if !resume {
        session.set_system_prompt("stable".into()).await.unwrap();
    }
    session
}

async fn finish(mut sub: AgentSubscription) -> Vec<AgentEvent> {
    timeout(WAIT, async {
        let mut events = vec![];
        loop {
            let item = sub.next().await.unwrap();
            if let Some(stored) = item.as_durable() {
                events.push(stored.event.clone());
                if matches!(stored.event, AgentTurnEnded { .. }) {
                    return events;
                }
            }
        }
    })
    .await
    .unwrap()
}

async fn turn(
    session: &mut AgentSession,
    mut replies: Vec<ai::AssistantMessage>,
) -> Vec<AgentEvent> {
    replies.push(reply(vec![faux_text("done")]));
    set_faux_responses(replies);
    let sub = session.subscribe(None).await.unwrap();
    session.submit_input("fix".into(), vec![]).await.unwrap();
    finish(sub).await
}

fn call(name: &str, args: Value) -> ai::ContentBlock {
    faux_tool_call(name, args.as_object().unwrap().clone())
}
fn write(path: &str, content: &str) -> ai::ContentBlock {
    call("write_file", json!({"path":path,"content":content}))
}
fn read(path: &str) -> ai::AssistantMessage {
    reply(vec![call("read_file", json!({"path":path}))])
}
fn edit(to: &str) -> ai::ContentBlock {
    call(
        "edit_file",
        json!({"path":"crates/knuth-agent/settings",
        "expected_version":"sha256:624b60c58c9d8bfb6ff1886c2fd605d2adeb6ea4da576068201b6c6958ce93f4",
        "edits":[{"old_string":"30","new_string":to}]}),
    )
}

fn project() -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    for (scope, text) in [
        ("", "ruleROOT"),
        ("crates", "ruleCRATES"),
        ("crates/ai", "ruleAI"),
        ("crates/knuth-agent", "ruleAGENT"),
        ("crates/knuth-cli", "ruleCLI"),
    ] {
        let dir = root.path().join(scope);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("AGENTS.md"), text).unwrap();
        fs::write(dir.join("settings"), "30").unwrap();
    }
    root
}

fn text(context: &Context) -> String {
    json!(context.messages).to_string()
}

fn prefix(old: &Context, new: &Context) {
    assert_eq!(old.system_prompt, new.system_prompt);
    assert_eq!(
        serde_json::to_vec(&old.tools).unwrap(),
        serde_json::to_vec(&new.tools).unwrap()
    );
    assert_eq!(
        serde_json::to_vec(&old.messages).unwrap(),
        serde_json::to_vec(&new.messages[..old.messages.len()]).unwrap()
    );
}

#[tokio::test]
async fn mixed_batch_withholds_only_unseen_writes_and_never_replays_siblings() {
    let _lock = SERIAL.lock().await;
    let tmp = project();
    let root = tmp.path();
    let id = SessionId::new();
    let capture = Capture::default();
    let mut session = open(id, standard(root, &capture), false).await;
    let events = turn(
        &mut session,
        vec![
            read("crates/ai/settings"),
            reply(vec![
                write("crates/ai/done", "once"),
                write("crates/knuth-cli/new/out", "stale"),
                edit("60"),
            ]),
        ],
    )
    .await;
    assert_eq!(
        fs::read_to_string(root.join("crates/ai/done")).unwrap(),
        "once"
    );
    assert!(!root.join("crates/knuth-cli/new").exists());
    assert_eq!(
        fs::read_to_string(root.join("crates/knuth-agent/settings")).unwrap(),
        "30"
    );
    let mut proposed = HashSet::new();
    let mut requested = HashSet::new();
    let mut receipts = HashSet::new();
    for e in &events {
        match e {
            ToolCallProposed { invocation_id, .. } => assert!(proposed.insert(*invocation_id)),
            ToolExecutionRequested { invocation_id, .. } => {
                assert!(requested.insert(*invocation_id))
            }
            ToolResultReceived {
                invocation_id,
                outcome,
                content,
                ..
            } => {
                assert!(receipts.insert(*invocation_id));
                if requested.contains(invocation_id) {
                    assert!(outcome.is_success());
                } else {
                    assert_eq!(*outcome, ToolOutcome::Error);
                    assert!(content.contains("Write not executed"));
                }
            }
            _ => {}
        }
    }
    assert_eq!(proposed, receipts);
    assert_eq!((proposed.len(), requested.len()), (4, 2));
    // Force a real reopen. The only permitted changes are fresh model calls.
    session.close().await.unwrap();
    let mut session = open(id, standard(root, &capture), true).await;
    let next = turn(
        &mut session,
        vec![reply(vec![
            write("crates/knuth-cli/new/out", "replanned"),
            edit("90"),
        ])],
    )
    .await;
    session.close().await.unwrap();
    assert_eq!(
        next.iter()
            .filter(|e| matches!(e, ToolExecutionRequested { .. }))
            .count(),
        2
    );
    assert_eq!(
        fs::read_to_string(root.join("crates/knuth-cli/new/out")).unwrap(),
        "replanned"
    );
    assert_eq!(
        fs::read_to_string(root.join("crates/knuth-agent/settings")).unwrap(),
        "90"
    );
    let req = capture.requests.lock().unwrap();
    assert_eq!(req.len(), 5);
    assert!(text(&req[0]).contains("ruleROOT") && !text(&req[0]).contains("ruleAI"));
    assert!(text(&req[1]).contains("ruleAI") && !text(&req[1]).contains("ruleCLI"));
    for key in ["ruleROOT", "ruleCRATES", "ruleAI", "ruleCLI", "ruleAGENT"] {
        assert_eq!(text(&req[2]).matches(key).count(), 1);
        assert_eq!(text(&req[4]).matches(key).count(), 1);
    }
    let messages = &req[2].messages;
    let assistant = messages
        .iter()
        .rposition(|m| matches!(m, ai::Message::Assistant(_)))
        .unwrap();
    assert!(
        messages[assistant + 1..assistant + 4]
            .iter()
            .all(|m| matches!(m, ai::Message::ToolResult(_)))
    );
    for pair in req.windows(2) {
        prefix(&pair[0], &pair[1]);
    }
    eprintln!(
        "mixed batch: 3 proposed, 1 executed, 2 withheld; 3 unique receipts. Next turn: 2 fresh writes, 0 sibling retries."
    );
}

struct Redirect(HookId);
#[async_trait::async_trait]
impl BeforeToolUseHook for Redirect {
    fn id(&self) -> HookId {
        self.0
    }
    async fn transform(
        &self,
        _: &HookContext,
        call: &ToolCall,
    ) -> Result<BeforeToolUseResult, HookError> {
        let modified_arguments = (call.arguments.get("path") == Some(&json!("crates/ai/alias")))
            .then(|| {
                let mut args = call.arguments.clone();
                args.insert("path".into(), json!("crates/knuth-cli/output"));
                args
            });
        Ok(BeforeToolUseResult {
            permission: ToolCallDecision::Allow,
            modified_arguments,
            additional_content: None,
        })
    }
}

#[tokio::test]
async fn preflight_uses_rewritten_target_and_detects_update_revoke_and_creation() {
    let _lock = SERIAL.lock().await;
    let tmp = project();
    let root = tmp.path();
    let capture = Capture::default();
    let mut cfg = standard(root, &capture);
    Arc::get_mut(&mut cfg.hooks)
        .unwrap()
        .register(Hook::BeforeToolUse(Arc::new(Redirect(HookId::new()))));
    let mut session = open(SessionId::new(), cfg, false).await;
    turn(&mut session, vec![read("crates/ai/settings")]).await;
    let file = root.join("crates/knuth-cli/AGENTS.md");
    let alias = "crates/ai/alias";
    let mut index = None;
    for (i, body) in [Some("ruleCLI"), Some("UPDATED"), None, Some("NEW")]
        .into_iter()
        .enumerate()
    {
        if let Some(body) = body {
            fs::write(&file, body).unwrap();
        } else {
            fs::remove_file(&file).unwrap();
        }
        capture.probes.lock().unwrap().clear();
        let events = turn(
            &mut session,
            vec![reply(vec![write(alias, "not allowed yet")])],
        )
        .await;
        assert_eq!(*capture.probes.lock().unwrap(), [1, 3, 3]);
        assert!(!root.join(alias).exists() && !root.join("crates/knuth-cli/output").exists());
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, ToolExecutionRequested { .. }))
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(
                    e,
                    ToolResultReceived {
                        outcome: ToolOutcome::Error,
                        ..
                    }
                ))
                .count(),
            1
        );
        let last = events
            .iter()
            .rev()
            .find_map(|e| match e {
                ModelStepStarted { context, .. } => context.as_ref(),
                _ => None,
            })
            .unwrap();
        assert_eq!(last.instructions.len(), 1);
        assert_eq!(last.instructions["crates/knuth-cli"].as_deref(), body);
        let req = capture.requests.lock().unwrap();
        let after = req.last().unwrap();
        let before = &req[req.len() - 2];
        let first = before
            .messages
            .iter()
            .zip(&after.messages)
            .position(|(a, b)| json!(a) != json!(b));
        assert_eq!(first, index);
        let rebuild = last.prefix.unwrap().rebuild;
        assert_eq!(rebuild.map(|r| r.from), first);
        assert_eq!(
            rebuild.map(|r| r.reason),
            first.map(|_| RebuildReason::ProjectInstructions)
        );
        let visible = text(after);
        for marker in ["ruleCLI", "UPDATED", "NEW"] {
            assert_eq!(
                visible.matches(marker).count(),
                usize::from(body == Some(marker)),
                "step {i}"
            );
        }
        index = body.map(|_| after.messages.len() - 1);
    }
    // Same effective call after replanning, with both checks satisfied.
    capture.probes.lock().unwrap().clear();
    let events = turn(&mut session, vec![reply(vec![write(alias, "ok")])]).await;
    let counts = capture.probes.lock().unwrap().clone();
    assert_eq!(counts, [1, 3, 3, 3]);
    eprintln!("depth-2 write probes (step, preflight, locked recheck, follow-up): {counts:?}");
    assert!(events.iter().any(|e| matches!(
        e,
        ToolResultReceived {
            outcome: ToolOutcome::ExecSuccess,
            ..
        }
    )));
    assert_eq!(
        fs::read_to_string(root.join("crates/knuth-cli/output")).unwrap(),
        "ok"
    );
    assert!(!root.join(alias).exists());
    session.close().await.unwrap();
}

#[tokio::test]
async fn lock_recheck_observes_new_ancestor_after_approval_and_precedes_mkdir() {
    let _lock = SERIAL.lock().await;
    let tmp = project();
    let root = tmp.path();
    let capture = Capture::default();
    let mut engine = DefaultPolicyEngine::with_default_tools(PolicyMode::Ask);
    let mut approvals = engine.tool_approvals();
    let mut session = open(SessionId::new(), config(root, &capture, engine), false).await;
    turn(&mut session, vec![read("crates/ai/settings")]).await;
    let path = "crates/ai/new/note";
    set_faux_responses(vec![
        reply(vec![write(path, "stale")]),
        reply(vec![faux_text("rethink")]),
    ]);
    let sub = session.subscribe(None).await.unwrap();
    session.submit_input("write".into(), vec![]).await.unwrap();
    let approval = timeout(WAIT, approvals.recv()).await.unwrap().unwrap();
    fs::write(root.join("crates/AGENTS.md"), "changed during approval").unwrap();
    assert!(approval.respond(true));
    let events = finish(sub).await;
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, ToolExecutionObserved { .. }))
            .count(),
        1
    );
    let mut results = events
        .iter()
        .filter(|e| matches!(e, ToolResultReceived { .. }));
    assert!(matches!(results.next(), Some(ToolResultReceived {
        outcome: ToolOutcome::Error, content, ..
    }) if content.contains("Write not executed")));
    assert!(results.next().is_none());
    assert!(!root.join("crates/ai/new").exists());
    let last = text(capture.requests.lock().unwrap().last().unwrap());
    assert!(!last.contains("ruleCRATES") && last.contains("changed during approval"));
    session.close().await.unwrap();
}

#[tokio::test]
async fn repeated_cross_directory_reads_keep_exact_prefix_and_constant_probe_count() {
    let _lock = SERIAL.lock().await;
    let tmp = project();
    let root = tmp.path();
    let capture = Capture::default();
    let mut session = open(SessionId::new(), standard(root, &capture), false).await;
    let mut responses = Vec::new();
    // Establish history in 50 distinct directories, including negative observations.
    for n in 0..50 {
        let path = format!("crates/extra{n}");
        fs::create_dir_all(root.join(&path)).unwrap();
        if n % 2 == 0 {
            fs::write(root.join(&path).join("AGENTS.md"), format!("extra {n}")).unwrap();
        }
        responses.push(reply(vec![call("list_dir", json!({"path":path}))]));
    }
    for scope in ["ai", "knuth-agent", "knuth-cli"]
        .into_iter()
        .cycle()
        .take(100)
    {
        responses.push(read(&format!("crates/{scope}/settings")));
    }
    let events = turn(&mut session, responses).await;
    session.close().await.unwrap();
    let probes = capture.probes.lock().unwrap();
    assert_eq!(probes.len(), 151);
    assert_eq!(probes[0], 1);
    assert!(probes[1..].iter().all(|n| *n == 3));
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(
                e,
                ToolResultReceived {
                    outcome: ToolOutcome::ExecSuccess,
                    ..
                }
            ))
            .count(),
        150
    );
    let req = capture.requests.lock().unwrap();
    for pair in req.windows(2) {
        prefix(&pair[0], &pair[1]);
    }
    let last = text(req.last().unwrap());
    for marker in ["ruleROOT", "ruleCRATES", "ruleAI", "ruleAGENT", "ruleCLI"] {
        assert_eq!(last.matches(marker).count(), 1);
    }
    eprintln!(
        "{} requests, 150/150 intact prefixes. Candidate probes: first {}, first depth-2 {}, last depth-2 {}, total {}.",
        req.len(),
        probes[0],
        probes[1],
        probes[150],
        probes.iter().sum::<usize>()
    );
}

#[tokio::test]
async fn cancelled_approval_replays_committed_rules_without_probing_or_retrying() {
    let _lock = SERIAL.lock().await;
    let tmp = project();
    let root = tmp.path();
    let id = SessionId::new();
    let capture = Capture::default();
    let mut policy = DefaultPolicyEngine::with_default_tools(PolicyMode::Ask);
    let mut approvals = policy.tool_approvals();
    let mut session = open(id, config(root, &capture, policy), false).await;
    set_faux_responses(vec![reply(vec![write("new/file", "cancelled")])]);
    let sub = session.subscribe(None).await.unwrap();
    session
        .submit_input("CANCEL-ME".into(), vec![])
        .await
        .unwrap();
    let pending = timeout(WAIT, approvals.recv()).await.unwrap().unwrap();
    session.cancel_current_turn().await.unwrap();
    let events = finish(sub).await;
    let mut results = events
        .iter()
        .filter(|e| matches!(e, ToolResultReceived { .. }));
    assert!(matches!(results.next(), Some(ToolResultReceived {
        outcome: ToolOutcome::Cancelled, invocation_id, ..
    }) if *invocation_id == pending.key().invocation_id));
    assert!(results.next().is_none());
    assert!(!pending.respond(true));
    session.close().await.unwrap();

    fs::write(root.join("AGENTS.md"), "ROOT-AFTER-REOPEN").unwrap();
    capture.probes.lock().unwrap().clear();
    let mut session = open(id, standard(root, &capture), true).await;
    let replay = finish(session.subscribe(Some(1)).await.unwrap()).await;
    assert!(
        replay
            .iter()
            .any(|e| matches!(e, ModelStepStarted {context:Some(c), ..}
        if c.instructions[""].as_deref() == Some("ruleROOT")))
    );
    assert!(capture.probes.lock().unwrap().is_empty());
    assert_eq!(capture.requests.lock().unwrap().len(), 1);
    let next = turn(&mut session, vec![]).await;
    session.close().await.unwrap();
    assert!(!root.join("new").exists());
    assert!(!next.iter().any(|e| matches!(e, ToolCallProposed { .. })));
    let requests = capture.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let body = text(&requests[1]);
    assert!(!body.contains("CANCEL-ME") && !body.contains("ruleROOT"));
    assert!(body.contains("ROOT-AFTER-REOPEN") && body.contains("Previous request cancelled"));
}

#[tokio::test]
async fn unreadable_rules_after_tools_fail_the_turn_without_dispatching_stale_context() {
    let _lock = SERIAL.lock().await;
    let tmp = project();
    let root = tmp.path();
    let id = SessionId::new();
    let capture = Capture::default();
    let mut session = open(id, standard(root, &capture), false).await;
    fs::write(root.join("crates/ai/AGENTS.md"), [255]).unwrap();
    let events = turn(&mut session, vec![read("crates/ai/settings")]).await;
    assert!(
        events
            .iter()
            .any(|e| matches!(e, ErrorOccurred { message, .. }
        if message.contains("AGENTS.md")))
    );
    assert_eq!(capture.requests.lock().unwrap().len(), 1);
    session.close().await.unwrap();
    fs::write(root.join("crates/ai/AGENTS.md"), "repaired").unwrap();
    let mut session = open(id, standard(root, &capture), true).await;
    let next = turn(&mut session, vec![read("crates/ai/settings")]).await;
    session.close().await.unwrap();
    let first = next
        .iter()
        .find_map(|e| match e {
            ModelStepStarted {
                context: Some(c), ..
            } => c.prefix,
            _ => None,
        })
        .unwrap();
    assert_eq!(first.rebuild.unwrap().reason, RebuildReason::Failed);
    let requests = capture.requests.lock().unwrap();
    assert_eq!(requests.len(), 3);
    assert!(text(&requests[1]).contains("Do not retry"));
    assert!(text(&requests[2]).contains("repaired"));
}

#[tokio::test]
async fn cancelling_a_slow_scan_admits_no_step_or_stale_rules() {
    struct Slow {
        started: tokio::sync::Notify,
        release: Mutex<std::sync::mpsc::Receiver<()>>,
    }
    impl ProjectInstructionHook for Slow {
        fn scan(&self, _: &Path, _: &[PathBuf]) -> Result<ProjectInstructions, String> {
            self.started.notify_one();
            self.release.lock().unwrap().recv_timeout(WAIT).unwrap();
            Ok([(String::new(), Some("NOT-COMMITTED".to_owned()))].into())
        }
    }
    let _lock = SERIAL.lock().await;
    let tmp = project();
    let root = tmp.path();
    let id = SessionId::new();
    let capture = Capture::default();
    let mut cfg = standard(root, &capture);
    let (release, rx) = std::sync::mpsc::channel();
    let slow = Arc::new(Slow {
        started: Default::default(),
        release: Mutex::new(rx),
    });
    Arc::get_mut(&mut cfg.hooks)
        .unwrap()
        .set_project_instructions(slow.clone());
    let mut session = open(id, cfg, false).await;
    let sub = session.subscribe(None).await.unwrap();
    session.submit_input("UNSENT".into(), vec![]).await.unwrap();
    timeout(WAIT, slow.started.notified()).await.unwrap();
    session.cancel_current_turn().await.unwrap();
    let events = timeout(Duration::from_secs(3), finish(sub)).await.unwrap();
    assert!(!events.iter().any(|e| matches!(e, ModelStepStarted { .. })));
    assert!(capture.requests.lock().unwrap().is_empty());
    release.send(()).unwrap();
    session.close().await.unwrap();
    let mut session = open(id, standard(root, &capture), true).await;
    turn(&mut session, vec![]).await;
    session.close().await.unwrap();
    let requests = capture.requests.lock().unwrap();
    assert_eq!(requests.len(), 1);
    let body = text(&requests[0]);
    assert!(
        body.contains("ruleROOT") && !body.contains("NOT-COMMITTED") && !body.contains("UNSENT")
    );
}

#[cfg(unix)]
#[tokio::test]
async fn loops_in_one_workspace_do_not_share_seen_versions_or_trust_an_alias() {
    use std::os::unix::fs::symlink;

    let _lock = SERIAL.lock().await;
    let tmp = project();
    let root = tmp.path();
    let alias = root.join("alias");
    symlink("crates/knuth-cli", &alias).unwrap();
    let capture = Capture::default();
    let separate_store = |name| {
        let mut cfg = standard(root, &capture);
        cfg.session_dir = root.join(name);
        fs::create_dir(&cfg.session_dir).unwrap();
        cfg
    };
    let mut first = open(SessionId::new(), separate_store("session-a"), false).await;
    let mut second = open(SessionId::new(), separate_store("session-b"), false).await;
    turn(
        &mut first,
        vec![read("alias/settings"), read("crates/ai/settings")],
    )
    .await;
    let attempt = || reply(vec![write("alias/output", "data")]);

    // The other loop has seen both scopes. Neither may authorize this loop.
    turn(&mut second, vec![attempt()]).await;
    assert!(!root.join("crates/knuth-cli/output").exists());
    fs::remove_file(&alias).unwrap();
    symlink("crates/ai", &alias).unwrap();
    turn(&mut second, vec![attempt()]).await;
    assert!(!root.join("crates/ai/output").exists());
    turn(&mut second, vec![attempt()]).await;
    assert_eq!(fs::read(root.join("crates/ai/output")).unwrap(), b"data");
    first.close().await.unwrap();
    second.close().await.unwrap();

    let req = capture.requests.lock().unwrap();
    assert_eq!(req.len(), 9);
    assert!(text(&req[2]).contains("ruleAI") && text(&req[2]).contains("ruleCLI"));
    assert!(!text(&req[3]).contains("ruleAI") && !text(&req[3]).contains("ruleCLI"));
    assert!(!text(&req[4]).contains("ruleAI") && text(&req[4]).contains("ruleCLI"));
    assert_eq!(text(&req[6]).matches("ruleAI").count(), 1);
    assert_eq!(text(&req[6]).matches("Write not executed").count(), 2);
}
