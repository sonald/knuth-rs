//! Real invocation keys, after-Hook arguments, command side effects and replay.
use ai::{
    ToolCall,
    providers::faux::{faux_assistant_message, faux_text, faux_tool_call, set_faux_responses},
};
use futures::StreamExt;
use knuth_agent::{
    AgentConfig, AgentSession, TranscriptEntry,
    hooks::{
        BeforeToolUseHook, BeforeToolUseResult, Hook, HookContext, HookError, HookRegistry,
        ToolCallDecision,
    },
};
use knuth_core::{
    AgentEvent, ToolOutcome,
    ids::{HookId, SessionId},
};
use knuth_kit::policy::{CommandApproval, DefaultPolicyEngine, PolicyMode};
use serde_json::json;
use std::{collections::HashMap, fs, path::Path, sync::Arc, time::Duration};
use tokio::sync::mpsc::Receiver;

struct Rewrite(HookId, String);

#[async_trait::async_trait]
impl BeforeToolUseHook for Rewrite {
    fn id(&self) -> HookId {
        self.0
    }
    async fn transform(
        &self,
        _: &HookContext,
        call: &ToolCall,
    ) -> Result<BeforeToolUseResult, HookError> {
        let rewrite =
            call.arguments.get("command").and_then(|v| v.as_str()) == Some("printf original");
        Ok(BeforeToolUseResult {
            modified_arguments: rewrite
                .then(|| json!({"command":self.1}).as_object().unwrap().clone()),
            permission: ToolCallDecision::Allow,
            additional_content: None,
        })
    }
}

fn config(root: &Path, command: &str) -> (AgentConfig, Receiver<CommandApproval>) {
    let mut hooks = HookRegistry::new();
    hooks.register(Hook::BeforeToolUse(Arc::new(Rewrite(
        HookId::new(),
        command.into(),
    ))));
    let mut engine = DefaultPolicyEngine::with_default_tools(PolicyMode::Ask);
    let requests = engine.command_approvals();
    (
        AgentConfig {
            model: ai::Model {
                id: "faux".into(),
                name: "Faux".into(),
                provider: "faux".into(),
                api: "faux".into(),
                base_url: String::new(),
                reasoning: false,
                thinking_level_map: None,
                input: vec![],
                cost: Default::default(),
                context_window: 128_000,
                max_tokens: 4096,
                headers: None,
                compat: None,
            },
            options: Default::default(),
            policy_engine: Arc::new(engine),
            policy_context: Default::default(),
            hooks: Arc::new(hooks),
            workspace: root.to_owned(),
            session_dir: root.to_owned(),
        },
        requests,
    )
}

fn call(name: &str, args: serde_json::Value) -> ai::ContentBlock {
    let mut block = faux_tool_call(name, args.as_object().unwrap().clone());
    let ai::ContentBlock::ToolCall(call) = &mut block else {
        unreachable!()
    };
    call.id = "same".into();
    block
}

#[tokio::test]
async fn command_approval_binds_effective_call_and_expires() -> anyhow::Result<()> {
    tokio::time::timeout(Duration::from_secs(12), exercise()).await?
}

async fn exercise() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let id = SessionId::new();
    let marker = root.join("ran");
    let command = format!("printf x >> '{}'", marker.display());
    let deny = format!("printf denied >> '{}'", marker.display());
    let (cfg, mut requests) = config(root, &command);
    let mut session = AgentSession::open(id, "test".into(), String::new(), cfg, false).await?;
    session.set_system_prompt("local".into()).await?;
    let mut sub = session.subscribe(None).await?;
    let bash = |s: &str| call("bash", json!({"command":s}));
    set_faux_responses(vec![
        faux_assistant_message(vec![bash("printf original"), bash(&deny)]),
        faux_assistant_message(vec![faux_text("continued")]),
    ]);
    session.submit_input("parallel".into(), vec![]).await?;
    let a = requests.recv().await.unwrap();
    let b = requests.recv().await.unwrap();
    assert_ne!(a.key().invocation_id, b.key().invocation_id);
    assert_eq!(a.key().step_id, b.key().step_id);
    assert!(!marker.exists());
    let mut expected = HashMap::new();
    for req in [b, a] {
        assert_eq!(req.call().id, "same");
        assert_eq!(req.cwd(), std::env::current_dir()?);
        let args = req.call().arguments.clone();
        let allow = args["command"] == command;
        assert!(allow || args["command"] == deny);
        expected.insert(req.key().invocation_id, (args, allow));
        assert!(req.respond(allow));
    }
    let mut committed = HashMap::new();
    while let Some(e) = sub.next().await {
        match e.as_durable().map(|s| &s.event) {
            Some(AgentEvent::ToolExecutionRequested {
                invocation_id,
                arguments,
                ..
            }) => {
                assert_eq!(arguments, &expected[invocation_id].0);
            }
            Some(AgentEvent::ToolResultReceived {
                invocation_id,
                outcome,
                ..
            }) => {
                let (_, allow) = expected.remove(invocation_id).unwrap();
                assert_eq!(
                    *outcome,
                    if allow {
                        ToolOutcome::ExecSuccess
                    } else {
                        ToolOutcome::PolicyDenied
                    }
                );
                committed.insert(*invocation_id, outcome.clone());
            }
            Some(AgentEvent::AgentTurnEnded { .. }) => break,
            _ => {}
        }
    }
    assert!(expected.is_empty());
    assert_eq!(committed.len(), 2);
    assert_eq!(fs::read_to_string(&marker)?, "x");

    // One displayed, one buffered, one worker potentially blocked on capacity.
    set_faux_responses(vec![faux_assistant_message(vec![
        bash(&deny),
        bash(&deny),
        bash(&deny),
    ])]);
    session.submit_input("interrupt".into(), vec![]).await?;
    let stale = requests.recv().await.unwrap();
    while requests.is_empty() {
        tokio::task::yield_now().await;
    }
    let queued = session.submit_input("queued".into(), vec![]).await?;
    assert!(session.interrupt(stale.key().turn_id, vec![queued]).await?);
    let mut cancelled = 0;
    while let Some(e) = sub.next().await {
        match e.as_durable().map(|s| &s.event) {
            Some(AgentEvent::ToolResultReceived { outcome, .. }) => {
                assert_eq!(*outcome, ToolOutcome::Cancelled);
                cancelled += 1;
            }
            Some(AgentEvent::AgentTurnEnded { .. }) => break,
            _ => {}
        }
    }
    assert_eq!(cancelled, 3);
    assert!(!requests.recv().await.unwrap().respond(true));
    let code = format!("open({}, 'a').write('p')", json!(marker));
    set_faux_responses(vec![
        faux_assistant_message(vec![call("python_exec", json!({"code":code}))]),
        faux_assistant_message(vec![faux_text("finished")]),
    ]);
    session.submit_input("next".into(), vec![]).await?;
    let next = requests.recv().await.unwrap();
    assert_eq!(next.call().arguments["code"], code);
    assert!(!stale.respond(true));
    assert_eq!(fs::read_to_string(&marker)?, "x");
    assert!(next.respond(true));
    while let Some(e) = sub.next().await {
        if matches!(
            e.as_durable().map(|s| &s.event),
            Some(AgentEvent::AgentTurnEnded { .. })
        ) {
            break;
        }
    }
    assert_eq!(fs::read_to_string(&marker)?, "xp");
    session.close().await?;
    fs::write(&marker, "external")?;
    let (cfg, mut requests) = config(root, &command);
    let (session, _, history) =
        AgentSession::resume_with_transcript(id, "test".into(), String::new(), cfg).await?;
    assert!(
        history
            .entries
            .iter()
            .any(|e| matches!(e,TranscriptEntry::Assistant{text,..} if text=="continued"))
    );
    let outcomes: Vec<_> = history
        .entries
        .iter()
        .filter_map(|e| match e {
            TranscriptEntry::Tool { outcome, .. } => Some(outcome.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(outcomes.len(), 6);
    assert_eq!(
        outcomes
            .iter()
            .filter(|o| **o == ToolOutcome::Cancelled)
            .count(),
        3
    );
    assert!(outcomes.contains(&ToolOutcome::PolicyDenied));
    assert_eq!(outcomes.last(), Some(&ToolOutcome::ExecSuccess));
    assert!(requests.try_recv().is_err());
    session.close().await?;
    assert_eq!(fs::read_to_string(marker)?, "external");
    Ok(())
}
