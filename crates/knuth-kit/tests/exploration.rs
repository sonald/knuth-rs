//! Drive Faux from the actual model context, including the last committed receipt.
use ai::{
    Message, UserContentBlock,
    providers::faux::{faux_assistant_message, faux_text, faux_tool_call, set_faux_responses},
};
use futures::StreamExt;
use knuth_agent::{
    AgentConfig, AgentSession, ReceiptStatus,
    hooks::{ContextHook, ContextPatch, ContextView, Hook, HookContext, HookError, HookRegistry},
    inspect_recovery,
};
use knuth_core::{
    AgentEvent, ToolOutcome,
    ids::{HookId, SessionId},
};
use knuth_kit::policy::{DefaultPolicyEngine, PolicyMode};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc, time::Duration};

struct Explore(HookId);

#[async_trait::async_trait]
impl ContextHook for Explore {
    fn id(&self) -> HookId {
        self.0
    }

    async fn transform(
        &self,
        ctx: &HookContext,
        view: &ContextView<'_>,
    ) -> Result<ContextPatch, HookError> {
        let call = |name, args: Value| faux_tool_call(name, args.as_object().unwrap().clone());
        let root = &ctx.workspace;
        let previous = view
            .snapshot
            .messages
            .iter()
            .filter_map(|msg| {
                if let Message::ToolResult(result) = msg {
                    Some(result)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        let text = || match previous.last().unwrap().content.as_slice() {
            [UserContentBlock::Text(t)] => t.text.as_str(),
            _ => panic!("expected text"),
        };
        let rows = || serde_json::from_str::<Value>(text()).unwrap()["results"].clone();
        let next = match previous.len() {
            0 => call("list_dir", json!({"path":root.join("missing")})),
            1 => {
                assert!(previous[0].is_error);
                call("list_dir", json!({"path":root}))
            }
            2 => {
                let entries = rows();
                let dir = entries
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|e| e["type"] == "dir")
                    .unwrap();
                call("glob", json!({"path":dir["path"],"pattern":"*_test.rs"}))
            }
            3 => {
                assert!(
                    rows()[0]["path"]
                        .as_str()
                        .unwrap()
                        .ends_with("login_test.rs")
                );
                call(
                    "grep",
                    json!({"path":root,"pattern":"invalid session token","glob":"*.rs","ignore_case":true,"context":2}),
                )
            }
            4 => {
                let hit = &rows()[0];
                assert_eq!(hit["before"], json!(["// login", ""]));
                call(
                    "read_file",
                    json!({"path":hit["path"],"offset":hit["line"],"limit":1}),
                )
            }
            5 => {
                assert!(text().contains("Invalid session token"));
                let symbol = text()
                    .split_once("fn ")
                    .unwrap()
                    .1
                    .split('(')
                    .next()
                    .unwrap();
                call(
                    "grep",
                    json!({"path":root,"pattern":symbol,"files_only":true}),
                )
            }
            6 => {
                let hits = rows();
                let hits = hits.as_array().unwrap();
                assert_eq!(hits.len(), 2);
                assert!(hits.iter().all(|row| row.get("line").is_none()));
                assert_ne!(hits[0]["path"], hits[1]["path"]);
                faux_text("located")
            }
            _ => panic!("unexpected step"),
        };
        set_faux_responses(vec![faux_assistant_message(vec![next])]);
        Ok(ContextPatch::default())
    }
}

fn config(root: &Path, mode: PolicyMode) -> AgentConfig {
    let mut hooks = HookRegistry::new();
    hooks.register(Hook::Context(Arc::new(Explore(HookId::new()))));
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
        policy_engine: Arc::new(DefaultPolicyEngine::with_default_tools(mode)),
        policy_context: Default::default(),
        hooks: Arc::new(hooks),
        workspace: root.to_owned(),
        session_dir: root.parent().unwrap().join("session"),
    }
}

#[tokio::test]
async fn exploration_from_real_receipts_in_both_restricted_modes() -> anyhow::Result<()> {
    let mut registry = knuth_agent::AgentToolRegistry::new();
    let tools = registry.load_default().schemas();
    for name in ["list_dir", "glob", "grep"] {
        assert!(
            tools.iter().any(|tool| tool.name == name),
            "missing {name} schema"
        );
        assert_eq!(
            registry.get(name).unwrap().description().capabilities,
            knuth_agent::ToolCapabilities::READ_FILE
        );
    }
    for mode in [PolicyMode::ReadOnly, PolicyMode::AcceptEdits] {
        let tmp = tempfile::tempdir()?;
        let root = &tmp.path().join("workspace");
        let project = root.join("陌生项目");
        fs::create_dir_all(project.join("tests"))?;
        fs::create_dir_all(project.join("src"))?;
        fs::create_dir_all(root.parent().unwrap().join("session"))?;
        let source = project
            .join("src")
            .join(format!("{}.rs", uuid::Uuid::new_v4()));
        fs::write(
            &source,
            "// login\n\nfn validate_session() { fail(\"Invalid session token\"); }\n",
        )?;
        fs::write(project.join("tests/login_test.rs"), "validate_session();")?;
        let id = SessionId::new();
        let mut session =
            AgentSession::open(id, "test".into(), String::new(), config(root, mode), false).await?;
        session.set_system_prompt("local".into()).await?;
        let mut sub = session.subscribe(None).await?;
        session
            .submit_input("Login failed: Invalid session token".into(), vec![])
            .await?;
        let mut calls = vec![];
        tokio::time::timeout(Duration::from_secs(10), async {
            while let Some(event) = sub.next().await {
                match event.as_durable().map(|e| &e.event) {
                    Some(AgentEvent::ToolResultReceived {
                        tool_name,
                        outcome,
                        content,
                        ..
                    }) => {
                        let expected = if calls.is_empty() {
                            ToolOutcome::Error
                        } else {
                            ToolOutcome::ExecSuccess
                        };
                        assert_eq!(*outcome, expected, "{tool_name}: {content}");
                        if tool_name == "read_file" {
                            assert!(
                                content.contains(source.to_str().unwrap())
                                    && content.contains("Lines 3-3")
                            );
                        }
                        calls.push(tool_name.clone());
                    }
                    Some(AgentEvent::AgentTurnEnded { .. }) => return,
                    _ => {}
                }
            }
            panic!("subscription closed");
        })
        .await?;
        session.close().await?;
        assert_eq!(
            calls,
            ["list_dir", "list_dir", "glob", "grep", "read_file", "grep"]
        );
        let report = inspect_recovery(id, &root.parent().unwrap().join("session"), root).await?;
        assert_eq!(report.turns.len(), 1);
        assert_eq!(report.steps.len(), 7);
        assert_eq!(report.receipts.len(), 6);
        assert!(
            report
                .steps
                .iter()
                .flat_map(|s| &s.calls)
                .all(|c| matches!(c.receipt, ReceiptStatus::Valid { .. }))
        );
    }
    Ok(())
}
