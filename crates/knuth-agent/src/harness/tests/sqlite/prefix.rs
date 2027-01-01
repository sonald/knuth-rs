//! Capture the final input at the provider boundary, after all hooks.
use super::*;
use ai::{
    ApiProvider, AssistantMessageEventStream, Context, SimpleStreamOptions,
    providers::faux::FauxProvider,
};

const API: &str = "knuth-test-prefix";

struct Capture(Arc<Mutex<Vec<Context>>>);

impl ApiProvider for Capture {
    fn api(&self) -> &str {
        API
    }
    fn stream(
        &self,
        model: &Model,
        context: &Context,
        options: Option<&StreamOptions>,
    ) -> AssistantMessageEventStream {
        self.0.lock().unwrap().push(context.clone());
        FauxProvider::default().stream(model, context, options)
    }
    fn stream_simple(
        &self,
        _: &Model,
        _: &Context,
        _: Option<&SimpleStreamOptions>,
    ) -> AssistantMessageEventStream {
        unreachable!()
    }
}

fn captured_config(path: &Path) -> AgentConfig {
    let mut cfg = config(path);
    cfg.model.api = Api::from(API);
    cfg
}

async fn turn(session: &mut AgentSession, input: &str) {
    let mut sub = session.subscribe(None).await.unwrap();
    session.submit_input(input.into(), vec![]).await.unwrap();
    loop {
        match next_durable_event(&mut sub).await {
            AgentEvent::ToolResultReceived { outcome, .. } => assert!(outcome.is_success()),
            AgentEvent::AgentTurnEnded { .. } => break,
            _ => {}
        }
    }
}

fn assert_prefix(old: &Context, new: &Context) {
    assert_eq!(old.system_prompt, new.system_prompt);
    let bytes = |value: &Vec<ai::Tool>| serde_json::to_vec(value).unwrap();
    assert_eq!(
        bytes(old.tools.as_ref().unwrap()),
        bytes(new.tools.as_ref().unwrap())
    );
    assert_eq!(
        serde_json::to_vec(&old.messages).unwrap(),
        serde_json::to_vec(&new.messages[..old.messages.len()]).unwrap()
    );
}

#[tokio::test]
async fn full_context_prefix_survives_100_tool_steps_user_turns_and_reopen() {
    let _guard = faux_lock().await;
    let requests = Arc::new(Mutex::new(Vec::new()));
    ai::register_api_provider(Box::new(Capture(requests.clone())), Some(API.into()));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let file = path.join("fixture");
    std::fs::write(&file, "example").unwrap();
    let mut replies: Vec<_> = (0..100)
        .map(|_| {
            let args = serde_json::json!({"path":file});
            faux_assistant_message(vec![faux_tool_call(
                "read_file",
                args.as_object().unwrap().clone(),
            )])
        })
        .collect();
    replies.extend((0..3).map(|_| faux_assistant_message(vec![faux_text("done")])));
    set_faux_responses(replies);
    let id = SessionId::new();
    let open = |resume| {
        AgentSession::open(
            id,
            "test".into(),
            String::new(),
            captured_config(path),
            resume,
        )
    };
    let mut session = open(false).await.unwrap();
    session.set_system_prompt("stable".into()).await.unwrap();
    turn(&mut session, "first").await;
    turn(&mut session, "second").await;
    session.close().await.unwrap();
    let mut session = open(true).await.unwrap();
    turn(&mut session, "third").await;
    session.close().await.unwrap();
    ai::unregister_api_providers(API);
    clear_faux_responses();
    let requests = requests.lock().unwrap();
    assert_eq!(requests.len(), 103);
    assert_eq!(requests[0].system_prompt.as_deref(), Some("stable"));
    assert!(!requests[0].tools.as_ref().unwrap().is_empty());
    for (i, pair) in requests.windows(2).enumerate() {
        assert_eq!(pair[0].messages.len(), 2 * i + 1);
        assert_prefix(&pair[0], &pair[1]);
    }
}

#[tokio::test]
async fn changed_prompt_discards_prepared_context_and_failed_step_commit_blocks_dispatch() {
    let mut actor = AgentActor::with_log(
        SessionId::new(),
        test_config(passthrough_engine()),
        failing_event_log(|e| matches!(e, AgentEvent::ModelStepStarted { .. })),
    );
    let (tx, mut mailbox) = tokio::sync::mpsc::channel(8);
    let mut ctx = crate::actor::test_context_with_mailbox(&tx);
    actor
        .accept_input("first".into(), vec![], UserMessageIntent::Normal)
        .await
        .unwrap();
    actor.try_dispatch_next_input(&mut ctx).await.unwrap();
    let prepared = mailbox.recv().await.unwrap();
    actor
        .log
        .commit(AgentEvent::SystemPromptSet {
            prompt: "changed".into(),
        })
        .await
        .unwrap();
    assert!(actor.handle(prepared, &mut ctx).await.is_continue());
    assert!(matches!(actor.turn, TurnState::PreparingContext { .. }));
    let refreshed = mailbox.recv().await.unwrap();
    assert!(
        matches!(&refreshed, AgentActorMessage::ContextPrepared {context, ..}
        if context.system_prompt.as_deref() == Some("changed"))
    );
    assert!(actor.handle(refreshed, &mut ctx).await.is_break());
    assert!(!matches!(actor.turn, TurnState::Streaming { .. }));
}

#[tokio::test]
async fn declarations_are_frozen_but_policy_decisions_are_live() {
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    #[derive(Default)]
    struct Policy(AtomicBool);

    #[async_trait]
    impl PolicyEngineTrait for Policy {
        fn schemas(&self) -> Vec<ai::Tool> {
            if self.0.load(SeqCst) {
                vec![]
            } else {
                default_tool_registry().schemas()
            }
        }

        async fn execute(
            &self,
            _: &ToolCall,
            _: CancellationToken,
            _: &PolicyContext,
        ) -> ToolResult {
            let outcome = if self.0.load(SeqCst) {
                ToolOutcome::PolicyDenied
            } else {
                ToolOutcome::ExecSuccess
            };
            ToolResult::new(outcome, "checked".into())
        }
    }

    let _guard = faux_lock().await;
    let policy = Arc::new(Policy::default());
    let mut actor = AgentActor::new(SessionId::new(), test_config(policy.clone()));
    let initial = actor.assemble_context();
    assert!(!initial.tools.as_ref().unwrap().is_empty());
    policy.0.store(true, SeqCst);
    assert_prefix(&initial, &actor.assemble_context());
    set_faux_responses(vec![
        faux_assistant_message(vec![faux_tool_call("bash", Map::new())]),
        faux_assistant_message(vec![faux_text("done")]),
    ]);
    let mut events = actor.log.subscribe(64);
    let mut session = AgentSession::spawn_initialized(actor, "test".into(), String::new()).await;
    session.submit_input("run".into(), vec![]).await.unwrap();
    let mut result = None;
    loop {
        match next_durable_event(&mut events).await {
            AgentEvent::ToolResultReceived { outcome, .. } => result = Some(outcome),
            AgentEvent::AgentTurnEnded { .. } => break,
            _ => {}
        }
    }
    session.close().await.unwrap();
    clear_faux_responses();
    assert_eq!(result, Some(ToolOutcome::PolicyDenied));
}
