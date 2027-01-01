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
    let usage = session.usage_at_open;
    assert_eq!(usage.steps, 102);
    assert_eq!(usage.cache_hit_rate(), None);
    assert_eq!(usage.prefix.comparisons, 101);
    assert_eq!(usage.prefix.intact, 101);
    assert_eq!(usage.prefix.previous_messages, 101 * 101);
    assert_eq!(
        usage.prefix.retained_messages,
        usage.prefix.previous_messages
    );
    turn(&mut session, "third").await;
    session.close().await.unwrap();
    ai::unregister_api_providers(API);
    clear_faux_responses();
    let mut log = EventLog::new(Box::new(store(path, id, true).await));
    log.recover().await.unwrap();
    assert_eq!(log.usage().prefix.intact, 102);
    assert_eq!(log.usage().prefix.comparisons, 102);
    assert_eq!(log.usage().prefix.retained_messages, 102 * 102);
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

#[tokio::test]
async fn committed_reminders_survive_reopen_and_only_changed_headers_reset_the_prefix() {
    use knuth_core::{ContextRebuild, RebuildReason};
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    #[derive(Default)]
    struct Reminder(HookId, AtomicUsize);
    #[async_trait]
    impl crate::hooks::ContextHook for Reminder {
        fn id(&self) -> HookId {
            self.0
        }
        async fn transform(
            &self,
            _: &HookContext,
            _: &ContextView<'_>,
        ) -> Result<ContextPatch, HookError> {
            let text = match self.1.fetch_add(1, SeqCst) {
                0..=2 => "alpha",
                3 => "beta",
                _ => " ",
            };
            Ok(ContextPatch {
                append: vec![text.to_string()],
            })
        }
    }

    let _guard = faux_lock().await;
    let requests = Arc::new(Mutex::new(Vec::new()));
    ai::register_api_provider(Box::new(Capture(requests.clone())), Some(API.into()));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let id = SessionId::new();
    let file = path.join("fixture");
    std::fs::write(&file, "example").unwrap();
    let args = serde_json::json!({"path":file});
    set_faux_responses(vec![faux_assistant_message(vec![faux_tool_call(
        "read_file",
        args.as_object().unwrap().clone(),
    )])]);
    let hook = Arc::new(Reminder::default());
    for (i, prompt) in ["stable", "stable", "changed", "changed"]
        .into_iter()
        .enumerate()
    {
        let mut cfg = captured_config(path);
        let mut hooks = HookRegistry::new();
        hooks.register(Hook::Context(hook.clone()));
        cfg.hooks = Arc::new(hooks);
        if i == 3 {
            cfg.policy_engine = Arc::new(DenyAllEngine);
        }
        let mut session = AgentSession::open(id, "test".into(), String::new(), cfg, i != 0)
            .await
            .unwrap();
        session.set_system_prompt(prompt.into()).await.unwrap();
        turn(&mut session, "run").await;
        session.close().await.unwrap();
    }
    ai::unregister_api_providers(API);
    clear_faux_responses();
    let db = store(path, id, true).await;
    let starts: Vec<_> = db
        .range(0, 100)
        .await
        .unwrap()
        .into_iter()
        .filter_map(|e| match e.event {
            AgentEvent::ModelStepStarted { context, .. } => Some(context.unwrap()),
            _ => None,
        })
        .collect();
    let mut log = EventLog::new(Box::new(db));
    log.recover().await.unwrap();
    let requests = requests.lock().unwrap();
    assert_eq!(requests.len(), 5);
    assert_eq!(
        hook.1.load(SeqCst),
        requests.len(),
        "replay must not run hooks"
    );
    assert_eq!(starts.len(), requests.len());
    assert!(starts[0].prefix.is_none());
    assert_prefix(&requests[0], &requests[1]);
    assert_prefix(&requests[1], &requests[2]);
    for (i, request) in requests.iter().enumerate() {
        let text = serde_json::to_string(&request.messages).unwrap();
        assert_eq!(text.matches("alpha").count(), 1);
        assert_eq!(text.matches("beta").count(), usize::from(i >= 3));
        assert_eq!(starts[i].reminder.is_some(), matches!(i, 0 | 3));
        assert_eq!(
            serde_json::to_vec(&request.messages).unwrap(),
            serde_json::to_vec(&log.conversation().model_messages()[..request.messages.len()])
                .unwrap()
        );
        if i > 0 {
            let prefix = starts[i].prefix.unwrap();
            assert_eq!(prefix.previous_messages, requests[i - 1].messages.len());
            let reason = match i {
                3 => Some(RebuildReason::SystemPrompt),
                4 => Some(RebuildReason::ToolSchemas),
                _ => None,
            };
            assert_eq!(
                prefix.rebuild,
                reason.map(|reason| ContextRebuild { reason, from: 0 })
            );
        }
    }
    assert!(requests[4].tools.as_ref().unwrap().is_empty());
}
