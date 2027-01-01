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
