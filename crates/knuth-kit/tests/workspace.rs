//! Two sessions in the same process must not depend on the process cwd.
use ai::ToolCall;
use knuth_agent::policy::{PolicyContext, PolicyEngineTrait};
use knuth_kit::policy::{DefaultPolicyEngine, PolicyMode};
use serde_json::{Value, json};
use std::path::Path;

async fn exercise(engine: &DefaultPolicyEngine, root: &Path, label: &str) {
    let context = PolicyContext {
        workspace: Some(root.to_owned()),
        ..Default::default()
    };
    let run = |name: &str, args: Value| {
        let call = ToolCall {
            id: "same".into(),
            name: name.into(),
            arguments: args.as_object().unwrap().clone(),
            thought_signature: None,
        };
        let ctx = &context;
        async move {
            let result = engine.execute(&call, Default::default(), ctx).await;
            assert!(result.outcome.is_success(), "{}", result.content);
            result.content
        }
    };
    run(
        "write_file",
        json!({"path":"nested/test.txt", "content":label}),
    )
    .await;
    let read = run("read_file", json!({"path":"nested/test.txt"})).await;
    assert!(read.contains(label));
    let version = read
        .lines()
        .nth(1)
        .unwrap()
        .strip_prefix("Version: ")
        .unwrap();
    run(
        "edit_file",
        json!({"path":"nested/test.txt", "expected_version":version,
        "edits":[{"old_string":label,"new_string":format!("{label}-edited")}]}),
    )
    .await;
    for (name, args) in [
        ("list_dir", json!({"path":"nested"})),
        ("glob", json!({"pattern":"*.txt"})),
        ("grep", json!({"pattern":label})),
    ] {
        let result = run(name, args).await;
        assert!(
            result.contains(root.to_str().unwrap()) && result.contains("test.txt"),
            "{result}"
        );
    }
    for (name, args) in [
        ("bash", json!({"command":"cat nested/test.txt"})),
        (
            "python_exec",
            json!({"code":"print(open('nested/test.txt').read())"}),
        ),
    ] {
        let result = run(name, args).await;
        assert!(result.contains(&format!("{label}-edited")), "{result}");
    }
}

#[tokio::test]
async fn concurrent_workspaces_resolve_relative_paths_independently() {
    let original = std::env::current_dir().unwrap();
    let a = tempfile::tempdir().unwrap();
    let b = tempfile::tempdir().unwrap();
    let engine = DefaultPolicyEngine::with_default_tools(PolicyMode::Auto);
    tokio::join!(
        exercise(&engine, a.path(), "first"),
        exercise(&engine, b.path(), "second")
    );
    assert_eq!(original, std::env::current_dir().unwrap());
}
