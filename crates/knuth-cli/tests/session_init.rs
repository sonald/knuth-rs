//! Exercise the CLI's choice of initialization path without a terminal or a model request.
use knuth_core::{AgentEvent, EventStore, SqliteEventStore, ids::SessionId};
use std::{fs, process::Command};

#[test]
fn oneshot_rejects_invalid_content_before_model_dispatch() {
    let home = tempfile::tempdir().unwrap();
    fs::write(home.path().join("broken.png"), b"not a png").unwrap();
    for (args, expected) in [
        (vec!["chat", "-p", " \n "], "empty prompt"),
        (
            vec!["chat", "-p", "check", "-i", "broken.png"],
            "broken.png",
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_knuth-cli"))
            .current_dir(home.path())
            .env_clear()
            .env("HOME", home.path())
            .env("XDG_CONFIG_HOME", home.path())
            .env("APPDATA", home.path())
            .env("KNUTH_MODEL", "anthropic/claude-sonnet-5-6")
            .env("KNUTH_BASE_URL", "http://127.0.0.1:1")
            .args(args)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success());
        assert!(
            stderr.contains(expected) && !stderr.contains("LLM error"),
            "{stderr}"
        );
    }
}

#[test]
fn oneshot_provider_errors_fail_the_process_and_print_once() {
    let home = tempfile::tempdir().unwrap();
    for model in ["openai/gpt-6.2-sol", "anthropic/claude-sonnet-5-6"] {
        let output = Command::new(env!("CARGO_BIN_EXE_knuth-cli"))
            .current_dir(home.path())
            .env_clear()
            .env("HOME", home.path())
            .env("XDG_CONFIG_HOME", home.path())
            .env("APPDATA", home.path())
            .env("KNUTH_BASE_URL", "http://127.0.0.1:1")
            .args(["-m", model, "chat", "-p", "hello"])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("API_KEY"), "{stderr}");
        assert_eq!(stderr.matches("LLM error").count(), 1, "{stderr}");
        assert!(!output.status.success(), "{model}: {output:?}");
    }
}

#[tokio::test]
async fn resume_requires_a_committed_prompt_and_never_replaces_it() {
    let id = SessionId::new();
    let home = std::env::temp_dir().join(format!("knuth-cli-{id}"));
    fs::create_dir(&home).unwrap();
    let home = home.canonicalize().unwrap();
    let config = if cfg!(target_os = "macos") {
        home.join("Library/Application Support")
    } else {
        home.clone()
    };
    let dir = config.join("knuth/sessions").join(id.to_string());
    fs::create_dir_all(&dir).unwrap();
    let mut cli = Command::new(env!("CARGO_BIN_EXE_knuth-cli"));
    cli.current_dir(&home)
        .env_clear()
        .env("HOME", &home)
        .env("APPDATA", &home)
        .env("XDG_CONFIG_HOME", &home)
        .env("KNUTH_MODEL", "openai/local")
        .env("KNUTH_API", "openai-completions")
        .env("KNUTH_API_KEY", "unused")
        .env("KNUTH_BASE_URL", "http://127.0.0.1:1/v1")
        .args(["chat", "--resume", &id.to_string()]);

    let db = SqliteEventStore::open(id, &dir, &home, false)
        .await
        .unwrap();
    db.append(AgentEvent::SessionStarted { session_id: id })
        .await
        .unwrap();
    drop(db);
    let rejected = cli.output().unwrap();
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("no committed system prompt"));

    let db = SqliteEventStore::open(id, &dir, &home, true).await.unwrap();
    assert_eq!(db.range(0, 10).await.unwrap().len(), 1);
    db.append(AgentEvent::SystemPromptSet {
        prompt: String::new(),
    })
    .await
    .unwrap();
    drop(db);
    let resumed = cli.output().unwrap();
    assert!(resumed.status.success(), "{resumed:?}");
    let db = SqliteEventStore::open(id, &dir, &home, true).await.unwrap();
    let events = db.range(0, 10).await.unwrap();
    assert_eq!(events.len(), 4);
    assert!(matches!(events[2].event, AgentEvent::SessionStarted { .. }));
    assert!(matches!(events[3].event, AgentEvent::SessionEnded { .. }));
    drop(db);
    fs::remove_dir_all(home).unwrap();
}
