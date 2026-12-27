//! Exercise the CLI's choice of initialization path without a terminal or a model request.
use knuth_core::{AgentEvent, EventStore, SqliteEventStore, ids::SessionId};
use std::{fs, process::Command};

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
