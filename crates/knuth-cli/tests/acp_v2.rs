mod acp;

use acp::{Editor, Model, update};
use serde_json::json;
use tokio::net::TcpListener;

async fn fixture() -> (tempfile::TempDir, TcpListener) {
    (
        tempfile::tempdir().unwrap(),
        TcpListener::bind("127.0.0.1:0").await.unwrap(),
    )
}

#[tokio::test]
async fn acp_v2_replay_mid_stream_and_retry_after_process_loss() {
    let (home, listener) = fixture().await;
    let dir = home.path();
    let mut editor = Editor::start(dir, &listener, "read-only").await;
    let sid = editor.create(2, dir).await;
    let blocks = json!([
        {"type":"text","text":"你好 "},
        {"type":"resource_link","name":"main","uri":"file:///project/src/main.rs"},
        {"type":"resource","resource":{"uri":"file:///project/note","text":"editor buffer"}},
    ]);
    editor
        .request(
            3,
            "session/prompt",
            json!({"sessionId":sid,"prompt":blocks,"idempotencyKey":"private-key"}),
        )
        .await;
    let message = editor.result(3).await["messageId"].clone();
    editor.state(&sid, "running").await;
    let mut model = Model::next(&listener).await;
    let body = model.body.to_string();
    assert!(body.contains("file:///project/src/main.rs") && body.contains("editor buffer"));
    assert!(!body.contains("private-key"));
    model.text("partial").await;
    let partial = editor
        .until(|m| update(m)["sessionUpdate"] == "agent_message_chunk")
        .await;
    let agent_id = update(&partial)["messageId"].clone();
    editor.seen.clear();
    let replay = json!({"sessionId":sid,"cwd":dir,"replayFrom":{"type":"start"}});
    editor.request(4, "session/resume", replay.clone()).await;
    editor.result(4).await;
    let updates: Vec<_> = editor.seen.iter().map(update).collect();
    assert_eq!(updates[0]["messageId"], message);
    assert_eq!(updates[0]["content"], blocks);
    assert_eq!(updates[1]["messageId"], agent_id);
    assert_eq!(updates[1]["content"][0]["text"], "partial");
    assert_eq!(updates[2]["sessionUpdate"], "replay_complete");
    assert_eq!(updates[4]["sessionUpdate"], "usage_update");
    assert_eq!(updates[5]["state"], "running");
    model.delta(" reply").await;
    model.finish().await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "end_turn");
    assert!(
        editor
            .seen
            .iter()
            .any(|m| update(m)["messageId"] == agent_id
                && update(m)["content"][0]["text"] == "partial reply")
    );
    assert!(
        editor
            .seen
            .iter()
            .any(|m| update(m)["used"] == 15 && update(m)["size"] == 200000)
    );
    assert!(!json!(editor.seen).to_string().contains("private-key"));

    // The client lost its copy of a receipt and the agent was killed.
    editor.kill().await;
    let mut editor = Editor::start(dir, &listener, "read-only").await;
    editor
        .request(2, "session/resume", json!({"sessionId":sid,"cwd":dir}))
        .await;
    editor.result(2).await;
    assert!(editor.seen.iter().all(
        |m| update(m)["messageId"].is_null() && update(m)["sessionUpdate"] != "replay_complete"
    ));
    editor
        .request(
            3,
            "session/prompt",
            json!({"sessionId":sid,"prompt":blocks,"idempotencyKey":"private-key"}),
        )
        .await;
    assert_eq!(editor.result(3).await["messageId"], message);
    editor.request(4, "session/resume", replay).await;
    editor.result(4).await;
    assert_eq!(
        editor
            .seen
            .iter()
            .filter(|m| update(m)["sessionUpdate"] == "user_message")
            .count(),
        1
    );
    assert!(
        editor
            .seen
            .iter()
            .any(|m| update(m)["messageId"] == agent_id
                && update(m)["content"][0]["text"] == "partial reply")
    );
    assert!(!editor.seen.iter().any(|m| update(m)["state"] == "running"));
    editor.close(5, &sid).await;
    editor.eof().await;
}

#[tokio::test]
async fn acp_v2_confirm_effective_changes_reject_stale_options_and_cancel_held_requests() {
    let (home, listener) = fixture().await;
    let dir = home.path();
    let project = dir.join("项目");
    std::fs::create_dir(&project).unwrap();
    let mut editor = Editor::start(dir, &listener, "auto").await;
    let sid = editor.create(2, &project).await;
    editor
        .prompt(3, &sid, "write OLD_CANCELLED_INSTRUCTION", "original")
        .await;
    editor.result(3).await;
    editor.state(&sid, "running").await;
    let model = Model::next(&listener).await;
    assert!(model.body.to_string().contains(project.to_str().unwrap()));
    model
        .tools(&[("write_file", json!({"path":"file.txt","content":"edited"}))])
        .await;
    let permission = editor
        .until(|m| m["method"] == "session/request_permission")
        .await;
    editor.state(&sid, "requires_action").await;
    let tool = &permission["params"]["subject"]["toolCall"];
    assert!(
        permission["params"]["description"]
            .as_str()
            .unwrap()
            .contains("file.txt")
    );
    assert_eq!(tool["rawInput"]["content"], "edited");
    assert_eq!(
        tool["locations"][0]["path"],
        json!(project.join("file.txt"))
    );
    assert!(!project.join("file.txt").exists());
    let grant = permission["params"]["options"][0]["optionId"].clone();
    let choice = json!({"outcome":{"outcome":"selected","optionId":grant}});
    editor
        .send(json!({"jsonrpc":"2.0","id":permission["id"],"result":choice}))
        .await;
    editor.state(&sid, "running").await;
    let model = Model::next(&listener).await;
    assert_eq!(
        std::fs::read_to_string(project.join("file.txt")).unwrap(),
        "edited"
    );
    assert!(!dir.join("file.txt").exists());
    model
        .tools(&[("bash", json!({"command":"echo wrong > stale"}))])
        .await;
    let stale = editor
        .until(|m| m["method"] == "session/request_permission")
        .await;
    assert_ne!(stale["params"]["options"][0]["optionId"], grant);
    editor
        .send(json!({"jsonrpc":"2.0","id":stale["id"],"result":choice}))
        .await;
    let model = Model::next(&listener).await;
    assert!(!project.join("stale").exists());
    assert!(model.body.to_string().contains("User denied"));
    model
        .tools(&[("bash", json!({"command":"echo wrong > cancelled"}))])
        .await;
    let pending = editor
        .until(|m| m["method"] == "session/request_permission")
        .await;
    editor.state(&sid, "requires_action").await;
    editor.prompt(4, &sid, "never", "held").await;
    editor.prompt(5, &sid, "never", "held").await;
    editor.prompt(6, &sid, "never either", "other").await;
    editor
        .send(json!({"jsonrpc":"2.0","method":"$/cancel_request","params":{"requestId":5}}))
        .await;
    editor
        .until(|m| m["id"] == 5 && m.get("method").is_none())
        .await;
    editor
        .send(json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":sid}}))
        .await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "cancelled");
    for id in 4..=6 {
        assert!(
            editor
                .seen
                .iter()
                .any(|m| m["id"] == id && m["error"]["code"] == -32800),
            "{:?}",
            editor.seen
        );
    }
    assert!(editor.seen.iter().any(|m|m["method"]=="$/cancel_request" && m["params"]["requestId"]==pending["id"]));
    assert_eq!(
        editor
            .seen
            .iter()
            .filter(|m| update(m)["sessionUpdate"] == "user_message")
            .count(),
        1
    );
    assert!(
        editor.seen.iter().any(
            |m| update(m)["status"] == "completed" && update(m)["content"][1]["type"] == "diff"
        )
    );
    assert!(!project.join("cancelled").exists());
    editor.prompt(8, &sid, "New task", "new").await;
    editor.result(8).await;
    let mut next = Model::next(&listener).await;
    let sent = next.body["messages"].to_string();
    assert!(sent.contains("New task") && !sent.contains("OLD_CANCELLED_INSTRUCTION"));
    // The cancellation cannot erase evidence of the tools that ran.
    assert!(sent.contains("edited") && sent.contains("tool_result"));
    next.text("OK").await;
    next.finish().await;
    editor.state(&sid, "idle").await;
    editor.close(7, &sid).await;
    editor.eof().await;
}

#[tokio::test]
async fn acp_v2_parallel_approval_state_and_restart_do_not_repeat_side_effects() {
    let (home, listener) = fixture().await;
    let dir = home.path();
    let mut editor = Editor::start(dir, &listener, "ask").await;
    let sid = editor.create(2, dir).await;
    editor.prompt(3, &sid, "run commands", "write-once").await;
    let receipt = editor.result(3).await;
    editor.state(&sid, "running").await;
    Model::next(&listener)
        .await
        .tools(&[
            ("bash", json!({"command":"printf A >> count"})),
            ("bash", json!({"command":"printf B >> count"})),
        ])
        .await;
    let first = editor.permission().await;
    let second = editor.permission().await;
    editor.state(&sid, "requires_action").await;
    assert_ne!(first["id"], second["id"]);
    assert!(!dir.join("count").exists());
    editor.allow(&second).await;
    editor.state(&sid, "running").await;
    // One job can now run. Once it completes, only blocked work remains.
    editor.state(&sid, "requires_action").await;
    let executed = std::fs::read_to_string(dir.join("count")).unwrap();
    assert_eq!(executed.len(), 1);
    assert!(
        second["params"]["subject"]["toolCall"]["rawInput"]["command"]
            .as_str()
            .unwrap()
            .contains(&executed)
    );
    let replay = json!({"sessionId":sid,"cwd":dir,"replayFrom":{"type":"start"}});
    editor.request(4, "session/resume", replay.clone()).await;
    editor.result(4).await;
    assert_eq!(
        editor
            .seen
            .iter()
            .rev()
            .find_map(|m| update(m)["state"].as_str()),
        Some("requires_action")
    );
    assert_eq!(
        editor
            .seen
            .iter()
            .filter(|m| m["method"] == "session/request_permission")
            .count(),
        2
    );

    editor
        .send(json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":sid}}))
        .await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "cancelled");
    editor.allow(&first).await;
    editor.eof().await;
    let mut editor = Editor::start(dir, &listener, "ask").await;
    editor.request(2, "session/resume", replay).await;
    editor.result(2).await;
    assert!(
        editor
            .seen
            .iter()
            .any(|m| update(m)["stopReason"] == "cancelled")
    );
    let tools: Vec<_> = editor
        .seen
        .iter()
        .map(update)
        .filter(|u| u["sessionUpdate"] == "tool_call_update")
        .collect();
    assert_eq!(tools.len(), 2);
    assert!(tools.iter().any(|u| u["status"] == "completed"));
    assert!(tools.iter().any(|u| u["status"] == "cancelled"));
    editor.prompt(3, &sid, "run commands", "write-once").await;
    assert_eq!(editor.result(3).await, receipt);
    editor.close(4, &sid).await;
    assert!(!editor.seen.iter().any(|m| update(m)["state"] == "running"));
    assert_eq!(
        std::fs::read_to_string(dir.join("count")).unwrap(),
        executed
    );
    editor.eof().await;
}

#[tokio::test]
async fn acp_v2_fifo_and_cancel_barriers_are_per_session() {
    let (home, listener) = fixture().await;
    let root = home.path();
    let other = root.join("second");
    std::fs::create_dir(&other).unwrap();
    let mut editor = Editor::start(root, &listener, "read-only").await;
    let a = editor.create(2, root).await;
    let b = editor.create(3, &other).await;
    editor.prompt(4, &a, "start", "same").await;
    let original = editor.result(4).await;
    editor.state(&a, "running").await;
    let mut first = Model::next(&listener).await;
    editor.prompt(5, &a, "second", "next").await;
    editor.prompt(6, &a, "second", "next").await;
    editor.prompt(7, &a, "third", "third").await;
    editor.prompt(8, &a, "start", "same").await;
    assert_eq!(editor.result(8).await, original);
    editor.prompt(9, &b, "also start", "same").await;
    assert_ne!(editor.result(9).await, original);
    editor.state(&b, "running").await;
    let mut other_model = Model::next(&listener).await;
    assert!(other_model.body.to_string().contains("also start"));
    other_model.text("independent").await;
    other_model.finish().await;
    editor.state(&b, "idle").await;
    assert!(
        !editor
            .seen
            .iter()
            .any(|m| matches!(m["id"].as_u64(), Some(5..=7)))
    );
    first.text("one").await;
    first.finish().await;
    editor.state(&a, "idle").await;
    let receipt = editor.result(5).await;
    assert_ne!(receipt, original);
    assert_eq!(editor.result(6).await, receipt);
    let mut second = Model::next(&listener).await;
    let body = second.body["messages"].to_string();
    assert!(body.contains("second") && !body.contains("third"));
    second.text("two").await;
    second.finish().await;
    editor.state(&a, "idle").await;
    editor.result(7).await;
    let third = Model::next(&listener).await;
    assert!(third.body["messages"].to_string().contains("third"));

    editor
        .send(json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":a}}))
        .await;
    editor.prompt(10, &a, "after", "after").await;
    assert_eq!(editor.state(&a, "idle").await["stopReason"], "cancelled");
    third.expect_disconnect().await;
    editor.result(10).await;
    editor.state(&a, "running").await;
    let after = Model::next(&listener).await;
    let sent = after.body["messages"].to_string();
    assert!(sent.contains("after") && sent.contains("second") && !sent.contains("third"));
    editor
        .request(11, "session/list", json!({"cwd":other}))
        .await;
    let listed = editor.result(11).await;
    assert_eq!(listed["sessions"].as_array().unwrap().len(), 1);
    assert_eq!(listed["sessions"][0]["sessionId"], b);
    editor.seen.clear();
    editor.close(12, &a).await;
    after.expect_disconnect().await;
    assert!(
        editor
            .seen
            .iter()
            .any(|m| update(m)["state"] == "idle" && update(m)["stopReason"] == "cancelled")
    );
    editor.prompt(13, &a, "closed", "closed").await;
    let error = editor.response(13).await;
    assert_eq!(error["error"]["code"], -32002);
    assert_eq!(error["error"]["data"]["sessionId"], a);
    editor.close(14, &b).await;
    editor.eof().await;

    let mut editor = Editor::start(root, &listener, "read-only").await;
    editor
        .request(
            2,
            "session/resume",
            json!({
                "sessionId":a,"cwd":root,"replayFrom":{"type":"start"}
            }),
        )
        .await;
    editor.result(2).await;
    let replay = json!(editor.seen).to_string();
    assert!(replay.contains("third") && replay.contains("after"));
    editor.prompt(3, &a, "current question", "new-key").await;
    editor.result(3).await;
    let mut next = Model::next(&listener).await;
    let sent = next.body["messages"].to_string();
    assert!(sent.contains("current question") && sent.contains("second"));
    assert!(!sent.contains("third") && !sent.contains("after"));
    next.text("OK").await;
    next.finish().await;
    editor.state(&a, "idle").await;
    editor.eof().await;
}

#[tokio::test]
async fn acp_v2_disconnect_during_permission_cancels_without_executing_or_replaying_work() {
    let (home, listener) = fixture().await;
    let dir = home.path();
    // Project-local .env must not opt the editor into unapproved execution.
    std::fs::write(dir.join(".env"), "KNUTH_POLICY_MODE=bypass-permissions\n").unwrap();
    let mut editor = Editor::start(dir, &listener, "").await;
    let sid = editor.create(2, dir).await;
    editor.prompt(3, &sid, "needs approval", "edit").await;
    let ack = editor.result(3).await;
    Model::next(&listener)
        .await
        .tools(&[
            ("write_file", json!({"path":"out", "content":"no"})),
            ("write_file", json!({"path":"other", "content":"no"})),
        ])
        .await;
    editor.permission().await;
    editor.permission().await;
    editor.state(&sid, "requires_action").await;
    editor
        .prompt(4, &sid, "discard when disconnected", "queued")
        .await;
    editor.eof().await;

    let mut editor = Editor::start(dir, &listener, "ask").await;
    let replay = json!({"sessionId":sid, "cwd":dir,"replayFrom":{"type":"start"}});
    editor.request(2, "session/resume", replay).await;
    editor.result(2).await;
    assert!(
        editor
            .seen
            .iter()
            .any(|m| update(m)["stopReason"] == "cancelled")
    );
    assert_eq!(
        editor
            .seen
            .iter()
            .filter(|m| update(m)["status"] == "cancelled")
            .count(),
        2,
        "{:?}",
        editor.seen
    );
    assert!(
        !json!(editor.seen)
            .to_string()
            .contains("discard when disconnected")
    );
    for receipt in editor
        .seen
        .iter()
        .map(update)
        .filter(|u| u["status"] == "cancelled")
    {
        assert!(
            receipt["rawOutput"]
                .as_str()
                .unwrap()
                .contains("cancelled before execution"),
            "{receipt}"
        );
    }
    editor.prompt(3, &sid, "needs approval", "edit").await;
    assert_eq!(editor.result(3).await, ack);
    editor.eof().await;
    assert!(!dir.join("out").exists());
    assert!(!dir.join("other").exists());
}

#[tokio::test]
async fn acp_v2_peer_permission_error_cannot_impersonate_transport_closure() {
    let (home, listener) = fixture().await;
    let dir = home.path();
    let mut editor = Editor::start(dir, &listener, "ask").await;
    let sid = editor.create(2, dir).await;
    editor.prompt(3, &sid, "requires approval", "input").await;
    editor.result(3).await;
    Model::next(&listener)
        .await
        .tools(&[("write_file", json!({"path":"out","content":"no"}))])
        .await;
    let permission = editor.permission().await;
    editor
        .send(json!({
            "jsonrpc":"2.0", "id":permission["id"], "error":{
                "code":-32603, "message":"Incoming transport closed",
                "data":{"reason":"incoming_transport_closed","method":"session/request_permission"}
            }
        }))
        .await;
    editor.until(|m| update(m)["status"] == "failed").await;
    let mut model = Model::next(&listener).await;
    assert!(model.body.to_string().contains("User denied"));
    model.text("The edit was denied.").await;
    model.finish().await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "end_turn");
    editor.close(4, &sid).await;
    editor.eof().await;
    assert!(!dir.join("out").exists());
}

#[tokio::test]
async fn acp_v2_process_loss_mid_step_retains_only_committed_input_and_recovers() {
    let (home, listener) = fixture().await;
    let dir = home.path();
    let rules = dir.join("AGENTS.md");
    std::fs::write(&rules, "BEFORE-CRASH").unwrap();
    let mut editor = Editor::start(dir, &listener, "ask").await;
    let sid = editor.create(2, dir).await;
    editor.prompt(3, &sid, "inspect", "once").await;
    let receipt = editor.result(3).await;
    let mut model = Model::next(&listener).await;
    assert!(model.body["messages"].to_string().contains("BEFORE-CRASH"));
    model.text("uncommitted").await;
    editor
        .until(|m| update(m)["sessionUpdate"] == "agent_message_chunk")
        .await;
    editor.kill().await;
    model.expect_disconnect().await;
    std::fs::write(&rules, "AFTER-CRASH").unwrap();
    let mut editor = Editor::start(dir, &listener, "ask").await;
    let replay = json!({"sessionId":sid, "cwd":dir,"replayFrom":{"type":"start"}});
    editor.request(2, "session/resume", replay).await;
    editor.result(2).await;
    assert!(
        editor
            .seen
            .iter()
            .any(|m| update(m)["stopReason"] == "error")
    );
    assert!(!json!(editor.seen).to_string().contains("uncommitted"));
    editor.prompt(3, &sid, "inspect", "once").await;
    assert_eq!(editor.result(3).await, receipt);
    editor.prompt(4, &sid, "follow up", "next").await;
    editor.result(4).await;
    let mut model = Model::next(&listener).await;
    let body = model.body["messages"].to_string();
    assert!(
        body.contains("inspect") && body.contains("follow up") && !body.contains("uncommitted")
    );
    assert!(!body.contains("BEFORE-CRASH"));
    assert_eq!(body.matches("AFTER-CRASH").count(), 1);
    model.text("recovered").await;
    model.finish().await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "end_turn");
    editor.eof().await;
}

#[tokio::test]
async fn acp_v2_invalid_input_does_not_consume_the_key_or_poison_the_connection() {
    let (home, listener) = fixture().await;
    let root = home.path();
    let mut editor = Editor::start(root, &listener, "read-only").await;
    let sid = editor.create(2, root).await;
    for (index, (method, params)) in [
        ("session/prompt",json!({"sessionId":sid,"prompt":[],"idempotencyKey":"valid"})),
        ("session/prompt",json!({"sessionId":sid,"prompt":[{"type":"audio","data":"AAAA","mimeType":"audio/mp3"}],"idempotencyKey":"valid"})),
        ("session/prompt",json!({"sessionId":sid,"prompt":[{"type":"text","text":"bad"}],"idempotencyKey":""})),
        ("session/resume",json!({"sessionId":sid,"cwd":root,"replayFrom":{"type":"_other"}})),
        ("session/new",json!({"cwd":"."})),
        ("session/list",json!({"cursor":"unknown"})),
    ].into_iter().enumerate() {
        let id=10+index as u32;
        editor.request(id,method,params).await;
        assert_eq!(editor.response(id).await["error"]["code"], -32602);
    }
    assert!(
        editor
            .seen
            .iter()
            .all(|m| update(m)["sessionUpdate"] != "user_message")
    );
    editor.prompt(20, &sid, "good", "valid").await;
    let receipt = editor.result(20).await;
    let model = Model::next(&listener).await;
    drop(model); // Broken stream after acceptance is a turn outcome, not an RPC failure.
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "error");
    editor.prompt(21, &sid, "good", "valid").await;
    assert_eq!(editor.result(21).await, receipt);
    editor.prompt(22, &sid, "next question", "next").await;
    editor.result(22).await;
    let mut model = Model::next(&listener).await;
    let body = model.body["messages"].to_string();
    assert!(
        body.contains("next question") && !body.contains("good"),
        "{body}"
    );
    model.text("recovered").await;
    model.finish().await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "end_turn");
    editor.eof().await;
}

#[tokio::test]
async fn acp_v2_local_commands_have_live_receipts_and_never_reach_the_model() {
    let (home, listener) = fixture().await;
    let root = home.path();
    let skill = root.join(".agents/skills/sample");
    std::fs::create_dir_all(&skill).unwrap();
    std::fs::write(
        skill.join("SKILL.md"),
        "---\nname: sample\ndescription: local test\n---\nprivate instructions",
    )
    .unwrap();
    let mut editor = Editor::start(root, &listener, "ask").await;
    editor.request(2, "session/new", json!({"cwd":root})).await;
    let session = editor.result(2).await;
    let sid = &session["sessionId"];
    editor.state(sid, "idle").await;
    for (i, (name, expected)) in [
        ("help", "/usage"),
        ("status", "claude-haiku"),
        ("tools", "read_file"),
        ("skills", "sample"),
        ("usage", "unavailable"),
    ]
    .into_iter()
    .enumerate()
    {
        assert!(
            session["availableCommands"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["type"] == "command" && c["name"] == name)
        );
        let id = 10 + 2 * i as u32;
        editor.seen.clear();
        let text = format!("/{name}");
        editor.prompt(id, sid, &text, name).await;
        let receipt = editor.result(id).await;
        editor.state(sid, "running").await;
        assert_eq!(editor.state(sid, "idle").await["stopReason"], "end_turn");
        assert!(
            editor
                .seen
                .iter()
                .map(update)
                .any(|u| u["sessionUpdate"] == "user_message"
                    && u["messageId"] == receipt["messageId"]
                    && u["content"][0]["text"] == text)
        );
        assert!(
            editor
                .seen
                .iter()
                .map(update)
                .any(|u| u["sessionUpdate"] == "agent_message"
                    && u["content"][0]["text"].as_str().unwrap().contains(expected))
        );
        assert!(
            !json!(editor.seen)
                .to_string()
                .contains("private instructions")
        );
        editor.prompt(id + 1, sid, &text, name).await;
        assert_eq!(editor.result(id + 1).await, receipt);
        assert_eq!(
            editor
                .seen
                .iter()
                .filter(|m| update(m)["sessionUpdate"] == "user_message")
                .count(),
            1
        );
    }
    // A partial command name is ordinary user content. Local commands are
    // never included in the model history, even when executed beforehand.
    editor.prompt(20, sid, "/usage-report", "model").await;
    editor.result(20).await;
    let mut model = Model::next(&listener).await;
    let messages = model.body["messages"].to_string();
    assert!(messages.contains("/usage-report") && !messages.contains("/skills"));
    model.text("done").await;
    model.finish().await;
    editor.state(sid, "idle").await;
    editor.close(21, sid).await;
    editor.seen.clear();
    editor
        .request(
            22,
            "session/resume",
            json!({"sessionId":sid,"cwd":root,"replayFrom":{"type":"start"}}),
        )
        .await;
    assert_eq!(
        editor.result(22).await["availableCommands"],
        session["availableCommands"]
    );
    assert_eq!(
        editor
            .seen
            .iter()
            .map(update)
            .filter(|u| u["sessionUpdate"] == "user_message")
            .count(),
        1
    );
    editor.prompt(23, sid, "/usage", "usage").await;
    editor.result(23).await;
    editor.state(sid, "idle").await;
    assert!(json!(editor.seen).to_string().contains("Session tokens 15"));
    editor.eof().await;
}

#[tokio::test]
async fn acp_v2_system_instructions_validate_before_creation_and_replace_without_duplication() {
    let (home, listener) = fixture().await;
    let root = home.path();
    std::fs::create_dir(root.join(".agents")).unwrap();
    std::fs::write(
        root.join(".agents/AGENTS.md"),
        "project-independent guidance",
    )
    .unwrap();
    let mut editor = Editor::start(root, &listener, "read-only").await;
    let invalid =
        json!({"mode":"append","content":[{"type":"resource_link","name":"x","uri":"file:///x"}]});
    editor
        .request(2, "session/new", json!({"cwd":root,"systemPrompt":invalid}))
        .await;
    assert_eq!(editor.response(2).await["error"]["code"], -32602);
    editor.request(3, "session/list", json!({})).await;
    assert_eq!(editor.result(3).await["sessions"], json!([]));
    let append = json!({"mode":"append","content":[{"type":"text","text":"editor-"},{"type":"text","text":"specific"}]});
    editor
        .request(4, "session/new", json!({"cwd":root,"systemPrompt":append}))
        .await;
    let sid = editor.result(4).await["sessionId"].clone();
    editor.state(&sid, "idle").await;
    editor
        .request(
            5,
            "session/resume",
            json!({"sessionId":sid,"cwd":root,"systemPrompt":append}),
        )
        .await;
    editor.result(5).await;
    editor.prompt(6, &sid, "first", "first").await;
    editor.result(6).await;
    let mut model = Model::next(&listener).await;
    let system = model.body["system"].to_string();
    assert!(system.contains("You are Knuth"));
    assert_eq!(system.matches("editor-specific").count(), 1);
    assert!(
        !model.body["messages"]
            .to_string()
            .contains("editor-specific")
    );
    let replace =
        json!({"mode":"override","content":[{"type":"text","text":"replacement instructions"}]});
    // Resume while the first model call is in flight. It only affects later steps.
    editor
        .request(
            7,
            "session/resume",
            json!({"sessionId":sid,"cwd":root,"systemPrompt":replace}),
        )
        .await;
    editor.result(7).await;
    model.text("ok").await;
    model.finish().await;
    editor.state(&sid, "idle").await;
    editor.close(8, &sid).await;
    editor
        .request(
            9,
            "session/resume",
            json!({"sessionId":sid,"cwd":root,"systemPrompt":invalid}),
        )
        .await;
    assert_eq!(editor.response(9).await["error"]["code"], -32602);
    editor
        .request(
            10,
            "session/resume",
            json!({"sessionId":sid,"cwd":root,"replayFrom":{"type":"start"}}),
        )
        .await;
    editor.result(10).await;
    assert!(
        !json!(editor.seen)
            .to_string()
            .contains("replacement instructions")
    );
    editor.prompt(11, &sid, "second", "second").await;
    editor.result(11).await;
    let mut model = Model::next(&listener).await;
    let system = model.body["system"].to_string();
    assert!(
        system.contains("replacement instructions")
            && system.contains("project-independent guidance")
    );
    assert!(!system.contains("You are Knuth") && !system.contains("editor-specific"));
    model.text("done").await;
    model.finish().await;
    editor.state(&sid, "idle").await;
    editor.eof().await;
}

#[tokio::test]
async fn acp_v2_extra_roots_are_validated_and_replaced_on_resume() {
    let (home, listener) = fixture().await;
    let root = home.path().canonicalize().unwrap();
    let cwd = root.join("app");
    let other = root.join("app-shared");
    std::fs::create_dir(&cwd).unwrap();
    std::fs::create_dir(&other).unwrap();
    let external = other.join("doc");
    std::fs::write(&external, "allowed context").unwrap();
    let mut editor = Editor::start(&root, &listener, "read-only").await;
    editor
        .request(
            2,
            "session/new",
            json!({"cwd":cwd,"additionalDirectories":["relative"]}),
        )
        .await;
    assert_eq!(editor.response(2).await["error"]["code"], -32602);
    editor
        .request(
            3,
            "session/new",
            json!({"cwd":cwd,"additionalDirectories":[other,other,cwd]}),
        )
        .await;
    let sid = editor.result(3).await["sessionId"].clone();
    editor.state(&sid, "idle").await;
    editor
        .request(4, "session/list", json!({"cwd":other}))
        .await;
    assert_eq!(editor.result(4).await["sessions"], json!([]));
    editor.request(5, "session/list", json!({"cwd":cwd})).await;
    assert_eq!(
        editor.result(5).await["sessions"][0]["additionalDirectories"],
        json!([other])
    );
    editor
        .request(
            6,
            "session/resume",
            json!({"sessionId":sid,"cwd":cwd,"additionalDirectories":[external]}),
        )
        .await;
    assert_eq!(editor.response(6).await["error"]["code"], -32602);
    editor.prompt(7, &sid, "read context", "one").await;
    editor.result(7).await;
    let read = ("read_file", json!({"path":"../app-shared/doc"}));
    Model::next(&listener)
        .await
        .tools(std::slice::from_ref(&read))
        .await;
    let mut model = Model::next(&listener).await;
    assert!(
        model.body["messages"]
            .to_string()
            .contains("allowed context")
    );
    model.text("done").await;
    model.finish().await;
    editor.state(&sid, "idle").await;
    assert!(
        !editor
            .seen
            .iter()
            .any(|m| m["method"] == "session/request_permission")
    );
    // Active resume with no additional roots revokes the implicit read.
    editor
        .request(8, "session/resume", json!({"sessionId":sid,"cwd":cwd}))
        .await;
    editor.result(8).await;
    editor.request(9, "session/list", json!({})).await;
    assert!(editor.result(9).await["sessions"][0]["additionalDirectories"].is_null());
    std::fs::write(&external, "do not expose").unwrap();
    editor.prompt(10, &sid, "read context again", "two").await;
    editor.result(10).await;
    Model::next(&listener).await.tools(&[read]).await;
    let permission = editor.permission().await;
    assert!(
        permission["params"]["description"]
            .as_str()
            .unwrap()
            .contains(external.to_str().unwrap())
    );
    editor.send(json!({"jsonrpc":"2.0","id":permission["id"],"result":{"outcome":{"outcome":"cancelled"}}})).await;
    let mut model = Model::next(&listener).await;
    let messages = model.body["messages"].to_string();
    assert!(messages.contains("User denied") && !messages.contains("do not expose"));
    model.text("denied").await;
    model.finish().await;
    editor.state(&sid, "idle").await;
    editor.eof().await;
}

#[tokio::test]
async fn acp_v2_session_options_are_read_only_and_never_elevate_startup_policy() {
    let (home, listener) = fixture().await;
    let root = home.path();
    let mut editor = Editor::start(root, &listener, "read-only").await;
    editor
        .request(2, "session/options", json!({"cwd":root}))
        .await;
    let available = editor.result(2).await;
    let modes = &available["configOptions"][0];
    assert_eq!(modes["configId"], "mode");
    assert_eq!(modes["currentValue"], "read-only");
    assert_eq!(modes["options"].as_array().unwrap().len(), 1);
    let request = json!({"configId":"mode","type":"id","value":"ask"});
    editor
        .request(
            3,
            "session/new",
            json!({"cwd":root,"configOptions":[request,request]}),
        )
        .await;
    assert_eq!(editor.response(3).await["error"]["code"], -32602);
    editor.request(4, "session/list", json!({})).await;
    assert_eq!(editor.result(4).await["sessions"], json!([]));
    // Unsupported preferences are ignored at setup. Explicit invalid changes
    // must be rejected while the session is active.
    editor
        .request(
            5,
            "session/new",
            json!({"cwd":root,"configOptions":[request]}),
        )
        .await;
    let created = editor.result(5).await;
    let sid = &created["sessionId"];
    assert_eq!(created["configOptions"], available["configOptions"]);
    editor.state(sid, "idle").await;
    for (i, value) in ["ask", "bypass-permissions"].into_iter().enumerate() {
        let id = 6 + i as u32;
        editor
            .request(
                id,
                "session/set_config_option",
                json!({"sessionId":sid,"configId":"mode","type":"id","value":value}),
            )
            .await;
        assert_eq!(editor.response(id).await["error"]["code"], -32602);
    }
    editor.close(8, sid).await;
    editor.seen.clear();
    editor
        .request(9, "session/options", json!({"sessionId":sid,"cwd":root}))
        .await;
    assert_eq!(editor.result(9).await, available);
    editor.prompt(10, sid, "not active", "retry").await;
    assert_eq!(editor.response(10).await["error"]["code"], -32002);
    assert!(editor.seen.iter().all(|m| m["method"] != "session/update"));
    editor.eof().await;
}

#[tokio::test]
async fn acp_v2_changing_mode_revokes_pending_grants_and_applies_before_active_resume() {
    let (home, listener) = fixture().await;
    let root = home.path();
    let mut editor = Editor::start(root, &listener, "auto").await;
    let read = json!({"configId":"mode","type":"id","value":"read-only"});
    editor
        .request(2, "session/new", json!({"cwd":root,"configOptions":[read]}))
        .await;
    let created = editor.result(2).await;
    let sid = &created["sessionId"];
    assert_eq!(created["configOptions"][0]["currentValue"], "read-only");
    editor.state(sid, "idle").await;
    editor.request(3,"session/resume",json!({
        "cwd":root,"sessionId":sid,"configOptions":[{"configId":"mode","type":"id","value":"ask"}]
    })).await;
    assert_eq!(
        editor.result(3).await["configOptions"][0]["currentValue"],
        "ask"
    );
    assert!(
        editor
            .seen
            .iter()
            .all(|m| update(m)["sessionUpdate"] != "config_option_update")
    );
    editor.prompt(4, sid, "write", "once").await;
    editor.result(4).await;
    Model::next(&listener)
        .await
        .tools(&[("write_file", json!({"path":"first","content":"no"}))])
        .await;
    let grant = editor.permission().await;
    editor.state(sid, "requires_action").await;
    editor.seen.clear();
    editor
        .request(
            5,
            "session/set_config_option",
            json!({"sessionId":sid,"configId":"mode","type":"id","value":"read-only"}),
        )
        .await;
    let config = editor.result(5).await;
    assert_eq!(config["configOptions"], created["configOptions"]);
    assert!(
        editor
            .seen
            .iter()
            .any(|m| update(m)["sessionUpdate"] == "config_option_update"
                && update(m)["configOptions"] == config["configOptions"])
    );
    editor.allow(&grant).await;
    Model::next(&listener)
        .await
        .tools(&[("bash", json!({"command":"touch second"}))])
        .await;
    let mut model = Model::next(&listener).await;
    assert!(
        model.body["messages"]
            .to_string()
            .contains("read-only mode")
    );
    model.text("blocked").await;
    model.finish().await;
    editor.state(sid, "idle").await;
    assert!(
        editor
            .seen
            .iter()
            .any(|m| m["method"] == "$/cancel_request" && m["params"]["requestId"] == grant["id"])
    );
    assert!(
        !editor
            .seen
            .iter()
            .any(|m| m["method"] == "session/request_permission")
    );
    assert!(!root.join("first").exists() && !root.join("second").exists());
    editor
        .request(6, "session/options", json!({"sessionId":sid,"cwd":root}))
        .await;
    assert_eq!(
        editor.result(6).await["configOptions"],
        config["configOptions"]
    );
    editor.eof().await;
}

#[tokio::test]
async fn redirected_oneshot_preserves_streamed_json() {
    use tokio::time::{Duration, timeout};

    let (home, listener) = fixture().await;
    let child = acp::cli(home.path(), &listener, "read-only")
        .args(["chat", "-p", "Output JSON"])
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut model = Model::next(&listener).await;
    model.text("{\"ticket\":\"AB-").await;
    model.delta("123\"}").await;
    model.finish().await;
    let result = timeout(Duration::from_secs(10), child.wait_with_output())
        .await
        .unwrap()
        .unwrap();
    assert!(result.status.success());
    let stdout = String::from_utf8(result.stdout).unwrap();
    assert_eq!(stdout.trim_end(), r#"{"ticket":"AB-123"}"#);
}

#[cfg(unix)]
#[tokio::test]
async fn acp_v2_edit_test_and_continue_in_both_terminal_and_editor() {
    use std::process::Stdio;
    use tokio::{
        io::AsyncWriteExt,
        time::{Duration, timeout},
    };
    let (home, listener) = fixture().await;
    let dir = home.path().canonicalize().unwrap();
    let path = dir.join("limits.sh");
    std::fs::write(&path, "within_limit() { (( $1 < 10 )); }\n").unwrap();
    std::fs::write(dir.join("test.sh"), concat!(
        "source ./limits.sh\n",
        "within_limit 10 && ! within_limit 11 && printf 'both limits verified\\n' && printf x >> runs\n"
    )).unwrap();
    let mut editor = Editor::start(&dir, &listener, "ask").await;
    let sid = editor.create(2, &dir).await;
    let prompt = "Fix the inclusive limit and run test.sh";
    editor.prompt(3, &sid, prompt, "work").await;
    let receipt = editor.result(3).await;
    Model::next(&listener)
        .await
        .tools(&[("read_file", json!({"path":"limits.sh"}))])
        .await;
    let read = editor.until(|m| update(m)["status"] == "completed").await;
    let version = update(&read)["rawOutput"]
        .as_str()
        .unwrap()
        .lines()
        .find_map(|s| s.strip_prefix("Version: "))
        .unwrap();
    let model = Model::next(&listener).await;
    assert!(model.body["messages"].to_string().contains(version));
    model
        .tools(&[(
            "edit_file",
            json!({
                "path":"limits.sh","expected_version":version,
                "edits":[{"old_string":"$1 < 10","new_string":"$1 <= 10"}]
            }),
        )])
        .await;
    let edit = editor.permission().await;
    assert_eq!(edit["params"]["subject"]["toolCall"]["name"], "edit_file");
    assert!(std::fs::read_to_string(&path).unwrap().contains("$1 < 10"));
    editor.allow(&edit).await;
    let changed = editor.until(|m| update(m)["status"] == "completed").await;
    let diff = &update(&changed)["content"][1];
    assert_eq!(diff["type"], "diff");
    assert_eq!(diff["changes"][0]["path"], json!(path));
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "within_limit() { (( $1 <= 10 )); }\n"
    );
    Model::next(&listener)
        .await
        .tools(&[("bash", json!({"command":"bash test.sh"}))])
        .await;
    let run = editor.permission().await;
    assert!(!dir.join("runs").exists());
    assert_eq!(
        run["params"]["subject"]["toolCall"]["rawInput"]["command"],
        "bash test.sh"
    );
    editor.allow(&run).await;
    let mut model = Model::next(&listener).await;
    assert!(
        model.body["messages"]
            .to_string()
            .contains("both limits verified")
    );
    model
        .text("Fixed the boundary and tested both cases.")
        .await;
    model.finish().await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "end_turn");
    editor.close(4, &sid).await;
    editor.eof().await;

    let listed = acp::cli(&dir, &listener, "read-only")
        .args(["sessions", "--preview", "--search", "inclusive"])
        .output()
        .await
        .unwrap();
    assert!(listed.status.success());
    let stdout = String::from_utf8(listed.stdout).unwrap();
    assert!(
        stdout.contains(sid.as_str().unwrap()) && stdout.contains(prompt),
        "{stdout}"
    );
    let mut chat = acp::cli(&dir, &listener, "read-only")
        .args(["chat", "--resume", sid.as_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    chat.stdin
        .take()
        .unwrap()
        .write_all(b"Explain the change\n")
        .await
        .unwrap();
    let mut model = Model::next(&listener).await;
    let context = model.body["messages"].to_string();
    assert!(context.contains("Explain the change") && context.contains("both limits verified"));
    model.text("Ten is ").await;
    model.delta("now allowed.").await;
    model.finish().await;
    let result = timeout(Duration::from_secs(10), chat.wait_with_output())
        .await
        .unwrap()
        .unwrap();
    assert!(result.status.success());
    let stdout = String::from_utf8(result.stdout).unwrap();
    assert!(stdout.contains("Ten is now allowed."), "{stdout:?}");
    assert!(!stdout.contains('\x1b'));

    let mut editor = Editor::start(&dir, &listener, "ask").await;
    editor
        .request(
            2,
            "session/resume",
            json!({"cwd":dir,"sessionId":sid,"replayFrom":{"type":"start"}}),
        )
        .await;
    editor.result(2).await;
    let history = json!(editor.seen).to_string();
    assert!(history.contains("Ten is now allowed.") && history.contains("Explain the change"));
    let completed: Vec<_> = editor
        .seen
        .iter()
        .map(update)
        .filter(|u| u["status"] == "completed")
        .collect();
    assert_eq!(completed.len(), 3);
    assert_eq!(completed[1]["content"][1], *diff);
    editor.prompt(3, &sid, prompt, "work").await;
    assert_eq!(editor.result(3).await, receipt);
    editor.close(4, &sid).await;
    assert_eq!(std::fs::read_to_string(dir.join("runs")).unwrap(), "x");
    editor.eof().await;
}
