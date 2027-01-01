use super::{Editor, Model, update};
use crate::fixture;
use serde_json::json;

#[tokio::test]
async fn tool_use_without_a_call_reports_failure_and_keeps_metering() {
    let (home, listener) = fixture().await;
    let dir = home.path();
    std::fs::write(dir.join("note"), "evidence").unwrap();
    let mut editor = Editor::start(dir, &listener, "read-only").await;
    let sid = editor.create(2, dir).await;
    editor.prompt(3, &sid, "PRIVATE-READ", "read").await;
    let accepted = editor.result(3).await;
    Model::next(&listener)
        .await
        .tools(&[("read_file", json!({"path":"note"}))])
        .await;
    let model = Model::next(&listener).await;
    assert!(model.body["messages"].to_string().contains("evidence"));
    // Sonnet sent message_delta(tool_use) and message_stop without a block.
    model.tools(&[]).await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "error");
    editor.close(4, &sid).await;
    editor.eof().await;

    let mut editor = Editor::start(dir, &listener, "read-only").await;
    editor
        .request(
            2,
            "session/resume",
            json!({"sessionId":sid, "cwd":dir, "replayFrom":{"type":"start"}}),
        )
        .await;
    editor.result(2).await;
    editor.prompt(3, &sid, "PRIVATE-READ", "read").await;
    assert_eq!(editor.result(3).await, accepted);
    editor.prompt(4, &sid, "/usage", "usage").await;
    editor.result(4).await;
    editor.state(&sid, "idle").await;
    let usage = json!(editor.seen).to_string();
    assert!(usage.contains("Session tokens 30"));
    assert!(usage.contains("Input cache hit rate 0.00%"));
    assert!(usage.contains("Harness prefix retention 100.00%"));
    assert!(usage.contains("1/1 intact prefixes"));
    editor.prompt(5, &sid, "review", "review").await;
    editor.result(5).await;
    let mut model = Model::next(&listener).await;
    let body = model.body["messages"].to_string();
    assert!(
        !body.contains("PRIVATE-READ") && !body.contains("cancelled") && !body.contains("/usage")
    );
    assert!(body.contains("failed after tool use") && body.contains("evidence"));
    model.text("reviewed").await;
    model.finish().await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "end_turn");
    editor.seen.clear();
    editor.prompt(6, &sid, "/usage", "after-review").await;
    editor.result(6).await;
    editor.state(&sid, "idle").await;
    let usage = json!(editor.seen).to_string();
    assert!(usage.contains("Harness prefix retention 25.00%"));
    assert!(usage.contains("1/2 intact prefixes"));
    assert!(usage.contains("Last rebuild from message 0 (zero-based) · failed request"));
    assert!(!usage.contains("PRIVATE-READ"));
    editor.eof().await;
}

#[tokio::test]
async fn failed_reply_after_a_write_preserves_evidence_of_a_possible_requirement_change() {
    let (home, listener) = fixture().await;
    let dir = home.path();
    let mut editor = Editor::start(dir, &listener, "ask").await;
    let sid = editor.create(2, dir).await;
    editor.prompt(3, &sid, "PRIVATE-REVISION", "edit").await;
    let accepted = editor.result(3).await;
    Model::next(&listener)
        .await
        .tools(&[("write_file", json!({"path":"options","content":"updated"}))])
        .await;
    let request = editor.permission().await;
    editor.allow(&request).await;
    drop(Model::next(&listener).await);
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "error");
    assert_eq!(std::fs::read(dir.join("options")).unwrap(), b"updated");

    // A separate failure before tool use must not inherit the earlier write.
    editor.prompt(4, &sid, "UNANSWERED", "other").await;
    editor.result(4).await;
    let model = Model::next(&listener).await;
    let live = model.body["messages"].to_string();
    assert!(!live.contains("PRIVATE-REVISION"));
    assert!(live.contains("requirements may have changed"), "{live}");
    drop(model);
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "error");
    editor.close(5, &sid).await;
    editor.eof().await;

    let mut editor = Editor::start(dir, &listener, "ask").await;
    let replay = json!({"sessionId":sid, "cwd":dir, "replayFrom":{"type":"start"}});
    editor.request(2, "session/resume", replay).await;
    editor.result(2).await;
    assert!(json!(editor.seen).to_string().contains("PRIVATE-REVISION"));
    editor.prompt(3, &sid, "PRIVATE-REVISION", "edit").await;
    assert_eq!(editor.result(3).await, accepted);
    editor.prompt(4, &sid, "review", "review").await;
    editor.result(4).await;
    let mut model = Model::next(&listener).await;
    let body = model.body["messages"].to_string();
    assert!(!body.contains("PRIVATE-REVISION") && !body.contains("UNANSWERED"));
    assert_eq!(body.matches("requirements may have changed").count(), 1);
    assert!(body.contains("Do not retry") && body.contains("undo"));
    assert!(body.contains("write_file") && body.contains("tool_result"));
    model.text("reviewed").await;
    model.finish().await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "end_turn");
    editor.eof().await;
}

#[tokio::test]
async fn resumed_pipe_keeps_failed_exit_status_but_finishes_later_lines() {
    use std::process::Stdio;
    use tokio::io::AsyncWriteExt;

    let (home, listener) = fixture().await;
    let dir = home.path();
    let mut editor = Editor::start(dir, &listener, "read-only").await;
    let sid = editor.create(2, dir).await;
    editor.close(3, &sid).await;
    editor.eof().await;

    // The next process must not inherit an earlier model failure. A failed
    // tool followed by a successful model step is a recovered turn.
    for with_failure in [true, false] {
        let mut child = super::cli(dir, &listener, "read-only")
            .args(["chat", "--resume", sid.as_str().unwrap()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        if with_failure {
            stdin.write_all(b"first\n").await.unwrap();
            drop(Model::next(&listener).await); // EOF before message_stop.
        }
        stdin.write_all(b"second\n").await.unwrap();
        drop(stdin);
        Model::next(&listener)
            .await
            .tools(&[("read_file", json!({"path":"missing.txt"}))])
            .await;
        let mut model = Model::next(&listener).await;
        assert!(model.body.to_string().contains("\"is_error\":true"));
        model.text("recovered").await;
        model.finish().await;
        let out = tokio::time::timeout(super::WAIT, child.wait_with_output())
            .await
            .unwrap()
            .unwrap();
        assert!(String::from_utf8_lossy(&out.stdout).contains("recovered"));
        assert_eq!(out.status.success(), !with_failure, "{out:?}");
    }
}

#[tokio::test]
async fn acp_v2_user_titles_survive_prompts_close_and_restart() {
    let (home, listener) = fixture().await;
    let dir = home.path();
    let mut editor = Editor::start(dir, &listener, "read-only").await;
    let sid = editor.create(2, dir).await;
    let rename = |text: &str| json!({"sessionId":sid,"title":text});
    editor
        .request(3, "session/set_title", rename("  \n\t"))
        .await;
    assert_eq!(editor.response(3).await["error"]["code"], -32602);
    editor
        .request(4, "session/set_title", rename("  边界\n 条件 "))
        .await;
    assert_eq!(editor.result(4).await["title"], "边界 条件");
    editor.prompt(5, &sid, "Explain the test", "explain").await;
    editor.result(5).await;
    editor.state(&sid, "running").await;
    let mut model = Model::next(&listener).await;
    assert!(!model.body.to_string().contains("边界"));
    model.text("A partial response.").await;
    editor
        .request(6, "session/set_title", rename("During execution"))
        .await;
    assert_eq!(editor.result(6).await["title"], "During execution");
    let titles: Vec<_> = editor
        .seen
        .iter()
        .map(update)
        .filter(|u| u["sessionUpdate"] == "session_info_update")
        .filter_map(|u| u["title"].as_str())
        .collect();
    assert_eq!(titles, ["边界 条件", "边界 条件", "During execution"]);
    model.finish().await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "end_turn");
    editor.close(7, &sid).await;
    editor
        .request(8, "session/set_title", rename("Closed session"))
        .await;
    assert_eq!(editor.result(8).await["title"], "Closed session");
    editor.eof().await;

    let mut editor = Editor::start(dir, &listener, "read-only").await;
    editor.request(2, "session/list", json!({"cwd":dir})).await;
    let list = editor.result(2).await;
    assert_eq!(list["sessions"][0]["title"], "Closed session");
    editor
        .request(
            3,
            "session/resume",
            json!({"sessionId":sid,"cwd":dir,"replayFrom":{"type":"start"}}),
        )
        .await;
    editor.result(3).await;
    assert!(
        editor
            .seen
            .iter()
            .map(update)
            .any(|u| u["title"] == "Closed session")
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
    editor.close(4, &sid).await;
    editor
        .request(5, "session/delete", json!({"sessionId":sid}))
        .await;
    editor.result(5).await;
    editor.request(6, "session/list", json!({})).await;
    assert_eq!(editor.result(6).await["sessions"], json!([]));
    editor.eof().await;
}

#[tokio::test]
async fn acp_v2_delete_requires_ownership_stops_work_and_never_reopens() {
    let (home, listener) = fixture().await;
    let dir = home.path();
    let mut editor = Editor::start(dir, &listener, "ask").await;
    let sid = editor.create(2, dir).await;
    let params = json!({"sessionId":sid});
    editor.prompt(3, &sid, "pending change", "file").await;
    editor.result(3).await;
    Model::next(&listener)
        .await
        .tools(&[("write_file", json!({"path":"forbidden","content":"no"}))])
        .await;
    let approval = editor.permission().await;
    editor.state(&sid, "requires_action").await;
    let mut other = Editor::start(dir, &listener, "read-only").await;
    other.request(2, "session/delete", params.clone()).await;
    assert_eq!(other.response(2).await["error"]["code"], -32603);
    other.request(3, "session/list", json!({})).await;
    assert_eq!(other.result(3).await["sessions"][0]["sessionId"], sid);

    editor.prompt(4, &sid, "never insert", "held").await;
    editor.request(5, "session/delete", params.clone()).await;
    assert_eq!(editor.result(5).await, json!({}));
    assert!(
        editor
            .seen
            .iter()
            .any(|m| m["id"] == 4 && m["error"]["code"] == -32800)
    );
    assert!(
        editor.seen.iter().any(
            |m| m["method"] == "$/cancel_request" && m["params"]["requestId"] == approval["id"]
        )
    );
    assert!(
        editor
            .seen
            .iter()
            .map(update)
            .any(|u| u["stopReason"] == "cancelled")
    );
    editor.allow(&approval).await;
    editor.close(6, &sid).await;
    editor.eof().await;
    assert!(!dir.join("forbidden").exists());
    other.request(4, "session/list", json!({})).await;
    assert_eq!(other.result(4).await["sessions"], json!([]));
    other.request(5, "session/delete", params).await;
    assert_eq!(other.result(5).await, json!({}));
    for (id, method, params) in [
        (
            6,
            "session/set_title",
            json!({"sessionId":sid,"title":"ignored"}),
        ),
        (7, "session/resume", json!({"sessionId":sid,"cwd":dir})),
        (8, "session/options", json!({"sessionId":sid,"cwd":dir})),
    ] {
        other.request(id, method, params).await;
        let error = other.response(id).await;
        assert_eq!(error["error"]["code"], -32002);
        assert_eq!(error["error"]["data"]["sessionId"], sid);
    }
    other.eof().await;
    let resumed = super::cli(dir, &listener, "read-only")
        .args(["chat", "--resume", sid.as_str().unwrap()])
        .output()
        .await
        .unwrap();
    assert!(!resumed.status.success());
}

#[tokio::test]
async fn acp_v2_lost_tool_receipt_blocks_resume_without_consuming_or_repeating_work() {
    let (home, listener) = fixture().await;
    let dir = home.path();
    let mut editor = Editor::start(dir, &listener, "ask").await;
    let sid = editor.create(2, dir).await;
    editor.prompt(3, &sid, "write exactly once", "once").await;
    editor.result(3).await;
    Model::next(&listener)
        .await
        .tools(&[("write_file", json!({"path":"unconfirmed","content":"no"}))])
        .await;
    editor.permission().await;
    editor.state(&sid, "requires_action").await;
    // Kill the owner after the durable execution request, before it can
    // commit a receipt. An EOF would instead cancel and drain the tool.
    editor.kill().await;

    let mut editor = Editor::start(dir, &listener, "ask").await;
    editor
        .request(
            2,
            "session/resume",
            json!({"sessionId":sid,"cwd":dir,"replayFrom":{"type":"start"}}),
        )
        .await;
    assert_eq!(editor.response(2).await["error"]["code"], -32603);
    editor.prompt(3, &sid, "write exactly once", "once").await;
    assert_eq!(editor.response(3).await["error"]["code"], -32002);
    assert!(!editor.seen.iter().any(|m| m["method"] == "session/request_permission"
        || m["method"] == "session/update"));
    editor.request(4, "session/list", json!({})).await;
    assert_eq!(editor.result(4).await["sessions"][0]["sessionId"], sid);
    editor
        .request(
            5,
            "session/set_title",
            json!({"sessionId":sid,"title":"Needs review"}),
        )
        .await;
    assert_eq!(editor.result(5).await["title"], "Needs review");
    editor
        .request(6, "session/delete", json!({"sessionId":sid}))
        .await;
    editor.result(6).await;
    assert!(!dir.join("unconfirmed").exists());
    editor.eof().await;
}

#[tokio::test]
async fn acp_v2_list_pages_preserve_the_workspace_and_session_ids() {
    use std::collections::HashSet;
    let (home, listener) = fixture().await;
    let dir = home.path();
    let another = dir.join("another");
    std::fs::create_dir(&another).unwrap();
    let mut editor = Editor::start(dir, &listener, "read-only").await;
    let other = editor.create(2, &another).await;
    editor.close(3, &other).await;
    let mut expected = HashSet::new();
    for i in 0..51 {
        let sid = editor.create(10 + 2 * i, dir).await;
        editor.close(11 + 2 * i, &sid).await;
        expected.insert(sid);
    }
    editor
        .request(120, "session/list", json!({"cwd":dir}))
        .await;
    let first = editor.result(120).await;
    assert!(first["nextCursor"].is_string());
    editor
        .request(
            121,
            "session/list",
            json!({"cwd":dir,"cursor":first["nextCursor"]}),
        )
        .await;
    let second = editor.result(121).await;
    assert!(second["nextCursor"].is_null());
    for page in [first, second] {
        let rows = page["sessions"].as_array().unwrap();
        assert!(!rows.is_empty());
        for info in rows {
            assert!(
                expected.remove(&info["sessionId"]),
                "duplicate or out of scope: {info}"
            );
        }
    }
    assert!(expected.is_empty());
    editor.eof().await;
}

#[tokio::test]
async fn project_instructions_survive_editor_pipe_editor_and_gate_before_approval() {
    use std::{fs, process::Stdio};
    use tokio::io::AsyncWriteExt;

    let (home, listener) = fixture().await;
    let dir = home.path();
    let target = dir.join("src/result");
    fs::create_dir(dir.join("src")).unwrap();
    fs::write(dir.join("AGENTS.md"), "ROOT-GUIDANCE").unwrap();
    fs::write(dir.join("src/AGENTS.md"), "SRC-GUIDANCE").unwrap();
    let mut editor = Editor::start(dir, &listener, "ask").await;
    let sid = editor.create(2, dir).await;
    editor.prompt(3, &sid, "create a file", "first").await;
    editor.result(3).await;
    let model = Model::next(&listener).await;
    let initial = model.body["messages"].to_string();
    assert_eq!(initial.matches("ROOT-GUIDANCE").count(), 1);
    assert!(!initial.contains("SRC-GUIDANCE"));
    model
        .tools(&[("write_file", json!({"path":"src/result","content":"stale"}))])
        .await;
    let mut model = Model::next(&listener).await;
    let body = model.body["messages"].to_string();
    assert_eq!(body.matches("SRC-GUIDANCE").count(), 1);
    assert!(body.contains("Write not executed") && !target.exists());
    model.text("awaiting a new decision").await;
    model.finish().await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "end_turn");
    assert!(
        !editor
            .seen
            .iter()
            .any(|m| m["method"] == "session/request_permission")
    );
    editor.close(4, &sid).await;
    editor.eof().await;

    let mut chat = super::cli(dir, &listener, "accept-edits")
        .args(["chat", "--resume", sid.as_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    chat.stdin
        .take()
        .unwrap()
        .write_all(b"reconsider\n")
        .await
        .unwrap();
    let model = Model::next(&listener).await;
    let body = model.body["messages"].to_string();
    assert_eq!(body.matches("ROOT-GUIDANCE").count(), 1);
    assert_eq!(body.matches("SRC-GUIDANCE").count(), 1);
    assert!(body.contains("Write not executed") && !target.exists());
    model
        .tools(&[(
            "write_file",
            json!({"path":"src/result","content":"replanned"}),
        )])
        .await;
    let mut model = Model::next(&listener).await;
    assert_eq!(fs::read(&target).unwrap(), b"replanned");
    model.text("created from terminal").await;
    model.finish().await;
    let out = tokio::time::timeout(super::WAIT, chat.wait_with_output())
        .await
        .unwrap()
        .unwrap();
    assert!(out.status.success(), "{out:?}");

    fs::write(dir.join("AGENTS.md"), "UPDATED-ROOT").unwrap();
    let mut editor = Editor::start(dir, &listener, "ask").await;
    editor
        .request(
            2,
            "session/resume",
            json!({
                "sessionId": sid, "cwd": dir, "replayFrom": {"type":"start"}
            }),
        )
        .await;
    editor.result(2).await;
    let history = json!(editor.seen).to_string();
    assert!(history.contains("created from terminal"));
    assert!(!history.contains("SRC-GUIDANCE") && !history.contains("ROOT-GUIDANCE"));
    editor.prompt(3, &sid, "review the file", "review").await;
    editor.result(3).await;
    let mut model = Model::next(&listener).await;
    let body = model.body["messages"].to_string();
    assert_eq!(body.matches("UPDATED-ROOT").count(), 1);
    assert_eq!(body.matches("SRC-GUIDANCE").count(), 1);
    assert!(!body.contains("ROOT-GUIDANCE"));
    model.text("reviewed").await;
    model.finish().await;
    assert_eq!(editor.state(&sid, "idle").await["stopReason"], "end_turn");
    editor.eof().await;
}
