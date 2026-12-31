use super::{Editor, Model, cli, update};
use crate::fixture;
use serde_json::json;

#[tokio::test]
async fn sonnet_rechecks_preserved_thinking_only_after_rebuilding_the_prefix() {
    let (home, listener) = fixture().await;
    let dir = home.path();
    let mut command = cli(dir, &listener, "read-only");
    command.env("KNUTH_MODEL", "anthropic/claude-sonnet-5-6");
    let mut editor = Editor::launch(command).await;
    let sid = editor.create(2, dir).await;
    editor.prompt(3, &sid, "first", "one").await;
    editor.result(3).await;
    let mut model = Model::next(&listener).await;
    let beta = "thinking-binding-controls-2026-08-01";
    assert!(!model.betas.contains(beta));
    model
        .event(
            "content_block_start",
            json!({"index":0,"content_block":{"type":"thinking","thinking":""}}),
        )
        .await;
    model
        .event(
            "content_block_delta",
            json!({"index":0,"delta":{"type":"signature_delta","signature":"opaque"}}),
        )
        .await;
    model.event("content_block_stop", json!({"index":0})).await;
    model
        .event(
            "content_block_start",
            json!({"index":1,"content_block":{"type":"text","text":""}}),
        )
        .await;
    model
        .event(
            "content_block_delta",
            json!({"index":1,"delta":{"type":"text_delta","text":"answer"}}),
        )
        .await;
    model.event("content_block_stop", json!({"index":1})).await;
    model.stop("end_turn").await;
    editor.state(&sid, "idle").await;

    for (id, changed) in [(4, false), (6, true)] {
        if changed {
            editor.request(5, "session/resume", json!({
                "sessionId":sid,"cwd":dir,
                "systemPrompt":{"mode":"append","content":[{"type":"text","text":"New guidance."}]}
            })).await;
            editor.result(5).await;
        }
        editor.prompt(id, &sid, "next", &id.to_string()).await;
        editor.result(id).await;
        let mut model = Model::next(&listener).await;
        let prior = &model.body["messages"][1]["content"];
        assert_eq!(prior[0]["signature"], "opaque");
        assert_eq!(prior[1]["text"], "answer");
        assert_eq!(model.betas.contains(beta), changed);
        assert_eq!(
            model.body["thinking"]["block_binding"]["prefix_mismatch_behavior"].as_str(),
            changed.then_some("drop_block")
        );
        model.text("done").await;
        model.finish().await;
        assert_eq!(editor.state(&sid, "idle").await["stopReason"], "end_turn");
    }
    editor.eof().await;
}

#[tokio::test]
async fn acp_v2_unconfigured_editor_can_discover_but_cannot_execute() {
    let (home, listener) = fixture().await;
    let dir = home.path();
    let mut configured = Editor::start(dir, &listener, "ask").await;
    let sid = configured.create(2, dir).await;
    configured.close(3, &sid).await;
    configured.eof().await;
    std::fs::write(
        dir.join(".env"),
        "KNUTH_MODEL=anthropic/claude-haiku-4-5-20251001\nKNUTH_API_KEY=untrusted\n",
    )
    .unwrap();
    let mut command = cli(dir, &listener, "");
    command
        .env_remove("KNUTH_MODEL")
        .env_remove("KNUTH_API_KEY");
    let mut editor = Editor::launch(command).await;
    assert!(editor.seen[0]["result"]["capabilities"]["session"]["prompt"]["image"].is_null());
    editor.request(2, "session/list", json!({})).await;
    assert_eq!(editor.result(2).await["sessions"][0]["sessionId"], sid);
    editor.request(3, "session/new", json!({"cwd":dir})).await;
    assert_eq!(editor.response(3).await["error"]["code"], -32603);
    editor
        .request(4, "session/resume", json!({"sessionId":sid,"cwd":dir}))
        .await;
    assert_eq!(editor.response(4).await["error"]["code"], -32603);
    editor.request(5, "session/list", json!({})).await;
    assert_eq!(
        editor.result(5).await["sessions"].as_array().unwrap().len(),
        1
    );
    editor.eof().await;
}

#[tokio::test]
async fn acp_v2_input_metadata_is_private_to_the_editor_and_images_replay_across_models() {
    let (home, listener) = fixture().await;
    let dir = home.path();
    let mut editor = Editor::start(dir, &listener, "read-only").await;
    let caps = &editor.seen[0]["result"]["capabilities"]["session"]["prompt"];
    assert_eq!(caps["image"], json!({}));
    assert_eq!(caps["embeddedContext"], json!({}));
    let sid = editor.create(2, dir).await;
    let key = "opaque-submission-private";
    let data = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    let invalid = [
        json!({"type":"image","data":"!","mimeType":"image/png"}),
        json!({"type":"image","data":"AAAA","mimeType":"text/plain"}),
        json!({"type":"resource","resource":{"uri":"file:///invalid","blob":"!!"}}),
        json!({"type":"image","data":"bm90IGEgcG5n","mimeType":"image/png"}),
        json!({"type":"image","data":"PHN2Zy8+","mimeType":"image/svg+xml"}),
        json!({"type":"image","data":&data[..48],"mimeType":"image/png"}),
        // Complete PNG with a bad IDAT checksum.
        json!({"type":"image","data":"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aL8sAAAAASUVORK5CYII=","mimeType":"image/png"}),
        json!({"type":"image","data":data,"mimeType":"image/jpeg"}),
        json!({"type":"text","text":""}),
        json!({"type":"text","text":" \t\n"}),
    ];
    for (i, block) in invalid.into_iter().enumerate() {
        let id = i as u32 + 10;
        editor
            .request(
                id,
                "session/prompt",
                json!({"sessionId":sid,"prompt":[block],"idempotencyKey":key}),
            )
            .await;
        assert_eq!(editor.response(id).await["error"]["code"], -32602);
    }
    let secret = dir.join("private.txt");
    std::fs::write(&secret, "contents-should-not-be-fetched").unwrap();
    let uri = format!("file://{}", secret.display());
    let blocks = json!([
        {"type":"text","text":""},
        {"type":"image","data":data,"mimeType":"image/png"},
        {"type":"text","text":"Look at this","_meta":{"test.example/annotation":"editor-only"}},
        {"type":"resource_link","uri":uri,"name":"private"},
        {"type":"resource","resource":{"uri":"file:///utf8","blob":"dXRmOC1jb250ZW50"}},
        {"type":"resource","resource":{"uri":"file:///binary","blob":"/w=="}}
    ]);
    let request = json!({"sessionId":sid,"prompt":blocks,"idempotencyKey":key});
    editor.request(6, "session/prompt", request.clone()).await;
    let original = editor.result(6).await;
    let mut model = Model::next(&listener).await;
    let content = &model.body["messages"][0]["content"];
    assert_eq!(content[0]["source"]["data"], data);
    assert_eq!(content[0]["source"]["media_type"], "image/png");
    let forwarded = content.to_string();
    assert!(forwarded.contains("utf8-content") && forwarded.contains("/w=="));
    assert!(forwarded.contains(&uri));
    assert!(!forwarded.contains("contents-should-not-be-fetched"));
    assert!(!forwarded.contains("editor-only") && !forwarded.contains(key));
    model.text("Received.").await;
    model.finish().await;
    editor.state(&sid, "idle").await;
    editor.close(7, &sid).await;
    editor.eof().await;

    let mut command = cli(dir, &listener, "read-only");
    command.env("KNUTH_MODEL", "openai/gpt-4");
    let mut editor = Editor::launch(command).await;
    assert!(editor.seen[0]["result"]["capabilities"]["session"]["prompt"]["image"].is_null());
    editor
        .request(
            2,
            "session/resume",
            json!({"sessionId":sid,"cwd":dir,"replayFrom":{"type":"start"}}),
        )
        .await;
    editor.result(2).await;
    let user = editor
        .seen
        .iter()
        .map(update)
        .find(|u| u["sessionUpdate"] == "user_message")
        .unwrap();
    assert_eq!(user["content"], blocks);
    assert!(!json!(editor.seen).to_string().contains(key));
    editor.request(3, "session/prompt", request).await;
    assert_eq!(editor.result(3).await, original);
    editor
        .request(
            4,
            "session/prompt",
            json!({"sessionId":sid,"prompt":blocks,"idempotencyKey":"new"}),
        )
        .await;
    assert_eq!(editor.response(4).await["error"]["code"], -32602);
    editor.eof().await;
}
