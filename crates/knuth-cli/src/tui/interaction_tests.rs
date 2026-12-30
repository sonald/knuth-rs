use super::*;
use knuth_core::{ToolOutcome, ids::StepId};

fn app() -> App {
    let mut app = tests::queued_app(&[]);
    app.cwd = "/非常长的测试路径".repeat(12);
    app.style = OutputStyle::Concise;
    app
}

fn start(a: &mut App) {
    a.on_agent_event(&tests::durable(AgentEvent::AgentTurnStarted {
        submission: None,
        turn_id: TurnId::new(),
        trigger_message_ids: vec![],
        content: serde_json::from_value(serde_json::json!("go")).unwrap(),
    }));
}

fn plain(lines: &[Line]) -> String {
    lines
        .iter()
        .map(|line| {
            line.iter()
                .map(|span| span.content().as_str())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn key(app: &mut App, code: KeyCode) -> Action {
    app.on_key(KeyEvent::new(code, KeyModifiers::NONE))
}

fn type_text(app: &mut App, text: &str) {
    for c in text.chars() {
        assert!(matches!(key(app, KeyCode::Char(c)), Action::None));
    }
}

#[test]
fn slash_filters_wraps_and_completes_commands() {
    let mut a = app();
    type_text(&mut a, "/st");
    assert_eq!(a.menu.items.len(), 2);
    key(&mut a, KeyCode::Up);
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.composer.text(), "/style");
    assert_eq!(a.style, OutputStyle::Concise);
    assert!(matches!(key(&mut a, KeyCode::Enter), Action::Submit(s) if s == "/style"));
    type_text(&mut a, "/");
    key(&mut a, KeyCode::Down);
    assert!(matches!(key(&mut a, KeyCode::Enter), Action::Submit(s) if s == "/status"));
    assert!(a.composer.is_empty());
    a.on_key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL));
    assert_eq!(a.style, OutputStyle::Default);
}

#[test]
fn menu_and_help_dismiss_before_interrupting_a_turn() {
    let mut a = app();
    start(&mut a);
    type_text(&mut a, "?");
    assert!(plain(&a.region(80, 24).0).contains("Shift+Enter"));
    assert!(matches!(key(&mut a, KeyCode::Esc), Action::None));
    type_text(&mut a, "/");
    assert!(matches!(key(&mut a, KeyCode::Esc), Action::None));
    assert!(!a.menu.active());
    assert!(matches!(key(&mut a, KeyCode::Esc), Action::Cancel));
    type_text(&mut a, "src/main.rs");
    assert!(matches!(key(&mut a, KeyCode::Enter), Action::Submit(text) if text == "/src/main.rs"));
}

#[test]
fn queue_recall_preserves_order_and_history_search_takes_priority() {
    let mut a = app();
    start(&mut a);
    let ids = [MessageId::new(), MessageId::new()];
    a.queued = tests::queued_app(&ids).queued;
    a.queued[1].text = "second".into();
    a.recall(false);
    assert!(a.composer.is_empty());
    assert_eq!(a.queued.len(), 2);
    a.recall(true);
    assert_eq!(a.queued[0].id, ids[0]);
    a.on_agent_event(&tests::durable(AgentEvent::PendingInputWithdrawn {
        message_id: ids[1],
    }));
    assert_eq!(a.queued.len(), 1);
    assert_eq!(a.composer.text(), "second");
    a.composer.history.push("/status".into());
    a.on_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL));
    type_text(&mut a, "/s");
    assert!(!a.menu.active());
    key(&mut a, KeyCode::Esc);
    assert_eq!(a.composer.text(), "second");
}

#[tokio::test]
async fn path_completion_inserts_only_a_relative_path_and_is_undoable() {
    let mut a = app();
    type_text(&mut a, "请检查 @src/tui/mar");
    assert!(a.paths.is_some());
    paths::Menu::resolve(&mut a.paths).await;
    assert!(matches!(key(&mut a, KeyCode::Enter), Action::None));
    assert_eq!(a.composer.text(), "请检查 src/tui/markdown.rs");
    a.composer.undo();
    assert_eq!(a.composer.text(), "请检查 @src/tui/mar");
}

#[test]
fn banner_and_live_region_fit_tiny_and_wide_terminals() {
    let mut a = app();
    start(&mut a);
    a.queued = tests::queued_app(&[MessageId::new(); 25]).queued;
    a.screen.push(&"好多文字".repeat(50), Color::Reset);
    for prompt in [
        "/".to_owned(),
        "?".to_owned(),
        "中文测试\n".repeat(40),
        "hello".into(),
    ] {
        a.composer.set_text(&prompt);
        a.menu.update(&a.composer);
        for width in [1, 4, 16, 44, 46, 72, 73, 80, 114] {
            let banner = a.banner(width, 24);
            if width >= 46 {
                for line in &banner[..5] {
                    assert_eq!(
                        str_width(&plain(std::slice::from_ref(line))),
                        (width - 1).min(96)
                    );
                }
            }
            for height in [1, 2, 5, 6, 9, 12, 24, 60] {
                let (lines, (row, col)) = a.region(width, height);
                assert!(lines.len() <= height && row < lines.len() && col < width);
                assert!(
                    plain(&lines)
                        .lines()
                        .all(|l| str_width(l) <= (width - 1).max(1))
                );
            }
        }
    }
}

#[test]
fn streamed_markdown_preserves_code_and_does_not_advance_on_preview() {
    let mut s = Screen {
        answer: Some(markdown::Answer::default()),
        ..Screen::new()
    };
    s.push("## Hello\n- **bold** and `code`\n```rust", Color::Reset);
    let preview = s.preview(60, 3);
    assert_eq!(plain(&preview), "  ╭─ rust");
    assert_eq!(s.preview(60, 3), preview);
    s.block("notice\x1b[31m", MUTED);
    s.push("\n**literal**\n```\n尾声", Color::Reset);
    s.end_answer();
    let result = plain(&s.committed);
    assert!(result.contains("● Hello\n  • bold and code"));
    assert!(result.contains("notice\n  ╭─ rust\n  │ **literal**\n  ╰─\n  尾声"));
    assert!(!result.contains('\x1b'));
}

#[test]
fn committed_results_match_invocations_and_last_preserves_full_output() {
    let mut a = app();
    start(&mut a);
    let ids = [ToolInvocationId::new(), ToolInvocationId::new()];
    for (id, path) in ids.into_iter().zip(["one", "two"]) {
        a.on_agent_event(&tests::durable(AgentEvent::ToolExecutionRequested {
            invocation_id: id,
            step_id: StepId::new(),
            tool_call_id: "same".into(),
            tool_name: "read_file".into(),
            arguments: serde_json::json!({"path":path})
                .as_object()
                .unwrap()
                .clone(),
        }));
    }
    a.on_agent_event(&tests::durable(AgentEvent::ToolResultReceived {
        invocation_id: ids[1],
        tool_call_id: "same".into(),
        tool_name: "read_file".into(),
        outcome: ToolOutcome::ExecSuccess,
        content: "File(two) - Lines 1-1 of 1 total:\ncontents".into(),
    }));
    let transcript = plain(&a.screen.committed);
    assert!(transcript.contains("read_file(two)") && !transcript.contains("contents"));
    assert!(a.last_tool.unwrap().contains("contents"));
    assert_eq!(a.turn.unwrap().tools.len(), 1);
}
