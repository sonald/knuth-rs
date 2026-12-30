use super::*;
use tempfile::tempdir;

fn run(kind: Kind, args: Value) -> Value {
    let result = search(kind, args.as_object().unwrap(), &CancellationToken::new()).unwrap();
    assert_eq!(result.outcome, ToolOutcome::ExecSuccess);
    assert!(result.content.len() <= MAX_OUTPUT);
    serde_json::from_str(&result.content).unwrap()
}

#[test]
fn exploration_listing_is_sorted_and_shallow_but_search_respects_ignores() {
    let tmp = tempdir().unwrap();
    let root = tmp.path();
    for name in [
        "src/子目录",
        "tests",
        "target",
        "node_modules",
        ".hidden",
        "empty",
    ] {
        fs::create_dir_all(root.join(name)).unwrap();
    }
    for name in [
        "src/子目录/中文.rs",
        "src/a.rs",
        "tests/a.rs",
        "excluded.rs",
        "ignored.rs",
        "target/generated.rs",
        "node_modules/lib.rs",
        ".hidden/private.rs",
        "src/skip.rs",
    ] {
        fs::write(root.join(name), "needle").unwrap();
    }
    fs::write(root.join(".gitignore"), "excluded.rs\n").unwrap();
    fs::write(root.join(".ignore"), "ignored.rs\n").unwrap();
    fs::write(root.join("src/.gitignore"), "skip.rs\n").unwrap();
    let src = root.join("src");
    let dirs = run(Kind::List, json!({"path":src}));
    assert_eq!(
        dirs["results"],
        json!([
            {"type":"file","path":src.join(".gitignore")},
            {"type":"file","path":src.join("a.rs")},
            {"type":"file","path":src.join("skip.rs")},
            {"type":"dir","path":src.join("子目录")}
        ])
    );
    let hits = run(Kind::Glob, json!({"path":root,"pattern":"*.rs"}));
    assert_eq!(
        hits["results"],
        json!([
            {"path":src.join("a.rs")},{"path":src.join("子目录/中文.rs")},{"path":root.join("tests/a.rs")}
        ])
    );
    let hits = run(Kind::Glob, json!({"path":root,"pattern":"src/*.rs"}));
    assert_eq!(hits["results"], json!([{"path":src.join("a.rs")}]));
    let hits = run(
        Kind::Grep,
        json!({"path":root,"pattern":"needle","glob":"src/**/*.rs"}),
    );
    assert_eq!(hits["results"].as_array().unwrap().len(), 2);
    for page in [
        run(Kind::List, json!({"path":root.join("empty")})),
        run(Kind::Glob, json!({"path":root,"pattern":"*.md"})),
        run(Kind::Grep, json!({"path":root,"pattern":"absent"})),
    ] {
        assert_eq!(page["results"], json!([]));
        assert!(page["incomplete"].is_null() && page["next_offset"].is_null());
    }
}

#[cfg(unix)]
#[test]
fn exploration_reports_links_without_following_them() {
    use std::os::unix::fs::symlink;
    let tmp = tempdir().unwrap();
    let root = tmp.path().join("root");
    fs::create_dir(&root).unwrap();
    let file = tmp.path().join("outside");
    fs::write(&file, "needle").unwrap();
    symlink(&file, root.join("link")).unwrap();
    symlink(tmp.path(), root.join("loop")).unwrap();
    symlink("missing", root.join("broken")).unwrap();
    let page = run(Kind::List, json!({"path":root}));
    let rows = page["results"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|r| r["type"] == "symlink"));
    for (kind, pattern) in [(Kind::Glob, "*"), (Kind::Grep, "needle")] {
        assert_eq!(
            run(kind, json!({"path":root,"pattern":pattern}))["results"],
            json!([])
        );
    }
    for name in ["link", "loop", "loop/"] {
        let args = json!({"path":root.join(name),"pattern":"needle"});
        assert!(
            search(
                Kind::Grep,
                args.as_object().unwrap(),
                &CancellationToken::new()
            )
            .is_err(),
            "{name}"
        );
    }
}

#[test]
fn exploration_paginates_without_losing_matches_or_splitting_unicode() {
    let tmp = tempdir().unwrap();
    let path = tmp.path().join("多字节");
    fs::write(
        &path,
        format!("{}a.b{}\r\n", "树".repeat(130), "叶".repeat(130)).repeat(103),
    )
    .unwrap();
    let mut offset = 1;
    loop {
        let page = run(
            Kind::Grep,
            json!({"path":path,"pattern":"a.b","offset":offset}),
        );
        let rows = page["results"].as_array().unwrap();
        assert!(!rows.is_empty() && rows.len() < MAX_RESULTS);
        for row in rows {
            let snippet = row["snippet"].as_str().unwrap();
            assert!(snippet.contains("a.b") && snippet.len() <= 246);
            assert_eq!(row["line"], offset);
            offset += 1;
        }
        if page["next_offset"].is_null() {
            break;
        }
        assert_eq!(page["next_offset"], offset);
    }
    assert_eq!(offset, 104);
    fs::write(&path, "axb\na.b\na.b\n").unwrap();
    let hits = run(Kind::Grep, json!({"path":path,"pattern":"a.b","limit":1}));
    assert_eq!(hits["results"][0]["line"], 2);
    assert_eq!(hits["next_offset"], 2);
    let hits = run(
        Kind::Grep,
        json!({"path":path,"pattern":"^a.b","regex":true,"limit":3}),
    );
    assert_eq!(hits["results"].as_array().unwrap().len(), 3);
    assert!(hits["next_offset"].is_null());
}

#[test]
fn exploration_distinguishes_skipped_files_and_exhaustion_from_no_match() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    fs::write(dir.join("nul"), b"foo\0bar").unwrap();
    fs::write(dir.join("invalid"), [0xff]).unwrap();
    fs::write(dir.join("big"), vec![b'x'; MAX_FILE + 1]).unwrap();
    let hits = run(Kind::Grep, json!({"path":dir,"pattern":"foo"}));
    assert_eq!(hits["skipped"], 3);
    assert!(hits["incomplete"].is_string() && hits["results"] == json!([]));
    let mut page = Page::new(&ToolInput::new()).unwrap();
    assert!(
        !grep_file(
            dir.join("nul").to_str().unwrap(),
            &Regex::new("foo").unwrap(),
            &mut page,
            &mut 2,
            &CancellationToken::new()
        )
        .unwrap()
    );
    assert!(page.incomplete.unwrap().contains("budget"));
}

#[tokio::test]
async fn exploration_rejects_bad_queries_and_honors_cancellation() {
    let mut reg = AgentToolRegistry::new();
    reg.load_default();
    for (name, args) in [
        ("glob", json!({"pattern":"["})),
        ("grep", json!({"pattern":"(","regex":true})),
        ("grep", json!({"pattern":"x","glob":""})),
        ("list_dir", json!({"offset":0})),
        ("list_dir", json!({"limit":MAX_RESULTS+1})),
    ] {
        let tool = reg.get(name).unwrap();
        let args = args.as_object().unwrap().clone();
        assert!(matches!(
            tool.execute(args.clone(), CancellationToken::new()).await,
            Err(ToolError::ArgumentError(_))
        ));
        let token = CancellationToken::new();
        token.cancel();
        assert_eq!(
            tool.execute(args, token).await.unwrap().outcome,
            ToolOutcome::Cancelled
        );
    }
}

#[test]
fn exploration_continues_directory_pages_in_stable_order() {
    let tmp = tempdir().unwrap();
    for i in (0..120).rev() {
        fs::write(tmp.path().join(format!("{i:03}.rs")), "").unwrap();
    }
    for (kind, mut args) in [
        (Kind::List, json!({"path":tmp.path()})),
        (Kind::Glob, json!({"path":tmp.path(),"pattern":"*.rs"})),
    ] {
        let mut count = 0;
        loop {
            let page = run(kind, args.clone());
            let rows = page["results"].as_array().unwrap();
            assert!(!rows.is_empty() && rows.len() <= MAX_RESULTS);
            for row in rows {
                assert_eq!(
                    row["path"],
                    json!(tmp.path().join(format!("{count:03}.rs")))
                );
                count += 1;
            }
            if page["next_offset"].is_null() {
                break;
            }
            assert_eq!(page["next_offset"], count + 1);
            args["offset"] = page["next_offset"].clone();
        }
        assert_eq!(count, 120);
    }
}

#[tokio::test]
async fn exploration_cancels_an_in_flight_scan_without_partial_success() {
    let tmp = tempdir().unwrap();
    fs::write(tmp.path().join("lines"), "x\n".repeat(MAX_FILE / 2)).unwrap();
    let mut registry = AgentToolRegistry::new();
    let grep = registry.load_default().get("grep").unwrap();
    let input = json!({"path":tmp.path(),"pattern":"absent"});
    let token = CancellationToken::new();
    let scan = grep.execute(input.as_object().unwrap().clone(), token.clone());
    tokio::pin!(scan);
    assert!(futures::poll!(&mut scan).is_pending());
    token.cancel();
    assert_eq!(scan.await.unwrap().outcome, ToolOutcome::Cancelled);
}
