use super::*;
use tempfile::tempdir;

fn run(kind: Kind, args: Value) -> Value {
    let result = search(
        Path::new("."),
        kind,
        args.as_object().unwrap(),
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(result.outcome, ToolOutcome::ExecSuccess);
    assert!(result.content.len() <= PAGE_BYTES);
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
    assert_eq!(
        workspace_paths(root).collect::<Vec<_>>(),
        [
            "empty",
            "src",
            "src/a.rs",
            "src/子目录",
            "src/子目录/中文.rs",
            "tests",
            "tests/a.rs"
        ]
        .map(PathBuf::from)
    );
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
    assert!(workspace_paths(&root).next().is_none());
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
                Path::new("."),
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
            &grep_options(json!({"pattern":"foo"}).as_object().unwrap()).unwrap(),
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
        ("grep", json!({"pattern":"x","files_only":true,"context":1})),
        ("grep", json!({"pattern":"x","context":4})),
        ("grep", json!({"pattern":"x","context":-1})),
        ("grep", json!({"pattern":"x","ignore_case":"true"})),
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

#[test]
fn grep_context_is_bounded_and_pages_by_match() {
    let tmp = tempdir().unwrap();
    let path = tmp.path().join("登录.rs");
    fs::write(
        &path,
        format!("LOGIN()\r\n{}\r\nlogin()\r\nend", "例".repeat(140)),
    )
    .unwrap();
    let first = run(
        Kind::Grep,
        json!({"path":path,"pattern":"login()","ignore_case":true,"context":2,"limit":1}),
    );
    let hit = &first["results"][0];
    assert_eq!(hit["line"], 1);
    assert_eq!(hit["before"], json!([]));
    assert_eq!(hit["after"][1], "login()");
    assert!(hit["after"][0].as_str().unwrap().ends_with('…'));
    assert_eq!(first["next_offset"], 2);
    let second = run(
        Kind::Grep,
        json!({"path":path,"pattern":"^login","ignore_case":true,"regex":true,"context":2,"offset":2}),
    );
    let hit = &second["results"][0];
    assert_eq!(hit["line"], 3);
    assert_eq!(hit["before"][0], "LOGIN()");
    assert_eq!(hit["after"], json!(["end"]));
    assert!(second["next_offset"].is_null());
    let ordinary = run(Kind::Grep, json!({"path":path,"pattern":"login()"}));
    assert_eq!(
        ordinary["results"],
        json!([{"path":path,"line":3,"snippet":"login()"}])
    );
}

#[test]
fn grep_files_only_returns_each_path_once_across_pages() {
    let tmp = tempdir().unwrap();
    for file in ["a.rs", "b.rs", "other.c"] {
        fs::write(tmp.path().join(file), "hit\nhit\nhit").unwrap();
    }
    let mut args =
        json!({"path":tmp.path(),"pattern":"hit","glob":"*.rs","files_only":true,"limit":1});
    for name in ["a.rs", "b.rs"] {
        let page = run(Kind::Grep, args.clone());
        assert_eq!(page["results"], json!([{"path":tmp.path().join(name)}]));
        args["offset"] = page["next_offset"].clone();
    }
    assert!(args["offset"].is_null());
}

#[test]
fn exploration_paginates_around_a_single_oversized_path_without_skipping_it() {
    let long = "文".repeat(2000);
    for offset in 1..=3 {
        let mut page = Page::new(json!({"offset":offset}).as_object().unwrap()).unwrap();
        let paths = ["first", &long, "last"];
        for path in paths {
            if !page.push(json!({"path":path})) {
                break;
            }
        }
        let result: Value = serde_json::from_str(&page.finish().content).unwrap();
        assert_eq!(result["results"], json!([{"path":paths[offset-1]}]));
        assert_eq!(
            result["next_offset"],
            json!((offset < 3).then_some(offset + 1))
        );
        assert_eq!(result["skipped"], 0);
        assert!(result["incomplete"].is_null());
    }
}
