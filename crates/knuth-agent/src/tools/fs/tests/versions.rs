use super::*;

async fn read_version(path: &Path) -> String {
    let read = ReadFileTool {}
        .execute(
            input(json!({"path":path,"limit":1})),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(!read.content.contains("   2:"));
    read.content
        .lines()
        .nth(1)
        .unwrap()
        .strip_prefix("Version: ")
        .unwrap()
        .into()
}

#[tokio::test]
async fn mistyped_versions_do_not_imply_that_the_file_changed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("checklist");
    let initial = "forms=waiting\nextra=waiting\n";
    fs::write(&path, initial).await.unwrap();
    let mut copied = read_version(&path).await;
    let last = copied.pop().unwrap();
    copied.push(if last == '0' { '1' } else { '0' });
    let cancel = CancellationToken::new();
    let edit = input(json!({
        "path": path, "expected_version": copied,
        "edits": [{"old_string": "forms=waiting", "new_string": "forms=passed"}]
    }));
    let overwrite = input(json!({
        "path": path, "expected_version": copied, "overwrite": true, "content": "passed"
    }));
    for result in [
        EditFileTool::apply(Path::new("."), &edit, &cancel, None),
        WriteFileTool::apply(Path::new("."), &overwrite, &cancel, None),
    ] {
        let message = result.unwrap_err().to_string();
        assert!(!message.contains("content changed"), "{message}");
        assert!(message.contains("expected_version") && message.contains("read_file"));
        assert_eq!(fs::read_to_string(&path).await.unwrap(), initial);
    }
}

#[tokio::test]
async fn stale_or_missing_versions_never_change_even_unique_matches() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings");
    let initial = "[dev]\ntimeout=30\n";
    fs::write(&path, initial).await.unwrap();
    let version = read_version(&path).await;
    let mtime = path.metadata().unwrap().modified().unwrap();
    let cancel = CancellationToken::new();
    let mut args = input(json!({"path":path,"edits":[{"old_string":"30","new_string":"60"}]}));
    for invalid in [None, Some("invalid"), Some("sha256:abc")] {
        if let Some(value) = invalid {
            args.insert("expected_version".into(), value.into());
        }
        assert!(
            EditFileTool::apply(Path::new("."), &args, &cancel, None)
                .unwrap_err()
                .to_string()
                .contains("read_file")
        );
        assert_eq!(fs::read_to_string(&path).await.unwrap(), initial);
    }
    args.insert("expected_version".into(), version.into());
    for (current, all) in [
        ("[prod]\ntimeout=30\n", false),
        ("[dev]\ntimeout=30\n[prod]\ntimeout=30\n", true),
        ("[dev]\ntimeout=30\n# only a comment\n", false),
        ("[dev]\r\ntimeout=30\r\n", false),
    ] {
        fs::write(&path, current).await.unwrap();
        std::fs::File::open(&path)
            .unwrap()
            .set_modified(mtime)
            .unwrap();
        assert_eq!(path.metadata().unwrap().modified().unwrap(), mtime);
        args["edits"][0]["replace_all"] = all.into();
        assert!(
            EditFileTool::apply(Path::new("."), &args, &cancel, None)
                .unwrap_err()
                .to_string()
                .contains("expected_version does not match the current file")
        );
        assert_eq!(fs::read_to_string(&path).await.unwrap(), current);
    }
}

#[tokio::test]
async fn edits_validate_all_ranges_on_the_original_before_writing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings");
    let old = "\u{feff}中文 aaa\r\n30 30\r\n";
    fs::write(&path, old).await.unwrap();
    let version = read_version(&path).await;
    let edit = |edits| {
        EditFileTool::apply(
            Path::new("."),
            &input(json!({"path":path,"expected_version":version,"edits":edits})),
            &CancellationToken::new(),
            None,
        )
    };
    let first = json!({"old_string":"中文","new_string":"30"});
    for edits in [
        json!([]),
        json!([first,{"old_string":"missing","new_string":"!"}]),
        json!([first,{"old_string":"文 a","new_string":"!"}]),
        json!([first,{"old_string":"aa","new_string":"!","replace_all":true}]),
        json!([first,{"old_string":"30","new_string":"!"}]),
        json!([first,{"old_string":"中文","new_string":"!"}]),
        json!([first,{"old_string":"aaa","new_string":"aaa"}]),
    ] {
        assert!(edit(edits).is_err());
        assert_eq!(fs::read_to_string(&path).await.unwrap(), old);
    }
    let result = edit(json!([
        {"old_string":"30","new_string":"60","replace_all":true},
        first,
        {"old_string":" aaa","new_string":""}
    ]))
    .unwrap();
    assert_eq!(result.content.matches("--- ").count(), 1);
    assert!(result.content.contains("-中文 aaa") && result.content.contains("+60 60"));
    let new = "\u{feff}30\r\n60 60\r\n";
    assert_eq!(fs::read_to_string(&path).await.unwrap(), new);
    assert!(result.content.contains(&file_version(new.as_bytes())));
}

#[tokio::test]
async fn create_race_and_explicit_overwrite_require_distinct_intent() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings");
    // Independent locks: create_new must arbitrate the race.
    let write = WriteFileTool {};
    let create = |content| {
        write.execute(
            input(json!({"path":path,"content":content})),
            CancellationToken::new(),
        )
    };
    let (a, b) = tokio::join!(create("A\nmore"), create("B\nmore"));
    assert_ne!(a.is_ok(), b.is_ok());
    let original = if a.is_ok() { "A\nmore" } else { "B\nmore" };
    let version = read_version(&path).await;
    assert!(a.or(b).unwrap().content.contains(&version));
    let save = |args| {
        WriteFileTool::apply(
            Path::new("."),
            &input(args),
            &CancellationToken::new(),
            None,
        )
    };
    for args in [
        json!({"path":path,"content":""}),
        json!({"path":path,"content":"","expected_version":version}),
        json!({"path":path,"content":"","overwrite":true}),
        json!({"path":path,"content":"","overwrite":true,"expected_version":file_version(b"")}),
    ] {
        assert!(save(args).is_err());
        assert_eq!(fs::read_to_string(&path).await.unwrap(), original);
    }
    // The version from one line is sufficient, even when other lines were unseen.
    let args = json!({"path":path,"overwrite":true,"expected_version":version,"content":""});
    assert!(
        save(args.clone())
            .unwrap()
            .content
            .contains(&file_version(b""))
    );
    assert_eq!(fs::read(&path).await.unwrap(), b"");
    fs::remove_file(&path).await.unwrap();
    assert!(
        save(args)
            .unwrap_err()
            .to_string()
            .contains("no longer exists")
    );
    assert!(!path.exists());
}
