use super::*;
use knuth_core::ToolOutcome::{Cancelled, ExecSuccess};
use std::io::Write;
use std::time::Duration;
use tokio::sync::oneshot;

#[tokio::test]
async fn edits_and_writes_observe_the_previous_lock_holder() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("settings");
    let lock = Arc::new(Mutex::new(()));
    let edit = EditFileTool::with_lock(lock.clone());
    let write = WriteFileTool::with_lock(lock.clone());
    let change = |old: &str, new: &str| -> (&dyn AgentTool, ToolInput) {
        (
            &edit,
            input(
                json!({"path":file,"expected_version":file_version(b"30"),"edits":[{"old_string":old,"new_string":new}]}),
            ),
        )
    };
    let replace = || {
        (
            &write as &dyn AgentTool,
            input(
                json!({"path":file, "content":"60","overwrite":true,"expected_version":file_version(b"30")}),
            ),
        )
    };
    for (first, second, first_fails, expected) in [
        (change("3", "6"), change("0", "1"), false, "60"),
        (change("0", "1"), change("3", "6"), false, "31"),
        (change("30", "60"), change("30", "90"), false, "60"),
        (change("30", "90"), change("30", "60"), false, "90"),
        (change("30", "60"), change("60", "90"), false, "60"),
        (change("60", "90"), change("30", "60"), true, "60"),
        (change("3", "6"), replace(), false, "60"),
        (replace(), change("60", "90"), false, "60"),
        (change("60", "90"), replace(), true, "60"),
    ] {
        std::fs::write(&file, "30").unwrap();
        // Queue both waiters in a controlled order, independent of model order.
        let held = lock.lock().await;
        let mut a = first.0.execute(first.1, CancellationToken::new());
        let mut b = second.0.execute(second.1.clone(), CancellationToken::new());
        assert!(futures::poll!(&mut a).is_pending());
        assert!(futures::poll!(&mut b).is_pending());
        drop(held);
        let (a, b) = tokio::join!(a, b);
        let (winner, second_stale) = if first_fails {
            assert!(a.unwrap_err().to_string().contains("not found"));
            (b.unwrap(), false)
        } else {
            assert!(b.unwrap_err().to_string().contains("version conflict"));
            (a.unwrap(), true)
        };
        assert_eq!(winner.outcome, ExecSuccess);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), expected);
        if second_stale
            && matches!(
                second
                    .1
                    .get("edits")
                    .and_then(|v| v[0]["old_string"].as_str()),
                Some("0" | "3")
            )
        {
            let read = ReadFileTool {}
                .execute(input(json!({"path":file})), CancellationToken::new())
                .await
                .unwrap();
            let mut retry = second.1;
            retry["expected_version"] = read
                .content
                .lines()
                .nth(1)
                .unwrap()
                .strip_prefix("Version: ")
                .unwrap()
                .into();
            assert_eq!(
                edit.execute(retry, CancellationToken::new())
                    .await
                    .unwrap()
                    .outcome,
                ExecSuccess
            );
            assert_eq!(std::fs::read_to_string(&file).unwrap(), "61");
        }
    }
}

#[tokio::test]
async fn cancelled_waiter_and_cancelled_holder_do_not_write() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("settings");
    std::fs::write(&file, "30").unwrap();
    let lock = Arc::new(Mutex::new(()));
    let write = WriteFileTool::with_lock(lock.clone());
    let args = input(
        json!({"path":file, "content":"60","overwrite":true,"expected_version":file_version(b"30")}),
    );
    let held = lock.lock().await;
    let cancel = CancellationToken::new();
    let mut waiter = write.execute(args.clone(), cancel.clone());
    assert!(futures::poll!(&mut waiter).is_pending());
    cancel.cancel();
    assert_eq!(waiter.await.unwrap().outcome, Cancelled);
    drop(held);

    // Cancel after the worker's entry check, before the tool's write check.
    for edit in [false, true] {
        let cancel = CancellationToken::new();
        let args = if edit {
            input(
                json!({"path":file,"expected_version":file_version(b"30"),"edits":[{"old_string":"30","new_string":"90"}]}),
            )
        } else {
            args.clone()
        };
        let (entered, ready) = oneshot::channel();
        let result = tokio::spawn(run_mutation(lock.clone(), cancel.clone(), move |token| {
            entered.send(()).unwrap();
            futures::executor::block_on(token.cancelled());
            if edit {
                EditFileTool::apply(Path::new("."), &args, token)
            } else {
                WriteFileTool::apply(Path::new("."), &args, token)
            }
        }));
        ready.await.unwrap();
        cancel.cancel();
        assert_eq!(result.await.unwrap().unwrap().outcome, Cancelled);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "30");
    }

    let bad = input(json!({"path":dir.path(), "content":"fail"}));
    assert!(write.execute(bad, CancellationToken::new()).await.is_err());
    assert_eq!(
        write
            .execute(args, CancellationToken::new())
            .await
            .unwrap()
            .outcome,
        ExecSuccess
    );
    assert_eq!(std::fs::read_to_string(file).unwrap(), "60");
}

#[tokio::test]
async fn dropping_waiter_during_write_keeps_lock_until_io_finishes() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("settings");
    let path = file.clone();
    let lock = Arc::new(Mutex::new(()));
    let edit = EditFileTool::with_lock(lock.clone());
    let (started, partial) = oneshot::channel();
    let (finish, resume) = std::sync::mpsc::channel();
    let cancel = CancellationToken::new();
    let writer = tokio::spawn(run_mutation(lock.clone(), cancel.clone(), move |_| {
        let mut out = std::fs::File::create(path).unwrap();
        out.write_all(b"3").unwrap();
        started.send(()).unwrap();
        resume.recv_timeout(Duration::from_secs(5)).unwrap();
        out.write_all(b"0").unwrap();
        Ok(ToolResult {
            outcome: ExecSuccess,
            content: String::new(),
        })
    }));
    partial.await.unwrap();
    cancel.cancel();
    writer.abort();
    assert!(writer.await.unwrap_err().is_cancelled());
    assert!(lock.try_lock().is_err());
    let mut next = edit.execute(
        input(json!({"path":file,"expected_version":file_version(b"30"),"edits":[{"old_string":"30","new_string":"60"}]})),
        CancellationToken::new(),
    );
    assert!(futures::poll!(&mut next).is_pending());
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "3");
    finish.send(()).unwrap();
    assert_eq!(next.await.unwrap().outcome, ExecSuccess);
    assert_eq!(std::fs::read_to_string(file).unwrap(), "60");
}
