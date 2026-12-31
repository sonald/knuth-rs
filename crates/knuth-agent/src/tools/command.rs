use super::output::Pipe;
use crate::{ToolError, ToolResult};
use knuth_core::ToolOutcome;
#[cfg(unix)]
use rustix::process::{Pid, Signal, kill_process_group};
use std::{io, process::Stdio, time::Duration};
use tokio::{
    io::AsyncReadExt,
    process::{Child, Command},
    time::{self, Instant},
};
use tokio_util::sync::CancellationToken;

struct Process(Child);

impl Process {
    #[cfg(unix)]
    fn pid(&self) -> Option<Pid> {
        Pid::from_raw(self.0.id()? as i32)
    }

    #[cfg(unix)]
    fn signal(&self, signal: Signal) {
        if let Some(pid) = self.pid() {
            let _ = kill_process_group(pid, signal);
        }
    }

    // A descendant may keep a pipe open. Observe exit without reaping the
    // leader so cancellation can still safely signal its group during drain.
    fn exited(&mut self) -> io::Result<bool> {
        #[cfg(all(
            unix,
            not(any(
                target_os = "openbsd",
                target_os = "redox",
                target_os = "cygwin",
                target_os = "horizon"
            ))
        ))]
        if let Some(pid) = self.pid() {
            use rustix::process::{WaitId, WaitIdOptions as W, waitid};
            return match waitid(WaitId::Pid(pid), W::EXITED | W::NOWAIT | W::NOHANG) {
                Ok(status) => Ok(status.is_some()),
                Err(rustix::io::Errno::INTR) => Ok(false),
                Err(e) => Err(e.into()),
            };
        }
        Ok(self.0.try_wait()?.is_some())
    }

    async fn stop(&mut self) -> io::Result<()> {
        if self.0.id().is_none() {
            return Ok(());
        }
        #[cfg(unix)]
        {
            self.signal(Signal::TERM);
            // Keep the leader unreaped until the last group signal. It pins the PGID
            // even if the shell exits while a descendant ignores SIGTERM.
            time::sleep(Duration::from_millis(200)).await;
            self.signal(Signal::KILL);
        }
        let _ = self.0.start_kill();
        self.0.wait().await?;
        Ok(())
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        // Future dropped during execution or during the grace period.
        #[cfg(unix)]
        self.signal(Signal::KILL);
        // kill_on_drop also covers the direct child on non-Unix platforms.
    }
}

fn cancelled() -> ToolResult {
    ToolResult::new(
        ToolOutcome::Cancelled,
        "Command cancelled. Side effects may have occurred.".into(),
    )
}

pub(super) enum Program {
    Bash,
    Python,
}

pub(super) async fn run(
    program: Program,
    workspace: &std::path::Path,
    command: &str,
    cancel: CancellationToken,
    mut preview: impl FnMut(String),
) -> Result<ToolResult, ToolError> {
    if cancel.is_cancelled() {
        return Ok(cancelled());
    }
    let (binary, label, timeout) = match program {
        Program::Bash => ("bash", "Command", None),
        Program::Python => ("python3", "Python", Some(Duration::from_secs(30))),
    };
    let deadline = timeout.map(|limit| Instant::now() + limit);
    let mut cmd = Command::new(binary);
    cmd.current_dir(workspace)
        .env_remove("OSC7577_TOKEN")
        .arg("-c")
        .arg(command)
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    cmd.process_group(0);
    let io_error = |err: io::Error| ToolError::Message(err.to_string());
    let mut process = Process(cmd.spawn().map_err(io_error)?);
    let mut stdout = process.0.stdout.take().unwrap();
    let mut stderr = process.0.stderr.take().unwrap();
    let (mut out, mut err) = (Pipe::default(), Pipe::default());
    let (mut a, mut b) = ([0; 8192], [0; 8192]);
    let (mut out_open, mut err_open) = (true, true);
    // First tick confirms a real spawn even for silent commands. Refresh an
    // idle snapshot slowly so a dropped first update need not hide the tool.
    let mut dirty = true;
    let mut refresh = Instant::now();
    let mut tick = time::interval(Duration::from_millis(100));
    tick.set_missed_tick_behavior(time::MissedTickBehavior::Skip);
    tick.tick().await;
    let mut drain_until = None;
    let status = loop {
        if cancel.is_cancelled() {
            process.stop().await.map_err(io_error)?;
            return Ok(cancelled());
        }
        tokio::select! {
            _ = cancel.cancelled() => continue,
            _ = time::sleep_until(deadline.unwrap_or_else(Instant::now)), if deadline.is_some() => {
                process.stop().await.map_err(io_error)?;
                return Err(ToolError::TimeoutError(timeout.unwrap()));
            }
            result = process.0.wait(), if !out_open && !err_open => break result.map_err(io_error)?,
            _ = time::sleep_until(drain_until.unwrap_or_else(Instant::now)), if drain_until.is_some() => {
                break process.0.wait().await.map_err(io_error)?;
            }
            count = stdout.read(&mut a), if out_open => {
                let n = count.map_err(io_error)?;
                out_open = n != 0;
                out.push(&a[..n]).await;
                dirty |= out_open;
            }
            count = stderr.read(&mut b), if err_open => {
                let n = count.map_err(io_error)?;
                err_open = n != 0;
                err.push(&b[..n]).await;
                dirty |= err_open;
            }
            _ = tick.tick() => {
                if (out_open || err_open) && drain_until.is_none() && process.exited().map_err(io_error)? {
                    drain_until = Some(Instant::now() + Duration::from_millis(500));
                }
                if dirty || Instant::now() >= refresh {
                    preview(format!("stdout: {}\nstderr: {}", out.output.preview(), err.output.preview()));
                    dirty = false;
                    refresh = Instant::now() + Duration::from_secs(1);
                }
            }
        }
        out.output.bound_pair(&mut err.output);
    };
    let incomplete = if out_open || err_open {
        " [output incomplete: pipe still open]"
    } else {
        ""
    };
    Ok(ToolResult::collected(
        if status.success() {
            ToolOutcome::ExecSuccess
        } else {
            ToolOutcome::Error
        },
        vec![
            (
                format!("{label} exited with {status}.{incomplete}\nstdout:\n"),
                out.output,
            ),
            ("\nstderr:\n".to_string(), err.output),
        ],
        !out_open && !err_open,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use time::timeout;

    #[tokio::test]
    async fn drains_both_busy_pipes_and_bounds_failures() {
        let command = r#"
            (printf out-first; head -c 2000000 /dev/zero | tr '\0' a; printf out-last) &
            (printf err-first; head -c 2000000 /dev/zero | tr '\0' b; printf err-last) >&2 &
            wait
            exit 17"#;
        let result = timeout(
            Duration::from_secs(10),
            run(
                Program::Bash,
                std::path::Path::new("."),
                command,
                CancellationToken::new(),
                |_| {},
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(result.outcome, ToolOutcome::Error);
        assert!(result.is_preview() && result.content.len() < 140_000);
        let mut saved = tokio::fs::File::from_std(tempfile::tempfile().unwrap());
        result.write_full_output(&mut saved).await.unwrap();
        use tokio::io::AsyncSeekExt;
        saved.rewind().await.unwrap();
        let mut full = String::new();
        saved.read_to_string(&mut full).await.unwrap();
        assert_eq!(
            full,
            format!(
                "Command exited with exit status: 17.\nstdout:\nout-first{}out-last\nstderr:\nerr-first{}err-last",
                "a".repeat(2_000_000),
                "b".repeat(2_000_000)
            )
        );
        assert_eq!(result.content.matches("truncated").count(), 2);
        for needle in [
            "out-first",
            "out-last",
            "err-first",
            "err-last",
            "exit status: 17",
        ] {
            assert!(result.content.contains(needle), "{needle}");
        }
    }

    #[tokio::test]
    async fn preview_before_exit_without_a_newline() {
        let dir = tempfile::tempdir().unwrap();
        let gate = dir.path().join("release");
        let command = format!(
            "printf '测试'; printf 'err' >&2; until test -f '{}'; do sleep .02; done; printf end",
            gate.display()
        );
        let mut shown = false;
        let result = timeout(
            Duration::from_secs(4),
            run(
                Program::Bash,
                std::path::Path::new("."),
                &command,
                CancellationToken::new(),
                |text| {
                    if text.contains("测试") && text.contains("stderr: err") {
                        shown = true;
                        std::fs::write(&gate, "").unwrap();
                    }
                },
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(shown && result.outcome.is_success());
        assert!(result.content.contains("测试end"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cancel_reaps_leader_and_stops_term_ignoring_descendant() {
        check_cancel("wait").await;
    }

    #[cfg(all(
        unix,
        not(any(
            target_os = "openbsd",
            target_os = "redox",
            target_os = "cygwin",
            target_os = "horizon"
        ))
    ))]
    #[tokio::test]
    async fn cancel_during_pipe_drain_after_leader_exit() {
        check_cancel("exit 0").await;
    }

    #[cfg(unix)]
    async fn check_cancel(ending: &str) {
        use rustix::{io::Errno, process::test_kill_process};
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("should-not-run");
        let command = format!(
            "echo $$; (trap '' TERM; printf ready; sleep .8; touch '{}') & {ending}",
            marker.display()
        );
        let token = CancellationToken::new();
        let mut leader = None;
        let result = timeout(
            Duration::from_secs(4),
            run(
                Program::Bash,
                std::path::Path::new("."),
                &command,
                token.clone(),
                |text| {
                    if text.contains("ready") {
                        let pid: String = text.chars().filter(char::is_ascii_digit).collect();
                        if let Ok(id) = pid.parse::<i32>() {
                            leader = Pid::from_raw(id);
                            token.cancel();
                        }
                    }
                },
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(result.outcome, ToolOutcome::Cancelled);
        assert_eq!(test_kill_process(leader.unwrap()), Err(Errno::SRCH));
        time::sleep(Duration::from_millis(850)).await;
        assert!(!marker.exists(), "descendant survived {ending}");
    }

    #[tokio::test]
    async fn inherited_pipe_cannot_block_receipt_forever() {
        let result = timeout(
            Duration::from_secs(2),
            run(
                Program::Bash,
                std::path::Path::new("."),
                "sleep 3 & printf complete",
                CancellationToken::new(),
                |_| {},
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(result.outcome.is_success());
        assert!(
            result.content.contains("complete") && result.content.contains("output incomplete")
        );
    }
}
