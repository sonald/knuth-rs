use anyhow::{Context, Result};
use knuth_core::{SqliteEventStore, ids::SessionId};
use knuth_kit::config::default_config_dir;
use std::{cmp::Reverse, io::ErrorKind, num::NonZeroUsize};
use uuid::Uuid;

pub(crate) fn keyword(value: &str) -> Result<String, String> {
    let query = value.trim();
    if query.is_empty() {
        return Err("enter a session ID or part of the first input".into());
    }
    Ok(query.to_lowercase())
}

fn matches_session(id: &str, first: Option<&str>, query: &str) -> bool {
    id.contains(query) || first.is_some_and(|s| s.to_lowercase().contains(query))
}

pub(crate) async fn list_sessions(
    preview: bool,
    search: Option<&str>,
    limit: Option<NonZeroUsize>,
) -> Result<()> {
    let workspace = std::env::current_dir().context("failed to determine current directory")?;
    let root = default_config_dir()?.join("sessions");
    let mut dirs = match tokio::fs::read_dir(root).await {
        Ok(dirs) => dirs,
        Err(e) if e.kind() == ErrorKind::NotFound => {
            println!("Sessions: empty");
            return Ok(());
        }
        Err(e) => return Err(e).context("reading session directory"),
    };
    let mut sessions = Vec::new();
    while let Some(entry) = dirs.next_entry().await? {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Ok(uuid) = Uuid::parse_str(name) else {
            continue;
        };
        // Only list directories that --resume can address by their canonical ID.
        if name != uuid.to_string().as_str() {
            continue;
        }
        let id = SessionId::from(uuid);
        let read_input = preview || search.is_some_and(|q| !name.contains(q));
        match SqliteEventStore::read_summary(id, &entry.path(), &workspace, read_input).await {
            Ok(Some(summary)) => {
                let first = match summary.first_input {
                    Ok(input) => input,
                    Err(_) => {
                        eprintln!("warning: cannot read first input for session {id}");
                        None
                    }
                };
                if search.is_some_and(|q| !matches_session(name, first.as_deref(), q)) {
                    continue;
                }
                // Filter before clipping. Keep prompt text out of metadata-only results.
                let text = if preview {
                    first.as_deref().map(single_line)
                } else {
                    None
                };
                sessions.push((summary.last_activity, uuid, text));
            }
            Ok(None) => {}
            Err(e) => eprintln!("warning: skipping session {id}: {e}"),
        }
    }
    if sessions.is_empty() && search.is_some() {
        println!("Sessions: no matches");
        return Ok(());
    }
    if sessions.is_empty() {
        println!("Sessions: empty");
        return Ok(());
    }
    sessions.sort_unstable_by_key(|(time, id, _)| (Reverse(*time), *id));
    if let Some(n) = limit {
        sessions.truncate(n.get());
    }
    if preview {
        println!("Last activity (UTC)    {:<36}  First input", "Session ID");
    } else {
        println!("Last activity (UTC)    Session ID");
    }
    for (time, id, text) in sessions {
        let date = time.format("%Y-%m-%d %H:%M:%S");
        if preview {
            let text = text.as_deref().filter(|s| !s.is_empty()).unwrap_or("—");
            println!("{date}    {id}  {text}");
        } else {
            println!("{date}    {id}");
        }
    }
    println!("\nResume: knuth-cli chat --resume <ID>");
    Ok(())
}

fn single_line(text: &str) -> String {
    crate::output::preview_line(text, 64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_search_uses_unclipped_first_input_or_id_and_validates_flags() {
        use clap::Parser;
        let input = format!("{} 登录 Timeout", "界".repeat(80));
        let query = keyword("  登录 TIMEOUT ").unwrap();
        assert!(matches_session("ab12", Some(&input), &query));
        assert!(!matches_session("ab12", Some(&single_line(&input)), &query));
        assert!(matches_session("ab12", None, &keyword("AB1").unwrap()));
        assert!(!matches_session("ab12", None, &query));
        for invalid in [["--search", "  "], ["--limit", "0"], ["-n", "-1"]] {
            assert!(
                crate::Args::try_parse_from(["knuth-cli", "sessions", invalid[0], invalid[1]])
                    .is_err()
            );
        }
        let args =
            crate::Args::try_parse_from(["knuth-cli", "sessions", "--search", "A", "-n", "2"])
                .unwrap();
        let crate::Commands::Sessions {
            preview,
            search,
            limit,
        } = args.commands
        else {
            panic!()
        };
        assert!(!preview);
        assert_eq!(search.as_deref(), Some("a"));
        assert_eq!(limit.unwrap().get(), 2);
    }

    #[test]
    fn preview_is_one_bounded_line_of_unicode_without_terminal_controls() {
        assert_eq!(
            single_line(" \t\n你好\r\n\x1b\u{9b} 🦀\u{202e}text "),
            "你好 🦀 text"
        );
        assert_eq!(single_line("\x07\u{2028}"), "");
        let limit = "界".repeat(64);
        assert_eq!(single_line(&limit), limit);
        assert_eq!(single_line(&format!("{limit}🦀")), format!("{limit}…"));
    }
}
