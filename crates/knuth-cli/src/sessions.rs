use anyhow::{Context, Result};
use knuth_core::{SqliteEventStore, ids::SessionId};
use knuth_kit::config::default_config_dir;
use std::{cmp::Reverse, io::ErrorKind};
use uuid::Uuid;

pub(crate) async fn list_sessions(preview: bool) -> Result<()> {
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
        let Some(uuid) = name.to_str().and_then(|s| Uuid::parse_str(s).ok()) else {
            continue;
        };
        // Only list directories that --resume can address by their canonical ID.
        if name != uuid.to_string().as_str() {
            continue;
        }
        let id = SessionId::from(uuid);
        match SqliteEventStore::read_summary(id, &entry.path(), &workspace, preview).await {
            Ok(Some(summary)) => {
                let text = match summary.first_input {
                    Ok(input) => input.as_deref().map(single_line),
                    Err(_) => {
                        eprintln!("warning: cannot preview first input for session {id}");
                        None
                    }
                };
                sessions.push((summary.last_activity, uuid, text));
            }
            Ok(None) => {}
            Err(e) => eprintln!("warning: skipping session {id}: {e}"),
        }
    }
    if sessions.is_empty() {
        println!("Sessions: empty");
        return Ok(());
    }
    sessions.sort_unstable_by_key(|(time, id, _)| (Reverse(*time), *id));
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
    println!("\nResume: knuth chat --resume <ID>");
    Ok(())
}

fn single_line(text: &str) -> String {
    // Treat terminal controls and bidi overrides as separators, including C1 controls.
    let words = text
        .split(|c: char| {
            c.is_whitespace()
                || c.is_control()
                || matches!(c, '\u{061c}' | '\u{200e}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
        })
        .filter(|word| !word.is_empty());
    let mut chars = words
        .flat_map(|word| std::iter::once(' ').chain(word.chars()))
        .skip(1);
    let mut line: String = chars.by_ref().take(64).collect();
    if chars.next().is_some() {
        line.push('…');
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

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
