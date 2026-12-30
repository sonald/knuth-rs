//! Local @path completion. Dropping the menu also retires its reply.
use super::{ACCENT, Composer, KeyCode, Line, MUTED, PathBuf, Stylize, fit};
use crate::output::preview_line;
use tokio::sync::oneshot;

const LIMIT: usize = 5;

fn candidates(paths: impl Iterator<Item = PathBuf>, query: &str) -> Vec<String> {
    let query = query.to_lowercase();
    let mut best = Vec::new();
    for path in paths {
        let Some(name) = path.to_str() else { continue };
        if name.len() > 1024 || !name.to_lowercase().contains(&query) {
            continue;
        }
        // Never show a normalized name that differs from what we would insert.
        if preview_line(name, 1024) != name {
            continue;
        }
        let base = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_lowercase();
        let score = (
            base != query,
            !base.starts_with(&query),
            name.len(),
            name.to_owned(),
        );
        let pos = best.partition_point(|v| v < &score);
        if pos < LIMIT {
            best.insert(pos, score);
            best.truncate(LIMIT);
        }
    }
    best.into_iter().map(|(_, _, _, name)| name).collect()
}

pub(super) struct Menu {
    start: usize,
    pending: Option<oneshot::Receiver<Vec<String>>>,
    choices: Vec<String>,
    selected: usize,
    automatic: bool,
}

impl Menu {
    pub fn start(c: &Composer, automatic: bool) -> Option<Self> {
        let start = c.bigword_left_pos();
        if c.buf.get(start) != Some(&'@')
            || start >= c.cursor
            || c.buf.get(c.cursor).is_some_and(|ch| !ch.is_whitespace())
            || c.buf[start..c.cursor].iter().any(|ch| ch.is_whitespace())
            || c.cursor - start > 257
        {
            return None;
        }
        let root = std::env::current_dir().ok()?;
        let query: String = c.buf[start + 1..c.cursor].iter().collect();
        let (tx, rx) = oneshot::channel();
        tokio::spawn(async move {
            if automatic {
                tokio::time::sleep(std::time::Duration::from_millis(120)).await;
            }
            if !tx.is_closed() {
                tokio::task::spawn_blocking(move || {
                    let paths = knuth_agent::workspace_paths(&root).take_while(|_| !tx.is_closed());
                    let results = candidates(paths, &query);
                    let _ = tx.send(results);
                });
            }
        });
        Some(Self {
            start,
            pending: Some(rx),
            choices: Vec::new(),
            selected: 0,
            automatic,
        })
    }

    pub async fn resolve(menu: &mut Option<Self>) {
        if let Some(menu) = menu
            && let Some(rx) = &mut menu.pending
        {
            menu.choices = rx.await.unwrap_or_default();
            menu.pending = None;
        } else {
            std::future::pending::<()>().await;
        }
    }

    /// Only a menu key keeps the selection alive. Editing the draft invalidates
    /// the saved cursor and discards any in-flight answer.
    pub fn key(menu: &mut Option<Self>, code: KeyCode, c: &mut Composer) -> bool {
        let Some(m) = menu else { return false };
        let n = m.choices.len();
        // An explicit first Tab after typing should never skip the top result.
        if std::mem::take(&mut m.automatic) && code == KeyCode::Tab {
            return true;
        }
        match code {
            KeyCode::Esc => *menu = None,
            KeyCode::Tab | KeyCode::Down if n > 0 => m.selected = (m.selected + 1) % n,
            KeyCode::BackTab | KeyCode::Up if n > 0 => m.selected = (m.selected + n - 1) % n,
            KeyCode::Tab => {}
            KeyCode::Enter => {
                if let Some(name) = m.choices.get(m.selected) {
                    c.snapshot();
                    c.last_insert = false;
                    c.buf.drain(m.start..c.cursor);
                    c.cursor = m.start;
                    if name.contains([' ', '"', '\\']) {
                        c.insert(&serde_json::to_string(name).unwrap());
                    } else {
                        c.insert(name);
                    }
                }
                *menu = None;
            }
            _ => {
                *menu = None;
                return false;
            }
        }
        true
    }

    pub fn rows(&self, width: usize, count: usize) -> Vec<Line> {
        if count == 0 {
            return vec![];
        }
        if self.choices.is_empty() {
            let hint = if self.pending.is_some() {
                "Finding paths…"
            } else {
                "No path suggestions · Esc to dismiss"
            };
            return vec![vec![fit(hint, width).with(MUTED)]];
        }
        let top = (self.selected + 1).saturating_sub(count);
        self.choices
            .iter()
            .enumerate()
            .skip(top)
            .take(count)
            .map(|(i, name)| {
                if i == self.selected {
                    vec![fit(&format!("❯ {name}"), width).with(ACCENT).bold()]
                } else {
                    vec![fit(&format!("  {name}"), width).reset()]
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::{Action, tests::queued_app};

    #[test]
    fn path_choices_prioritize_names_and_filter_unsafe_paths() {
        let paths = [
            "misc/login-info.rs",
            "a/login",
            "LOGIN/x",
            "src/Login",
            "x/login\n",
            "x/login\u{202e}",
            "d/mylogin",
            "z/login2",
            "z/login1",
        ];
        assert_eq!(
            candidates(paths.into_iter().map(PathBuf::from), "LOGIN"),
            [
                "a/login",
                "src/Login",
                "z/login1",
                "z/login2",
                "misc/login-info.rs"
            ]
        );
    }

    #[tokio::test]
    async fn path_selection_only_inserts_and_stale_results_cannot_edit_the_draft() {
        let mut app = queued_app(&[]);
        for text in ["a@b", "go @file ", "hello"] {
            app.composer.set_text(text);
            assert!(Menu::start(&app.composer, false).is_none());
        }
        app.composer.set_text("看 @文 接着");
        app.composer.cursor = 4;
        app.paths = Some(Menu {
            start: 2,
            pending: None,
            choices: vec!["文.txt".into(), "src/文 件.rs".into()],
            selected: 0,
            automatic: false,
        });
        for code in [KeyCode::Tab, KeyCode::Enter] {
            assert!(matches!(app.on_key(code.into()), Action::None));
        }
        assert_eq!(app.composer.text(), "看 \"src/文 件.rs\" 接着");
        app.composer.undo();
        assert_eq!(app.composer.text(), "看 @文 接着");
        for code in [KeyCode::Esc, KeyCode::Enter, KeyCode::Char('件')] {
            let (tx, rx) = oneshot::channel();
            app.paths = Some(Menu {
                start: 2,
                pending: Some(rx),
                choices: vec![],
                selected: 0,
                automatic: false,
            });
            assert!(matches!(app.on_key(code.into()), Action::None));
            assert!(tx.send(vec!["stale".into()]).is_err());
        }
        assert_eq!(app.composer.text(), "看 @文件 接着");
    }
}
