use super::*;

const SHORTCUTS: &[(&str, &str)] = &[
    ("Enter", "Send, or queue while busy"),
    (
        "Shift+Enter",
        "New line  ·  also Alt+Enter, Ctrl+J or \\ then Enter",
    ),
    ("Esc", "Dismiss menu or interrupt task and clear queue"),
    ("Ctrl+O", "Toggle compact / full tool output"),
    ("Ctrl+R", "Search history  ·  Ctrl+G to cancel"),
    ("↑ / ↓", "Move between lines, then history"),
    ("Ctrl+L", "Clear screen"),
    ("Ctrl+D", "Exit on empty input  ·  or Ctrl+C twice"),
];

fn field(name: &str, value: &str) -> Line {
    vec![
        format!("  {name:<15}").with(ACCENT),
        value.to_owned().reset(),
    ]
}

fn clip(line: Line, width: usize) -> Line {
    let mut room = width;
    let mut result = vec![];
    for span in line {
        if room == 0 {
            break;
        }
        let used = str_width(span.content());
        if used > room {
            result.push(span.style().apply(fit(span.content(), room)));
            break;
        }
        room -= used;
        result.push(span);
    }
    result
}

fn heading(label: &str) -> Line {
    vec![format!("  {label}").bold().with(ACCENT)]
}

impl App {
    fn mode(&self) -> &'static str {
        match self.style {
            OutputStyle::Default => "full",
            OutputStyle::Concise => "compact",
        }
    }

    pub(super) fn banner(&self, width: usize, height: usize) -> Vec<Line> {
        let w = width.saturating_sub(1).min(96);
        let version = env!("CARGO_PKG_VERSION");
        if w < 45 || height < 12 {
            return vec![clip(
                vec![
                    "Knuth".to_owned().bold().with(ACCENT),
                    format!("  {}  ·  {}", self.model, self.cwd).with(MUTED),
                ],
                w,
            )];
        }
        let title = format!("╭─ Knuth v{version} ");
        let top = format!("{title}{}╮", "─".repeat(w - str_width(&title) - 1));
        let mut lines = vec![vec![top.bold().with(ACCENT)]];
        let logo = ["█▌ ▄▀", "██▀  ", "█▌ ▀▄"];
        let info = [
            self.model.clone(),
            format!("{}  ·  {}", self.provider, self.policy),
            self.cwd.clone(),
        ];
        let tips = [
            ("/", "Browse commands"),
            ("@", "Complete a path"),
            ("?", "Keyboard shortcuts"),
        ];
        let wide = w >= 72;
        let room = w - 13 - if wide { 26 } else { 0 };
        for i in 0..3 {
            let label = fit(&info[i], room);
            let pad = " ".repeat(room - str_width(&label));
            let mut row = vec![
                "│  ".to_owned().with(ACCENT),
                logo[i].to_owned().with(ACCENT),
                "  ".to_owned().reset(),
                if i == 0 {
                    label.bold()
                } else {
                    label.with(MUTED)
                },
                pad.reset(),
            ];
            if wide {
                let (key, text) = tips[i];
                row.extend([
                    " │  ".to_owned().with(EDGE),
                    format!("{key}  ").with(ACCENT).bold(),
                    format!("{text:<19}").reset(),
                ]);
            }
            row.push("  │".to_owned().with(ACCENT));
            lines.push(row);
        }
        lines.push(vec![format!("╰{}╯", "─".repeat(w - 2)).with(ACCENT)]);
        lines.push(vec![]);
        lines
    }

    pub(super) fn help(&mut self) {
        let lines = &mut self.screen.committed;
        lines.extend([vec![], heading("Commands")]);
        for &(name, desc) in local::COMMANDS {
            lines.push(field(name, desc));
        }
        lines.extend([vec![], heading("Keyboard")]);
        lines.push(field(
            "/ commands",
            "↑ ↓ select  ·  Tab complete  ·  Enter runs a command",
        ));
        lines.push(field(
            "@path",
            "Tab to find  ·  ↑ ↓ select  ·  Enter inserts path only",
        ));
        for &(key, desc) in SHORTCUTS {
            lines.push(field(key, desc));
        }
        lines.push(field(
            "Ctrl+C",
            "Clear input or interrupt  ·  repeat to force quit",
        ));
        lines.push(field(
            "Move",
            "Ctrl+B/F character  ·  Alt+B/F word  ·  Ctrl+A/E line  ·  Alt+</> buffer",
        ));
        lines.push(field(
            "Cut & paste",
            "Ctrl+K/U line end/start  ·  Ctrl+W word  ·  Alt+D forward  ·  Ctrl+Y paste",
        ));
        lines.push(field(
            "Edit",
            "Ctrl+Z undo  ·  Ctrl+T transpose  ·  Alt+U/L/C case",
        ));
        lines.push(vec![]);
    }

    fn activity(&self, width: usize) -> Vec<Line> {
        let mut lines: Vec<Line> = Vec::new();
        if let Some(turn) = &self.turn {
            // Requested precedes permission checks. Only a snapshot confirms execution.
            let visible = turn
                .tools
                .iter()
                .filter(|row| !matches!(row, ToolRow::Bash {snapshot, ..} if snapshot.is_empty()));
            let count = visible.clone().count();
            let elapsed = turn.started.elapsed();
            let frame = SPINNER[(elapsed.as_millis() / 80) as usize % SPINNER.len()];
            let label = if turn.cancel_requested {
                "Interrupting…"
            } else if turn.thinking {
                "Thinking…"
            } else if count > 0 {
                "Running…"
            } else if self.screen.answer.is_some() {
                "Writing…"
            } else {
                "Working…"
            };
            let interrupt =
                if self.paths.is_some() || self.menu.active() || self.composer.buf == ['?'] {
                    "ctrl+c"
                } else {
                    "esc"
                };
            let meta = format!(" ({}s · {interrupt} to interrupt)", elapsed.as_secs());
            lines.push(vec![
                format!("{frame} {label}").with(ACCENT).bold(),
                meta.with(MUTED),
            ]);
            for draft in turn.drafts.iter().take(MAX_TOOL_ROWS) {
                let path = draft.path.as_deref().unwrap_or("…");
                let snippet = draft.snippet.as_deref().unwrap_or_default();
                let row = format!(
                    "Preparing {} · {} B args · {path}  {snippet}",
                    draft.tool_name, draft.argument_bytes
                );
                let row = crate::output::preview_line(&row, width);
                lines.push(vec![fit(&row, width.saturating_sub(1)).dark_grey()]);
            }
            for tool in visible.take(MAX_TOOL_ROWS) {
                let room = width.saturating_sub(1);
                match tool {
                    ToolRow::Other { label, started, .. } => lines.push(vec![
                        fit(
                            &format!("  ⎿ {}s {label}", started.elapsed().as_secs()),
                            room,
                        )
                        .cyan(),
                    ]),
                    ToolRow::Bash {
                        label,
                        started,
                        snapshot,
                        ..
                    } => {
                        lines.push(vec![
                            fit(
                                &format!("  ⎿ {}s {label}", started.elapsed().as_secs()),
                                room,
                            )
                            .cyan(),
                        ]);
                        if !turn.cancel_requested {
                            for stream in snapshot.lines().take(2) {
                                let row = crate::output::preview_line(stream, 256);
                                let Some((name, text)) = row.split_once(": ") else {
                                    continue;
                                };
                                let tail = crate::tail(text, room.saturating_sub(14));
                                lines.push(vec![
                                    fit(&format!("    {name}: {tail}"), room).dark_grey(),
                                ]);
                            }
                        }
                    }
                }
            }
            if count > MAX_TOOL_ROWS {
                lines.push(vec![
                    format!("  … +{} more", count - MAX_TOOL_ROWS).dark_grey(),
                ]);
            }
        }
        if let Some(next) = self.queued.first() {
            lines.push(vec![
                format!("  ↳ {} queued  ", self.queued.len()).cyan(),
                next.text
                    .lines()
                    .next()
                    .unwrap_or_default()
                    .to_owned()
                    .with(MUTED),
            ]);
        }
        if let Some(search) = &self.composer.search {
            let label = if search.failed { "No match" } else { "History" };
            lines.push(vec![
                format!("  {label}  ").yellow(),
                search.query.clone().reset(),
                "  ·  ctrl+r older  ·  esc cancel".to_owned().with(MUTED),
            ]);
        }
        lines
    }

    fn footer(&self, width: usize) -> Line {
        let hint: String = if self.exit_armed {
            "ctrl+c again to exit".into()
        } else if self.paths.is_some() {
            "↑↓ choose  ·  enter insert  ·  esc close".into()
        } else if self.menu.active() {
            let verb = if width < 55 {
                "enter run"
            } else {
                "enter run  ·  tab complete"
            };
            format!(
                "↑↓ {}/{}  ·  {verb}  ·  esc close",
                self.menu.selected + 1,
                self.menu.items.len()
            )
        } else if self.composer.buf == ['?'] {
            "esc close  ·  enter for all keys".into()
        } else if self.turn.is_some() {
            if self.queued.is_empty() {
                "enter queue".into()
            } else {
                "/dequeue to edit last".into()
            }
        } else if self.composer.is_empty() {
            if width < 48 {
                "/ commands  ·  ? keys".into()
            } else if self.turns == 0 && width >= 72 {
                "ctrl+r history  ·  ctrl+o output".into()
            } else {
                "? keys  ·  / commands  ·  @ paths".into()
            }
        } else if width < 50 {
            "enter send".into()
        } else {
            "enter send  ·  shift+enter newline".into()
        };
        let mode = self.mode();
        let right = [
            format!("{}  ·  {}  ·  {mode}", self.model, self.policy),
            format!("{}  ·  {mode}", self.policy),
            mode.to_owned(),
        ]
        .into_iter()
        .find(|s| str_width(s) + str_width(&hint) + 5 <= width)
        .unwrap_or_default();
        let pad = width.saturating_sub(str_width(&hint) + str_width(&right) + 3);
        vec![
            format!("  {hint}").with(MUTED),
            " ".repeat(pad).reset(),
            right.with(if self.policy == "bypass-permissions" {
                Color::Yellow
            } else {
                Color::Cyan
            }),
        ]
    }

    /// Budget the live rows from the input outward so that menus and tool
    /// previews cannot scroll the cursor out of a short terminal.
    pub(super) fn region(&self, width: usize, height: usize) -> (Vec<Line>, (usize, usize)) {
        let height = height.max(1);
        let w = width.saturating_sub(1).max(1);
        let rules = height >= 6;
        let footer = height >= 2;
        let mut free = height - usize::from(rules) * 2 - usize::from(footer) - 1;
        let mut activity = self.activity(width);
        let menu_room = free.saturating_sub(usize::from(!activity.is_empty()));
        let mut menu = if let Some(paths) = &self.paths {
            paths.rows(w, menu_room)
        } else if self.menu.active() {
            self.menu.rows(menu_room.min(local::COMMANDS.len()))
        } else if self.composer.buf == ['?'] && self.composer.search.is_none() {
            SHORTCUTS
                .iter()
                .take(menu_room)
                .map(|&(key, desc)| {
                    let short = match key {
                        "Enter" => "Send / queue",
                        "Esc" => "Dismiss / interrupt",
                        "Ctrl+O" => "Toggle tool output",
                        "↑ / ↓" => "Move / history",
                        _ => desc.split("  ·").next().unwrap_or(desc),
                    };
                    field(key, if w < 68 { short } else { desc })
                })
                .collect()
        } else {
            vec![]
        };
        free -= menu.len();
        activity.truncate(free);
        free -= activity.len();
        let (rows, (cur_row, cur_col)) = self.composer.layout(w.saturating_sub(2));
        let count = rows.len().min(MAX_INPUT_ROWS).min(free + 1);
        let start = (cur_row + 1).saturating_sub(count);
        let mut lines = self.screen.preview(w, (free + 1 - count).min(6));
        lines.extend(activity);
        let rule = || vec!["─".repeat(w).with(EDGE)];
        if rules {
            lines.push(rule());
        }
        let cursor = (
            lines.len() + cur_row - start,
            (cur_col + 2).min(width.saturating_sub(1)),
        );
        for (i, row) in rows.into_iter().enumerate().skip(start).take(count) {
            let marker = if i == 0 {
                "❯ "
            } else if i == start {
                "↑ "
            } else {
                "  "
            };
            let text = if self.composer.is_empty() {
                let hint = if self.turn.is_some() {
                    "Queue a follow-up…"
                } else if self.turns > 0 {
                    "Ask a follow-up…"
                } else if w < 48 {
                    "Ask Knuth…"
                } else {
                    "Ask Knuth to explain or change this project…"
                };
                hint.to_owned().with(MUTED)
            } else if self.menu.active() {
                row.with(ACCENT)
            } else {
                row.reset()
            };
            lines.push(vec![marker.to_owned().with(ACCENT).bold(), text]);
        }
        if rules {
            lines.push(rule());
        }
        lines.append(&mut menu);
        if footer {
            lines.push(self.footer(w));
        }
        (
            lines.into_iter().map(|line| clip(line, w)).collect(),
            cursor,
        )
    }
}
