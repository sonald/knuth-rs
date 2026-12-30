//! A separate input surface: neither the composer nor pasted text can grant access.
use super::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers, Line, Stylize, char_width, fit};
use knuth_core::ids::ToolInvocationId;
use knuth_kit::policy::CommandApproval;

pub(super) struct Review {
    heading: String,
    details: String,
    code: String,
    input: String,
    size: (usize, usize),
    rows: Vec<String>,
    page: usize,
    pages: usize,
}

pub(super) enum Choice {
    Answer(bool),
    Interrupt,
    Wait,
}

impl Review {
    pub fn new(request: &CommandApproval, number: usize) -> Self {
        let call = request.call();
        // Keep JSON quoting, including newlines, and escape terminal controls
        // and Unicode formatting characters in otherwise printable text.
        let json = serde_json::to_string(&call.arguments).expect("JSON arguments");
        let mut details = format!("cwd {:?}\nargs ", request.cwd());
        for c in json.chars() {
            if c.is_ascii_graphic() || c == ' ' {
                details.push(c);
            } else {
                details.extend(c.escape_debug());
            }
        }
        Self::from_details(&call.name, request.key().invocation_id, number, details)
    }

    fn from_details(name: &str, id: ToolInvocationId, number: usize, details: String) -> Self {
        let short = id.short().to_string();
        Self {
            heading: format!("Permission · {name} {short}"),
            details,
            // A repeated answer cannot match a later prompt in this TUI,
            // even if both invocation IDs have the same suffix.
            code: format!("{number:02}{:02x}", id.as_uuid().as_bytes()[15]),
            input: String::new(),
            size: (0, 0),
            rows: vec![],
            page: 0,
            pages: 0,
        }
    }

    pub fn draw(&mut self, width: usize, height: usize) -> (Vec<Line>, (usize, usize)) {
        let room = width.saturating_sub(1);
        let per_page = height.saturating_sub(6);
        if self.size != (width, height) {
            self.size = (width, height);
            self.input.clear();
            self.page = 0;
            self.pages = 0;
            self.rows.clear();
            if room >= 38 && per_page > 0 {
                for line in self.details.lines() {
                    let mut used = 0;
                    let mut start = 0;
                    for (i, c) in line.char_indices() {
                        let w = char_width(c);
                        if used + w > room - 2 {
                            self.rows.push(line[start..i].to_owned());
                            start = i;
                            used = 0;
                        }
                        used += w;
                    }
                    self.rows.push(line[start..].to_owned());
                }
                self.pages = self.rows.len().div_ceil(per_page);
            }
        }
        if self.pages == 0 {
            return (
                vec![vec![fit("Resize to review · Esc cancels", room).yellow()]],
                (0, 0),
            );
        }
        let mut lines = vec![vec![self.heading.clone().yellow().bold()]];
        for row in self.rows.iter().skip(self.page * per_page).take(per_page) {
            lines.push(vec![format!("│ {row}").reset()]);
        }
        if self.pages > 1 {
            lines.push(vec![
                fit(
                    &format!("Page {}/{} · ←/→ or PgUp/PgDn", self.page + 1, self.pages),
                    room,
                )
                .dark_grey(),
            ]);
        }
        let instruction = if self.page + 1 == self.pages {
            format!("Allow once: {} + Enter", self.code)
        } else {
            "Review all pages to allow".into()
        };
        lines.push(vec![instruction.green()]);
        lines.push(vec![
            "Deny: n + Enter · Cancel turn: Esc".to_string().yellow(),
        ]);
        let cursor = (lines.len(), 2 + self.input.len());
        lines.push(vec![format!("> {}", self.input).bold()]);
        (lines, cursor)
    }

    pub fn key(&mut self, key: KeyEvent) -> Choice {
        if key.kind != KeyEventKind::Press {
            return Choice::Wait;
        }
        if key.code == KeyCode::Esc
            || (key.modifiers.contains(KeyModifiers::CONTROL)
                && matches!(key.code, KeyCode::Char('c' | 'd')))
        {
            return Choice::Interrupt;
        }
        if !key.modifiers.is_empty() {
            return Choice::Wait;
        }
        match key.code {
            KeyCode::PageDown | KeyCode::Right if self.page + 1 < self.pages => {
                self.page += 1;
                self.input.clear();
            }
            KeyCode::PageUp | KeyCode::Left => {
                self.page = self.page.saturating_sub(1);
                self.input.clear();
            }
            KeyCode::Backspace => {
                self.input.pop();
            }
            KeyCode::Char(c)
                if (c.is_ascii_hexdigit() || c == 'n') && self.input.len() < self.code.len() =>
            {
                self.input.push(c)
            }
            KeyCode::Enter => {
                let input = std::mem::take(&mut self.input);
                if input == "n" {
                    return Choice::Answer(false);
                }
                if self.page + 1 == self.pages && input == self.code {
                    return Choice::Answer(true);
                }
            }
            _ => self.input.clear(),
        }
        Choice::Wait
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enter(review: &mut Review, text: &str) -> Choice {
        for c in text.chars() {
            review.key(KeyCode::Char(c).into());
        }
        review.key(KeyCode::Enter.into())
    }

    #[test]
    fn approval_requires_current_code_and_the_entire_command() {
        let text = format!("cwd /tmp\n{}LAST", "测".repeat(160));
        let id = ToolInvocationId::new();
        let mut review = Review::from_details("bash", id, 1, text.clone());
        let code = review.code.clone();
        review.draw(40, 9);
        assert!(review.pages > 1);
        assert_eq!(review.rows.concat(), text.replace('\n', ""));
        assert!(matches!(enter(&mut review, &code), Choice::Wait));
        while review.page + 1 < review.pages {
            review.key(KeyCode::Right.into());
        }
        assert!(matches!(enter(&mut review, ""), Choice::Wait));
        assert!(matches!(enter(&mut review, "123"), Choice::Wait));
        review.draw(50, 9);
        assert!(matches!(enter(&mut review, &code), Choice::Wait));
        review.draw(120, 32);
        assert!(matches!(enter(&mut review, &code), Choice::Answer(true)));
        assert!(matches!(enter(&mut review, "n"), Choice::Answer(false)));
        assert!(matches!(review.key(KeyCode::Esc.into()), Choice::Interrupt));
        let mut next = Review::from_details("bash", id, 2, text);
        next.draw(120, 32);
        assert!(matches!(enter(&mut next, &code), Choice::Wait));
        review.draw(20, 3);
        assert!(matches!(enter(&mut review, &code), Choice::Wait));
    }
}
