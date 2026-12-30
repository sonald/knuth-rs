//! Commands come from the same list as /help. Never rewrite a path or a
//! multi-line draft, and keep the existing Tab behavior for ambiguous prefixes.
use super::{ACCENT, Composer, KeyCode, KeyEvent, KeyModifiers, Line, MUTED, Stylize, local};

#[derive(Default)]
pub(super) struct Menu {
    pub items: Vec<(&'static str, &'static str)>,
    pub selected: usize,
    navigated: bool,
}

impl Menu {
    pub fn active(&self) -> bool {
        !self.items.is_empty()
    }

    pub fn update(&mut self, c: &Composer) {
        *self = Self::default();
        if c.search.is_some()
            || c.cursor != c.buf.len()
            || c.buf.first() != Some(&'/')
            || c.buf.len() > 32
        {
            return;
        }
        let query = c.text();
        self.items.extend(
            local::COMMANDS
                .iter()
                .copied()
                .filter(|(name, _)| name.starts_with(&query)),
        );
    }

    pub fn key(&mut self, key: KeyEvent, c: &mut Composer) -> bool {
        if key.code == KeyCode::Tab && !self.navigated {
            self.update(c);
        }
        if !self.active() {
            return false;
        }
        let n = self.items.len();
        match key.code {
            KeyCode::Esc => *self = Self::default(),
            KeyCode::Up | KeyCode::Down | KeyCode::BackTab => {
                self.selected =
                    (self.selected + if key.code == KeyCode::Down { 1 } else { n - 1 }) % n;
                self.navigated = true;
            }
            KeyCode::Enter | KeyCode::Tab
                if !key
                    .modifiers
                    .intersects(KeyModifiers::SHIFT | KeyModifiers::ALT) =>
            {
                let enter = key.code == KeyCode::Enter;
                if enter || self.navigated || n == 1 || c.buf.len() >= 3 {
                    let name = self.items[self.selected].0;
                    if let Some(rest) = name.strip_prefix(&c.text())
                        && !rest.is_empty()
                    {
                        c.insert_step(rest);
                        c.last_insert = false;
                    }
                    self.update(c);
                }
                return !enter;
            }
            _ => return false,
        }
        true
    }

    pub fn rows(&self, count: usize) -> Vec<Line> {
        let top = (self.selected + 1).saturating_sub(count);
        self.items
            .iter()
            .enumerate()
            .skip(top)
            .take(count)
            .map(|(i, (name, desc))| {
                if i == self.selected {
                    vec![
                        format!("❯ {name:<11}").with(ACCENT).bold(),
                        desc.to_string().reset(),
                    ]
                } else {
                    vec![
                        format!("  {name:<11}").reset(),
                        desc.to_string().with(MUTED),
                    ]
                }
            })
            .collect()
    }
}
