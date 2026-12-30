//! Lightweight, line-oriented rendering for streaming answers. Only the
//! assistant stream goes through this renderer, after ANSI sanitization.
use super::{ACCENT, Line};
use crossterm::style::Stylize;

#[derive(Default, Clone)]
pub(super) struct Answer {
    started: bool,
    fence: Option<String>,
}

impl Answer {
    pub fn line(&mut self, text: &str) -> Line {
        let mut spans = vec![if !self.started && !text.is_empty() {
            self.started = true;
            "● ".to_string().with(ACCENT)
        } else {
            "  ".to_string().reset()
        }];
        let trimmed = text.trim_start();
        if let Some(fence) = &self.fence {
            if trimmed.starts_with(fence) && trimmed[fence.len()..].trim().is_empty() {
                self.fence = None;
                spans.push("╰─".to_string().dark_grey());
            } else {
                spans.push("│ ".to_string().dark_grey());
                spans.push(match text.chars().next() {
                    Some('+') => text.to_owned().green(),
                    Some('-') => text.to_owned().red(),
                    _ => text.to_owned().cyan(),
                });
            }
        } else if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            let n = trimmed
                .chars()
                .take_while(|&c| trimmed.starts_with(c))
                .count();
            self.fence = Some(trimmed[..n].to_owned());
            spans.push(format!("╭─ {}", trimmed[n..].trim()).dark_grey());
        } else if let Some((marks, title)) = text.split_once(' ')
            && (1..=6).contains(&marks.len())
            && marks.chars().all(|c| c == '#')
        {
            spans.push(title.to_owned().bold().with(ACCENT));
        } else {
            let body = if let Some(rest) = trimmed
                .strip_prefix("- ")
                .or_else(|| trimmed.strip_prefix("* "))
            {
                spans.push(format!("{}• ", &text[..text.len() - trimmed.len()]).with(ACCENT));
                rest
            } else {
                text
            };
            inline(body, &mut spans);
        }
        spans
    }
}

fn inline(mut text: &str, spans: &mut Line) {
    while !text.is_empty() {
        let code = text.find('`').unwrap_or(text.len());
        let strong = text.find("**").unwrap_or(text.len());
        let pos = code.min(strong);
        if pos > 0 {
            spans.push(text[..pos].to_owned().reset());
            text = &text[pos..];
        }
        if text.is_empty() {
            break;
        }
        let delimiter = if code < strong { "`" } else { "**" };
        let rest = &text[delimiter.len()..];
        let Some((body, after)) = rest.split_once(delimiter) else {
            spans.push(text.to_owned().reset());
            break;
        };
        spans.push(if body.is_empty() {
            delimiter.repeat(2).reset()
        } else if code < strong {
            body.to_owned().cyan()
        } else {
            body.to_owned().bold()
        });
        text = after;
    }
}
