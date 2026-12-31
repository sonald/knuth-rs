//! Shared presentation for a large unified diff. The stored full text stays intact.

/// Select changed lines from a unified diff body, reserving space for each side.
/// Callers supply the receipt header and truncation notice separately.
pub fn diff_excerpt(body: &str, budget: usize, lines: usize) -> Option<String> {
    // Two path labels and up to one hunk header per selected line.
    let per_side = 8.min(lines.saturating_sub(2) / 4);
    let mut lines = body.lines().peekable();
    let from = lines.next()?.strip_prefix("--- ")?;
    let to = lines.next()?.strip_prefix("+++ ")?;
    let mut out = format!("--- {from}\n+++ {to}");
    let mut remaining = [budget.checked_sub(out.len())? / 2; 2];
    let mut counts = [0; 2];
    let mut hunk = None;
    let mut paired = 0;
    while let Some(line) = lines.next() {
        let side = match line.as_bytes().first() {
            Some(b'@') => {
                hunk = Some(line);
                continue;
            }
            Some(b'-') => 0,
            Some(b'+') => 1,
            _ => continue,
        };
        // In a long single-line replacement the change is often nowhere near
        // the ends. Show the first differing character on both sides.
        let mut at = std::mem::take(&mut paired);
        if side == 0
            && let Some(after) = lines.peek().and_then(|s| s.strip_prefix('+'))
        {
            at = line[1..]
                .bytes()
                .zip(after.bytes())
                .take_while(|(a, b)| a == b)
                .count();
            paired = at;
        }
        let header = hunk.map_or(0, |s: &str| s.len() + 1);
        if counts[side] >= per_side || remaining[side] < header + 16 {
            continue;
        }
        let excerpt = clip(line, (remaining[side] - header - 1).min(480), at);
        if let Some(label) = hunk.take() {
            out.push('\n');
            out.push_str(label);
        }
        out.push('\n');
        out.push_str(&excerpt);
        remaining[side] -= header + excerpt.len() + 1;
        counts[side] += 1;
    }
    (counts != [0, 0]).then_some(out)
}

fn clip(line: &str, limit: usize, at: usize) -> String {
    if line.len() <= limit {
        return line.to_owned();
    }
    let body = &line[1..];
    let width = limit - 1 - 2 * '…'.len_utf8();
    let start = body.floor_char_boundary(at.saturating_sub(width / 2).min(body.len() - width));
    let end = body.floor_char_boundary(start + width);
    let mut text = line[..1].to_owned();
    if start > 0 {
        text.push('…');
    }
    text.push_str(&body[start..end]);
    if end < body.len() {
        text.push('…');
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_excerpt_keeps_the_edit_in_the_middle_and_respects_tiny_limits() {
        let long = "文字".repeat(2000);
        let body = format!("--- a\n+++ b\n@@ -1 +1 @@\n-{long}before{long}\n+{long}after{long}");
        for budget in [0, 10, 48, 100, 300, 4000] {
            if let Some(text) = diff_excerpt(&body, budget, 40) {
                assert!(text.len() <= budget);
                if budget >= 100 {
                    assert!(text.contains("before") && text.contains("after"));
                }
            } else {
                assert!(budget < 100);
            }
        }
    }
}
