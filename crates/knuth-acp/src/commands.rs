//! Inspection commands are connection-local. Their invocation and answer
//! never enter the model conversation or the SQLite event stream.
use super::s;
use knuth_agent::SessionUsage;
use std::path::Path;

#[derive(Clone, Copy)]
pub enum Local {
    Help,
    Status,
    Tools,
    Skills,
    Usage,
}

const COMMANDS: &[(Local, &str, &str)] = &[
    (Local::Help, "help", "Show local Knuth commands"),
    (
        Local::Status,
        "status",
        "Show session, project, model and permissions",
    ),
    (Local::Tools, "tools", "List registered tools"),
    (Local::Skills, "skills", "List available skills"),
    (
        Local::Usage,
        "usage",
        "Show reported session tokens and cache usage",
    ),
];

pub fn available() -> Vec<s::AvailableCommand> {
    COMMANDS
        .iter()
        .map(|&(_, name, description)| {
            s::AvailableCommand::Command(s::Command::new(name, description))
        })
        .collect()
}

pub fn recognize(prompt: &[s::ContentBlock]) -> Option<Local> {
    let first = prompt.iter().find_map(|block| match block {
        s::ContentBlock::Text(text) => Some(text.text.as_str()),
        _ => None,
    })?;
    let word = first.strip_prefix('/')?.split(char::is_whitespace).next()?;
    COMMANDS
        .iter()
        .find(|(_, name, _)| word == *name)
        .map(|c| c.0)
}

pub struct Catalog {
    pub model: String,
    pub tools: Vec<String>,
    pub skills: Vec<String>,
}

impl Catalog {
    pub fn answer(
        &self,
        command: Local,
        id: &s::SessionId,
        cwd: &Path,
        mode: &str,
        usage: SessionUsage,
    ) -> String {
        match command {
            Local::Help => COMMANDS
                .iter()
                .map(|(_, name, about)| format!("- /{name} — {about}"))
                .collect::<Vec<_>>()
                .join("\n"),
            Local::Status => format!(
                "Session {}\n\nWorkspace {}\n\nModel {}\n\nPolicy {mode}",
                id.0,
                cwd.display(),
                self.model
            ),
            Local::Tools => format!(
                "Registered tools ({}) · subject to {mode} policy\n\n{}",
                self.tools.len(),
                self.tools.join(", ")
            ),
            Local::Skills if self.skills.is_empty() => {
                "No skills found in the project or your home directory.".into()
            }
            Local::Skills => format!(
                "Available skills ({})\n\n{}",
                self.skills.len(),
                self.skills.join(", ")
            ),
            Local::Usage if usage.reported == 0 => format!(
                "Session tokens unavailable · {} finished steps",
                usage.steps
            ),
            Local::Usage => format!(
                "Session tokens {} · reported for {}/{} finished steps\n\nInput {} · Output {} · Cache read {} · Cache write {}",
                usage.total,
                usage.reported,
                usage.steps,
                usage.input,
                usage.output,
                usage.cache_read,
                usage.cache_write,
            ),
        }
    }
}
