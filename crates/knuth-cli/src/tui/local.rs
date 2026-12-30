//! Session-local inspection. Never submit these commands as model input.
use super::{CommandApproval, Receiver, UserSettings};
use crate::output::preview_line;
use knuth_agent::{SessionUsage, policy::PolicyEngineTrait};
use knuth_core::ids::SessionId;
use knuth_kit::{
    policy::{DefaultPolicyEngine, PolicyMode},
    skill::SkillSet,
};

pub(super) const COMMANDS: &[(&str, &str)] = &[
    ("/help", "Show commands and shortcuts"),
    ("/status", "Model, permissions and session"),
    ("/style", "Toggle tool output  ·  ctrl+o"),
    ("/last", "Inspect the last tool result"),
    ("/clear", "Clear screen, keep context"),
    ("/dequeue", "Edit the last queued message"),
    ("/usage", "Reported session tokens and cache usage"),
    ("/tools", "List registered tools"),
    ("/skills", "List available skills"),
    ("/exit", "Close this session (also /quit)"),
];

pub struct Client {
    pub(super) approvals: Option<Receiver<CommandApproval>>,
    pub(super) tools: String,
    pub(super) skills: String,
}

impl Client {
    pub(crate) fn new(engine: &mut DefaultPolicyEngine, mode: &PolicyMode, skills: String) -> Self {
        let tools = engine.schemas();
        let mut tool_list = format!(
            "Registered tools ({}) · subject to {} policy\n",
            tools.len(),
            mode.as_str()
        );
        for tool in tools {
            let description = tool.description.lines().next().unwrap_or_default();
            tool_list.push_str(&format!(
                "  {}  {}\n",
                tool.name,
                preview_line(description, 96)
            ));
        }
        Self {
            approvals: matches!(mode, PolicyMode::Ask).then(|| engine.command_approvals()),
            tools: tool_list,
            skills,
        }
    }
}

pub(crate) fn describe_skills(skills: &SkillSet) -> String {
    let mut skill_list = format!("Available skills ({})\n", skills.len());
    if skills.is_empty() {
        skill_list.push_str("  Checked .agents/skills here and in your home directory.\n");
    }
    for name in skills.names() {
        if let Some(skill) = skills.get(name) {
            skill_list.push_str(&format!(
                "  {}  {}\n",
                preview_line(name, 80),
                preview_line(&skill.description, 120)
            ));
        }
    }
    skill_list
}

pub(super) fn status(
    settings: &UserSettings,
    cwd: &str,
    id: SessionId,
    style: super::OutputStyle,
) -> String {
    let model = &settings.base.model;
    format!(
        "Session {id}\nWorkspace  {}\nModel      {}/{}\nContext    {} tokens\nPolicy     {}\nOutput     {}\nResume here with  knuth-cli chat --resume {id}\n",
        preview_line(cwd, 512),
        preview_line(&model.provider.0, 80),
        preview_line(&model.id, 120),
        model.context_window,
        settings.base.policy_mode.as_str(),
        style.as_str(),
    )
}

pub(super) fn usage(tokens: SessionUsage) -> String {
    if tokens.reported == 0 {
        return format!(
            "Session tokens unavailable · {} finished steps\n",
            tokens.steps
        );
    }
    format!(
        "Session tokens  {} · reported for {}/{} finished steps\nInput  {} · Output  {} · Cache read  {} · Cache write  {}\n",
        tokens.total,
        tokens.reported,
        tokens.steps,
        tokens.input,
        tokens.output,
        tokens.cache_read,
        tokens.cache_write
    )
}
