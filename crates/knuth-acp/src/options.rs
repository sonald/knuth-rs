//! The editor may narrow the process policy for an active session. It can
//! never select a more permissive policy than the user started Knuth with.
use super::{Server, commands, discovery, invalid, s};
use agent_client_protocol::Result;
use knuth_kit::policy::PolicyMode;
use std::collections::HashSet;

const READ_ONLY: &str = "read-only";

pub fn startup(server: &Server) -> &'static str {
    match server.settings.as_ref().map(|s| &s.policy_mode) {
        Some(PolicyMode::Auto | PolicyMode::Ask) => "ask",
        Some(mode) => mode.as_str(),
        None => READ_ONLY,
    }
}

pub fn selected(startup: &'static str, restricted: bool) -> &'static str {
    if restricted { READ_ONLY } else { startup }
}

pub fn list(startup: &'static str, restricted: bool) -> Vec<s::SessionConfigOption> {
    let mut choices = vec![];
    if startup != READ_ONLY {
        let label = match startup {
            "ask" => "Ask before edits and commands",
            "accept-edits" => "Allow edits, block commands",
            _ => "Bypass permissions",
        };
        choices.push(s::SessionConfigSelectOption::new(startup, label));
    }
    choices.push(s::SessionConfigSelectOption::new(READ_ONLY, "Read only"));
    vec![
        s::SessionConfigOption::select(
            "mode",
            "Permissions",
            selected(startup, restricted),
            choices,
        )
        .category(s::SessionConfigOptionCategory::Mode),
    ]
}

pub fn restriction(
    startup: &str,
    id: &s::SessionConfigId,
    value: &s::SessionConfigOptionValue,
) -> Option<bool> {
    let s::SessionConfigOptionValue::Id { value, .. } = value else {
        return None;
    };
    match (id.0.as_ref(), value.0.as_ref()) {
        ("mode", READ_ONLY) => Some(true),
        ("mode", value) if value == startup => Some(false),
        _ => None,
    }
}

// Initial options are preferences. Reject malformed sets as a whole but
// ignore stale choices, even though a live set of the same value is invalid.
pub fn initial(startup: &str, entries: &[s::InitialSessionConfigOption]) -> Result<Option<bool>> {
    let mut ids = HashSet::new();
    let mut mode = None;
    for entry in entries {
        if !ids.insert(&entry.config_id.0) {
            return Err(invalid("Duplicate configId"));
        }
        if !matches!(
            entry.value,
            s::SessionConfigOptionValue::Id { .. } | s::SessionConfigOptionValue::Boolean { .. }
        ) {
            return Err(invalid("Unsupported configuration value type"));
        }
        if let Some(value) = restriction(startup, &entry.config_id, &entry.value) {
            mode = Some(value);
        }
    }
    Ok(mode)
}

pub async fn inspect(
    server: &Server,
    request: s::SessionOptionsRequest,
) -> Result<s::SessionOptionsResponse> {
    let (cwd, _) = discovery::roots(&request.cwd, &request.additional_directories)?;
    let mut restricted = false;
    if let Some(id) = request.session_id {
        discovery::check_workspace(server, &id, &cwd).await?;
        restricted = server.access(&id).is_some_and(|a| a.read_only);
    }
    Ok(s::SessionOptionsResponse::new()
        .config_options(list(startup(server), restricted))
        .available_commands(commands::available()))
}
