use super::command::{self, Program};
use ai::Tool;
use async_trait::async_trait;
#[cfg(test)]
use knuth_core::ToolOutcome;
use once_cell::sync::Lazy;
use tokio_util::sync::CancellationToken;

use crate::{ToolCapabilities, ToolDescription, ToolError};

use super::{AgentTool, ToolInput, ToolResult, required_string};

pub struct PythonTool {}

#[async_trait]
impl AgentTool for PythonTool {
    fn schema(&self) -> &Tool {
        &PYTHON_SCHEMA
    }

    fn description(&self) -> ToolDescription {
        ToolDescription {
            id: (&PYTHON_SCHEMA.name).into(),
            introduction: None,
            capabilities: ToolCapabilities::ALL,
        }
    }

    async fn execute(
        &self,
        input: ToolInput,
        cancel_token: CancellationToken,
    ) -> Result<ToolResult, ToolError> {
        self.execute_in(std::path::Path::new("."), input, cancel_token, None)
            .await
    }

    async fn execute_in(
        &self,
        workspace: &std::path::Path,
        input: ToolInput,
        cancel_token: CancellationToken,
        progress: Option<&crate::ToolProgress>,
    ) -> Result<ToolResult, ToolError> {
        let code = required_string(&input, "code")?;

        command::run(Program::Python, workspace, code, cancel_token, |text| {
            if let Some(progress) = progress {
                progress.report(text);
            }
        })
        .await
    }
}

static PYTHON_SCHEMA: Lazy<Tool> = Lazy::new(|| Tool {
    name: "python_exec".to_string(),
    description: include_str!("descriptions/python.md").trim().to_string(),
    parameters: serde_json::json!({
        "type": "object",
        "properties": { "code": { "type": "string" } },
        "required": ["code"],
        "additionalProperties": false
    }),
});

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn python_reports_cancelled() {
        let cancel = CancellationToken::new();
        cancel.cancel();
        let mut input = ToolInput::new();
        input.insert("code".to_string(), "import time; time.sleep(10)".into());

        let result = PythonTool {}.execute(input, cancel).await.unwrap();

        assert!(matches!(result.outcome, ToolOutcome::Cancelled));
        assert!(
            result.content.contains("cancelled"),
            "content={}",
            result.content
        );
    }

    #[tokio::test]
    async fn python_returns_stdout() {
        let mut input = ToolInput::new();
        input.insert("code".to_string(), "print('python-ok')".into());

        let result = PythonTool {}
            .execute(input, CancellationToken::new())
            .await
            .unwrap();

        assert!(matches!(result.outcome, ToolOutcome::ExecSuccess));
        let content = result.content;
        assert!(content.contains("python-ok"), "content={content}");
    }
}
