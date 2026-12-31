//! Earlier clients could commit malformed media or empty prompts. One such
//! message makes the provider reject every subsequent request, even on resume.
use ai::{Message, UserContent, UserContentBlock as Block};
use async_trait::async_trait;
use knuth_agent::hooks::{
    ContextEdit, ContextEditData, ContextHook, ContextPatch, ContextView, HookContext, HookError,
};
use knuth_core::ids::{HookId, SessionId};
use std::collections::HashMap;
use tokio::sync::Mutex;

#[derive(Default)]
pub(crate) struct PromptHistory {
    id: HookId,
    // The committed conversation is append-only. Don't retain image data or
    // decode the entire history again on each tool step.
    valid: Mutex<HashMap<(SessionId, usize), bool>>,
}

#[async_trait]
impl ContextHook for PromptHistory {
    fn id(&self) -> HookId {
        self.id
    }

    async fn transform(
        &self,
        ctx: &HookContext,
        view: &ContextView<'_>,
    ) -> Result<ContextPatch, HookError> {
        let mut patch = ContextPatch::default();
        let messages = &view.snapshot.messages;
        let Some(current) = messages.iter().rposition(|m| matches!(m, Message::User(_))) else {
            return Ok(patch);
        };
        for (message_id, message) in messages[..current].iter().enumerate() {
            let Message::User(user) = message else {
                continue;
            };
            let key = (ctx.session_id, message_id);
            if let Some(content) = self.replacement(key, &user.content).await {
                patch.edits.push(ContextEdit {
                    message_id,
                    edit: ContextEditData::UserMessageEdit(content),
                });
            }
        }
        Ok(patch)
    }
}

impl PromptHistory {
    async fn replacement(
        &self,
        key: (SessionId, usize),
        content: &UserContent,
    ) -> Option<UserContent> {
        let omitted = || {
            UserContent::Text(
                "[Earlier input omitted because it was empty or contained an invalid image.]"
                    .into(),
            )
        };
        let parts = match content {
            UserContent::Text(text) => return text.trim().is_empty().then(omitted),
            UserContent::Blocks(parts) => parts,
        };
        // Never run an old instruction that was rejected with its attachment.
        if parts.iter().any(|b| matches!(b, Block::Image(_)))
            && !self.valid_images(key, parts).await
        {
            return Some(omitted());
        }
        let blank = |b: &Block| matches!(b, Block::Text(t) if t.text.trim().is_empty());
        if parts.iter().all(blank) {
            return Some(omitted());
        }
        parts
            .iter()
            .any(blank)
            .then(|| UserContent::Blocks(parts.iter().filter(|p| !blank(p)).cloned().collect()))
    }

    async fn valid_images(&self, key: (SessionId, usize), parts: &[Block]) -> bool {
        if let Some(valid) = self.valid.lock().await.get(&key) {
            return *valid;
        }
        let images: Vec<_> = parts
            .iter()
            .filter_map(|part| match part {
                Block::Image(i) => Some(i.clone()),
                Block::Text(_) => None,
            })
            .collect();
        let valid = tokio::task::spawn_blocking(move || {
            images
                .iter()
                .all(|image| knuth_agent::validate_prompt_image(image).is_ok())
        })
        .await
        .unwrap_or(false);
        self.valid.lock().await.insert(key, valid);
        valid
    }
}
