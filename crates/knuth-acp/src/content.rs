//! Convert model inputs without dereferencing any client-supplied URI.
//! Echo and replay always use the original typed blocks, including metadata.
use super::{invalid, s};
use agent_client_protocol::Result;
use ai::{UserContent, UserContentBlock as Block};
use base64::{Engine, engine::general_purpose::STANDARD};
use knuth_core::ClientSubmission;

const SOURCE: &str = "acp.v2";

pub struct Input {
    pub content: UserContent,
    pub submission: ClientSubmission,
}

impl Input {
    pub fn parse(request: s::PromptRequest, images: bool) -> Result<Self> {
        if request.prompt.is_empty() {
            return Err(invalid("prompt must contain at least one content block"));
        }
        let mut blocks = Vec::new();
        for block in &request.prompt {
            let text = match block {
                s::ContentBlock::Text(t) => t.text.clone(),
                s::ContentBlock::ResourceLink(link) => {
                    format!("\n[Resource: {} <{}>]\n", link.name, link.uri)
                }
                s::ContentBlock::Resource(resource) => match &resource.resource {
                    s::EmbeddedResourceResource::TextResourceContents(r) => {
                        format!("\n[Embedded resource: {}]\n{}\n", r.uri, r.text)
                    }
                    s::EmbeddedResourceResource::BlobResourceContents(r) => {
                        let bytes = STANDARD
                            .decode(&r.blob)
                            .map_err(|_| invalid("Invalid base64 resource"))?;
                        match String::from_utf8(bytes) {
                            Ok(text) => format!("\n[Embedded resource: {}]\n{text}\n", r.uri),
                            Err(_) => {
                                format!("\n[Embedded resource: {} (base64)]\n{}\n", r.uri, r.blob)
                            }
                        }
                    }
                    _ => return Err(invalid("Unsupported resource content")),
                },
                s::ContentBlock::Image(image) if images => {
                    if !image.mime_type.0.starts_with("image/")
                        || image.data.is_empty()
                        || STANDARD.decode(&image.data).is_err()
                    {
                        return Err(invalid("Expected a base64 image with an image MIME type"));
                    }
                    blocks.push(Block::Image(ai::ImageContent {
                        data: image.data.clone(),
                        mime_type: image.mime_type.0.to_string(),
                    }));
                    continue;
                }
                _ => return Err(invalid("Unsupported prompt content type")),
            };
            if let Some(Block::Text(previous)) = blocks.last_mut() {
                previous.text.push_str(&text);
            } else {
                blocks.push(Block::text(text));
            }
        }
        let original =
            serde_json::to_value(request.prompt).map_err(|_| invalid("Invalid prompt"))?;
        Ok(Self {
            content: UserContent::Blocks(blocks),
            submission: ClientSubmission {
                source: SOURCE.into(),
                idempotency_key: request.idempotency_key.map(|k| k.as_str().to_string()),
                original,
            },
        })
    }
}

pub fn original(
    content: &UserContent,
    submission: Option<&ClientSubmission>,
) -> (Vec<s::ContentBlock>, Option<String>) {
    if let Some(data) = submission.filter(|data| data.source == SOURCE) {
        let blocks =
            serde_json::from_value(data.original.clone()).unwrap_or_else(|_| model_blocks(content));
        (blocks, data.idempotency_key.clone())
    } else {
        (model_blocks(content), None)
    }
}

pub fn model_blocks(content: &UserContent) -> Vec<s::ContentBlock> {
    match content {
        UserContent::Text(t) => vec![t.clone().into()],
        UserContent::Blocks(blocks) => blocks
            .iter()
            .map(|block| match block {
                Block::Text(t) => t.text.clone().into(),
                Block::Image(i) => s::ContentBlock::Image(s::ImageContent::new(
                    i.data.clone(),
                    i.mime_type.clone(),
                )),
            })
            .collect(),
    }
}
