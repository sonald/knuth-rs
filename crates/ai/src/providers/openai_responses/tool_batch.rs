//! Evidence for client function calls in one Responses stream. A failed check
//! terminates the consumer, so later events cannot repair a rejected batch.
use super::{
    AssistantMessage, AssistantMessageEvent, AssistantMessageEventSender, ContentBlock, HashMap,
    HashSet, Map, ToolCall, Value, responses_tool_call_id,
};

type Check<T = ()> = Result<T, &'static str>;

#[derive(Default)]
pub(super) struct ToolBatch {
    // Output positions also include messages and reasoning. Assistant content
    // indices are assigned in arrival order and need not equal these positions.
    calls: HashMap<usize, Call>,
    positions: HashSet<usize>,
    items: HashMap<String, usize>,
    call_ids: HashSet<String>,
}

struct Call {
    item_id: String,
    call_id: String,
    content: usize,
    phase: Phase,
}

enum Phase {
    // None means no fragments. Even a single empty delta is evidence.
    Collecting(Option<String>),
    ArgumentsDone,
    Closed,
    // A JSON prefix is never executable. Check it against the item and
    // response snapshots before accepting an explicit output-limit stop.
    TruncatedArguments(String),
    TruncatedItem(String),
}

fn required<'a>(v: &'a Value, key: &str) -> Check<&'a str> {
    v[key]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("missing function call field")
}

fn position(v: &Value) -> Check<usize> {
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or("invalid output_index")
}

impl Call {
    fn tool<'a>(&self, partial: &'a AssistantMessage) -> &'a ToolCall {
        // The slot is allocated together with the Call and content only appends.
        let ContentBlock::ToolCall(tool) = &partial.content[self.content] else {
            unreachable!()
        };
        tool
    }

    fn check_identity(&self, item: &Value, partial: &AssistantMessage) -> Check {
        if item["id"] != self.item_id
            || item["call_id"] != self.call_id
            || item["name"] != self.tool(partial).name
        {
            return Err("inconsistent function call");
        }
        Ok(())
    }

    fn check_item(&self, item: &Value, partial: &AssistantMessage) -> Check<Map<String, Value>> {
        self.check_identity(item, partial)?;
        if item.get("status").is_some_and(|s| s != "completed") {
            return Err("incomplete function call");
        }
        arguments(item)
    }

    fn accept(
        &mut self,
        partial: &mut AssistantMessage,
        args: Map<String, Value>,
        next: Phase,
    ) -> Check {
        let ContentBlock::ToolCall(tool) = &mut partial.content[self.content] else {
            unreachable!()
        };
        match &self.phase {
            Phase::Collecting(Some(raw)) if parse_object(raw)? != args => {
                return Err("function arguments disagree with fragments");
            }
            Phase::ArgumentsDone if !matches!(next, Phase::Closed) || tool.arguments != args => {
                return Err("repeated or conflicting arguments.done");
            }
            Phase::Closed | Phase::TruncatedArguments(_) | Phase::TruncatedItem(_) => {
                return Err("function call already closed");
            }
            _ => {}
        }
        tool.arguments = args;
        self.phase = next;
        Ok(())
    }
}

impl ToolBatch {
    pub(super) fn add(
        &mut self,
        p: &Value,
        partial: &mut AssistantMessage,
        sender: &mut AssistantMessageEventSender,
    ) -> Check {
        let item = &p["item"];
        let tool = item["type"] == "function_call";
        let Some(index) = p.get("output_index") else {
            if tool {
                return Err("missing function output_index");
            }
            return Ok(());
        };
        let index = position(index)?;
        if !self.positions.insert(index) && (tool || self.calls.contains_key(&index)) {
            return Err("duplicate output_index");
        }
        if let Some(id) = item["id"].as_str()
            && let Some(previous) = self.items.insert(id.into(), index)
            && (tool || self.calls.contains_key(&previous))
        {
            return Err("duplicate output item id");
        }
        if !tool {
            return Ok(());
        }
        let item_id = required(item, "id")?;
        let call_id = required(item, "call_id")?;
        let name = required(item, "name")?;
        // Result serialization splits the composite ID at the first pipe.
        if call_id.contains('|') || !self.call_ids.insert(call_id.into()) {
            return Err("ambiguous function call_id");
        }
        let seed = match item.get("arguments") {
            None => None,
            Some(v) => {
                let raw = v.as_str().ok_or("invalid initial function arguments")?;
                (!raw.is_empty()).then(|| raw.to_owned())
            }
        };
        let content = partial.content.len();
        self.calls.insert(
            index,
            Call {
                item_id: item_id.into(),
                call_id: call_id.into(),
                content,
                phase: Phase::Collecting(seed),
            },
        );
        partial.content.push(ContentBlock::ToolCall(ToolCall {
            id: responses_tool_call_id(call_id, Some(item_id)),
            name: name.into(),
            arguments: Map::new(),
            thought_signature: None,
        }));
        sender.push(AssistantMessageEvent::ToolCallStart {
            content_index: content,
            partial: partial.clone(),
        });
        Ok(())
    }

    fn lookup(&mut self, p: &Value, partial: &AssistantMessage) -> Check<&mut Call> {
        let index = match p.get("output_index") {
            Some(n) => position(n)?,
            None => {
                let id = if p.get("item_id").is_some() {
                    required(p, "item_id")?
                } else {
                    required(&p["item"], "id")?
                };
                *self.items.get(id).ok_or("unknown function item_id")?
            }
        };
        let call = self
            .calls
            .get_mut(&index)
            .ok_or("unknown function output_index")?;
        if p.get("item_id").is_some_and(|v| v != &call.item_id)
            || p.get("name").is_some_and(|v| v != &call.tool(partial).name)
            || p.get("call_id").is_some_and(|v| v != &call.call_id)
        {
            return Err("conflicting function identity");
        }
        Ok(call)
    }

    pub(super) fn delta(
        &mut self,
        p: &Value,
        partial: &AssistantMessage,
        sender: &mut AssistantMessageEventSender,
    ) -> Check {
        let call = self.lookup(p, partial)?;
        let Phase::Collecting(buf) = &mut call.phase else {
            return Err("late function argument delta");
        };
        let delta = p["delta"]
            .as_str()
            .ok_or("invalid function argument delta")?;
        buf.get_or_insert_default().push_str(delta);
        sender.push(AssistantMessageEvent::ToolCallDelta {
            content_index: call.content,
            delta: delta.into(),
            partial: partial.clone(),
        });
        Ok(())
    }

    pub(super) fn arguments_done(&mut self, p: &Value, partial: &mut AssistantMessage) -> Check {
        let call = self.lookup(p, partial)?;
        let raw = required(p, "arguments")?;
        match serde_json::from_str::<Unique>(raw) {
            Ok(Unique(Value::Object(args))) => call.accept(partial, args, Phase::ArgumentsDone),
            Err(e)
                if e.is_eof()
                    && matches!(&call.phase, Phase::Collecting(buf)
                        if buf.as_deref().is_none_or(|fragments| fragments == raw)) =>
            {
                call.phase = Phase::TruncatedArguments(raw.into());
                Ok(())
            }
            _ => Err("expected a complete JSON object with unique keys"),
        }
    }

    pub(super) fn close(
        &mut self,
        p: &Value,
        partial: &mut AssistantMessage,
        sender: &mut AssistantMessageEventSender,
    ) -> Check {
        let call = self.lookup(p, partial)?;
        if p["item"]["status"] == "incomplete" {
            let item = &p["item"];
            call.check_identity(item, partial)?;
            let raw = required(item, "arguments")?;
            match &call.phase {
                Phase::TruncatedArguments(prefix) if prefix == raw => {}
                Phase::ArgumentsDone if parse_object(raw)? == call.tool(partial).arguments => {}
                _ => return Err("inconsistent incomplete function call"),
            }
            call.phase = Phase::TruncatedItem(raw.into());
            return Ok(());
        }
        let args = call.check_item(&p["item"], partial)?;
        call.accept(partial, args, Phase::Closed)?;
        sender.push(AssistantMessageEvent::ToolCallEnd {
            content_index: call.content,
            tool_call: call.tool(partial).clone(),
            partial: partial.clone(),
        });
        Ok(())
    }

    pub(super) fn validate(
        &self,
        response: &Value,
        partial: &AssistantMessage,
        status: &str,
    ) -> Check {
        let mut truncated = false;
        for call in self.calls.values() {
            match call.phase {
                Phase::Closed => {}
                Phase::TruncatedItem(_) => truncated = true,
                _ => return Err("unclosed function call"),
            }
        }
        if truncated {
            if status != "incomplete"
                || response["status"] != "incomplete"
                || response["incomplete_details"]["reason"] != "max_output_tokens"
                || !response["output"].is_array()
            {
                return Err("unconfirmed output limit in function call");
            }
        } else if !self.calls.is_empty()
            && (status != "completed"
                || response.get("status").is_some_and(|s| s != status)
                || !response.is_object())
        {
            return Err("incomplete response with function calls");
        }
        // Some endpoints omit output. An explicitly supplied array must account
        // for the entire batch, even when one side contains no calls.
        if let Some(output) = response.get("output") {
            let mut count = 0;
            for (index, item) in output
                .as_array()
                .ok_or("invalid response output")?
                .iter()
                .enumerate()
            {
                if item["type"] != "function_call" {
                    continue;
                }
                let call = self
                    .calls
                    .get(&index)
                    .ok_or("unexpected function in response output")?;
                if let Phase::TruncatedItem(prefix) = &call.phase {
                    call.check_identity(item, partial)?;
                    if item["status"] != "incomplete" || item["arguments"] != *prefix {
                        return Err("conflicting incomplete function snapshot");
                    }
                } else if call.check_item(item, partial)? != call.tool(partial).arguments {
                    return Err("conflicting final function arguments");
                }
                count += 1;
            }
            if count != self.calls.len() {
                return Err("missing function in response output");
            }
        }
        Ok(())
    }
}

fn arguments(v: &Value) -> Check<Map<String, Value>> {
    parse_object(required(v, "arguments")?)
}

fn parse_object(raw: &str) -> Check<Map<String, Value>> {
    match serde_json::from_str::<Unique>(raw) {
        Ok(Unique(Value::Object(map))) => Ok(map),
        _ => Err("expected a complete JSON object with unique keys"),
    }
}

// serde_json::Value normally keeps the last occurrence of a key. Reject
// duplicates while reading each argument object, including nested objects.
struct Unique(Value);
impl<'de> serde::Deserialize<'de> for Unique {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Reader;
        impl<'de> serde::de::Visitor<'de> for Reader {
            type Value = Unique;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("JSON with unique keys")
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(
                self,
                mut input: M,
            ) -> Result<Unique, M::Error> {
                let mut obj = Map::new();
                while let Some((key, Unique(value))) = input.next_entry::<String, Unique>()? {
                    if obj.insert(key, value).is_some() {
                        return Err(serde::de::Error::custom("duplicate key"));
                    }
                }
                Ok(Unique(Value::Object(obj)))
            }
            fn visit_seq<S: serde::de::SeqAccess<'de>>(
                self,
                mut input: S,
            ) -> Result<Unique, S::Error> {
                let mut array = Vec::new();
                while let Some(Unique(v)) = input.next_element()? {
                    array.push(v);
                }
                Ok(Unique(Value::Array(array)))
            }
            fn visit_bool<E>(self, v: bool) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_str<E>(self, v: &str) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_f64<E>(self, v: f64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_unit<E>(self) -> Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
        }
        d.deserialize_any(Reader)
    }
}

#[test]
fn duplicate_argument_keys_are_rejected_at_any_depth() {
    assert!(parse_object(r#"{"a":[{"b":1,"\u0062":2}]}"#).is_err());
}
