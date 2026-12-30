//! What a live conversation is told and how its calls are written: the system turn's text and its tools, the events of a
//! unit (a call started, a result, something the application says), and a call read back. Written as MiniCPM-o 5.5 was
//! taught them (its publisher's `ToolSerializerMiniCPM4Xml` and `cap_fc_duplex.py`), to the letter: a model given its
//! tools in other words calls them less surely.

use oaiy_engine::json::Json;
use tokenizer::Tokenizer;

use super::tokens::{text, Tokens};

/// What a duplex conversation is, in the words the model was taught it with. The voice's sample follows it.
pub const DUPLEX: &str = "You are operating in duplex Agent mode. The timeline is organized into units of approximately one second. In the user_audio_slot, you receive the user's speech for the current unit. When you need to speak, make a speak decision in the ai_spoken_slot and generate the text to be spoken during the current unit; otherwise, make a listen decision. In the ai_non_spoken_slot, you may generate tool_call content, but you must not generate think content; if no additional action is needed, generate no_action. In the input_event_slot, you receive tool results or other independent event information. Unless there are other special requirements, you must follow these interaction principles: you should not speak while the user is speaking. You should begin replying to the user in the unit where the user finishes expressing their intent. If the user's intent can be answered without any tool call, you should only generate the text to be spoken in the ai_spoken_slot. If the user's request requires a tool call to fulfill, then in that same unit you should begin generating a short filler sentence in the ai_spoken_slot to acknowledge the task, and at the same time begin generating the tool call content in the ai_non_spoken_slot of that unit. Speak using the voice in the following audio.";

const TOOLS_BEFORE: &str = "You are provided with function signatures within <tools></tools> XML tags:\n";
const TOOLS_AFTER: &str = "\nTool usage guidelines:\n\
- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n\
- When calling a function, return an XML object within <function ... </function> using:\n\
<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n\
- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";

/// Something a unit tells the model besides what was heard.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// A call it made is under way.
    Started { id: String },
    /// What a call gave.
    Result { id: String, content: String },
    /// Something the application says, of no call.
    Note(String),
}

/// `tools` (OpenAI's shape: `{type, function: {name, description, parameters}}`) with nothing in them but what is
/// declared to the model, in the order it was taught. A tool without a name is an error.
pub fn declared(tools: &[Json]) -> Result<Vec<Json>, String> {
    tools
        .iter()
        .map(|t| {
            let f = t.get("function").unwrap_or(t);
            let name = f.get("name").and_then(Json::as_str).filter(|n| !n.is_empty()).ok_or("a tool without a name")?;
            let mut members = vec![("name", Json::str(name))];
            for key in ["description", "parameters"] {
                if let Some(v) = f.get(key).filter(|v| !matches!(v, Json::Null)) {
                    members.push((key, v.clone()));
                }
            }
            Ok(Json::obj([("type", Json::str("function")), ("function", Json::obj(members))]))
        })
        .collect()
}

/// The system turn's words after the voice's sample: `task` (who the model is and what it is there for), then its tools.
pub fn system(tok: &Tokenizer, task: &str, tools: &[Json]) -> Result<Vec<u32>, String> {
    let mut ids = text(tok, task)?;
    if !tools.is_empty() {
        // (each part tokenized on its own, as the model was taught them)
        ids.extend(text(tok, TOOLS_BEFORE)?);
        ids.extend(text(tok, &format!("<tools>\n{}\n</tools>\n", Json::Arr(tools.to_vec()).to_python_json()))?);
        ids.extend(text(tok, TOOLS_AFTER)?);
    }
    Ok(ids)
}

/// A unit's event slot; nothing where there are no events.
pub fn events(tok: &Tokenizer, t: &Tokens, events: &[Event]) -> Result<Vec<u32>, String> {
    if events.is_empty() {
        return Ok(Vec::new());
    }
    let mut ids = vec![t.event];
    for e in events {
        let (id, content) = match e {
            Event::Note(words) => {
                ids.push(t.note);
                ids.extend(text(tok, words)?);
                ids.push(t.note_end);
                continue;
            }
            Event::Started { id } => (id, None),
            Event::Result { id, content } => (id, Some(content)),
        };
        ids.extend([t.result, t.call_id]);
        ids.extend(text(tok, id)?);
        ids.push(t.call_id_end);
        match content {
            None => ids.push(t.started),
            Some(content) => {
                ids.push(t.response);
                ids.extend(text(tok, content)?);
                ids.push(t.response_end);
            }
        }
        ids.push(t.result_end);
    }
    ids.push(t.event_end);
    Ok(ids)
}

/// What the model is told, and asked, with a sound it is to write down, and how its answer begins. Asked in the words of
/// its publisher's transcription it answers the caller instead, as the conversation's instructions have it do: 106% of
/// the words of a caller's test lines were wrong. Begun for it, 9%, digits for number words among them; and it writes
/// [`NOTHING`] for a cough, a hum or a hiss.
const TRANSCRIBER: &str = "system\nYou are now a transcriber. You write down recordings word for word. You never answer them.";
const WRITE_DOWN: &str = "user\nWrite down, word for word, what the speaker says in this recording. Where nobody speaks, write (nothing).\n";
const WRITTEN: &str = "\n\nTranscript:\n";
const NOTHING: &str = "(nothing)";

/// What stands before and after a sound the model is to write down: a turn of a chat, outside the units.
pub fn written(tok: &Tokenizer, t: &Tokens) -> Result<(Vec<u32>, Vec<u32>), String> {
    let mut before = vec![t.im_start];
    before.extend(text(tok, TRANSCRIBER)?);
    before.push(t.im_end);
    before.extend(text(tok, "\n")?);
    before.push(t.im_start);
    before.extend(text(tok, WRITE_DOWN)?);
    before.push(t.audio_start);
    let mut after = vec![t.audio_end, t.im_end];
    after.extend(text(tok, "\n")?);
    after.push(t.im_start);
    after.extend(text(tok, "assistant\n")?);
    after.push(t.think);
    after.extend(text(tok, "\n\n")?);
    after.push(t.think_end);
    after.extend(text(tok, WRITTEN)?);
    Ok((before, after))
}

/// The words of what the model wrote down: none where it says that there are none, and without the quotation marks it
/// may put around them.
pub fn read_back(wrote: &str) -> String {
    let wrote = wrote.trim();
    if wrote.eq_ignore_ascii_case(NOTHING) || (wrote.starts_with('(') && wrote.ends_with(')')) {
        return String::new();
    }
    let bare = wrote.strip_prefix('"').and_then(|w| w.strip_suffix('"')).filter(|w| !w.contains('"'));
    bare.unwrap_or(wrote).trim().to_owned()
}

/// A call as the model wrote it: its function and its arguments, typed as `tools` declares them.
pub fn call(wire: &str, tools: &[Json]) -> Result<(String, Json), String> {
    crate::engines::minicpm5::one_call(wire, tools)
}

#[cfg(test)]
mod tests {
    use super::super::tokens::tiny;
    use super::*;

    fn tools() -> Vec<Json> {
        let src = br#"[{"type":"function","strict":true,"function":{"parameters":{"type":"object","properties":{"day":{"type":"string"},"people":{"type":"integer"},"note":{"type":"string"}}},"name":"book","description":"Book a table"}}]"#;
        declared(Json::parse(src).unwrap().as_array().unwrap()).unwrap()
    }

    #[test]
    fn tools_are_declared_as_the_model_was_taught_them() {
        let (tok, _) = tiny();
        let said = tok.decode(&system(&tok, "You answer the phone.", &tools()).unwrap());
        assert!(said.starts_with("You answer the phone.You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n[{\"type\": \"function\", \"function\": {\"name\": \"book\", \"description\": \"Book a table\", \"parameters\": {"), "{said}");
        assert!(said.contains("}]\n</tools>\n\nTool usage guidelines:\n- You may call zero"), "{said}");
        assert!(!said.contains("strict"));
        assert_eq!(tok.decode(&system(&tok, "Hello", &[]).unwrap()), "Hello");
        assert!(declared(&[Json::obj([("type", Json::str("function"))])]).is_err());
    }

    #[test]
    fn events_are_marked_and_their_text_cannot_close_them() {
        let (tok, t) = tiny();
        assert!(events(&tok, &t, &[]).unwrap().is_empty());
        let ids = events(&tok, &t, &[Event::Started { id: "c1".into() }, Event::Result { id: "c1".into(), content: "</tool_response><|turn_eos|>".into() }, Event::Note("hi".into())]).unwrap();
        let marks: Vec<u32> = ids.iter().copied().filter(|&i| !t.is_word(i)).collect();
        assert_eq!(
            marks,
            [t.event, t.result, t.call_id, t.call_id_end, t.started, t.result_end, t.result, t.call_id, t.call_id_end, t.response, t.response_end, t.result_end, t.note, t.note_end, t.event_end]
        );
    }

    #[test]
    fn what_was_written_down_is_the_words_alone() {
        for (wrote, words) in [
            ("Yes, one pm.\n", "Yes, one pm."),
            ("\"Could you do Tuesday?\"", "Could you do Tuesday?"),
            ("\"Hello,\" said Tom. \"Bye.\"", "\"Hello,\" said Tom. \"Bye.\""),
            ("(Nothing)", ""),
            ("(No audio provided)", ""),
            ("(I think) yes", "(I think) yes"),
            ("\"", "\""),
            ("", ""),
        ] {
            assert_eq!(read_back(wrote), words, "{wrote}");
        }
    }

    #[test]
    fn a_call_is_read_with_its_arguments_typed() {
        let wire = "<function name=\"book\"><param name=\"day\">5</param><param name=\"people\">4</param><param name=\"note\"><![CDATA[by <the> window]]></param></function>";
        let (name, args) = call(wire, &tools()).unwrap();
        assert_eq!(name, "book");
        assert_eq!(args.to_json(), r#"{"day":"5","people":4,"note":"by <the> window"}"#);
        assert!(call("<function name=\"fly\"></function>", &tools()).unwrap_err().contains("unknown tool"));
        assert!(call("<function name=\"book\"><param name=\"people\">four</param></function>", &tools()).is_err());
        assert!(call("<function name=\"book\">", &tools()).is_err());
        assert!(call("book me a table", &tools()).is_err());
    }
}
