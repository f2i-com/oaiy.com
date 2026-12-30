//! Asking a provider for pictures: made from words, or out of other pictures. Each company has its own way of being asked
//! for them, and all of them answer in OpenAI's: `data`, each with its picture in base64. The key is added here, as the
//! chat's is (`gateway`), and never leaves this computer but for the provider it is of.

use base64::Engine as _;
use serde_json::{json, Value};

use super::egress;
use super::gateway::{apply_auth, read_capped_with_limit, says_busy, unsent, with_json_body, ChatFailure, GatewayError};
use super::providers::{AiProvider, Protocol};
use super::routes::ENGINE_PROVIDER_ID;

/// The most an answer with pictures in it may hold: four large ones, in base64.
pub(crate) const MAX_ANSWER: u64 = 128 << 20;

/// The pictures that are wanted.
pub(crate) struct Wanted<'a> {
    /// The model's name; empty for the one an OAIY's engine has chosen.
    pub model: &'a str,
    pub prompt: &'a str,
    /// The pictures to make them out of, as `data:` URLs; none, and they are made from the words alone.
    pub images: &'a [String],
    /// `<width>x<height>`.
    pub size: Option<&'a str>,
    pub count: u32,
}

/// Pictures as they came, and the model that says it made them (a company need not say).
#[derive(Debug)]
pub(crate) struct Made {
    pub pictures: Vec<Vec<u8>>,
    pub model: Option<String>,
}

/// How a server is asked.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    /// An OAIY's engines: OpenAI's fields, and nothing is kept of it there.
    Engine,
    /// OpenAI itself, which refuses the field for the format and takes the pictures to change as JSON.
    OpenAi,
    /// OpenRouter's own route for every vendor's picture models.
    OpenRouter,
    /// Anyone else who speaks OpenAI's: pictures to change are sent as files, as its clients have always sent them.
    Like,
}

impl Way {
    fn of(provider: &AiProvider) -> Way {
        let host = reqwest::Url::parse(&provider.base_url).ok().and_then(|u| u.host_str().map(str::to_ascii_lowercase)).unwrap_or_default();
        match host.as_str() {
            _ if provider.id == ENGINE_PROVIDER_ID => Way::Engine,
            "api.openai.com" => Way::OpenAi,
            "openrouter.ai" => Way::OpenRouter,
            _ => Way::Like,
        }
    }

    fn path(self, wanted: &Wanted) -> &'static str {
        match (self, wanted.images.is_empty()) {
            (Way::OpenRouter, _) => "/v1/images",
            (_, true) => "/v1/images/generations",
            (_, false) => "/v1/images/edits",
        }
    }

    fn body(self, wanted: &Wanted) -> Value {
        let mut body = json!({ "prompt": wanted.prompt, "n": wanted.count });
        if !wanted.model.is_empty() {
            body["model"] = json!(wanted.model);
        }
        if let Some(size) = wanted.size {
            body["size"] = json!(size);
        }
        if self != Way::OpenAi {
            body["response_format"] = json!("b64_json");
        }
        if self == Way::Engine {
            body["incognito"] = json!(true);
        }
        if !wanted.images.is_empty() {
            match self {
                Way::OpenRouter => body["input_references"] = wanted.images.iter().map(|url| json!({ "type": "image_url", "image_url": { "url": url } })).collect(),
                _ => body["images"] = wanted.images.iter().map(|url| json!({ "image_url": url })).collect(),
            }
        }
        body
    }
}

/// What an OAIY's engines are asked, and below which route of their gateway: for a paired computer's, which is reached
/// another way.
pub(crate) fn for_engines(wanted: &Wanted) -> (&'static str, Value) {
    (Way::Engine.path(wanted), Way::Engine.body(wanted))
}

/// Ask `provider` for pictures and wait for all of them. Dropping the future drops the request, and an OAIY's engine then
/// stops making them. `direct`: not through the computer's proxy.
pub(crate) async fn pictures_told(provider: &AiProvider, wanted: &Wanted<'_>, direct: bool) -> Result<Made, ChatFailure> {
    if provider.protocol == Protocol::Anthropic {
        return Err(ChatFailure::NotSent(GatewayError::BadRequest(format!("{} makes no pictures", provider.name))));
    }
    let way = Way::of(provider);
    let bad = |e: String| ChatFailure::NotSent(GatewayError::BadRequest(e));
    let target = egress::target(&provider.base_url, way.path(wanted), provider.allow_local).await.map_err(bad)?;
    let client = egress::patient_client(direct || provider.allow_local, &target).map_err(bad)?;
    let call = client.post(target.url.clone());
    let call = match way == Way::Like && !wanted.images.is_empty() {
        true => {
            let (kind, form) = form(&way.body(wanted), wanted.images).map_err(bad)?;
            call.header(reqwest::header::CONTENT_TYPE, kind).body(form)
        }
        false => with_json_body(call, &way.body(wanted)).map_err(ChatFailure::NotSent)?,
    };
    let answer = apply_auth(call, provider, provider.api_key.as_deref()).send().await.map_err(unsent)?;
    let status = answer.status().as_u16();
    let bytes = read_capped_with_limit(answer, MAX_ANSWER).await.map_err(|e| match status {
        200..=299 => ChatFailure::Unknown(e.message().to_string()),
        _ => ChatFailure::Refused { status, detail: String::new(), busy: false },
    })?;
    read_made(status, &bytes)
}

/// The pictures in an answer.
pub(crate) fn read_made(status: u16, bytes: &[u8]) -> Result<Made, ChatFailure> {
    let said: Option<Value> = serde_json::from_slice(bytes).ok();
    if !(200..300).contains(&status) {
        let error = said.as_ref().and_then(|v| v.get("error"));
        let detail = error.and_then(|e| e.as_str().or_else(|| e.get("message")?.as_str())).unwrap_or("").to_string();
        return Err(ChatFailure::Refused { status, detail, busy: said.as_ref().is_some_and(says_busy) });
    }
    let said = said.ok_or_else(|| ChatFailure::Unknown("the answer is no JSON".into()))?;
    let decoded = |one: &Value| {
        let data = one.get("b64_json").and_then(Value::as_str).or_else(|| one.get("url")?.as_str()?.strip_prefix("data:")?.split_once(";base64,").map(|(_, data)| data))?;
        base64::engine::general_purpose::STANDARD.decode(data.trim()).ok()
    };
    let pictures = said.get("data").and_then(Value::as_array).filter(|all| !all.is_empty()).and_then(|all| all.iter().map(decoded).collect::<Option<Vec<_>>>());
    let model = said.get("model").and_then(Value::as_str).map(|m| m.chars().take(256).collect());
    Ok(Made { pictures: pictures.ok_or_else(|| ChatFailure::Unknown("the answer holds no picture".into()))?, model })
}

/// `body`'s fields and the pictures as files, as a browser's form sends them; and what its type is said to be.
fn form(body: &Value, images: &[String]) -> Result<(String, Vec<u8>), String> {
    let edge = format!("oaiy-{}", uuid::Uuid::new_v4().simple());
    let mut form = Vec::new();
    for (name, value) in body.as_object().into_iter().flatten().filter(|(name, _)| *name != "images") {
        let value = value.as_str().map_or_else(|| value.to_string(), str::to_string);
        form.extend(format!("--{edge}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").into_bytes());
    }
    // (one is `image`, as every server knows it; more of them are a list)
    let name = if images.len() == 1 { "image" } else { "image[]" };
    for (i, url) in images.iter().enumerate() {
        let (kind, data) = url.strip_prefix("data:").and_then(|u| u.split_once(";base64,")).ok_or("a picture to change is no data: URL")?;
        let bytes = base64::engine::general_purpose::STANDARD.decode(data).map_err(|e| e.to_string())?;
        let ending = kind.strip_prefix("image/").unwrap_or("png");
        form.extend(format!("--{edge}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"picture-{}.{ending}\"\r\nContent-Type: {kind}\r\n\r\n", i + 1).into_bytes());
        form.extend(bytes);
        form.extend(b"\r\n");
    }
    form.extend(format!("--{edge}--\r\n").into_bytes());
    Ok((format!("multipart/form-data; boundary={edge}"), form))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn provider(id: &str, base_url: &str) -> AiProvider {
        serde_json::from_value(json!({ "id": id, "name": id, "baseUrl": base_url })).unwrap()
    }

    #[test]
    fn each_is_asked_the_way_it_knows() {
        let images = vec!["data:image/png;base64,AAEC".to_string()];
        let make = Wanted { model: "m", prompt: "a cat", images: &[], size: Some("1024x1024"), count: 2 };
        let change = Wanted { images: &images, ..make };
        let asked = |id: &str, base: &str, w: &Wanted| {
            let way = Way::of(&provider(id, base));
            (way.path(w), way.body(w))
        };
        let (path, body) = asked("openai", "https://api.openai.com/v1", &make);
        assert_eq!((path, body), ("/v1/images/generations", json!({ "model": "m", "prompt": "a cat", "n": 2, "size": "1024x1024" })), "its models refuse response_format");
        let (path, body) = asked("openai", "https://api.openai.com/v1", &change);
        assert_eq!((path, &body["images"]), ("/v1/images/edits", &json!([{ "image_url": images[0] }])));
        let (path, body) = asked("openrouter", "https://openrouter.ai/api/v1", &change);
        assert_eq!((path, body["input_references"][0]["image_url"]["url"].as_str()), ("/v1/images", Some(images[0].as_str())));
        let (path, body) = asked("gemini", "https://generativelanguage.googleapis.com/v1beta/openai", &make);
        assert_eq!((path, body["response_format"].as_str()), ("/v1/images/generations", Some("b64_json")));
        let (path, body) = asked(ENGINE_PROVIDER_ID, "http://127.0.0.1:8080", &Wanted { model: "", ..change });
        assert_eq!((path, body.get("model"), &body["incognito"]), ("/v1/images/edits", None, &json!(true)));
        // The addresses they come to.
        for (base, path, whole) in [
            ("https://api.openai.com/v1", "/v1/images/edits", "https://api.openai.com/v1/images/edits"),
            ("https://openrouter.ai/api/v1", "/v1/images", "https://openrouter.ai/api/v1/images"),
            ("https://generativelanguage.googleapis.com/v1beta/openai", "/v1/images/generations", "https://generativelanguage.googleapis.com/v1beta/openai/images/generations"),
        ] {
            assert_eq!(egress::request_url(base, path, false).unwrap().as_str(), whole);
        }
    }

    #[test]
    fn a_form_holds_the_fields_and_the_pictures() {
        let images = vec!["data:image/png;base64,AAEC".to_string(), "data:image/jpeg;base64,AwQ=".to_string()];
        let (kind, form) = form(&json!({ "prompt": "make it blue", "n": 1, "images": "left out" }), &images).unwrap();
        let edge = kind.split_once("boundary=").unwrap().1.to_string();
        let text = String::from_utf8_lossy(&form).into_owned();
        assert!(text.contains("name=\"prompt\"\r\n\r\nmake it blue\r\n") && text.contains("name=\"n\"\r\n\r\n1\r\n") && !text.contains("left out"));
        assert!(text.contains("name=\"image[]\"; filename=\"picture-2.jpeg\"\r\nContent-Type: image/jpeg\r\n\r\n\u{3}\u{4}\r\n"), "{text}");
        assert!(text.ends_with(&format!("--{edge}--\r\n")));
    }

    #[test]
    fn an_answer_is_its_pictures_or_why_there_are_none() {
        let made = read_made(200, br#"{"model":"m-1","data":[{"b64_json":"AAEC"},{"url":"data:image/png;base64,AwQ="}]}"#).unwrap();
        assert_eq!((made.pictures, made.model.as_deref()), (vec![vec![0, 1, 2], vec![3, 4]], Some("m-1")));
        for none in [r#"{"data":[]}"#, r#"{"data":[{"url":"https://example.com/a.png"}]}"#, "<html>"] {
            assert!(matches!(read_made(200, none.as_bytes()), Err(ChatFailure::Unknown(_))), "{none}");
        }
        for (said, words) in [(r#"{"error":"no such model"}"#, "no such model"), (r#"{"error":{"message":"too large"}}"#, "too large"), ("<html>", "")] {
            assert!(matches!(read_made(400, said.as_bytes()), Err(ChatFailure::Refused { status: 400, detail, busy: false }) if detail == words));
        }
    }
}
