//! The checkpoint's chat template: a conversation (the API's `messages`, plus
//! `tools`) rendered into the one prompt text the model was trained on, which
//! [`Tokenizer::encode`](crate::tokenizer::Tokenizer::encode) then turns into ids.
//!
//! The template is Jinja, run here by MiniJinja set up the way Hugging Face's
//! `apply_chat_template` sets up Jinja2, so a prompt renders identically:
//! `trim_blocks` + `lstrip_blocks`; Python's string methods (`pycompat`); a
//! `raise_exception` function; and `tojson` as Python's `json.dumps` writes
//! (`", "` / `": "` separators, keys in document order, no ASCII escaping) —
//! tool schemas enter the prompt through it.

use std::fmt;
use std::io;
use std::path::Path;

use minijinja::syntax::SyntaxConfig;
use minijinja::value::Serde;
use minijinja::{Environment, Error, ErrorKind, Value};
use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemplateError(pub String);

impl fmt::Display for TemplateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "chat template: {}", self.0)
    }
}

impl std::error::Error for TemplateError {}

pub type TemplateResult<T> = std::result::Result<T, TemplateError>;

const NAME: &str = "chat_template";

pub struct ChatTemplate {
    env: Environment<'static>,
}

impl ChatTemplate {
    /// `chat_template.jinja` in `model_dir`, else the `chat_template` field of
    /// its `tokenizer_config.json`.
    pub fn load(model_dir: &Path) -> TemplateResult<Self> {
        let file = model_dir.join("chat_template.jinja");
        if file.exists() {
            let source = std::fs::read_to_string(&file).map_err(|e| TemplateError(format!("{}: {e}", file.display())))?;
            return Self::from_source(source);
        }
        let config = model_dir.join("tokenizer_config.json");
        let text = std::fs::read_to_string(&config).map_err(|e| TemplateError(format!("{}: {e}", config.display())))?;
        let json: serde_json::Value = serde_json::from_str(&text).map_err(|e| TemplateError(format!("{}: {e}", config.display())))?;
        match json.get("chat_template") {
            Some(serde_json::Value::String(source)) => Self::from_source(source.clone()),
            _ => Err(TemplateError(format!("no chat_template.jinja and no string `chat_template` in {}", config.display()))),
        }
    }

    pub fn from_source(source: String) -> TemplateResult<Self> {
        let mut env = Environment::new();
        let syntax = SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build().map_err(|e| TemplateError(format!("{e:#}")))?;
        env.set_syntax(syntax);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", raise_exception);
        env.add_filter("tojson", tojson);
        env.add_template_owned(NAME, source).map_err(|e| TemplateError(format!("{e:#}")))?;
        Ok(Self { env })
    }

    /// Renders `context` — `messages`, `tools`, `add_generation_prompt` and
    /// any template switches such as `enable_thinking`. A template's own
    /// refusal (`raise_exception`: no user message, a misplaced system
    /// message, …) comes back as its message alone.
    pub fn render(&self, context: &serde_json::Map<String, serde_json::Value>) -> TemplateResult<String> {
        let template = self.env.get_template(NAME).map_err(|e| TemplateError(format!("{e:#}")))?;
        template.render(Value::from(Serde(context))).map_err(|e| match (e.kind(), e.detail()) {
            (ErrorKind::InvalidOperation, Some(detail)) => TemplateError(detail.to_string()),
            _ => TemplateError(format!("{e:#}")),
        })
    }
}

fn raise_exception(message: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message))
}

fn tojson(value: Value) -> Result<Value, Error> {
    let mut out = Vec::new();
    value
        .serialize(&mut serde_json::Serializer::with_formatter(&mut out, PythonJson))
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("tojson: {e}")))?;
    let text = String::from_utf8(out).expect("serde_json writes UTF-8");
    Ok(Value::from(text))
}

/// `json.dumps` defaults: `", "` between items, `": "` after a key.
struct PythonJson;

impl serde_json::ser::Formatter for PythonJson {
    fn begin_array_value<W: ?Sized + io::Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }

    fn begin_object_key<W: ?Sized + io::Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }
}

/// Rendered prompts here match transformers' `apply_chat_template` byte for
/// byte (checked against Jinja2 on the Qwen3.6 template, tools and
/// multi-turn reasoning included); these pin the parts set up above.
#[cfg(test)]
mod tests {
    use super::*;

    fn render(source: &str, context: serde_json::Value) -> TemplateResult<String> {
        ChatTemplate::from_source(source.into())?.render(context.as_object().unwrap())
    }

    #[test]
    fn tojson_writes_like_python() {
        let out = render("{{ v | tojson }}", serde_json::json!({"v": {"b": [1, 2.5, null], "a": "天\"<b>"}})).unwrap();
        assert_eq!(out, r#"{"b": [1, 2.5, null], "a": "天\"<b>"}"#);
    }

    #[test]
    fn python_string_methods_and_block_trimming() {
        let source = "{% for m in messages %}\n  {% if m.startswith('a') %}{{ m.split('-')[1].rstrip() }}\n{% endif %}\n{% endfor %}";
        let out = render(source, serde_json::json!({"messages": ["a-x  ", "b-y", "a-z"]})).unwrap();
        assert_eq!(out, "x\nz\n");
    }

    #[test]
    fn raise_exception_message_comes_back_alone() {
        let err = render("{{ raise_exception('No messages provided.') }}", serde_json::json!({})).unwrap_err();
        assert_eq!(err.0, "No messages provided.");
    }

    #[test]
    fn qwen_template_renders_a_conversation() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(".weight/qwen3.6-4layers");
        if !dir.join("chat_template.jinja").exists() {
            eprintln!("no chat template downloaded; skipping");
            return;
        }
        let t = ChatTemplate::load(&dir).unwrap();
        let ctx = serde_json::json!({
            "messages": [{"role": "system", "content": "你是助手"}, {"role": "user", "content": "你好"}],
            "add_generation_prompt": true,
        });
        let out = t.render(ctx.as_object().unwrap()).unwrap();
        assert_eq!(out, "<|im_start|>system\n你是助手<|im_end|>\n<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n<think>\n");
    }
}
