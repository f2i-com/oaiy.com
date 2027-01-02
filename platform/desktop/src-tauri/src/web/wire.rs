//! The line to a browser: commands of its DevTools protocol, each with its answer, and what the browser says by itself. To
//! the Agent's own browser ([`super::cdp`]) and to the person's ([`super::chrome`]) alike.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::{broadcast, mpsc, oneshot};
use tokio_tungstenite::tungstenite::{protocol::WebSocketConfig, Message};
use tokio_tungstenite::WebSocketStream;

const ANSWER_TIME: Duration = Duration::from_secs(30);
/// The longest thing a browser may say at once: a page's text, or a picture of it. Past it the line ends, and every
/// conversation's pages with it.
const MOST_SAID: usize = 64 << 20;

pub const CLOSED: &str = "the browser was closed";

pub fn limits() -> WebSocketConfig {
    WebSocketConfig { max_message_size: Some(MOST_SAID), max_frame_size: Some(MOST_SAID), ..Default::default() }
}

/// Something the browser said by itself: in which page's session (none: of the browser's own), what, and its details.
#[derive(Clone, Debug)]
pub struct Event {
    pub session: Option<String>,
    pub method: String,
    pub params: Value,
}

type Pending = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, String>>>>>;

pub struct Wire {
    out: mpsc::UnboundedSender<Message>,
    pending: Pending,
    next: AtomicU64,
    events: broadcast::Sender<Event>,
    gone: Arc<AtomicBool>,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

impl Wire {
    pub fn over<S: AsyncRead + AsyncWrite + Unpin + Send + 'static>(socket: WebSocketStream<S>) -> Arc<Wire> {
        let (mut write, mut read) = socket.split();
        let (out, mut outgoing) = mpsc::unbounded_channel::<Message>();
        let (events, _) = broadcast::channel(1024);
        let pending = Pending::default();
        let gone = Arc::new(AtomicBool::new(false));
        tokio::spawn(async move {
            while let Some(m) = outgoing.recv().await {
                let last = matches!(m, Message::Close(_));
                if write.send(m).await.is_err() || last {
                    break;
                }
            }
        });
        let (waiting, told, ended) = (Arc::clone(&pending), events.clone(), Arc::clone(&gone));
        tokio::spawn(async move {
            while let Some(Ok(m)) = read.next().await {
                let Message::Text(text) = m else { continue };
                let Ok(mut v) = serde_json::from_str::<Value>(&text) else { continue };
                if let Some(id) = v.get("id").and_then(Value::as_u64) {
                    let answer = match v.get("error") {
                        Some(e) => Err(e.get("message").and_then(Value::as_str).unwrap_or("refused").to_string()),
                        None => Ok(v.get_mut("result").map(Value::take).unwrap_or(Value::Null)),
                    };
                    if let Some(tx) = lock(&waiting).remove(&id) {
                        let _ = tx.send(answer);
                    }
                } else if let Some(method) = v.get("method").and_then(Value::as_str).map(str::to_string) {
                    let session = v.get("sessionId").and_then(Value::as_str).map(str::to_string);
                    let _ = told.send(Event { session, method, params: v.get_mut("params").map(Value::take).unwrap_or(Value::Null) });
                }
            }
            // Ended, by itself or by the person who closed its window: who waits is told.
            ended.store(true, Ordering::SeqCst);
            lock(&waiting).clear();
            let _ = told.send(Event { session: None, method: "gone".into(), params: Value::Null });
        });
        Arc::new(Wire { out, pending, next: AtomicU64::new(1), events, gone })
    }

    pub fn is_gone(&self) -> bool {
        self.gone.load(Ordering::SeqCst)
    }

    /// End the line: nothing more is asked over it, and who waits for an answer is told.
    pub fn hang_up(&self) {
        self.gone.store(true, Ordering::SeqCst);
        let _ = self.out.send(Message::Close(None));
        lock(&self.pending).clear();
    }

    pub fn events(&self) -> broadcast::Receiver<Event> {
        self.events.subscribe()
    }

    /// A command, in a page's `session` or to the browser itself, and what it answered.
    pub async fn call(&self, session: Option<&str>, method: &str, params: Value) -> Result<Value, String> {
        if self.is_gone() {
            return Err(CLOSED.into());
        }
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        lock(&self.pending).insert(id, tx);
        let mut asked = json!({"id": id, "method": method, "params": params});
        if let Some(s) = session {
            asked["sessionId"] = json!(s);
        }
        if self.out.send(Message::Text(asked.to_string())).is_err() {
            return Err(CLOSED.into());
        }
        match tokio::time::timeout(ANSWER_TIME, rx).await {
            Ok(Ok(answer)) => answer,
            Ok(Err(_)) => Err(CLOSED.into()),
            Err(_) => {
                lock(&self.pending).remove(&id);
                Err("the page does not answer: it may be busy, or stuck".into())
            }
        }
    }
}
