//! Pictures: the ones an app shows a model or wants changed, and the ones that were made for it. An app sends a picture as
//! a `data:` URL, or names one that was made in the same run. No address is taken: OAIY fetches nothing for an app. What
//! was made is kept beside the run for a day, for the app to collect, and is the run's alone.

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{new_id, Answer, Core, Refusal, Session};

/// The pictures one question may come with, and the most they may hold together (a paired computer takes no larger question).
pub(super) const MAX_SHOWN: usize = 8;
const MAX_SHOWN_BYTES: usize = 11 << 20;
/// The largest request there is with its pictures in it, as JSON.
pub(super) const MAX_BODY: usize = 16 << 20;
const MAX_SIDE: u32 = 8_192;
const PICTURES_DIR: &str = "pictures";
/// How long a picture that was made is kept, and how much all of them may take before the oldest go sooner.
const KEPT: Duration = Duration::from_secs(24 * 3_600);
const MAX_KEPT_BYTES: u64 = 2 << 30;

/// A picture that was made, as the record and the app have it. Its bytes are in a file of its own.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Picture {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
}

/// What `bytes` are a picture of: its type by what it holds, whatever it was said to be, and its size.
pub(super) fn look_at(bytes: &[u8]) -> Result<(&'static str, (u32, u32)), String> {
    let reader = image::ImageReader::new(Cursor::new(bytes)).with_guessed_format().map_err(|e| e.to_string())?;
    let kind = match reader.format() {
        Some(image::ImageFormat::Png) => "image/png",
        Some(image::ImageFormat::Jpeg) => "image/jpeg",
        Some(image::ImageFormat::WebP) => "image/webp",
        _ => return Err("it is no PNG, JPEG or WebP".into()),
    };
    let size = reader.into_dimensions().map_err(|_| "it cannot be read".to_string())?;
    match size.0.max(size.1) > MAX_SIDE || size.0.min(size.1) == 0 {
        true => Err(format!("a side of it is more than {MAX_SIDE} points")),
        false => Ok((kind, size)),
    }
}

pub(super) fn in_base64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

pub(super) fn as_url(kind: &str, bytes: &[u8]) -> String {
    format!("data:{kind};base64,{}", in_base64(bytes))
}

/// The bytes a `data:` URL holds.
fn of_url(url: &str) -> Option<Vec<u8>> {
    let (head, data) = url.strip_prefix("data:")?.split_once(',')?;
    head.ends_with(";base64").then(|| base64::engine::general_purpose::STANDARD.decode(data.trim()).ok()).flatten()
}

/// Pictures an app sent, each looked at: as `data:` URLs that say what each really is, and their sizes.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Shown {
    pub urls: Vec<String>,
    pub sizes: Vec<(u32, u32)>,
}

impl Core {
    /// The pictures an app sent with a question in `run`: `data:` URLs, or the ids of pictures that were made in that run.
    pub(super) fn shown(&self, session: &Session, run: &str, given: &[String]) -> Answer<Shown> {
        if given.len() > MAX_SHOWN {
            return Err(Refusal::invalid(format!("a question comes with at most {MAX_SHOWN} pictures")));
        }
        let (mut shown, mut all) = (Shown::default(), 0);
        for (i, one) in given.iter().enumerate() {
            let odd = |why: String| Refusal::invalid(format!("picture {}: {why}", i + 1));
            let bytes = match one.starts_with("pic_") {
                true => self.picture(session, run, one)?.1,
                false => of_url(one).ok_or_else(|| odd("send it as a data: URL in base64, or as the id of a picture that was made in this run".into()))?,
            };
            all += bytes.len();
            if all > MAX_SHOWN_BYTES {
                return Err(odd(format!("the pictures of one question hold at most {} MB together", MAX_SHOWN_BYTES >> 20)));
            }
            let (kind, size) = look_at(&bytes).map_err(odd)?;
            shown.urls.push(as_url(kind, &bytes));
            shown.sizes.push(size);
        }
        Ok(shown)
    }

    /// A picture that was made in `session`'s run.
    pub(super) fn picture(&self, session: &Session, run: &str, id: &str) -> Answer<(Picture, Vec<u8>)> {
        let found = self.with_run(session, run, |r| r.picture(id))?;
        self.read_picture(found)
    }

    /// The same for the owner, of a question of their own (`trial`): what an app had made is the app's.
    pub(super) fn owners_picture(&self, run: &str, id: &str) -> Answer<(Picture, Vec<u8>)> {
        let found = {
            let inner = self.lock();
            let run = inner.runs.get(run).filter(|r| inner.sessions.iter().any(|s| s.id == r.session && s.from == super::asks::From::Own));
            run.and_then(|r| r.picture(id))
        };
        self.read_picture(found)
    }

    fn read_picture(&self, found: Option<Picture>) -> Answer<(Picture, Vec<u8>)> {
        let picture = found.ok_or_else(|| Refusal::missing("picture"))?;
        let gone = || Refusal::new(axum::http::StatusCode::GONE, "picture_gone", "OAIY keeps a picture for a day, and this one is gone");
        let bytes = self.pictures_dir().and_then(|dir| std::fs::read(dir.join(&picture.id)).ok()).ok_or_else(gone)?;
        Ok((picture, bytes))
    }

    fn pictures_dir(&self) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join(PICTURES_DIR))
    }

    /// Keep what a model made. Nothing is kept of a set that holds something else.
    pub(super) fn keep_pictures(&self, made: &[Vec<u8>]) -> Result<Vec<Picture>, String> {
        let dir = self.pictures_dir().ok_or("there is no folder to keep them in")?;
        let looked = made.iter().map(|bytes| look_at(bytes)).collect::<Result<Vec<_>, _>>()?;
        clear_out(&dir, made.iter().map(|b| b.len() as u64).sum());
        let mut kept: Vec<Picture> = Vec::new();
        for (bytes, (kind, (width, height))) in made.iter().zip(looked) {
            let id = new_id("pic_");
            if let Err(e) = crate::secret_file::write(&dir.join(&id), bytes) {
                self.drop_pictures(&kept);
                return Err(e.to_string());
            }
            kept.push(Picture { id, kind: kind.into(), width, height, bytes: bytes.len() as u64 });
        }
        Ok(kept)
    }

    pub(super) fn drop_pictures(&self, pictures: &[Picture]) {
        let Some(dir) = self.pictures_dir() else { return };
        for p in pictures {
            let _ = std::fs::remove_file(dir.join(&p.id));
        }
    }

    /// Let go of the pictures whose day is over.
    pub(super) fn clear_pictures(&self) {
        if let Some(dir) = self.pictures_dir() {
            clear_out(&dir, 0);
        }
    }
}

/// Take out of `dir` what is older than [`KEPT`], and the oldest of the rest until `room` more bytes fit.
fn clear_out(dir: &Path, room: u64) {
    let mut there: Vec<(SystemTime, u64, PathBuf)> = std::fs::read_dir(dir).into_iter().flatten().flatten()
        .filter_map(|e| e.metadata().ok().filter(|m| m.is_file()).and_then(|m| Some((m.modified().ok()?, m.len(), e.path())))).collect();
    there.sort();
    let mut all = there.iter().map(|(_, len, _)| len).sum::<u64>() + room;
    for (at, len, path) in there {
        let over = at.elapsed().is_ok_and(|age| age > KEPT);
        if !over && all <= MAX_KEPT_BYTES {
            break;
        }
        if std::fs::remove_file(path).is_ok() {
            all = all.saturating_sub(len);
        }
    }
}

/// The pictures among the parts of a chat's messages, in their order.
pub(super) fn urls_of(messages: &[Value]) -> impl Iterator<Item = &str> {
    messages.iter().filter_map(|m| m.get("content")?.as_array()).flatten().filter_map(url_of)
}

/// The picture a part of a message is.
pub(super) fn url_of(part: &Value) -> Option<&str> {
    part.pointer("/image_url/url").and_then(Value::as_str)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_is_what_it_holds_and_not_what_it_is_said_to_be() {
        let mut png = Vec::new();
        image::RgbImage::new(6, 4).write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
        assert_eq!(look_at(&png), Ok(("image/png", (6, 4))));
        assert_eq!(of_url(&as_url("image/png", &png)), Some(png.clone()));
        assert!(look_at(b"<svg xmlns='http://www.w3.org/2000/svg'/>").is_err() && look_at(b"GIF89a\x01\x00\x01\x00\x00\x00\x00;").is_err());
        assert!(look_at(&png[..20]).is_err(), "cut off");
        for no in ["https://example.com/a.png", "data:image/png,abc", "data:image/png;base64,***", "file:///etc/passwd"] {
            assert_eq!(of_url(no), None, "{no}");
        }
    }

    #[test]
    fn what_was_made_goes_after_a_day() {
        let dir = crate::secret_file::testing::TempDir::new("pictures");
        let (old, new) = (dir.0.join("old"), dir.0.join("new"));
        for path in [&old, &new] {
            std::fs::write(path, b"x").unwrap();
        }
        let yesterday = SystemTime::now() - KEPT - Duration::from_secs(60);
        std::fs::File::options().write(true).open(&old).unwrap().set_modified(yesterday).unwrap();
        clear_out(&dir.0, 0);
        assert!(!old.exists() && new.exists());
        clear_out(&dir.0, MAX_KEPT_BYTES);
        assert!(!new.exists(), "the oldest make room");
    }
}
