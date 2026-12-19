//! The live documents engines write for the console whatever program runs them (one JSON file a process in
//! Q4_LIVE_DIR, in the shape of q4serve's /v1/status): the newest of a process that is still alive.

use std::path::Path;

use serde_json::Value;

/// the newest live document whose process is alive; files of processes that are gone are skipped
pub fn newest(dir: &Path) -> Option<Value> {
    let mut best: Option<(std::time::SystemTime, Value)> = None;
    for ent in std::fs::read_dir(dir).ok()?.flatten() {
        let p = ent.path();
        let Some(pid) = p
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|_| p.extension().is_some_and(|e| e == "json"))
        else {
            continue;
        };
        if !Path::new("/proc").join(pid).exists() {
            continue;
        }
        let (Ok(meta), Ok(text)) = (ent.metadata(), std::fs::read_to_string(&p)) else {
            continue;
        };
        let (Ok(at), Ok(doc)) = (meta.modified(), serde_json::from_str::<Value>(&text)) else {
            continue;
        };
        if best.as_ref().is_none_or(|b| at > b.0) {
            best = Some((at, doc));
        }
    }
    best.map(|b| b.1)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_live_process_document_is_read_and_a_gone_one_skipped() {
        let d = std::env::temp_dir().join(format!("q4dash-live-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(format!("{}.json", std::process::id())), r#"{"model":"m5run x"}"#).unwrap();
        std::fs::write(d.join("999999999.json"), r#"{"model":"gone"}"#).unwrap();
        std::fs::write(d.join("note.txt"), "x").unwrap();
        assert_eq!(super::newest(&d).unwrap()["model"], "m5run x");
        std::fs::remove_dir_all(&d).unwrap();
        assert!(super::newest(&d).is_none());
    }
}
