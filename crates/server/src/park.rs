//! Parked conversations: a session's cache written to a file when the session goes to another conversation or the
//! server stops, read back into a session when a prompt goes on from it, instead of read again. A file read back
//! stays (another conversation may share only its start); a later file of the same conversation replaces it. The engine writes a
//! session's checkpoints to NAME.park; beside it NAME.idx holds the checkpoints' positions, the tokens to the
//! furthest and the checkpoints' ids (little-endian i32 counts, then values; a file of before the ids reads with none).
//! The least recently used files go once they pass the budget, or once the disk has less than its floor free (a file
//! that would take it below parks not at all). Up to PINS files, prefix-N.park, are pinned: conversations' starts (their
//! tools, system prompt and the context the client sends before the user's words) that stay whatever parks after them,
//! so a new conversation that starts the same way reads only its own words, after a restart too. A start replaces the
//! pinned one with the same tools and system prompt (a client's next conversation in the same folder), else the least
//! recently used when PINS are pinned.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub struct Parked {
    pub path: PathBuf,
    pub tokens: Vec<i32>,
    pub stops: Vec<usize>,
    pub ids: Vec<i32>, // the checkpoints' ids, as stops (empty: not kept)
    bytes: u64,
    used: SystemTime,
    pinned: bool,
}

const PIN: &str = "prefix";
const PINS: usize = 4;

pub struct Store {
    dir: PathBuf,
    budget: u64,
    floor: u64,
    items: Vec<Parked>,
    next: u64,
}

fn ints(v: &[i32]) -> Vec<u8> {
    let mut b = (v.len() as i32).to_le_bytes().to_vec();
    v.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
    b
}

// the index of a parked file: its checkpoints' positions, its tokens and its checkpoints' ids
fn read_idx(p: &Path) -> Option<(Vec<usize>, Vec<i32>, Vec<i32>)> {
    let b = std::fs::read(p).ok()?;
    let mut at = 0;
    let mut list = || -> Option<Vec<i32>> {
        let n = i32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize;
        at += 4;
        let v = b
            .get(at..at + 4 * n)?
            .chunks(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        at += 4 * n;
        Some(v)
    };
    let stops: Vec<usize> = list()?.into_iter().map(|x| x as usize).collect();
    let tokens = list()?;
    let ids = list().filter(|v| v.len() == stops.len()).unwrap_or_default();
    Some((stops, tokens, ids))
}

impl Store {
    /// the folder the files are parked in
    pub fn dir(&self) -> &std::path::Path {
        &self.dir
    }
    /// The files parked in `dir` (made if missing); a file without its index, or the other way round, goes.
    pub fn open(dir: PathBuf, budget: u64, floor: u64) -> Result<Store, String> {
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut items = Vec::new();
        let mut next = 0;
        for ent in std::fs::read_dir(&dir).map_err(|e| e.to_string())?.flatten() {
            let path = ent.path();
            let (Some(stem), Some(ext)) = (path.file_stem(), path.extension()) else {
                continue;
            };
            let number = stem
                .to_str()
                .map(|s| s.strip_prefix(PIN).and_then(|n| n.strip_prefix('-')).unwrap_or(s));
            next = next.max(number.and_then(|s| s.parse::<u64>().ok()).unwrap_or(0) + 1);
            let pinned = stem
                .to_str()
                .is_some_and(|s| s == PIN || s.strip_prefix(PIN).is_some_and(|n| n.starts_with('-')));
            let (park, idx) = (path.with_extension("park"), path.with_extension("idx"));
            if ext != "park" {
                if !park.exists() {
                    let _ = std::fs::remove_file(&path);
                }
                continue;
            }
            let meta = std::fs::metadata(&park).ok();
            match (read_idx(&idx), meta) {
                (Some((stops, tokens, ids)), Some(m)) => items.push(Parked {
                    path: park,
                    tokens,
                    stops,
                    ids,
                    bytes: m.len(),
                    used: m.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                    pinned,
                }),
                _ => {
                    let _ = std::fs::remove_file(&park);
                    let _ = std::fs::remove_file(&idx);
                }
            }
        }
        let mut s = Store {
            dir,
            budget,
            floor,
            items,
            next,
        };
        s.trim();
        Ok(s)
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// The parked conversation a prompt goes on from furthest: its place here and its furthest checkpoint within the
    /// prompt's tokens shared with it, short of the prompt's last token.
    pub fn best(&self, prompt: &[i32]) -> Option<(usize, usize)> {
        self.items
            .iter()
            .enumerate()
            .filter_map(|(k, p)| {
                let shared = p.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
                let upto = shared.min(prompt.len().saturating_sub(1));
                p.stops.iter().filter(|&&s| s <= upto).max().map(|&s| (s, k))
            })
            .max()
            .map(|(s, k)| (k, s))
    }

    /// The parked conversation sharing the most tokens with a prompt: how many, its checkpoints' positions, and its
    /// tokens about where it and the prompt part.
    pub fn most_shared(&self, prompt: &[i32]) -> Option<(usize, Vec<usize>, Vec<i32>)> {
        self.items
            .iter()
            .map(|p| {
                let n = p.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
                let there = p.tokens[n.saturating_sub(6)..(n + 6).min(p.tokens.len())].to_vec();
                (n, p.stops.clone(), there)
            })
            .max_by_key(|x| x.0)
    }

    /// Room for a file of about `need` bytes: the least recently used go until the disk keeps its floor free with it
    /// written (false, with all of them gone, when even that is not enough, or the free space cannot be read).
    pub fn room(&mut self, need: u64) -> bool {
        let Ok(free) = q4sys::disk_free(&self.dir) else {
            return false;
        };
        // what a removal frees counts at once (the filesystem may report it later)
        let mut free = free;
        self.items.sort_by_key(|p| (!p.pinned, std::cmp::Reverse(p.used)));
        while free < self.floor + need {
            let Some(p) = self.items.pop_if(|p| !p.pinned) else {
                return false;
            };
            Store::remove(&p);
            free += p.bytes;
        }
        true
    }

    /// A path for the engine to park a session to; add() files it.
    pub fn path_new(&mut self) -> PathBuf {
        self.next += 1;
        self.dir.join(format!("{}.park", self.next - 1))
    }

    /// The file the engine parked at `path`, with its checkpoints' positions and the tokens to the furthest. A file it
    /// covers (its tokens the start of this one's, its checkpoints this one's too) goes.
    pub fn add(&mut self, path: PathBuf, stops: Vec<usize>, ids: Vec<i32>, tokens: Vec<i32>) -> Result<(), String> {
        let idx = path.with_extension("idx");
        let mut b = ints(&stops.iter().map(|&s| s as i32).collect::<Vec<_>>());
        b.extend(ints(&tokens));
        b.extend(ints(&ids));
        let size = std::fs::metadata(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len();
        std::fs::write(&idx, b).map_err(|e| format!("{}: {e}", idx.display()))?;
        self.items.retain(|q| {
            let covered = !q.pinned && tokens.starts_with(&q.tokens) && q.stops.iter().all(|s| stops.contains(s));
            if covered {
                Store::remove(q);
            }
            !covered
        });
        self.items.push(Parked {
            path,
            tokens,
            stops,
            ids,
            bytes: size,
            used: SystemTime::now(),
            pinned: false,
        });
        self.trim();
        Ok(())
    }

    /// Whether a pinned start covers `start` (its tokens begin with all of start's).
    pub fn covers(&self, start: &[i32]) -> bool {
        self.items.iter().any(|p| p.pinned && p.tokens.starts_with(start))
    }

    /// The path for the engine to write a new pinned start to (`start`, whose system prompt ends at `body`): the pinned
    /// start with the same first `body` tokens goes, else the least recently used once PINS are pinned.
    pub fn pin_path(&mut self, start: &[i32], body: usize) -> PathBuf {
        let same =
            |p: &Parked| p.pinned && p.tokens.len() >= body && start.len() >= body && p.tokens[..body] == start[..body];
        let gone = match self.items.iter().position(same) {
            Some(k) => Some(k),
            None if self.items.iter().filter(|p| p.pinned).count() >= PINS => self
                .items
                .iter()
                .enumerate()
                .filter(|(_, p)| p.pinned)
                .min_by_key(|(_, p)| p.used)
                .map(|(k, _)| k),
            None => None,
        };
        if let Some(k) = gone {
            Store::remove(&self.items.remove(k));
        }
        self.next += 1;
        self.dir.join(format!("{PIN}-{}.park", self.next - 1))
    }

    /// The start the engine wrote at `path` (from pin_path), pinned: no budget, floor or later file removes it.
    pub fn pin(&mut self, path: PathBuf, stops: Vec<usize>, ids: Vec<i32>, tokens: Vec<i32>) -> Result<(), String> {
        let idx = path.with_extension("idx");
        let mut b = ints(&stops.iter().map(|&s| s as i32).collect::<Vec<_>>());
        b.extend(ints(&tokens));
        b.extend(ints(&ids));
        let size = std::fs::metadata(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len();
        std::fs::write(&idx, b).map_err(|e| format!("{}: {e}", idx.display()))?;
        self.items.push(Parked {
            path,
            tokens,
            stops,
            ids,
            bytes: size,
            used: SystemTime::now(),
            pinned: true,
        });
        Ok(())
    }

    /// Parked conversation k out of the store while a session reads it (what parks meanwhile cannot push it out);
    /// back() files it again.
    pub fn take(&mut self, k: usize) -> Parked {
        self.items.remove(k)
    }

    /// A file take() gave, back in the store as the most recently used.
    pub fn back(&mut self, mut p: Parked) {
        p.used = SystemTime::now();
        let _ = std::fs::File::options()
            .write(true)
            .open(&p.path)
            .and_then(|f| f.set_modified(p.used));
        self.items.push(p);
        self.trim();
    }

    pub fn remove(p: &Parked) {
        let _ = std::fs::remove_file(&p.path);
        let _ = std::fs::remove_file(p.path.with_extension("idx"));
    }

    // the least recently used go until the rest fit the budget (the pinned start always stays)
    fn trim(&mut self) {
        self.items.sort_by_key(|p| (!p.pinned, std::cmp::Reverse(p.used)));
        let mut total = 0;
        let mut keep = self.items.len();
        for (k, p) in self.items.iter().enumerate() {
            total += p.bytes;
            if !p.pinned && total > self.budget {
                keep = k;
                break;
            }
        }
        for p in self.items.drain(keep..) {
            Store::remove(&p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Store;

    fn file(p: &std::path::Path) {
        std::fs::write(p, vec![0u8; 60]).unwrap();
    }

    // the pinned start stays past the budget, the disk floor and a later conversation that covers it; another start
    // replaces it
    #[test]
    fn the_pinned_start_stays() {
        let dir = std::env::temp_dir().join(format!("q4park-pin-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let start = [1, 2, 3, 4, 5];
        let mut s = Store::open(dir.clone(), 200, 0).unwrap();
        let pin = s.pin_path(&start, 4);
        file(&pin);
        s.pin(pin, vec![4], vec![5], start.to_vec()).unwrap();
        for k in 0..3 {
            let p = s.path_new();
            file(&p);
            s.add(p, vec![4, 8], vec![0, 1], vec![1, 2, 3, 4, 5, 6, 7, 8, k])
                .unwrap();
        }
        assert!(s.covers(&start));
        assert_eq!(s.len(), 3, "the pinned start and the two newest within the budget");
        assert_eq!(s.best(&[1, 2, 3, 4, 5, 9, 9]).map(|b| b.1), Some(4));
        let mut tight = Store::open(dir.clone(), 200, u64::MAX / 2).unwrap();
        assert!(tight.covers(&start), "pinned again after a restart");
        assert!(!tight.room(1));
        assert_eq!(tight.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // a start replaces the pinned one with the same system prompt; other starts are pinned beside it, the least
    // recently used going past PINS
    #[test]
    fn a_pin_per_system_prompt() {
        let dir = std::env::temp_dir().join(format!("q4park-pins-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut s = Store::open(dir.clone(), 0, 0).unwrap();
        let pin = |s: &mut Store, start: Vec<i32>| {
            let p = s.pin_path(&start, 3);
            file(&p);
            s.pin(p, vec![3, start.len()], vec![5, 6], start).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        pin(&mut s, vec![1, 2, 3, 10, 11]);
        pin(&mut s, vec![1, 2, 3, 10, 11, 12, 13]);
        assert_eq!(s.len(), 1, "the same system prompt: replaced");
        assert!(s.covers(&[1, 2, 3, 10, 11, 12]) && !s.covers(&[1, 2, 3, 10, 9]));
        for k in 0..super::PINS as i32 {
            pin(&mut s, vec![1, 2, 4 + k, 20]);
        }
        assert_eq!(s.len(), super::PINS, "at most PINS");
        assert!(!s.covers(&[1, 2, 3, 10]), "the least recently used went");
        assert!(s.covers(&[1, 2, 7, 20]));
        let reopened = Store::open(dir.clone(), 0, 0).unwrap();
        assert_eq!(
            reopened.len(),
            super::PINS,
            "pinned after a restart, past a zero budget"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
