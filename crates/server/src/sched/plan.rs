use std::sync::Arc;
use std::time::Duration;

use crate::pixels::Image;

pub fn image_spans(prompt: &[i32], end: i32, images: &[Arc<Image>]) -> Result<Vec<(usize, usize, Arc<Image>)>, String> {
    let mut out: Vec<(usize, usize, Arc<Image>)> = Vec::new();
    let mut open: Option<(usize, i32)> = None;
    for (k, &t) in prompt.iter().enumerate() {
        match open {
            None if t < 0 => open = Some((k, t)),
            Some((_, id)) if t < 0 && t != id => return Err("image tokens of two images in one run".into()),
            Some((a, id)) if t == end => {
                let img = images
                    .iter()
                    .find(|i| i.id == id)
                    .ok_or("image tokens without their image")?;
                out.push((a, k, img.clone()));
                open = None;
            }
            _ => {}
        }
    }
    match open {
        Some(_) => Err("an image's tokens without their end".into()),
        None => Ok(out),
    }
}

fn same_bytes(p: &[i32], i: usize, h: &[i32], j: usize, bytes: &[Vec<u8>]) -> Option<(usize, usize)> {
    const SPELL: usize = 32;
    // (an image's tokens spell nothing: they match only themselves)
    let of = |t: i32| (t >= 0).then(|| bytes.get(t as usize).map_or(&[][..], |b| &b[..]));
    let (mut a, mut b, mut pa, mut pb) = (0, 0, Vec::new(), Vec::new());
    while a < SPELL && b < SPELL {
        if pa.len() <= pb.len() {
            pa.extend_from_slice(of(*p.get(i + a)?)?);
            a += 1;
        } else {
            pb.extend_from_slice(of(*h.get(j + b)?)?);
            b += 1;
        }
        let n = pa.len().min(pb.len());
        if pa[..n] != pb[..n] {
            return None;
        }
        if b > 0 && pa.len() == pb.len() {
            return Some((a, b));
        }
    }
    None
}

// a reply comes back as the client's text, tokenized again, and may split a word other than the model did: the prompt
// takes the session's tokens for the same bytes and goes on from its cache rather than reading the reply again
pub fn align(prompt: &[i32], h: &[i32], bytes: &[Vec<u8>]) -> Vec<i32> {
    let (mut out, mut i, mut j) = (Vec::with_capacity(prompt.len()), 0, 0);
    loop {
        while i < prompt.len() && j < h.len() && prompt[i] == h[j] {
            out.push(prompt[i]);
            i += 1;
            j += 1;
        }
        match (i < prompt.len() && j < h.len())
            .then(|| same_bytes(prompt, i, h, j, bytes))
            .flatten()
        {
            Some((a, b)) => {
                out.extend_from_slice(&h[j..j + b]);
                i += a;
                j += b;
            }
            None => break,
        }
    }
    out.extend_from_slice(&prompt[i..]);
    out
}

pub const CELLS: usize = 576;

#[derive(Default)]
pub struct Cells {
    pub total: usize,
    pub uses: Vec<u64>,
    pub tier: Vec<u8>,
}

impl Cells {
    pub fn of(hits: &[u32], tiers: &[u8]) -> Cells {
        let n = hits.len().min(tiers.len());
        if n == 0 {
            return Cells::default();
        }
        let (mut uses, mut tier) = (vec![0u64; CELLS], vec![0u8; CELLS]);
        for c in 0..CELLS {
            let (a, b) = (c * n / CELLS, ((c + 1) * n / CELLS).max(c * n / CELLS + 1).min(n));
            let mut w = [0u64; 4];
            for k in a..b {
                uses[c] += hits[k] as u64;
                w[match tiers[k] {
                    0 | 1 => 0,
                    2 => 2,
                    _ => 3,
                }] += hits[k] as u64 + 1;
            }
            let all: u64 = w.iter().sum();
            tier[c] = (0..4).rev().find(|&t| w[t] * 4 >= all).unwrap_or(0) as u8;
        }
        Cells { total: n, uses, tier }
    }
}

// checkpoint ids from MARK on: the starts of a prompt's second and third messages (ids below it near its ends); a
// prompt starts from another session's mark or a parked file when that saves SHARE_MIN tokens or more (fewer read
// faster than a copy)
pub(super) const MARK: i32 = 5;
pub(super) const SHARE_MIN: usize = 2048;
// a conversation's first prompt keeps a checkpoint where it parts from the most alike of the last STARTS first prompts
// (the client's context before the user's words), LEARN_MIN tokens or more past its system prompt; BACK tokens short
// of there, so a third prompt that splits its next word differently still has it
pub(super) const STARTS: usize = 8;
const LEARN_MIN: usize = 1024;
pub(super) const BACK: usize = 2;
// a conversation of this many tokens or more is parked to a file rather than lost (reading it back takes a second or
// two, reading it again from the prompt minutes); one parked costs a sixteenth of its tokens when a job writes over it
pub(super) const PARK_MIN: usize = 8192;
// measured: 6 KB a cell, about 80 MiB of states a checkpoint
pub(super) fn park_bytes(cells: usize, ckpts: usize) -> u64 {
    (cells as u64) * 6144 + (ckpts as u64) * (80 << 20)
}

// a conversation idle this long is likely over: its cached tokens count a tenth when a request needs a session
pub(super) const STALE: Duration = Duration::from_secs(600);
// resizable sessions: a session used this recently is active (it has a fair share of the cells and keeps its cache
// while it is within that share); one used within the server's hot window (a minute by default, an agent's tool calls)
// has VRAM, so a finished conversation gives its VRAM to the others soon
pub(super) const ACTIVE: Duration = Duration::from_secs(300);
// tokens a request may cost rather than wait for a busy session that would cost fewer
pub(super) const WAIT_OVER: usize = 8192;
// a conversation whose last reply called a tool keeps its idle session this long from a job that does not go on from it
// (the client comes back in a moment; a side request such as Claude Code's session title runs once it has not); with a
// park store only long enough for a quick tool's result, since the conversation is parked and resumed without being
// read again (a subagent's first request comes while its parent's last reply is the call that started it)
pub(super) const BACK_HOLD: Duration = Duration::from_secs(30);
pub(super) const PARKED_HOLD: Duration = Duration::from_secs(3);

pub(super) fn hold(parks: bool) -> Duration {
    if parks {
        PARKED_HOLD
    } else {
        BACK_HOLD
    }
}
// a job that waited this long goes before any other (the oldest first) and takes a held session: the queue's order
// (the most reused first) must not keep a conversation out while two others take turns
pub(super) const AGED: Duration = Duration::from_secs(60);
// with one session, a request that reads everything waits this long for another before it is placed (Claude Code sends
// its title request just before the turn, and the title would take the only session); one that goes on from a held or
// parked conversation starts at once, and with several sessions every request does (the title runs beside the turn)
pub(super) const BURST: Duration = Duration::from_millis(300);
// with one session, Claude Code's session title can come seconds before its turn (its prompt hooks run first): it
// waits this long for the turn, which then goes first; nobody waits on a title
pub(super) const SIDE_WAIT: Duration = Duration::from_secs(3);

pub(super) fn company_wait(sessions: usize, reuse: usize, len: usize, side_request: bool) -> Duration {
    if sessions > 1 {
        Duration::ZERO
    } else if side_request {
        SIDE_WAIT
    } else if reuse >= SHARE_MIN || 2 * reuse >= len {
        Duration::ZERO
    } else {
        BURST
    }
}

pub(super) fn common(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

pub(super) fn marks(prompt: &[i32], open: i32) -> Vec<usize> {
    (1..prompt.len()).filter(|&k| prompt[k] == open).take(2).collect()
}

// the second message is a system prompt when it has the first's role
pub(super) fn body(prompt: &[i32], marks: &[usize]) -> usize {
    match marks {
        [m2, m3] if prompt[m2 + 1] == prompt[1] => *m3,
        [m2, ..] => *m2,
        [] => 0,
    }
}

fn first_prompt(prompt: &[i32], body: usize, opens: usize, open: i32) -> bool {
    body > 0 && prompt[body..opens].iter().filter(|&&t| t == open).count() <= 1
}

// a side request (a short system prompt, no tools: a session title) is not one learned_mark should compare with
pub(super) fn conversation_start(prompt: &[i32], body: usize, opens: usize, open: i32) -> bool {
    body >= SHARE_MIN && first_prompt(prompt, body, opens, open)
}

// where a conversation's first prompt parts from the most alike of `starts`, BACK tokens short: a checkpoint there
// lets the next conversation read only its own words
pub(super) fn learned_mark(prompt: &[i32], body: usize, opens: usize, open: i32, starts: &[Vec<i32>]) -> Option<usize> {
    if !first_prompt(prompt, body, opens, open) {
        return None;
    }
    let at = starts.iter().map(|s| common(prompt, s)).max()?.saturating_sub(BACK);
    (at >= body + LEARN_MIN && at < opens).then_some(at)
}

pub struct Budget {
    pub total: usize,
    pub ram_free: u64,
    pub decode_share: f64,
}

// one agent's long tool result, read at a few hundred ms a chunk, must not hold another's reply to a round every chunk
pub struct Turns {
    owed: Duration,
    ratio: f64,
}

impl Turns {
    pub fn new(share: f64) -> Turns {
        Turns {
            owed: Duration::ZERO,
            ratio: share / (1.0 - share),
        }
    }
    pub fn may_read(&self, writing: bool) -> bool {
        !writing || self.owed.is_zero()
    }
    pub fn read(&mut self, took: Duration, writing: bool) {
        self.owed = if writing {
            self.owed + took.mul_f64(self.ratio)
        } else {
            Duration::ZERO
        };
    }
    pub fn round(&mut self, took: Duration) {
        self.owed = self.owed.saturating_sub(took);
    }
}

pub fn ram_budget(total: usize, held: usize, avail: u64, floor: u64, cell: u64) -> usize {
    if total == 0 {
        return 0;
    }
    total.min(held + (avail.saturating_sub(floor) / cell.max(1)) as usize)
}

pub fn mem_available() -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo").ok().and_then(|m| {
        m.lines()
            .find(|l| l.starts_with("MemAvailable:"))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|k| k.parse::<u64>().ok())
            .map(|k| k * 1024)
    })
}

// one token short of the end, for a checkpoint the same prompt again (or one after an interrupted reply) starts from
pub(super) fn chunk_end(fed: usize, feed: usize, n: usize, marks: [usize; 4]) -> usize {
    match marks.iter().find(|&&m| fed < m) {
        Some(&m) => (fed + feed).min(m),
        None if fed + 1 < n => (fed + feed).min(n - 1),
        None => n,
    }
}

pub(super) fn next_job(waits: &[Duration], reuse: impl Fn(usize) -> usize) -> usize {
    match (0..waits.len())
        .filter(|&k| waits[k] >= AGED)
        .max_by_key(|&k| (waits[k], std::cmp::Reverse(k)))
    {
        Some(k) => k,
        None => (0..waits.len())
            .max_by_key(|&k| (reuse(k), std::cmp::Reverse(k)))
            .unwrap(),
    }
}
