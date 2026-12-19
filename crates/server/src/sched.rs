//! The engine thread. Each request goes to the session that leaves the fewest tokens to read: the prompt past the
//! checkpoint it restarts from, plus the cached tokens it writes over as likely asked for again (all of a conversation
//! whose client comes back for it soon, its last reply having called a tool or been cut off; a quarter of one that
//! ended its turn, or of an older branch of the conversation the request goes on with; a tenth of one idle long; none
//! of one the request takes over: the same conversation sent again after another system prompt, as for a summary of
//! it, or a new conversation of the client whose last one there ended its turn), then the one with the most VRAM,
//! waiting for a busy session when that would cost far fewer. The session goes back to that checkpoint, or starts from
//! another session's state when that one read further into the same prompt (a new conversation with the same tools and
//! system prompt), and reads the rest of the prompt in chunks (the sessions reading in turn), between batched
//! rounds of the sessions that are generating. A session keeps four checkpoints near the ends of what it read last
//! (where the last prompt's reply opens, so the same prompt again, or a new message after a reply cut off, reads only
//! what follows; where that prompt's last message and the one before it start, so a request that changes them, as a
//! client does to mark a reply it interrupted, reads only those messages again; and the end of its last reply) and
//! marks where a prompt's second and third messages start (after the tools, after the system prompt), and, in a
//! conversation's first prompt, where it parts from the most alike of the last conversations' first prompts (past the
//! client's context, before the user's words). A conversation's start (its marks) is pinned to a file when it parks.

use std::collections::VecDeque;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use q4sys::{Engine, Sampling, DECODE_MAX};

use crate::park::{Parked, Store};
use crate::pixels::{Image, CELL};
use crate::sizes::{self, up, Admit, Seat, STEP};
use tokio::sync::mpsc::UnboundedSender;

/// What a request hears back.
pub enum Gen {
    Start {
        input: usize,
        cached: usize,
        session: usize,
        /// tokens a cache or a parked file held past `cached` that are read again (no checkpoint there)
        again: usize,
        /// other conversations whose cache the job took (each parked to a file first when it can be)
        evicted: usize,
        /// seconds it waited for a session (not reading: other conversations had it)
        waited: f64,
    },
    Tokens(Vec<u32>),
    /// the prompt does not fit beside the other sessions (before Start): the API's prompt-too-long error
    Refused(String),
    /// the reply ended; its decode rounds (every token after the first comes from one), whether the loop guard ended
    /// its reasoning, stuck in a loop, and its expert lookups served from VRAM, host RAM and the model file (an engine
    /// of one session that counts them)
    Done(Stop, usize, bool, Option<[u64; 3]>),
    Error(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    End,
    MaxTokens,
    Gone,
}

pub struct Job {
    pub prompt: Vec<i32>,
    pub sampling: Sampling,
    pub max_tokens: usize,
    /// who sent it (the API's metadata.user_id): one client's conversations, one after another
    pub client: Option<String>,
    /// the images the prompt's image tokens (negative ids) stand for, by id
    pub images: Vec<Arc<Image>>,
    pub tx: UnboundedSender<Gen>,
    /// when it was sent to the scheduler (how long it waits for a session)
    pub at: Instant,
}

/// What the engine thread is sent: a job, or the server stopping (its sessions are parked first).
pub enum Work {
    Job(Job),
    Stop,
}

/// The tokens the scheduler watches for: the end of a reply, the start of a message, a tool call; and every token's
/// bytes, to see a prompt spell out a session's tokens in other ones.
pub struct Tokens {
    pub eos: i32,
    pub open: i32,
    pub call: i32,
    /// the token that ends an image's tokens (-1: no images)
    pub img_end: i32,
    pub bytes: Vec<Vec<u8>>,
}

/// The images in a prompt: each run of an image's tokens (its negative id, up to the `end` token) as (its first
/// token, the token after its last, the image), in the prompt's order.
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

// the shortest spans from p[i] and h[j] (up to SPELL tokens each) that spell the same bytes: their lengths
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

/// The prompt with each span that spells the same bytes as `h` in other tokens taken in h's tokens, as far as they go
/// on together: a reply a session wrote comes back as the client's text, tokenized again, and may split a word other
/// than the model did; the prompt then goes on from the session's cache past it rather than reading the reply again.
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

/// Per session, for the status endpoint and the panel.
#[derive(Clone, Debug, Default)]
pub struct SessionStat {
    pub busy: bool,
    pub position: usize,
    pub reading: usize,
    pub generated: usize,
    pub tok_s: f64,
    /// the cells the session holds and how many of them it keeps in VRAM
    pub cells: usize,
    pub vram_cells: usize,
}

#[derive(Default)]
pub struct Stats {
    pub sessions: Vec<SessionStat>,
    pub queued: usize,
    /// tokens generated and prompt tokens read since the start
    pub generated: u64,
    pub read: u64,
    /// tokens routed to each expert since the start, summed over the layers (refreshed twice a second)
    pub experts: Vec<u64>,
    /// the expert map: every (layer, expert) in CELLS slices
    pub cells: Cells,
    /// experts now in VRAM, in host RAM alone, only in the model file, and in host RAM (alone or beside VRAM); the
    /// bytes one takes (when the engine says)
    pub tiers: [usize; 4],
    pub expert_bytes: Option<u64>,
    /// expert lookups since the start served from VRAM, host RAM and the model file (when the engine counts them)
    pub lookups: Option<[u64; 3]>,
    /// free and total VRAM, MiB
    pub vram_mib: (usize, usize),
    /// the cells the sessions may hold together now (Sched::budget; 0: fixed sizes)
    pub budget: usize,
}

/// the expert map's slices of the (layer, expert) pairs, in order
pub const CELLS: usize = 576;

/// The expert map: `total` (layer, expert) pairs in CELLS slices; each slice's tokens routed and the slowest tier (0
/// VRAM, 2 host RAM, 3 the model file) that holds a quarter or more of them, counting each expert's routes plus one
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
const MARK: i32 = 5;
const SHARE_MIN: usize = 2048;
// a conversation's first prompt keeps a checkpoint where it parts from the most alike of the last STARTS first prompts
// (the client's context before the user's words), LEARN_MIN tokens or more past its system prompt; BACK tokens short
// of there, so a third prompt that splits its next word differently still has it
const STARTS: usize = 8;
const LEARN_MIN: usize = 1024;
const BACK: usize = 2;
// a conversation of this many tokens or more is parked to a file rather than lost (reading it back takes a second or
// two, reading it again from the prompt minutes); one parked costs a sixteenth of its tokens when a job writes over it
const PARK_MIN: usize = 8192;
// about what a parked file of `cells` cells and `ckpts` checkpoints takes (each checkpoint's states, 6 KB a cell)
fn park_bytes(cells: usize, ckpts: usize) -> u64 {
    (cells as u64) * 6144 + (ckpts as u64) * (80 << 20)
}

struct Active {
    job: Job,
    marks: Vec<usize>, // the starts of the prompt's second and third messages (after the tools, the system prompt)
    opens: usize,      // where the reply opens: the start of the prompt's last message
    lasts: usize,      // where the message before it starts
    ends: usize,       // where that message's text ends (before its end token): what a client appends to it goes on
    prevs: usize,      // where the message before that starts
    fed: usize,
    feeds: usize, // engine calls the prompt took so far
    pending: Option<i32>,
    called: bool, // the reply calls a tool
    generated: usize,
    rounds: usize,
    t0: Instant,
    writing: Option<Instant>,  // when its reply began (its prompt read)
    lookups: Option<[u64; 3]>, // the engine's expert lookups when it started
}

struct Session {
    history: Vec<i32>,
    ckpts: Vec<(usize, i32)>, // (position, id), oldest first
    job: Option<Active>,
    used: Instant, // when its last job ended
    client: Option<String>,
    body: usize, // where its conversation starts, past the tools and the system prompt
    back: bool,  // its last reply called a tool or was cut off (client gone, max_tokens): the client comes back soon
    tool: bool,  // its last reply called a tool: the client sends the result in a moment
}

impl Default for Session {
    fn default() -> Session {
        Session {
            history: Vec::new(),
            ckpts: Vec::new(),
            job: None,
            used: Instant::now(),
            client: None,
            body: 0,
            back: false,
            tool: false,
        }
    }
}

// a conversation idle this long is likely over: its cached tokens count a tenth when a request needs a session
const STALE: Duration = Duration::from_secs(600);
// resizable sessions: a session used this recently is active (it has a fair share of the cells and keeps its cache
// while it is within that share); one used within the server's hot window (a minute by default, an agent's tool calls)
// has VRAM, so a finished conversation gives its VRAM to the others soon
const ACTIVE: Duration = Duration::from_secs(300);
// tokens a request may cost rather than wait for a busy session that would cost fewer
const WAIT_OVER: usize = 8192;
// a conversation whose last reply called a tool keeps its idle session this long from a job that does not go on from it
// (the client comes back in a moment; a side request such as Claude Code's session title runs once it has not)
const BACK_HOLD: Duration = Duration::from_secs(30);
// a job that waited this long goes before any other (the oldest first) and takes a held session: the queue's order
// (the most reused first) must not keep a conversation out while two others take turns (12-19: four subagents of one
// agent waited minutes behind it and a fifth)
const AGED: Duration = Duration::from_secs(60);
// with one session, a request that reads everything waits this long for another before it is placed (Claude Code sends
// its title request just before the turn, and the title would take the only session); one that goes on from a held or
// parked conversation starts at once, and with several sessions every request does (the title runs beside the turn)
const BURST: Duration = Duration::from_millis(300);

// how long a job waits for company: it goes on when SHARE_MIN tokens or half of its prompt come from a cache (a short
// conversation's next turn too)
fn company_wait(sessions: usize, reuse: usize, len: usize) -> Duration {
    if sessions > 1 || reuse >= SHARE_MIN || 2 * reuse >= len {
        Duration::ZERO
    } else {
        BURST
    }
}

/// What a session would give a prompt: the checkpoint it restarts from (tokens not read again), and the cost of the
/// cached tokens past it that the prompt writes over.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Fit {
    reuse: usize,
    loss: usize,
}

fn common(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

// the starts of a prompt's second and third messages (after the tools, after the system prompt)
fn marks(prompt: &[i32], open: i32) -> Vec<usize> {
    (1..prompt.len()).filter(|&k| prompt[k] == open).take(2).collect()
}

// where a prompt's conversation starts: its third message when the second is a system prompt (the same role as the
// first, the template's), else its second
fn body(prompt: &[i32], marks: &[usize]) -> usize {
    match marks {
        [m2, m3] if prompt[m2 + 1] == prompt[1] => *m3,
        [m2, ..] => *m2,
        [] => 0,
    }
}

// a conversation's first prompt: one message after its body, then the reply's opening (at `opens`)
fn first_prompt(prompt: &[i32], body: usize, opens: usize, open: i32) -> bool {
    body > 0 && prompt[body..opens].iter().filter(|&&t| t == open).count() <= 1
}

// a conversation's first prompt with a system prompt of SHARE_MIN tokens or more (its tools and instructions): one
// learned_mark compares later ones with; a side request (a short system prompt, no tools: a session title) is not
fn conversation_start(prompt: &[i32], body: usize, opens: usize, open: i32) -> bool {
    body >= SHARE_MIN && first_prompt(prompt, body, opens, open)
}

// where a conversation's first prompt parts from the most alike of `starts`, BACK tokens short: a checkpoint there
// lets the next conversation read only its own words
fn learned_mark(prompt: &[i32], body: usize, opens: usize, open: i32, starts: &[Vec<i32>]) -> Option<usize> {
    if !first_prompt(prompt, body, opens, open) {
        return None;
    }
    let at = starts.iter().map(|s| common(prompt, s)).max()?.saturating_sub(BACK);
    (at >= body + LEARN_MIN && at < opens).then_some(at)
}

struct Sched {
    e: Engine,
    feed: usize, // prompt tokens a session reads between two rounds (the engine's prompt chunk)
    t: Tokens,
    s: Vec<Session>,
    stats: Arc<Mutex<Stats>>,
    generated: u64,
    read: u64,
    probed: Instant, // when the expert counters and VRAM were last read
    ended: u64,      // jobs ended since the start (a waiting job looks for a session again after one ends)
    // resizable sessions: the cells all of them hold together (0: fixed sizes) and one may hold, each one's size and
    // whether it has VRAM, as last laid out
    total: usize,
    most: usize,
    caps: Vec<usize>,
    hot: Vec<bool>,
    hot_for: Duration,
    park: Option<Store>,
    starts: Vec<Vec<i32>>, // the last conversations' first prompts, newest first (learned_mark)
    // the system RAM the sessions leave available, and a cell's pinned host bytes (Sched::budget)
    ram_free: u64,
    cell: u64,
}

impl Sched {
    // each session's tokens shared with a prompt, short of its last token (what a checkpoint may restore)
    fn keeps(&self, prompt: &[i32]) -> Vec<usize> {
        self.s
            .iter()
            .map(|s| common(&s.history, prompt).min(prompt.len() - 1))
            .collect()
    }
    // session i's own checkpoint furthest into the prompt
    fn own(&self, i: usize, keeps: &[usize]) -> usize {
        self.s[i]
            .ckpts
            .iter()
            .map(|c| c.0)
            .filter(|&p| p <= keeps[i])
            .max()
            .unwrap_or(0)
    }
    // the mark of another session furthest into the prompt and past `own`: (position, session, id)
    // (worth a copy: SHARE_MIN tokens or more past `own`), not of a session in `gone`
    fn shared(&self, i: usize, keeps: &[usize], own: usize, gone: &[usize]) -> Option<(usize, usize, i32)> {
        (0..self.s.len())
            .filter(|&j| j != i && !gone.contains(&j))
            .flat_map(|j| {
                self.s[j]
                    .ckpts
                    .iter()
                    .filter(move |c| c.1 >= MARK && c.0 >= own + SHARE_MIN && c.0 <= keeps[j])
                    .map(move |c| (c.0, j, c.1))
            })
            .max()
    }
    // the job takes over idle session i's conversation, which is not asked for again: it does not go on from it, and
    // it is that conversation again after another system prompt (half of it at least, and SHARE_MIN tokens, as for a
    // summary of it); with `guess`, also the client's next one after a reply there that ended its turn (only a guess:
    // a client's side requests, such as Claude Code's session title, come between its turns too, so it never decides
    // whether the conversation parks)
    fn over(&self, i: usize, job: &Job, body: usize, keeps: &[usize], guess: bool) -> bool {
        let s = &self.s[i];
        let held = s.history.len().saturating_sub(s.body);
        if s.job.is_some() || held == 0 || keeps[i] > s.body {
            return false;
        }
        let same = common(&job.prompt[body..], &s.history[s.body..]);
        let again = same >= SHARE_MIN && 2 * same >= held;
        again || (guess && !s.back && job.client.is_some() && job.client == s.client)
    }
    // what session i gives a job: its own checkpoint, or another session's mark (then all of its cache goes), and its
    // cached tokens the job writes over as likely asked for again
    fn fit(&self, i: usize, job: &Job, body: usize, keeps: &[usize], parked: usize) -> Fit {
        let s = &self.s[i];
        let own = self.own(i, keeps);
        let (reuse, lost) = match self.shared(i, keeps, own, &[]) {
            Some((at, _, _)) if at >= parked => (at, s.history.len()),
            _ if parked > own => (parked, s.history.len()),
            _ => (own, s.history.len() - own),
        };
        // (a job that goes on from the session's own conversation writes over an older branch of it)
        let loss = if s.job.is_some() {
            lost
        } else if self.over(i, job, body, keeps, true) {
            0
        } else if s.used.elapsed() >= STALE {
            lost / 10
        } else if s.back && own <= s.body {
            lost
        } else {
            lost / 4
        };
        let loss = if self.park.is_some() && lost >= PARK_MIN {
            loss / 16
        } else {
            loss
        };
        Fit { reuse, loss }
    }

    /// The session for a job: None to wait (every session that holds it is busy, or a busy one would cost WAIT_OVER
    /// tokens less to read than any idle one).
    fn pick(&self, job: &Job) -> Option<usize> {
        let prompt = &job.prompt;
        let n = prompt.len();
        let keeps = self.keeps(prompt);
        let body = body(prompt, &marks(prompt, self.t.open));
        let parked = self.park.as_ref().and_then(|p| p.best(prompt)).map_or(0, |b| b.1);
        let cells = |i: usize| self.e.session_ctx(i).0;
        let room = |i: usize| self.total > 0 || cells(i) > n + DECODE_MAX;
        // the sessions with room for the prompt and a round after it, else the largest (it ends at its last cell)
        let most = (0..self.s.len()).map(cells).max().unwrap_or(0);
        let holds: Vec<usize> = if (0..self.s.len()).any(room) {
            (0..self.s.len()).filter(|&i| room(i)).collect()
        } else {
            (0..self.s.len()).filter(|&i| cells(i) == most).collect()
        };
        // the fewest tokens to read, now (the prompt past the reuse) and likely later (the cached tokens written over),
        // then the most VRAM (a new conversation starts in the big session, a side request then takes a short one)
        let cost = |f: Fit| n - f.reuse + f.loss;
        let fit = |i: usize| self.fit(i, job, body, &keeps, parked);
        let key = |i: usize| (cost(fit(i)), std::cmp::Reverse(self.e.session_ctx(i).1));
        // an idle session whose client comes back in a moment is not taken by a job that does not go on from it
        let held = |i: usize| {
            let s = &self.s[i];
            s.tool
                && job.at.elapsed() < AGED
                && s.used.elapsed() < BACK_HOLD
                && self.own(i, &keeps) <= s.body
                && !self.over(i, job, body, &keeps, true)
        };
        let idle = holds
            .iter()
            .copied()
            .filter(|&i| self.s[i].job.is_none() && !held(i))
            .min_by_key(|&i| key(i))?;
        let busy = holds
            .iter()
            .copied()
            .filter(|&i| self.s[i].job.is_some())
            .min_by_key(|&i| key(i));
        match busy {
            Some(b) if cost(fit(b)) + WAIT_OVER < cost(fit(idle)) => None,
            _ => Some(idle),
        }
    }

    // the tokens a job reads from a session's checkpoint or a parked file at best
    fn reuse(&self, job: &Job) -> usize {
        let keeps = self.keeps(&job.prompt);
        let parked = self.park.as_ref().and_then(|p| p.best(&job.prompt)).map_or(0, |b| b.1);
        (0..self.s.len()).map(|i| self.own(i, &keeps)).fold(parked, usize::max)
    }

    fn busy(&self, j: usize) -> bool {
        self.s[j].job.is_some()
    }
    fn active(&self, j: usize) -> bool {
        self.busy(j) || (self.caps[j] > 0 && self.s[j].used.elapsed() < ACTIVE)
    }
    // the cells session j keeps while another job is sized: a busy one its size, an idle one what it read (0: none)
    fn kept(&self, j: usize) -> usize {
        if self.busy(j) {
            self.caps[j]
        } else if self.s[j].history.is_empty() {
            0
        } else {
            up(self.e.position(j) + DECODE_MAX + 1).min(self.most)
        }
    }

    /// Resizable sessions: the sizes for a job of n prompt tokens on session i (see sizes.rs).
    fn size_for(&self, i: usize, n: usize, max_tokens: usize) -> Admit {
        let seats: Vec<Seat> = (0..self.s.len())
            .map(|j| Seat {
                busy: self.busy(j),
                active: self.active(j),
                kept: self.kept(j),
                used: self.s[j].used,
                back: self.s[j].back,
                cap: self.caps[j],
            })
            .collect();
        sizes::size_for(&seats, i, n, max_tokens, self.budget(), self.most)
    }

    // the cells the sessions may hold together: Q4_TOTAL_CTX, and no more than leaves Q4_RAM_FREE_GB of the system's
    // RAM available (a cell past a session's VRAM ring has a pinned host copy); 0 for fixed sizes
    fn budget(&self) -> usize {
        let held: usize = self.s.iter().map(|s| s.history.len()).sum();
        ram_budget(self.total, held, mem_available().unwrap_or(0), self.ram_free, self.cell)
    }

    // the engine laid out with these sizes, VRAM for the hot sessions and session i
    fn lay(&mut self, caps: Vec<usize>, i: usize) -> Result<(), String> {
        let hot: Vec<bool> = (0..caps.len())
            .map(|j| caps[j] > 0 && (j == i || self.busy(j) || self.s[j].used.elapsed() < self.hot_for))
            .collect();
        if caps != self.caps || hot != self.hot {
            let t = Instant::now();
            self.e.layout(&caps, &hot)?;
            let vram: Vec<usize> = (0..caps.len()).map(|j| self.e.session_ctx(j).1).collect();
            eprintln!(
                "q4serve: sessions resized in {:.0} ms: cells {caps:?}, in VRAM {vram:?}",
                t.elapsed().as_secs_f64() * 1e3
            );
            (self.caps, self.hot) = (caps, hot);
        }
        Ok(())
    }

    // a busy session at its last cells grows a step when the others leave room
    fn grow(&mut self, i: usize) -> bool {
        let c = (self.caps[i] + STEP).min(self.most);
        let others: usize = (0..self.s.len()).filter(|&j| j != i).map(|j| self.caps[j]).sum();
        let total = self.budget();
        if total == 0 || c <= self.caps[i] || others + c > total {
            return false;
        }
        let mut caps = self.caps.clone();
        caps[i] = c;
        self.lay(caps, i)
            .map_err(|e| eprintln!("q4serve: a session growing: {e}"))
            .is_ok()
    }

    // the job with its prompt aligned to the session whose cache it then shares the most of (align)
    fn aligned(&self, mut job: Job) -> Job {
        let best = self
            .s
            .iter()
            .map(|s| {
                let p = align(&job.prompt, &s.history, &self.t.bytes);
                (common(&s.history, &p), p)
            })
            .max_by_key(|x| x.0);
        if let Some((_, p)) = best {
            job.prompt = p;
        }
        job
    }

    // a checkpoint at session i's position: ids 0 to 4 in turn near the ends of what it read, or `mark` (MARK + k: the
    // start of a prompt's message k + 2)
    fn save_as(&mut self, i: usize, mark: Option<i32>) -> Result<(), String> {
        let pos = self.e.position(i);
        let s = &mut self.s[i];
        if s.ckpts.iter().any(|c| c.0 == pos) {
            return Ok(());
        }
        let id = match mark {
            Some(id) => {
                s.ckpts.retain(|c| c.1 != id);
                id
            }
            None => match (0..MARK).find(|id| s.ckpts.iter().all(|c| c.1 != *id)) {
                Some(id) => id,
                None => {
                    let k = s.ckpts.iter().position(|c| c.1 < MARK).unwrap();
                    s.ckpts.remove(k).1
                }
            },
        };
        self.e.save(i, id)?;
        self.s[i].ckpts.push((pos, id));
        Ok(())
    }
    fn save(&mut self, i: usize) -> Result<(), String> {
        self.save_as(i, None)
    }
    // session j's conversation (PARK_MIN tokens or more, with checkpoints) to a file before it is written over
    fn park_session(&mut self, j: usize) {
        self.pin_start(j);
        let s = &self.s[j];
        let Some(store) = self.park.as_mut() else { return };
        if s.history.len() < PARK_MIN || s.ckpts.is_empty() || s.job.is_some() {
            return;
        }
        let (ids, stops): (Vec<i32>, Vec<usize>) = s.ckpts.iter().map(|c| (c.1, c.0)).unzip();
        let top = stops.iter().copied().max().unwrap_or(0);
        if !store.room(park_bytes(top, ids.len())) {
            eprintln!("q4serve: session {j} not parked: the disk is short of its free floor (Q4_PARK_FREE_GB)");
            return;
        }
        let path = store.path_new();
        let t = Instant::now();
        let r = self
            .e
            .park(j, &ids, &path)
            .and_then(|_| store.add(path.clone(), stops, ids, s.history[..top].to_vec()));
        match r {
            Ok(()) => eprintln!(
                "q4serve: session {j} parked ({top} tokens) in {:.2} s, {} parked",
                t.elapsed().as_secs_f64(),
                store.len()
            ),
            Err(e) => {
                eprintln!("q4serve: parking session {j}: {e}");
                let _ = std::fs::remove_file(&path);
            }
        }
    }
    // session j's start (its tools, its system prompt and the client's context its first prompt shared with recent
    // ones: its mark checkpoints, one where its conversation begins) to the pinned file, unless a pinned start covers
    // it: a new conversation that starts the same way reads only its own words
    fn pin_start(&mut self, j: usize) {
        let s = &self.s[j];
        if s.job.is_some() || !s.ckpts.iter().any(|c| c.1 >= MARK && c.0 == s.body) {
            return;
        }
        let mut pins: Vec<(usize, i32)> = s.ckpts.iter().copied().filter(|c| c.1 >= MARK).collect();
        pins.sort_unstable();
        let at = pins.last().map_or(0, |c| c.0);
        let (start, body) = (s.history[..at].to_vec(), s.body);
        let Some(store) = self.park.as_mut() else { return };
        let covered = store.covers(&start);
        if at < SHARE_MIN || covered || !store.room(park_bytes(at, pins.len())) {
            return;
        }
        let (stops, ids): (Vec<usize>, Vec<i32>) = pins.into_iter().unzip();
        let path = store.pin_path(&start, body);
        let r = self
            .e
            .park(j, &ids, &path)
            .and_then(|_| store.pin(path.clone(), stops, ids, start));
        match r {
            Ok(()) => eprintln!("q4serve: the start of session {j}'s conversation ({at} tokens) pinned"),
            Err(e) => {
                eprintln!("q4serve: pinning session {j}'s start: {e}");
                let _ = std::fs::remove_file(&path);
            }
        }
    }
    // a parked conversation into session i, from its checkpoint at `at`, its checkpoints to there session i's again
    // (its marks too, so a later prompt that parts from it early still starts near); the file stays parked, for a
    // prompt that shares only its start or a session lost before it parks again (one that cannot be read goes)
    fn unpark(&mut self, i: usize, p: Parked, at: usize, prompt: &[i32]) -> Result<usize, String> {
        let t = Instant::now();
        let pos = match self.e.unpark(i, &p.path, at, &p.ids) {
            Ok(pos) => pos,
            Err(e) => {
                Store::remove(&p);
                return Err(e);
            }
        };
        eprintln!(
            "q4serve: session {i} unparked ({pos} tokens) in {:.2} s",
            t.elapsed().as_secs_f64()
        );
        let mut back: Vec<(usize, i32)> = p.stops.iter().copied().zip(p.ids.iter().copied()).collect();
        back.retain(|c| c.0 <= pos && c.1 >= 0);
        back.sort_unstable();
        self.s[i].ckpts = back;
        self.s[i].history = prompt[..pos].to_vec();
        if let Some(store) = self.park.as_mut() {
            store.back(p);
        }
        Ok(pos)
    }

    fn start(&mut self, i: usize, job: Job, plan: Option<(Vec<usize>, Vec<usize>)>) {
        let waited = job.at.elapsed().as_secs_f64();
        let n = job.prompt.len();
        let keeps = self.keeps(&job.prompt);
        let from = self.s[i]
            .ckpts
            .iter()
            .filter(|c| c.0 <= keeps[i])
            .max_by_key(|c| c.0)
            .copied();
        let own = from.map_or(0, |c| c.0);
        let body_of = body(&job.prompt, &marks(&job.prompt, self.t.open));
        // a prompt that starts like another session's (the same tools, the same system prompt) begins with its state,
        // one that goes on from a parked conversation further with that
        let gone = plan.as_ref().map_or(&[][..], |p| &p.1[..]);
        let copy = self.shared(i, &keeps, own, gone);
        let parked = self.park.as_ref().and_then(|p| p.best(&job.prompt));
        let parked = parked.filter(|&(_, at)| at >= SHARE_MIN && at > own.max(copy.map_or(0, |c| c.0)));
        // out of the store at once: what is parked next may not push it out
        let parked = parked.and_then(|(k, at)| Some((self.park.as_mut()?.take(k), at)));
        let copy = copy.filter(|_| parked.is_none());
        // another conversation's cache the job writes over goes to a file first (not an older branch of the one it
        // goes on with)
        let mut evicted = plan
            .as_ref()
            .map_or(0, |p| p.1.iter().filter(|&&j| !self.s[j].history.is_empty()).count());
        if (copy.is_some() || parked.is_some() || own <= self.s[i].body) && !self.over(i, &job, body_of, &keeps, false)
        {
            evicted += !self.s[i].history.is_empty() as usize;
            self.park_session(i);
        }
        let r = match (copy, &parked, from) {
            (None, None, Some((pos, id))) => self.e.restore(i, id).map(|_| pos),
            _ => self.e.reset(i).map(|_| 0),
        };
        let r = r.and_then(|pos| match plan {
            Some((caps, evict)) => {
                for j in evict {
                    self.park_session(j);
                    self.s[j] = Session::default();
                }
                self.lay(caps, i).map(|_| pos)
            }
            None => Ok(pos),
        });
        let r = match (copy, parked) {
            (Some((at, j, id)), _) => r.and_then(|_| {
                self.e.copy_session(j, id, i).map(|_| {
                    self.s[i].ckpts.clear();
                    self.s[i].history = job.prompt[..at].to_vec();
                    at
                })
            }),
            (None, Some((p, at))) => match r {
                // a file that cannot be read (an older format, damaged): the prompt is read from its start
                Ok(_) => self.unpark(i, p, at, &job.prompt).or_else(|e| {
                    eprintln!("q4serve: session {i}: a parked file could not be read ({e}); reading the prompt");
                    self.s[i].ckpts.clear();
                    self.s[i].history.clear();
                    self.e.reset(i).map(|_| 0)
                }),
                Err(e) => {
                    if let Some(store) = self.park.as_mut() {
                        store.back(p);
                    }
                    Err(e)
                }
            },
            (None, None) => r,
        };
        let again = r.as_ref().map_or(0, |&pos| self.why_read(i, &job.prompt, pos));
        // one session engines: the job's own expert lookups are the counters' change while it runs
        let lookups = if self.s.len() == 1 {
            self.e.expert_lookups()
        } else {
            None
        };
        // the images whose tokens are read from pos on, encoded for the feeds (the rows before pos skipped)
        let r = r.and_then(|pos| self.see(i, &job, pos).map(|_| pos));
        let s = &mut self.s[i];
        match r {
            Ok(pos) => {
                // a later checkpoint is of tokens this job writes over
                s.ckpts.retain(|c| c.0 <= pos);
                s.history.truncate(pos);
                let _ = job.tx.send(Gen::Start {
                    input: n,
                    cached: pos,
                    session: i,
                    again,
                    evicted,
                    waited,
                });
                let mut marks = marks(&job.prompt, self.t.open);
                let opens = (1..n).rev().find(|&k| job.prompt[k] == self.t.open).unwrap_or(n - 1);
                let body_at = body(&job.prompt, &marks);
                let lasts = (1..opens).rev().find(|&k| job.prompt[k] == self.t.open).unwrap_or(0);
                let prevs = (1..lasts).rev().find(|&k| job.prompt[k] == self.t.open).unwrap_or(0);
                let ends = (lasts..opens)
                    .rev()
                    .find(|&k| job.prompt[k] == self.t.eos)
                    .unwrap_or(lasts);
                (s.client, s.body, s.back, s.tool) = (job.client.clone(), body_at, false, false);
                let learned = learned_mark(&job.prompt, body_at, opens, self.t.open, &self.starts);
                if conversation_start(&job.prompt, body_at, opens, self.t.open) {
                    self.starts.retain(|x| x[..] != job.prompt[..opens]);
                    self.starts.insert(0, job.prompt[..opens].to_vec());
                    self.starts.truncate(STARTS);
                }
                if let Some(at) = learned.filter(|&at| at > pos && !marks.contains(&at)) {
                    eprintln!("q4serve: session {i}: a checkpoint at {at}, where recent conversations part");
                    marks.push(at);
                    marks.sort_unstable();
                }
                let s = &mut self.s[i];
                s.job = Some(Active {
                    job,
                    marks,
                    opens,
                    lasts,
                    ends,
                    prevs,
                    fed: pos,
                    feeds: 0,
                    pending: None,
                    writing: None,
                    called: false,
                    generated: 0,
                    rounds: 0,
                    t0: Instant::now(),
                    lookups,
                });
            }
            Err(e) => {
                let _ = job.tx.send(Gen::Error(e));
            }
        }
    }

    fn see(&mut self, i: usize, job: &Job, pos: usize) -> Result<(), String> {
        if job.images.is_empty() {
            return Ok(());
        }
        for (a, b, img) in image_spans(&job.prompt, self.t.img_end, &job.images)? {
            if b <= pos {
                continue;
            }
            let skip = job.prompt[a..pos.max(a)].iter().filter(|&&t| t < 0).count();
            let (h, w) = (img.rows * CELL, img.cols * CELL);
            self.e.image(i, &img.pixels, h, w, skip)?;
        }
        Ok(())
    }

    // ends session i's job; the session keeps what it read and a checkpoint there
    fn finish(&mut self, i: usize, why: Result<Stop, String>) {
        let Some(a) = self.s[i].job.take() else { return };
        self.s[i].used = Instant::now();
        self.s[i].back = a.called || matches!(why, Ok(Stop::Gone | Stop::MaxTokens));
        self.s[i].tool = a.called && matches!(why, Ok(Stop::End));
        self.ended += 1;
        let saved = if why.is_ok() { self.save(i) } else { Ok(()) };
        let _ = a.job.tx.send(match (why, saved) {
            (Ok(stop), Ok(())) => {
                let own = a
                    .lookups
                    .zip(self.e.expert_lookups())
                    .map(|(s, e)| [e[0] - s[0], e[1] - s[1], e[2] - s[2]]);
                Gen::Done(stop, a.rounds, self.e.loop_closed(i), own)
            }
            (Err(e), _) | (_, Err(e)) => {
                let _ = self.e.reset(i);
                self.s[i] = Session::default();
                Gen::Error(e)
            }
        });
    }

    // sends a session's new tokens, up to the end token or max_tokens; Some when that ends its job
    fn emit(&mut self, i: usize, toks: &[i32]) -> Option<Stop> {
        let a = self.s[i].job.as_mut().unwrap();
        let mut out = Vec::new();
        let mut stop = None;
        for &t in toks {
            out.push(t as u32);
            a.generated += 1;
            a.called |= t == self.t.call;
            if t == self.t.eos {
                stop = Some(Stop::End);
                break;
            }
            if a.generated >= a.job.max_tokens {
                stop = Some(Stop::MaxTokens);
                break;
            }
        }
        self.generated += out.len() as u64;
        if a.job.tx.send(Gen::Tokens(out)).is_err() {
            stop = Some(Stop::Gone);
        }
        stop
    }

    // the tokens a cache or a parked file shares with a prompt past where it starts reading (read again, for want of
    // a checkpoint); for any, where they part and the checkpoints there were, in the log (each is a case to fix)
    fn why_read(&self, i: usize, prompt: &[i32], pos: usize) -> usize {
        let shared = |h: &[i32]| h.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        // the tokens about where the two part, on each side
        let around = |h: &[i32], n: usize| h[n.saturating_sub(6)..(n + 6).min(h.len())].to_vec();
        let live = self.s.iter().enumerate().map(|(j, s)| {
            let stops = s.ckpts.iter().map(|c| c.0).collect::<Vec<_>>();
            let n = shared(&s.history);
            (n, format!("session {j}"), stops, around(&s.history, n))
        });
        let parked = self.park.as_ref().and_then(|p| p.most_shared(prompt));
        let best = live
            .chain(parked.map(|(n, stops, there)| (n, "a parked file".to_string(), stops, there)))
            .max_by_key(|x| x.0);
        let shared = best.as_ref().map_or(0, |b| b.0.min(prompt.len().saturating_sub(1)));
        // shared only as far as the tools and system prompt: another conversation's, not this one read again
        if shared <= body(prompt, &marks(prompt, self.t.open)) {
            return 0;
        }
        if let Some((n, from, stops, there)) = best.filter(|b| b.0 > pos) {
            eprintln!(
                "q4serve: session {i} reads from {pos}: the prompt shares {n} tokens with {from}, its checkpoints at \
                 {stops:?}; tokens about the parting: there {there:?}, here {:?}",
                around(prompt, n)
            );
        }
        shared.saturating_sub(pos)
    }

    // one prompt chunk for session i; the chunks stop where the reply opens, for a checkpoint
    fn read(&mut self, i: usize) {
        let (a, feed) = (self.s[i].job.as_ref().unwrap(), self.feed);
        let (n, opens, lasts, ends, prevs) = (a.job.prompt.len(), a.opens, a.lasts, a.ends, a.prevs);
        let mut end = chunk_end(a.fed, feed, n, [prevs, lasts, ends, opens]);
        // a feed stops at a mark, for a checkpoint other sessions can start from
        let mark = a.marks.iter().position(|&m| m > a.fed && m <= end);
        if let Some(k) = mark {
            end = a.marks[k];
        }
        let chunk = a.job.prompt[a.fed..end].to_vec();
        let smp = a.job.sampling;
        match self.e.feed(i, &chunk, &smp) {
            Ok(next) => {
                self.s[i].history.extend_from_slice(&chunk);
                self.read += chunk.len() as u64;
                let a = self.s[i].job.as_mut().unwrap();
                (a.fed, a.feeds) = (end, a.feeds + 1);
                if let Some(k) = mark.filter(|_| end < n) {
                    if let Err(e) = self.save_as(i, Some(MARK + k as i32)) {
                        self.finish(i, Err(e));
                        return;
                    }
                }
                if end == n {
                    let a = self.s[i].job.as_mut().unwrap();
                    eprintln!("q4serve: session {i} read its prompt in {} calls", a.feeds);
                    a.pending = Some(next);
                    a.writing = Some(Instant::now());
                    a.t0 = Instant::now();
                    if let Some(stop) = self.emit(i, &[next]) {
                        self.finish(i, Ok(stop));
                    }
                } else if end == opens || end == ends || end == lasts || end == prevs || end + 1 == n {
                    if let Err(e) = self.save(i) {
                        self.finish(i, Err(e));
                    }
                }
            }
            Err(e) => self.finish(i, Err(e)),
        }
    }

    // one batched round for the sessions generating
    fn round(&mut self, ids: &[usize]) {
        let mut go = Vec::new();
        for &i in ids {
            if self.e.position(i) + DECODE_MAX + 1 > self.e.session_ctx(i).0 && !self.grow(i) {
                self.finish(i, Ok(Stop::MaxTokens));
            } else {
                go.push(i);
            }
        }
        if go.is_empty() {
            return;
        }
        let smp: Vec<Sampling> = go
            .iter()
            .map(|&i| self.s[i].job.as_ref().unwrap().job.sampling)
            .collect();
        match self.e.decode(&go, &smp) {
            Ok(outs) => {
                for (&i, toks) in go.iter().zip(outs) {
                    let a = self.s[i].job.as_mut().unwrap();
                    a.rounds += 1;
                    let old = a.pending.replace(*toks.last().unwrap()).unwrap();
                    self.s[i].history.push(old);
                    self.s[i].history.extend_from_slice(&toks[..toks.len() - 1]);
                    if let Some(stop) = self.emit(i, &toks) {
                        self.finish(i, Ok(stop));
                    }
                }
            }
            Err(e) => {
                for i in go {
                    self.finish(i, Err(e.clone()));
                }
            }
        }
    }

    fn publish(&mut self, queued: usize) {
        let probe = self.probed.elapsed() >= Duration::from_millis(500);
        let experts = if probe {
            self.probed = Instant::now();
            match self.e.expert_hits().and_then(|h| Ok((self.e.expert_tiers()?, h))) {
                Ok((t, h)) => {
                    let per = self.e.experts_per_layer();
                    let mut sum = vec![0u64; per];
                    for (k, v) in h.iter().enumerate() {
                        sum[k % per] += *v as u64;
                    }
                    let mut tiers = [0usize; 4];
                    for &x in &t {
                        tiers[match x {
                            0 | 1 => 0,
                            2 => 1,
                            _ => 2,
                        }] += 1;
                        tiers[3] += matches!(x, 1 | 2) as usize;
                    }
                    Some((sum, Cells::of(&h, &t), tiers))
                }
                Err(e) => {
                    eprintln!("q4serve: the panel's expert counts: {e}");
                    None
                }
            }
        } else {
            None
        };
        let vram = if probe {
            q4sys::vram_info()
                .map_err(|e| eprintln!("q4serve: the panel's VRAM figures: {e}"))
                .ok()
        } else {
            None
        };
        let mut st = self.stats.lock().unwrap();
        if let Some((sum, cells, tiers)) = experts {
            (st.experts, st.cells, st.tiers) = (sum, cells, tiers);
            (st.expert_bytes, st.lookups) = (self.e.expert_bytes(), self.e.expert_lookups());
        }
        if let Some(v) = vram {
            st.vram_mib = v;
            st.budget = self.budget();
        }
        (st.queued, st.generated, st.read) = (queued, self.generated, self.read);
        st.sessions = (0..self.s.len())
            .map(|i| {
                let a = self.s[i].job.as_ref();
                SessionStat {
                    busy: a.is_some(),
                    position: self.e.position(i),
                    reading: a.map_or(0, |a| a.job.prompt.len() - a.fed),
                    generated: a.map_or(0, |a| a.generated),
                    tok_s: a.map_or(0.0, |a| {
                        a.writing
                            .map_or(0.0, |w| a.generated as f64 / w.elapsed().as_secs_f64().max(1e-3))
                    }),
                    cells: self.e.session_ctx(i).0,
                    vram_cells: self.e.session_ctx(i).1,
                }
            })
            .collect();
    }
}

/// Runs the engine until every sender of `rx` is gone.
/// `budget`: with a total above 0, the engine is resizable and its sessions share that many cells (each up to its
/// max_ctx), no more than leaves `ram_free` bytes of the system's RAM available.
/// `t.open`: the token that opens a chat message (a prompt's marks are where its second and third messages start);
/// `hot_for`: how long after its last request a resizable session keeps VRAM.
/// `park`: where sessions given up are parked (None: nowhere). Returns once told to stop (its sessions parked) or every
/// sender of `rx` is gone.
pub fn run(
    e: Engine,
    rx: Receiver<Work>,
    t: Tokens,
    budget: Budget,
    hot_for: Duration,
    park: Option<Store>,
    stats: Arc<Mutex<Stats>>,
) {
    let Budget {
        total,
        ram_free,
        decode_share,
    } = budget;
    let mut turns = Turns::new(decode_share);
    let n = e.sessions();
    let most = e.max_ctx();
    let cell = e.cell_host_bytes();
    let feed = e.prompt_chunk();
    let mut s = Sched {
        e,
        feed,
        t,
        s: (0..n).map(|_| Session::default()).collect(),
        stats,
        generated: 0,
        read: 0,
        probed: Instant::now() - Duration::from_secs(1),
        ended: 0,
        total,
        most,
        caps: vec![0; n],
        hot: vec![false; n],
        hot_for,
        park,
        starts: Vec::new(),
        ram_free,
        cell,
    };
    s.caps = (0..n).map(|i| s.e.session_ctx(i).0).collect();
    let mut queue: VecDeque<Job> = VecDeque::new();
    let mut seen = u64::MAX; // the jobs ended at the last look for sessions, and the queue's length then
    let mut waiting = 0;
    let mut turn = n - 1; // the session that read the last prompt chunk
    s.publish(0);
    loop {
        // wait for work only when there is none; then take whatever else has come in
        let mut stop = false;
        if queue.is_empty() && s.s.iter().all(|x| x.job.is_none()) {
            match rx.recv() {
                Ok(Work::Job(j)) => {
                    let j = s.aligned(j);
                    let until = Instant::now() + company_wait(n, s.reuse(&j), j.prompt.len());
                    queue.push_back(j);
                    while let Ok(w) = rx.recv_timeout(until.saturating_duration_since(Instant::now())) {
                        match w {
                            Work::Job(j) => {
                                let j = s.aligned(j);
                                let goes_on = company_wait(n, s.reuse(&j), j.prompt.len()).is_zero();
                                queue.push_back(j);
                                if goes_on {
                                    break;
                                }
                            }
                            Work::Stop => stop = true,
                        }
                    }
                }
                Ok(Work::Stop) => stop = true,
                Err(_) => return,
            }
        } else if seen == s.ended && waiting == queue.len() && s.s.iter().all(|x| x.job.is_none()) {
            // jobs held back, nothing running and nothing new: wait for a request or the hold to run out, then look again
            match rx.recv_timeout(Duration::from_secs(1)) {
                Ok(Work::Job(j)) => queue.push_back(s.aligned(j)),
                Ok(Work::Stop) => stop = true,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => seen = u64::MAX,
                Err(_) => return,
            }
        }
        while let Ok(w) = rx.try_recv() {
            match w {
                Work::Job(j) => queue.push_back(s.aligned(j)),
                Work::Stop => stop = true,
            }
        }
        if stop {
            for i in 0..n {
                s.finish(i, Ok(Stop::Gone));
                s.park_session(i);
            }
            return;
        }
        // queued jobs, the one that reads the least first (the earliest of equals), each to the session that saves the
        // most reading (or waiting for one); looked at again only when a job came in or one ended
        // (a queued job whose client went away is not read)
        queue.retain(|j| !j.tx.is_closed());
        let aged = s.s.iter().any(|x| x.job.is_none()) && queue.iter().any(|j| j.at.elapsed() >= AGED);
        if seen != s.ended || waiting != queue.len() || aged {
            while !queue.is_empty() {
                let waits: Vec<Duration> = queue.iter().map(|j| j.at.elapsed()).collect();
                let k = next_job(&waits, |k| s.reuse(&queue[k]));
                let first = queue.remove(k).unwrap();
                queue.push_front(first);
                let job = &queue[0];
                let Some(i) = s.pick(job) else { break };
                let plan = match s.total > 0 {
                    false => None,
                    true => match s.size_for(i, job.prompt.len(), job.max_tokens) {
                        Admit::Wait => break,
                        Admit::Go(caps, evict) => Some((caps, evict)),
                        Admit::TooLong(most) => {
                            let job = queue.pop_front().unwrap();
                            let m = format!("prompt is too long: {} tokens > {most} maximum", job.prompt.len());
                            let _ = job.tx.send(Gen::Refused(m));
                            continue;
                        }
                    },
                };
                let job = queue.pop_front().unwrap();
                s.start(i, job, plan);
            }
            (seen, waiting) = (s.ended, queue.len());
        }
        // a client that went away while its prompt is read
        for i in 0..n {
            if s.s[i].job.as_ref().is_some_and(|a| a.job.tx.is_closed()) {
                s.finish(i, Ok(Stop::Gone));
            }
        }
        // one prompt chunk, the sessions reading in turn: a short tool result does not wait behind a long prompt, and
        // a long one is not put off by a stream of short ones
        let reading = |i: usize| s.s[i].job.as_ref().is_some_and(|a| a.pending.is_none());
        let writing = (0..n).any(|i| s.s[i].job.as_ref().is_some_and(|a| a.pending.is_some()));
        if turns.may_read(writing) {
            if let Some(i) = (1..=n).map(|k| (turn + k) % n).find(|&i| reading(i)) {
                let t = Instant::now();
                s.read(i);
                if writing {
                    if let Err(e) = s.e.wait() {
                        eprintln!("q4serve: waiting for a prompt chunk: {e}");
                    }
                }
                turns.read(t.elapsed(), writing);
                turn = i;
            }
        }
        let gen: Vec<usize> = (0..n)
            .filter(|&i| s.s[i].job.as_ref().is_some_and(|a| a.pending.is_some()))
            .collect();
        if !gen.is_empty() {
            let t = Instant::now();
            s.round(&gen);
            turns.round(t.elapsed());
        }
        s.publish(queue.len());
    }
}

/// Resizable sessions' budget: the cells they share (0: fixed sizes) and the system RAM, bytes, they leave available.
pub struct Budget {
    pub total: usize,
    pub ram_free: u64,
    /// the share of the GPU's time the sessions writing a reply get while another reads a prompt (0: a decode round
    /// a prompt chunk, as before)
    pub decode_share: f64,
}

/// Prompt reading and decode rounds in turn by time: while a session writes, each prompt chunk owes the writers
/// `share / (1 - share)` of the chunk's time in rounds before the next chunk is read (one agent's long tool result read
/// at a few hundred ms a chunk must not hold another's reply to a round every chunk).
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

/// The cells sessions may hold together under `total` (0: fixed sizes, no budget) when they hold `held` now and the
/// system has `avail` bytes of RAM available, of which `floor` must stay: each cell more takes `cell` bytes.
pub fn ram_budget(total: usize, held: usize, avail: u64, floor: u64, cell: u64) -> usize {
    if total == 0 {
        return 0;
    }
    total.min(held + (avail.saturating_sub(floor) / cell.max(1)) as usize)
}

/// The system's available RAM (MemAvailable), bytes; None when it cannot be read (q4serve refuses to start then).
pub fn mem_available() -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo").ok().and_then(|m| {
        m.lines()
            .find(|l| l.starts_with("MemAvailable:"))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|k| k.parse::<u64>().ok())
            .map(|k| k * 1024)
    })
}

/// Where a prompt chunk read from `fed` ends: at the next of the marks (the previous message, the last one, its end,
/// where the reply opens) at most `feed` tokens on, then one token short of the prompt's end `n`, for a checkpoint
/// where the same prompt again, or one that goes on after an interrupted reply, starts from (a chunk at a time too:
/// the reply's mark may be far before it), then the end.
fn chunk_end(fed: usize, feed: usize, n: usize, marks: [usize; 4]) -> usize {
    match marks.iter().find(|&&m| fed < m) {
        Some(&m) => (fed + feed).min(m),
        None if fed + 1 < n => (fed + feed).min(n - 1),
        None => n,
    }
}

/// The queued job placed next, of jobs that waited `waits`: the one that waited longest of those waiting AGED or more,
/// else the one that reads the least (`reuse(k)` tokens it reads from a cache or a parked file at best), the earliest
/// of equals.
fn next_job(waits: &[Duration], reuse: impl Fn(usize) -> usize) -> usize {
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

#[cfg(test)]
mod tests {
    use super::{
        align, body, chunk_end, company_wait, conversation_start, image_spans, learned_mark, marks, next_job,
        ram_budget, Cells, Turns, AGED, BACK, BURST, CELLS,
    };
    use crate::pixels::Image;
    use std::sync::Arc;

    // each run of an image's tokens up to the end token is a span of that image (the same image twice: two spans);
    // tokens of two images in one run, an id with no image, a run with no end are errors
    #[test]
    fn image_spans_follow_the_end_tokens() {
        let img = |id| {
            Arc::new(Image {
                cols: 1,
                rows: 2,
                pixels: Vec::new(),
                id,
            })
        };
        let (a, b, end, brk) = (-5, -9, 13, 12);
        let imgs = [img(a), img(b)];
        let p = [1, a, brk, a, end, 7, b, brk, b, end, a, brk, a, end];
        let spans = image_spans(&p, end, &imgs).unwrap();
        let got: Vec<(usize, usize, i32)> = spans.iter().map(|s| (s.0, s.1, s.2.id)).collect();
        assert_eq!(got, [(1, 4, a), (6, 9, b), (10, 13, a)]);
        assert!(image_spans(&[a, brk, b, end], end, &imgs).is_err());
        assert!(image_spans(&[-3, end], end, &imgs).is_err());
        assert!(image_spans(&[a, brk, a], end, &imgs).is_err());
        assert!(image_spans(&[1, 2, 3], end, &[]).unwrap().is_empty());
    }

    // the most reused job goes first, until another waited AGED: then the longest waiting does (a conversation that
    // reuses little is not kept out by two that take turns)
    #[test]
    fn a_job_that_waited_long_goes_before_the_most_reused() {
        let s = Duration::from_secs;
        let reuse = [10_000, 45_000, 30_000, 10_000];
        assert_eq!(next_job(&[s(5), s(1), s(0), s(5)], |k| reuse[k]), 1);
        assert_eq!(next_job(&[s(5), s(5), s(5), s(5)], |k| [7, 7, 7, 7][k]), 0);
        assert_eq!(next_job(&[AGED, s(1), s(0), AGED + s(3)], |k| reuse[k]), 3);
        assert_eq!(next_job(&[AGED + s(3), s(1), s(0), AGED + s(3)], |k| reuse[k]), 0);
    }
    use std::time::Duration;

    // a slice's tier is the slowest one holding a quarter of its routes (each expert's plus one)
    #[test]
    fn map_cells_sum_routes_and_take_the_slowest_quarter() {
        let n = 2 * CELLS;
        let (mut hits, mut tiers) = (vec![0u32; n], vec![0u8; n]);
        (hits[0], hits[1], tiers[1]) = (9, 1, 3); // slice 0: 2 of 12 on file: under a quarter
        (hits[2], hits[3], tiers[3]) = (5, 5, 2); // slice 1: half in RAM
        (tiers[4], tiers[5]) = (1, 3); // slice 2: no routes, one expert of two on file (the other in VRAM and RAM)
        let c = Cells::of(&hits, &tiers);
        assert_eq!((c.total, c.uses.len(), c.tier.len()), (n, CELLS, CELLS));
        assert_eq!((c.uses[0], c.tier[0]), (10, 0));
        assert_eq!((c.uses[1], c.tier[1]), (10, 2));
        assert_eq!((c.uses[2], c.tier[2]), (0, 3));
        assert_eq!(Cells::of(&[], &[]).total, 0);
    }

    // while a session writes, a prompt chunk is followed by rounds for its share of the time; with none writing,
    // chunks follow one another; share 0 is a round a chunk as before
    #[test]
    fn writers_get_their_share_of_the_time() {
        let ms = Duration::from_millis;
        let mut t = Turns::new(0.5);
        assert!(t.may_read(true));
        t.read(ms(200), true);
        assert!(!t.may_read(true));
        assert!(t.may_read(false));
        t.round(ms(120));
        assert!(!t.may_read(true));
        t.round(ms(80));
        assert!(t.may_read(true));
        t.read(ms(200), true);
        t.read(ms(200), false);
        assert!(t.may_read(true));
        let mut z = Turns::new(0.0);
        z.read(ms(200), true);
        assert!(z.may_read(true));
    }

    // the budget follows the RAM left above the floor, never past the configured total; fixed sizes have none
    #[test]
    fn the_budget_keeps_the_ram_floor() {
        const GIB: u64 = 1 << 30;
        let cell = 5760;
        assert_eq!(ram_budget(0, 1000, 20 * GIB, 4 * GIB, cell), 0);
        assert_eq!(
            ram_budget(4 << 20, 0, 20 * GIB, 4 * GIB, cell),
            (16 * GIB / cell) as usize
        );
        assert_eq!(ram_budget(1 << 20, 0, 20 * GIB, 4 * GIB, cell), 1 << 20);
        assert_eq!(ram_budget(4 << 20, 300_000, 4 * GIB, 4 * GIB, cell), 300_000);
        assert_eq!(ram_budget(4 << 20, 300_000, 3 * GIB, 4 * GIB, cell), 300_000);
    }

    // a reply the model wrote as "ab" + "c" and the client's text tokenized as "abc": the prompt takes the reply's
    // tokens and goes on with the history past them; bytes that differ stay the prompt's own
    #[test]
    fn align_takes_the_history_tokens_of_the_same_bytes() {
        let bytes: Vec<Vec<u8>> = ["x", "ab", "c", "abc", "d", "e"]
            .iter()
            .map(|s| s.as_bytes().to_vec())
            .collect();
        let h = [0, 1, 2, 4];
        assert_eq!(align(&[0, 3, 4, 5], &h, &bytes), vec![0, 1, 2, 4, 5]);
        assert_eq!(align(&[0, 3, 5], &h, &bytes), vec![0, 1, 2, 5]);
        assert_eq!(align(&[0, 4, 5], &h, &bytes), vec![0, 4, 5]);
    }

    // a prompt read a chunk at a time: to each mark in turn, then one short of its end, then the end; never more than a
    // chunk at once, even when the reply's mark is near the start (a single long message)
    // with one session a request that reads everything waits for company; a short conversation's next turn (most of
    // its prompt cached) and every request with several sessions start at once
    #[test]
    fn only_a_cold_request_with_one_session_waits_for_company() {
        assert_eq!(company_wait(1, 0, 40_000), BURST);
        assert_eq!(
            company_wait(1, 355, 383),
            Duration::ZERO,
            "a short conversation goes on"
        );
        assert_eq!(company_wait(1, 30_000, 33_000), Duration::ZERO);
        assert_eq!(
            company_wait(4, 0, 40_000),
            Duration::ZERO,
            "several sessions: the title runs beside the turn"
        );
    }

    #[test]
    fn chunks_stop_at_marks_and_never_pass_the_chunk() {
        assert_eq!(chunk_end(0, 512, 5000, [100, 200, 4000, 4990]), 100);
        assert_eq!(chunk_end(200, 512, 5000, [100, 200, 4000, 4990]), 712);
        assert_eq!(chunk_end(3900, 512, 5000, [100, 200, 4000, 4990]), 4000);
        assert_eq!(chunk_end(4990, 512, 5000, [100, 200, 4000, 4990]), 4999);
        assert_eq!(chunk_end(4999, 512, 5000, [100, 200, 4000, 4990]), 5000);
        assert_eq!(chunk_end(21, 8192, 233_884, [0, 0, 21, 21]), 8213);
        assert_eq!(chunk_end(229_397, 8192, 233_884, [0, 0, 21, 21]), 233_883);
    }

    // a first prompt: tools, a system prompt, then the user's message (the client's context, then the words) and the
    // reply's opening; 1 opens a message, 9 / 8 / 7 the roles
    fn first(context: usize, words: &[i32]) -> Vec<i32> {
        let mut p = vec![1, 9];
        p.extend(vec![20; 3000]);
        p.extend([1, 9]);
        p.extend(vec![21; 500]);
        p.extend([1, 8]);
        p.extend(vec![22; context]);
        p.extend(words);
        p.extend([1, 7]);
        p
    }

    fn mark_of(p: &[i32], starts: &[Vec<i32>]) -> Option<usize> {
        let opens = (1..p.len()).rev().find(|&k| p[k] == 1).unwrap();
        learned_mark(p, body(p, &marks(p, 1)), opens, 1, starts)
    }

    #[test]
    fn a_first_prompt_learns_where_conversations_part() {
        let (a, b) = (first(4000, &[30, 31]), first(4000, &[40, 41, 42]));
        assert_eq!(body(&b, &marks(&b, 1)), 3504);
        assert_eq!(
            mark_of(&b, std::slice::from_ref(&a)),
            Some(3504 + 2 + 4000 - BACK),
            "short of the user's words"
        );
        assert_eq!(mark_of(&b, &[]), None, "nothing to learn from");
        let (c, d) = (first(500, &[30]), first(500, &[40]));
        assert_eq!(mark_of(&d, &[c]), None, "too little past the system prompt");
        let mut later = b.clone();
        later.extend([50, 51, 1, 8, 52, 1, 7]);
        assert_eq!(
            mark_of(&later, std::slice::from_ref(&a)),
            None,
            "not a conversation's first prompt"
        );
        let starts = |p: &[i32]| {
            let opens = (1..p.len()).rev().find(|&k| p[k] == 1).unwrap();
            conversation_start(p, body(p, &marks(p, 1)), opens, 1)
        };
        let side = vec![1, 9, 21, 21, 1, 8, 30, 31, 1, 7];
        assert!(
            starts(&a) && !starts(&later) && !starts(&side),
            "a start; a later prompt; a side request"
        );
    }
}
