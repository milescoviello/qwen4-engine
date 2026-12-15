//! The engine thread. Each request goes to the idle session whose tokens share the longest prefix with its prompt; the
//! session goes back to its nearest checkpoint inside that prefix and reads the rest of the prompt in chunks, between
//! batched rounds of the sessions that are generating. A session keeps two checkpoints near the ends of what it read
//! last: within 16 tokens before the end of the last prompt (so the same prompt again still has tokens to read) and the
//! end of its last reply. It also keeps one at the start of a prompt's second message and one at its third: where the
//! template's block (the tools) and a system prompt end, which a new conversation shares with the last one.

use std::collections::VecDeque;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use q4sys::{Engine, Sampling, DECODE_MAX};
use tokio::sync::mpsc::UnboundedSender;

/// What a request hears back.
pub enum Gen {
    Start {
        input: usize,
        cached: usize,
    },
    Tokens(Vec<u32>),
    /// the reply ended; its decode rounds (every token after the first comes from one)
    Done(Stop, usize),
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
    /// the least cells its session holds (beside its prompt and output)
    pub min_ctx: usize,
    pub tx: UnboundedSender<Gen>,
}

/// Per session, for the status endpoint and the panel.
#[derive(Clone, Debug, Default)]
pub struct SessionStat {
    pub busy: bool,
    pub position: usize,
    pub reading: usize,
    pub generated: usize,
    pub tok_s: f64,
}

#[derive(Default)]
pub struct Stats {
    pub sessions: Vec<SessionStat>,
    pub queued: usize,
    /// tokens generated and prompt tokens read since the start
    pub generated: u64,
    pub read: u64,
}

const FEED: usize = 512; // prompt tokens a session reads between two rounds (without prompt groups)

// checkpoint ids: 0 and 1 near the ends of the last prompt and reply, PREFIX at the starts of a prompt's second and
// third messages
const PREFIX: [i32; 2] = [2, 3];
// the shortest prompt start kept for a warm start (a shorter one reads about as fast as the warm start saves)
const WARM_MIN: usize = 1024;

struct Active {
    job: Job,
    marks: Vec<usize>, // the starts of the prompt's second and third messages
    fed: usize,
    pending: Option<i32>,
    generated: usize,
    rounds: usize,
    t0: Instant,
}

#[derive(Default)]
struct Session {
    history: Vec<i32>,
    ckpts: Vec<(usize, i32)>, // (position, id), oldest first
    job: Option<Active>,
}

fn common(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

// the prompt through the opening token of its first message that is not a system message, when that is WARM_MIN
// tokens or more
fn warm_part(p: &[i32], open: i32, system: Option<i32>) -> Option<&[i32]> {
    let k = (1..p.len()).find(|&k| p[k] == open && p.get(k + 1).copied() != system)?;
    (k + 1 >= WARM_MIN).then(|| &p[..=k])
}

// the starts of a prompt's second and third messages (the token that opens a message)
fn marks_of(prompt: &[i32], open: Option<i32>) -> Vec<usize> {
    let Some(t) = open else { return Vec::new() };
    (1..prompt.len()).filter(|&k| prompt[k] == t).take(2).collect()
}

struct Sched {
    e: Engine,
    eos: i32,
    s: Vec<Session>,
    stats: Arc<Mutex<Stats>>,
    generated: u64,
    read: u64,
    counts: Option<String>,
    feed: usize,
    open: Option<i32>,
    system: Option<i32>,  // the role token of a system message
    warm: Option<String>, // where a largest session's prompt start goes (warm_start)
    warmed: Vec<i32>,
}

impl Sched {
    // a checkpoint id near the ends for session i: a free one, else the older one's
    fn end_id(&mut self, i: usize) -> i32 {
        let s = &mut self.s[i];
        match (0..2).find(|id| s.ckpts.iter().all(|c| c.1 != *id)) {
            Some(id) => id,
            None => {
                let k = s.ckpts.iter().position(|c| c.1 < 2).unwrap();
                s.ckpts.remove(k).1
            }
        }
    }

    fn save(&mut self, i: usize) -> Result<(), String> {
        let pos = self.e.position(i);
        if self.s[i].ckpts.iter().any(|c| c.0 == pos) {
            return Ok(());
        }
        let id = self.end_id(i);
        self.e.save(i, id)?;
        self.s[i].ckpts.push((pos, id));
        Ok(())
    }

    fn start(&mut self, i: usize, job: Job) {
        let n = job.prompt.len();
        let keep = common(&self.s[i].history, &job.prompt).min(n - 1);
        let from = self.s[i]
            .ckpts
            .iter()
            .filter(|c| c.0 <= keep)
            .max_by_key(|c| c.0)
            .copied();
        let r = match from {
            Some((pos, id)) => self.e.restore(i, id).map(|_| pos),
            None => self.e.reset(i).map(|_| 0),
        };
        let s = &mut self.s[i];
        match r {
            Ok(pos) => {
                // a later checkpoint is of tokens this job writes over
                s.ckpts.retain(|c| c.0 <= pos);
                s.history.truncate(pos);
                let _ = job.tx.send(Gen::Start { input: n, cached: pos });
                s.job = Some(Active {
                    marks: marks_of(&job.prompt, self.open),
                    job,
                    fed: pos,
                    pending: None,
                    generated: 0,
                    rounds: 0,
                    t0: Instant::now(),
                });
            }
            Err(e) => {
                let _ = job.tx.send(Gen::Error(e));
            }
        }
    }

    // ends session i's job; the session keeps what it read and a checkpoint there
    fn finish(&mut self, i: usize, why: Result<Stop, String>) {
        let Some(a) = self.s[i].job.take() else { return };
        if let Some(path) = &self.counts {
            if let Err(e) = self.e.expert_counts().and_then(|c| write_profile(path, &c)) {
                eprintln!("q4serve: expert counts: {e}");
            }
        }
        let saved = if why.is_ok() { self.save(i) } else { Ok(()) };
        let _ = a.job.tx.send(match (why, saved) {
            (Ok(stop), Ok(())) => Gen::Done(stop, a.rounds),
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
            if t == self.eos {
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

    // the next `feed` tokens of session i's prompt, with checkpoints on the way: at its marks and the last multiple of
    // 16 before its end, each a multiple of 16 on from where this feed starts
    fn read(&mut self, i: usize) {
        let a = self.s[i].job.as_ref().unwrap();
        let n = a.job.prompt.len();
        let (fed, end) = (a.fed, a.fed.saturating_add(self.feed).min(n));
        let at = |m: usize| fed + (m - fed) / 16 * 16;
        let mut marks: Vec<(usize, i32)> = Vec::new();
        for (k, &m) in a.marks.iter().enumerate() {
            if m > fed && at(m) > fed && at(m) <= end && at(m) < n && marks.last().is_none_or(|l| l.0 < at(m)) {
                marks.push((at(m), PREFIX[k]));
            }
        }
        let chunk = a.job.prompt[fed..end].to_vec();
        let smp = a.job.sampling;
        if end == n && n > fed + 1 && at(n - 1) > fed && marks.last().is_none_or(|l| l.0 < at(n - 1)) {
            let id = self.end_id(i);
            marks.push((at(n - 1), id));
        }
        match self.e.feed_marked(i, &chunk, &marks, &smp) {
            Ok(next) => {
                let s = &mut self.s[i];
                for &(p, id) in &marks {
                    s.ckpts.retain(|c| c.1 != id);
                    s.ckpts.push((p, id));
                }
                s.history.extend_from_slice(&chunk);
                self.read += chunk.len() as u64;
                self.s[i].job.as_mut().unwrap().fed = end;
                if end == n && self.e.session_ctx(i) == self.e.max_ctx() {
                    self.keep_warm(i);
                }
                let a = self.s[i].job.as_mut().unwrap();
                if end == n {
                    a.pending = Some(next);
                    a.t0 = Instant::now();
                    if let Some(stop) = self.emit(i, &[next]) {
                        self.finish(i, Ok(stop));
                    }
                }
            }
            Err(e) => self.finish(i, Err(e)),
        }
    }

    // session i's prompt through the opening token of its first message that is not a system message (the
    // template's block and a system prompt, which new conversations share) to the warm file, by a rename, when it
    // changed
    fn keep_warm(&mut self, i: usize) {
        let (Some(path), Some(open), Some(a)) = (self.warm.clone(), self.open, self.s[i].job.as_ref()) else {
            return;
        };
        let Some(start) = warm_part(&a.job.prompt, open, self.system).map(|s| s.to_vec()) else {
            return;
        };
        if start == self.warmed {
            return;
        }
        let tmp = format!("{path}.tmp");
        let text = serde_json::to_string(&start).expect("token ids serialize");
        match std::fs::write(&tmp, text).and_then(|_| std::fs::rename(&tmp, &path)) {
            Ok(()) => self.warmed = start,
            Err(e) => eprintln!("q4serve: warm file {path}: {e}"),
        }
    }

    // one batched round for the sessions generating
    fn round(&mut self, ids: &[usize]) {
        let mut go = Vec::new();
        for &i in ids {
            if self.e.position(i) + DECODE_MAX + 1 > self.e.session_ctx(i) {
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

    fn publish(&self, queued: usize) {
        let mut st = self.stats.lock().unwrap();
        (st.queued, st.generated, st.read) = (queued, self.generated, self.read);
        st.sessions = (0..self.s.len())
            .map(|i| {
                let a = self.s[i].job.as_ref();
                SessionStat {
                    busy: a.is_some(),
                    position: self.e.position(i),
                    reading: a.map_or(0, |a| a.job.prompt.len() - a.fed),
                    generated: a.map_or(0, |a| a.generated),
                    tok_s: a.map_or(0.0, |a| a.generated as f64 / a.t0.elapsed().as_secs_f64().max(1e-3)),
                }
            })
            .collect();
    }
}

/// Runs the engine until every sender of `rx` is gone.
/// With `counts`, each layer's routed expert counts go to that file (an expert profile) after every job; with prompt
/// groups (`group` above 1) a session reads its whole prompt between two rounds.
/// `open`: the token that opens a message (checkpoints at the starts of a prompt's second and third) and `system` the
/// role token of a system message after it; `warm`: the file a largest session's prompt start goes to (see
/// `warm_start`).
#[allow(clippy::too_many_arguments)]
pub fn run(
    e: Engine,
    rx: Receiver<Job>,
    eos: i32,
    open: Option<i32>,
    system: Option<i32>,
    stats: Arc<Mutex<Stats>>,
    counts: Option<String>,
    group: usize,
    warm: Option<String>,
) {
    let n = e.sessions();
    let mut s = Sched {
        e,
        eos,
        s: (0..n).map(|_| Session::default()).collect(),
        stats,
        generated: 0,
        read: 0,
        counts,
        // with prompt groups the whole prompt at once: the drafter reads only its last positions
        feed: if group > 1 { usize::MAX } else { FEED },
        open,
        system,
        warm,
        warmed: Vec::new(),
    };
    let mut queue: VecDeque<Job> = VecDeque::new();
    s.publish(0);
    loop {
        // wait for work only when there is none; then take whatever else has come in
        if queue.is_empty() && s.s.iter().all(|x| x.job.is_none()) {
            match rx.recv() {
                Ok(j) => queue.push_back(j),
                Err(_) => return,
            }
        }
        while let Ok(j) = rx.try_recv() {
            queue.push_back(j);
        }
        // queued jobs to the smallest sessions that hold their prompt and output (else the longest), waiting when those
        // are busy: a side request never takes the conversation's session; among them the least work and loss (the
        // prompt left to read plus the cached tokens written over)
        while let Some(job) = queue.front() {
            let need = (job.prompt.len() + job.max_tokens + DECODE_MAX + 1).max(job.min_ctx);
            let cap = (0..n)
                .map(|i| s.e.session_ctx(i))
                .filter(|&c| c >= need)
                .min()
                .unwrap_or_else(|| s.e.max_ctx());
            let best = (0..n)
                .filter(|&i| s.s[i].job.is_none() && s.e.session_ctx(i) == cap)
                .min_by_key(|&i| {
                    let c = common(&s.s[i].history, &job.prompt);
                    (job.prompt.len() - c) + (s.s[i].history.len() - c)
                });
            let Some(i) = best else { break };
            let job = queue.pop_front().unwrap();
            s.start(i, job);
        }
        // a client that went away while its prompt is read
        for i in 0..n {
            if s.s[i].job.as_ref().is_some_and(|a| a.job.tx.is_closed()) {
                s.finish(i, Ok(Stop::Gone));
            }
        }
        if let Some(i) = (0..n).find(|&i| s.s[i].job.as_ref().is_some_and(|a| a.pending.is_none())) {
            s.read(i);
        }
        let gen: Vec<usize> = (0..n)
            .filter(|&i| s.s[i].job.as_ref().is_some_and(|a| a.pending.is_some()))
            .collect();
        if !gen.is_empty() {
            s.round(&gen);
        }
        s.publish(queue.len());
    }
}

// one line of 256 counts a layer (the engine's expert profile), written whole by a rename
fn write_profile(path: &str, c: &[u64]) -> Result<(), String> {
    let text: String = c
        .chunks(256)
        .map(|l| l.iter().map(u64::to_string).collect::<Vec<_>>().join(" ") + "\n")
        .collect();
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, text)
        .and_then(|_| std::fs::rename(&tmp, path))
        .map_err(|e| e.to_string())
}

/// A job for the largest session that reads the prompt start kept in the warm file (by an earlier run), so the first
/// conversation after a start finds it cached; None without a file. The receiver ends with the job.
pub fn warm_start(path: &str) -> Option<(Job, tokio::sync::mpsc::UnboundedReceiver<Gen>)> {
    let text = std::fs::read_to_string(path).ok()?;
    let prompt: Vec<i32> = match serde_json::from_str(&text) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("q4serve: warm file {path}: {e}");
            return None;
        }
    };
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let sampling = Sampling {
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        seed: 0,
    };
    let job = Job {
        prompt,
        sampling,
        max_tokens: 1,
        min_ctx: usize::MAX,
        tx,
    };
    Some((job, rx))
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPEN: i32 = 1;
    const SYSTEM: i32 = 2;
    const USER: i32 = 3;

    // a message: the opening token, its role and n tokens of text
    fn message(role: i32, n: usize) -> Vec<i32> {
        let mut m = vec![OPEN, role];
        m.extend(std::iter::repeat_n(9, n));
        m
    }

    #[test]
    fn warm_part_ends_at_the_first_message_that_is_not_a_system_message() {
        let p = [message(SYSTEM, 600), message(SYSTEM, 600), message(USER, 10)].concat();
        let part = warm_part(&p, OPEN, Some(SYSTEM)).expect("a long system start");
        assert_eq!(part.len(), 2 * 602 + 1);
        assert_eq!(*part.last().unwrap(), OPEN);
        assert_eq!(p[part.len()], USER);
    }

    #[test]
    fn warm_part_skips_a_short_start() {
        // the template's block alone before the user's message, as when a request has no system prompt
        let p = [message(SYSTEM, 12), message(USER, 5000)].concat();
        assert_eq!(warm_part(&p, OPEN, Some(SYSTEM)), None);
    }
}
