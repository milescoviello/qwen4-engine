//! The engine thread. Each request goes to the session that saves the most reading: the one with a checkpoint furthest
//! into its prompt, else the one whose cached tokens are cheapest to write over (those of a conversation idle long count
//! less), then the one with the most VRAM, waiting for a busy session when every idle one would throw away a recent
//! conversation. The session goes
//! back to that checkpoint and reads the rest of the prompt in chunks, between batched rounds of the sessions that are
//! generating. A session keeps its last two checkpoints: one token before the end of the last prompt it read (so the
//! same prompt again still has a token to read) and the end of its last reply.

use std::collections::VecDeque;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use q4sys::{Engine, Sampling, DECODE_MAX};

use crate::sizes::{self, up, Admit, Seat, STEP};
use tokio::sync::mpsc::UnboundedSender;

/// What a request hears back.
pub enum Gen {
    Start {
        input: usize,
        cached: usize,
        session: usize,
    },
    Tokens(Vec<u32>),
    /// the prompt does not fit beside the other sessions (before Start): the API's prompt-too-long error
    Refused(String),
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
    /// free and total VRAM, MiB
    pub vram_mib: (usize, usize),
}

const FEED: usize = 512; // prompt tokens a session reads between two rounds

struct Active {
    job: Job,
    fed: usize,
    pending: Option<i32>,
    generated: usize,
    rounds: usize,
    t0: Instant,
}

struct Session {
    history: Vec<i32>,
    ckpts: Vec<(usize, i32)>, // (position, id), oldest first
    job: Option<Active>,
    used: Instant, // when its last job ended
}

impl Default for Session {
    fn default() -> Session {
        Session {
            history: Vec::new(),
            ckpts: Vec::new(),
            job: None,
            used: Instant::now(),
        }
    }
}

// a conversation idle this long is likely over: its cached tokens count a tenth when a request needs a session
const STALE: Duration = Duration::from_secs(600);
// resizable sessions: a session used this recently is active (it gets VRAM and a fair share of the cells)
const ACTIVE: Duration = Duration::from_secs(300);
// tokens a request may throw away rather than wait for a busy session that would lose fewer
const WAIT_OVER: usize = 8192;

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

struct Sched {
    e: Engine,
    eos: i32,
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
}

impl Sched {
    fn fit(&self, i: usize, prompt: &[i32]) -> Fit {
        let s = &self.s[i];
        let keep = common(&s.history, prompt).min(prompt.len() - 1);
        let reuse = s.ckpts.iter().map(|c| c.0).filter(|&p| p <= keep).max().unwrap_or(0);
        let lost = s.history.len() - reuse;
        let loss = if s.job.is_none() && s.used.elapsed() >= STALE {
            lost / 10
        } else {
            lost
        };
        Fit { reuse, loss }
    }

    /// The session for a prompt of n tokens: None to wait (every session that holds it is busy, or the idle ones would
    /// lose more than WAIT_OVER tokens past what a busy one would).
    fn pick(&self, prompt: &[i32]) -> Option<usize> {
        let n = prompt.len();
        let cells = |i: usize| self.e.session_ctx(i).0;
        let room = |i: usize| self.total > 0 || cells(i) > n + DECODE_MAX;
        // the sessions with room for the prompt and a round after it, else the largest (it ends at its last cell)
        let most = (0..self.s.len()).map(cells).max().unwrap_or(0);
        let holds: Vec<usize> = if (0..self.s.len()).any(room) {
            (0..self.s.len()).filter(|&i| room(i)).collect()
        } else {
            (0..self.s.len()).filter(|&i| cells(i) == most).collect()
        };
        // the most reuse, then the least loss, then the most VRAM (a new conversation starts in the big session, a side
        // request then takes a short one)
        let key = |i: usize| {
            let f = self.fit(i, prompt);
            (
                std::cmp::Reverse(f.reuse),
                f.loss,
                std::cmp::Reverse(self.e.session_ctx(i).1),
            )
        };
        let idle = holds
            .iter()
            .copied()
            .filter(|&i| self.s[i].job.is_none())
            .min_by_key(|&i| key(i))?;
        let busy = holds
            .iter()
            .copied()
            .filter(|&i| self.s[i].job.is_some())
            .min_by_key(|&i| key(i));
        let (fi, waits) = (self.fit(idle, prompt), busy.map(|b| self.fit(b, prompt)));
        match waits {
            Some(fb) if fb.reuse > fi.reuse || fi.loss > fb.loss + WAIT_OVER => None,
            _ => Some(idle),
        }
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
            })
            .collect();
        sizes::size_for(&seats, i, n, max_tokens, self.total, self.most)
    }

    // the engine laid out with these sizes, VRAM for the active sessions and session i
    fn lay(&mut self, caps: Vec<usize>, i: usize) -> Result<(), String> {
        let hot: Vec<bool> = (0..caps.len())
            .map(|j| caps[j] > 0 && (j == i || self.active(j)))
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
        if self.total == 0 || c <= self.caps[i] || others + c > self.total {
            return false;
        }
        let mut caps = self.caps.clone();
        caps[i] = c;
        self.lay(caps, i)
            .map_err(|e| eprintln!("q4serve: a session growing: {e}"))
            .is_ok()
    }

    fn save(&mut self, i: usize) -> Result<(), String> {
        let pos = self.e.position(i);
        let s = &mut self.s[i];
        if s.ckpts.last().is_some_and(|c| c.0 == pos) {
            return Ok(());
        }
        let id = match (0..2).find(|id| s.ckpts.iter().all(|c| c.1 != *id)) {
            Some(id) => id,
            None => s.ckpts.remove(0).1,
        };
        self.e.save(i, id)?;
        self.s[i].ckpts.push((pos, id));
        Ok(())
    }

    fn start(&mut self, i: usize, job: Job, plan: Option<(Vec<usize>, Vec<usize>)>) {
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
        let r = r.and_then(|pos| match plan {
            Some((caps, evict)) => {
                for j in evict {
                    self.s[j] = Session::default();
                }
                self.lay(caps, i).map(|_| pos)
            }
            None => Ok(pos),
        });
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
                });
                s.job = Some(Active {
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
        self.s[i].used = Instant::now();
        self.ended += 1;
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

    // one prompt chunk for session i; the chunks stop one token before the end for a checkpoint
    fn read(&mut self, i: usize) {
        let a = self.s[i].job.as_ref().unwrap();
        let n = a.job.prompt.len();
        let end = if a.fed + 1 < n { (a.fed + FEED).min(n - 1) } else { n };
        let chunk = a.job.prompt[a.fed..end].to_vec();
        let smp = a.job.sampling;
        match self.e.feed(i, &chunk, &smp) {
            Ok(next) => {
                self.s[i].history.extend_from_slice(&chunk);
                self.read += chunk.len() as u64;
                let a = self.s[i].job.as_mut().unwrap();
                a.fed = end;
                if end + 1 == n {
                    if let Err(e) = self.save(i) {
                        self.finish(i, Err(e));
                    }
                } else if end == n {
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
            match self.e.expert_hits() {
                Ok(h) => {
                    let mut sum = vec![0u64; 256];
                    for (k, v) in h.iter().enumerate() {
                        sum[k % 256] += *v as u64;
                    }
                    Some(sum)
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
        if let Some(x) = experts {
            st.experts = x;
        }
        if let Some(v) = vram {
            st.vram_mib = v;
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
                    tok_s: a.map_or(0.0, |a| a.generated as f64 / a.t0.elapsed().as_secs_f64().max(1e-3)),
                    cells: self.e.session_ctx(i).0,
                    vram_cells: self.e.session_ctx(i).1,
                }
            })
            .collect();
    }
}

/// Runs the engine until every sender of `rx` is gone.
/// `total`: above 0, the engine is resizable and its sessions share that many cells (each up to its max_ctx).
pub fn run(e: Engine, rx: Receiver<Job>, eos: i32, total: usize, stats: Arc<Mutex<Stats>>) {
    let n = e.sessions();
    let most = e.max_ctx();
    let mut s = Sched {
        e,
        eos,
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
    };
    s.caps = (0..n).map(|i| s.e.session_ctx(i).0).collect();
    let mut queue: VecDeque<Job> = VecDeque::new();
    let mut seen = u64::MAX; // the jobs ended at the last look for sessions, and the queue's length then
    let mut waiting = 0;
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
        // queued jobs in order, each to the session that saves the most reading (or waiting for one); looked at again
        // only when a job came in or one ended
        if seen != s.ended || waiting != queue.len() {
            while let Some(job) = queue.front() {
                let Some(i) = s.pick(&job.prompt) else { break };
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
