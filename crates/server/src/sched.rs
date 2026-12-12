//! The engine thread. Each request goes to the idle session whose tokens share the longest prefix with its prompt; the
//! session goes back to its nearest checkpoint inside that prefix and reads the rest of the prompt in chunks, between
//! batched rounds of the sessions that are generating. A session keeps its last two checkpoints: one token before the
//! end of the last prompt it read (so the same prompt again still has a token to read) and the end of its last reply.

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

struct Active {
    job: Job,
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

struct Sched {
    e: Engine,
    eos: i32,
    s: Vec<Session>,
    stats: Arc<Mutex<Stats>>,
    generated: u64,
    read: u64,
    counts: Option<String>,
    feed: usize,
}

impl Sched {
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

    // one prompt chunk for session i; the chunks stop one token before the end for a checkpoint
    fn read(&mut self, i: usize) {
        let a = self.s[i].job.as_ref().unwrap();
        let n = a.job.prompt.len();
        let end = if a.fed + 1 < n {
            a.fed.saturating_add(self.feed).min(n - 1)
        } else {
            n
        };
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
pub fn run(e: Engine, rx: Receiver<Job>, eos: i32, stats: Arc<Mutex<Stats>>, counts: Option<String>, group: usize) {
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
        // queued jobs to idle sessions that hold their prompt and output (else to an idle one of the longest): a side
        // request takes a short session and leaves a conversation's cache alone
        while let Some(job) = queue.front() {
            let need = job.prompt.len() + job.max_tokens + DECODE_MAX + 1;
            let idle: Vec<usize> = (0..n).filter(|&i| s.s[i].job.is_none()).collect();
            let fits: Vec<usize> = idle.iter().copied().filter(|&i| s.e.session_ctx(i) >= need).collect();
            let longest = s.e.max_ctx();
            let pool = if fits.is_empty() {
                idle.into_iter().filter(|&i| s.e.session_ctx(i) == longest).collect()
            } else {
                fits
            };
            // the least work and loss: the prompt left to read plus the cached tokens the job would write over
            let best = pool.into_iter().min_by_key(|&i| {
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
