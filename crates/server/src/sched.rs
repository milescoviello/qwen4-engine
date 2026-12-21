mod plan;
mod run;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use q4sys::{Engine, Sampling, DECODE_MAX};

use crate::park::{Parked, Store};
use crate::pixels::{Image, CELL};
use crate::sizes::{self, up, Admit, Seat, STEP};
use tokio::sync::mpsc::UnboundedSender;

use plan::*;
pub use plan::{mem_available, Budget};
pub use run::run;

pub enum Gen {
    Start {
        input: usize,
        cached: usize,
        session: usize,
        again: usize,
        evicted: usize,
        waited: f64,
    },
    Tokens(Vec<u32>),
    Refused(String),
    Done {
        stop: Stop,
        rounds: usize,
        loop_closed: bool,
        lookups: Option<[u64; 3]>,
    },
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
    pub client: Option<String>,
    pub images: Vec<Arc<Image>>,
    pub tx: UnboundedSender<Gen>,
    pub at: Instant,
    pub side_request: bool,
}

pub enum Work {
    Job(Job),
    Stop,
}

pub struct Tokens {
    pub eos: i32,
    pub open: i32,
    pub call: i32,
    pub img_end: i32,
    pub bytes: Vec<Vec<u8>>,
}

#[derive(Clone, Debug, Default)]
pub struct SessionStat {
    pub busy: bool,
    pub position: usize,
    pub reading: usize,
    pub generated: usize,
    pub tok_s: f64,
    pub cells: usize,
    pub vram_cells: usize,
}

#[derive(Default)]
pub struct Stats {
    pub sessions: Vec<SessionStat>,
    pub queued: usize,
    pub generated: u64,
    pub read: u64,
    pub experts: Vec<u64>,
    pub cells: Cells,
    pub tiers: [usize; 4],
    pub expert_bytes: Option<u64>,
    pub lookups: Option<[u64; 3]>,
    pub vram_mib: (usize, usize),
    pub budget: usize,
}

struct Active {
    job: Job,
    marks: Vec<usize>,
    opens: usize,
    lasts: usize,
    ends: usize,
    prevs: usize,
    fed: usize,
    feeds: usize,
    pending: Option<i32>,
    called: bool,
    generated: usize,
    rounds: usize,
    t0: Instant,
    writing: Option<Instant>,
    lookups: Option<[u64; 3]>,
}

struct Session {
    history: Vec<i32>,
    ckpts: Vec<(usize, i32)>, // oldest first: save_as replaces the oldest near-end checkpoint
    job: Option<Active>,
    used: Instant,
    client: Option<String>,
    body: usize,
    back: bool, // a reply that called a tool or was cut off: the client comes back soon
    tool: bool,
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

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Fit {
    reuse: usize,
    loss: usize,
}

struct Sched {
    e: Engine,
    feed: usize,
    t: Tokens,
    s: Vec<Session>,
    stats: Arc<Mutex<Stats>>,
    generated: u64,
    read: u64,
    probed: Instant,
    ended: u64,
    total: usize,
    most: usize,
    caps: Vec<usize>,
    hot: Vec<bool>,
    hot_for: Duration,
    park: Option<Store>,
    starts: Vec<Vec<i32>>,
    ram_free: u64,
    cell: u64,
}

impl Sched {
    fn keeps(&self, prompt: &[i32]) -> Vec<usize> {
        self.s
            .iter()
            .map(|s| common(&s.history, prompt).min(prompt.len() - 1))
            .collect()
    }
    fn own(&self, i: usize, keeps: &[usize]) -> usize {
        self.s[i]
            .ckpts
            .iter()
            .map(|c| c.0)
            .filter(|&p| p <= keeps[i])
            .max()
            .unwrap_or(0)
    }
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
    // `guess` (the client's next conversation after a reply that ended its turn) never decides whether a conversation
    // parks: a client's side requests, such as Claude Code's session title, come between its turns too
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

    fn pick(&self, job: &Job) -> Option<usize> {
        let prompt = &job.prompt;
        let n = prompt.len();
        let keeps = self.keeps(prompt);
        let body = body(prompt, &marks(prompt, self.t.open));
        let parked = self.park.as_ref().and_then(|p| p.best(prompt)).map_or(0, |b| b.1);
        let cells = |i: usize| self.e.session_ctx(i).0;
        let room = |i: usize| self.total > 0 || cells(i) > n + DECODE_MAX;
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
        let hold = hold(self.park.is_some());
        let held = |i: usize| {
            let s = &self.s[i];
            s.tool
                && job.at.elapsed() < AGED
                && s.used.elapsed() < hold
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
    fn kept(&self, j: usize) -> usize {
        if self.busy(j) {
            self.caps[j]
        } else if self.s[j].history.is_empty() {
            0
        } else {
            up(self.e.position(j) + DECODE_MAX + 1).min(self.most)
        }
    }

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

    fn budget(&self) -> usize {
        let held: usize = self.s.iter().map(|s| s.history.len()).sum();
        ram_budget(self.total, held, mem_available().unwrap_or(0), self.ram_free, self.cell)
    }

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
    // a new conversation that starts the same way then reads only its own words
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
    // the file stays parked, for a prompt that shares only its start or a session lost before it parks again; its marks
    // come back too, so a later prompt that parts from it early still starts near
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
                Gen::Done {
                    stop,
                    rounds: a.rounds,
                    loop_closed: self.e.loop_closed(i),
                    lookups: own,
                }
            }
            (Err(e), _) | (_, Err(e)) => {
                let _ = self.e.reset(i);
                self.s[i] = Session::default();
                Gen::Error(e)
            }
        });
    }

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

    // logged with where the prompt parts and the checkpoints there: each such read is a case to fix
    fn why_read(&self, i: usize, prompt: &[i32], pos: usize) -> usize {
        let shared = |h: &[i32]| h.iter().zip(prompt).take_while(|(a, b)| a == b).count();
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
