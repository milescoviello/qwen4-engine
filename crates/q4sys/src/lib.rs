//! Safe bindings to the engine's C interface (core/include/q4.h). An `Engine` is used by one thread at a time.

use std::ffi::{c_char, c_int, CString};

#[repr(C)]
struct Options {
    model: *const c_char,
    drafter: *const c_char,
    draft_vocab: *const c_char,
    sessions: c_int,
    max_ctx: c_int,
    vram_cells: c_int,
    vram_free_mib: c_int,
    expert_vram_mib: c_int,
    expert_profile: *const c_char,
    count_experts: c_int,
    prefill_chunks: c_int,
    adapt_experts: c_int,
    aux_ctx: c_int,
    cpu_experts: c_int,
    attn_tok: c_int,
}

/// How a session samples: temperature 0 is greedy; top_k 1 to 32.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: c_int,
    pub top_p: f32,
    pub seed: u64,
}

#[repr(C)]
struct RawEngine {
    _p: [u8; 0],
}

extern "C" {
    fn q4_open(o: *const Options, err: *mut c_char, len: usize) -> *mut RawEngine;
    fn q4_close(e: *mut RawEngine);
    fn q4_n_vocab(e: *const RawEngine) -> c_int;
    fn q4_max_ctx(e: *const RawEngine) -> c_int;
    fn q4_session_ctx(e: *const RawEngine, s: c_int) -> c_int;
    fn q4_vram_cells(e: *const RawEngine) -> c_int;
    fn q4_sessions(e: *const RawEngine) -> c_int;
    fn q4_position(e: *const RawEngine, session: c_int) -> c_int;
    fn q4_feed_marked(
        e: *mut RawEngine,
        s: c_int,
        t: *const i32,
        n: c_int,
        marks: *const c_int,
        ids: *const c_int,
        nmarks: c_int,
        smp: *const Sampling,
        next: *mut i32,
        err: *mut c_char,
        len: usize,
    ) -> c_int;
    fn q4_decode(
        e: *mut RawEngine,
        sessions: *const c_int,
        n: c_int,
        smp: *const Sampling,
        out: *mut i32,
        nout: *mut c_int,
        err: *mut c_char,
        len: usize,
    ) -> c_int;
    fn q4_save(e: *mut RawEngine, s: c_int, id: c_int, err: *mut c_char, len: usize) -> c_int;
    fn q4_restore(e: *mut RawEngine, s: c_int, id: c_int, err: *mut c_char, len: usize) -> c_int;
    fn q4_reset(e: *mut RawEngine, s: c_int, err: *mut c_char, len: usize) -> c_int;
    fn q4_expert_counts(e: *mut RawEngine, out: *mut u64, n: usize, err: *mut c_char, len: usize) -> c_int;
}

pub struct Engine {
    p: *mut RawEngine,
}

// SAFETY: the engine has no thread affinity; Engine is not Sync, so one thread uses it at a time.
unsafe impl Send for Engine {}

/// What `Engine::open` needs.
pub struct Config<'a> {
    pub model: &'a str,
    /// The drafter pack and its head's token ids; None: drafts are copies from the session's context only.
    pub drafter: Option<(&'a str, &'a str)>,
    pub sessions: usize,
    pub max_ctx: usize,
    pub vram_cells: usize,
    /// VRAM left free once loaded (fewer VRAM cells if needed; 0: no limit).
    pub vram_free_mib: usize,
    /// VRAM for routed experts, the rest in pinned host memory (0: all in VRAM), ranked by the profile.
    pub expert_vram_mib: usize,
    pub expert_profile: Option<&'a str>,
    /// Count each layer's routed experts (expert_counts).
    pub count_experts: bool,
    /// With experts in host memory: prompt chunks read a layer at a time together (1: one).
    pub prefill_chunks: usize,
    /// With experts in host memory: move the experts decode rounds use most into VRAM.
    pub adapt_experts: bool,
    /// Cells of every session after the first (0: max_ctx), for side requests beside a long conversation.
    pub aux_ctx: usize,
    /// With experts in host memory: CPU threads that multiply them in decode steps (0: the GPU).
    pub cpu_experts: usize,
    /// Attention a row at a time over its own pools: 1 prompts, 2 decode steps too (0: over the window's union).
    pub attn_tok: usize,
}

const ERR: usize = 512;
/// Q4_DECODE_MAX in q4.h: the most tokens one session gets from a decode round.
pub const DECODE_MAX: usize = 16;

fn message(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// Runs a call that writes its error into a buffer; Err with that text when it returns nonzero.
fn call(f: impl FnOnce(*mut c_char) -> c_int) -> Result<(), String> {
    let mut buf = [0u8; ERR];
    if f(buf.as_mut_ptr() as *mut c_char) == 0 {
        Ok(())
    } else {
        Err(message(&buf))
    }
}

impl Engine {
    pub fn open(c: &Config) -> Result<Engine, String> {
        let s = |x: &str| CString::new(x).map_err(|e| e.to_string());
        let opt = |x: Option<&str>| x.map(s).transpose();
        let m = s(c.model)?;
        let (d, v) = (opt(c.drafter.map(|d| d.0))?, opt(c.drafter.map(|d| d.1))?);
        let prof = opt(c.expert_profile)?;
        let ptr = |x: &Option<CString>| x.as_ref().map_or(std::ptr::null(), |x| x.as_ptr());
        let o = Options {
            model: m.as_ptr(),
            drafter: ptr(&d),
            draft_vocab: ptr(&v),
            sessions: c.sessions as c_int,
            max_ctx: c.max_ctx as c_int,
            vram_cells: c.vram_cells as c_int,
            vram_free_mib: c.vram_free_mib as c_int,
            expert_vram_mib: c.expert_vram_mib as c_int,
            expert_profile: ptr(&prof),
            count_experts: c.count_experts as c_int,
            prefill_chunks: c.prefill_chunks as c_int,
            adapt_experts: c.adapt_experts as c_int,
            aux_ctx: c.aux_ctx as c_int,
            cpu_experts: c.cpu_experts as c_int,
            attn_tok: c.attn_tok as c_int,
        };
        let mut buf = [0u8; ERR];
        // SAFETY: the strings outlive the call; buf has ERR bytes.
        let p = unsafe { q4_open(&o, buf.as_mut_ptr() as *mut c_char, ERR) };
        if p.is_null() {
            Err(message(&buf))
        } else {
            Ok(Engine { p })
        }
    }

    pub fn n_vocab(&self) -> usize {
        // SAFETY: p is a live engine.
        unsafe { q4_n_vocab(self.p) as usize }
    }
    pub fn max_ctx(&self) -> usize {
        // SAFETY: p is a live engine.
        unsafe { q4_max_ctx(self.p) as usize }
    }
    /// The cells session i holds.
    pub fn session_ctx(&self, i: usize) -> usize {
        // SAFETY: p is a live engine; an unknown session gives -1, read as 0.
        unsafe { q4_session_ctx(self.p, i as c_int).max(0) as usize }
    }
    /// The K/V cells a session keeps in VRAM (fewer than asked when vram_free_mib needed the room).
    pub fn vram_cells(&self) -> usize {
        // SAFETY: p is a live engine.
        unsafe { q4_vram_cells(self.p) as usize }
    }
    pub fn sessions(&self) -> usize {
        // SAFETY: p is a live engine.
        unsafe { q4_sessions(self.p) as usize }
    }
    pub fn position(&self, session: usize) -> usize {
        // SAFETY: p is a live engine; the C side checks the session.
        unsafe { q4_position(self.p, session as c_int).max(0) as usize }
    }

    /// Reads tokens into the session and returns the sampled token after them (pending).
    pub fn feed(&mut self, session: usize, tokens: &[i32], s: &Sampling) -> Result<i32, String> {
        self.feed_marked(session, tokens, &[], s)
    }

    /// `feed`, taking checkpoint id at each (position, id) of marks on the way: up to 8, ascending past the
    /// session's position up to its end, each a multiple of 16 tokens on from the position.
    pub fn feed_marked(
        &mut self,
        session: usize,
        tokens: &[i32],
        marks: &[(usize, i32)],
        s: &Sampling,
    ) -> Result<i32, String> {
        let pos: Vec<c_int> = marks.iter().map(|m| m.0 as c_int).collect();
        let ids: Vec<c_int> = marks.iter().map(|m| m.1).collect();
        let mut next = 0i32;
        // SAFETY: tokens, the marks and next are valid for the call; the error buffer is ERR bytes.
        call(|e| unsafe {
            q4_feed_marked(
                self.p,
                session as c_int,
                tokens.as_ptr(),
                tokens.len() as c_int,
                pos.as_ptr(),
                ids.as_ptr(),
                marks.len() as c_int,
                s,
                &mut next,
                e,
                ERR,
            )
        })?;
        Ok(next)
    }

    /// One drafted round for the sessions: each one's new tokens (the last its new pending token).
    pub fn decode(&mut self, sessions: &[usize], s: &[Sampling]) -> Result<Vec<Vec<i32>>, String> {
        if sessions.len() != s.len() {
            return Err("decode: a sampler per session".into());
        }
        let ids: Vec<c_int> = sessions.iter().map(|&x| x as c_int).collect();
        let mut out = vec![0i32; sessions.len() * DECODE_MAX];
        let mut n = vec![0 as c_int; sessions.len()];
        // SAFETY: every buffer has the length the C side writes (DECODE_MAX tokens and one count per session).
        call(|e| unsafe {
            q4_decode(
                self.p,
                ids.as_ptr(),
                ids.len() as c_int,
                s.as_ptr(),
                out.as_mut_ptr(),
                n.as_mut_ptr(),
                e,
                ERR,
            )
        })?;
        Ok((0..sessions.len())
            .map(|i| out[i * DECODE_MAX..i * DECODE_MAX + n[i] as usize].to_vec())
            .collect())
    }

    pub fn save(&mut self, session: usize, id: i32) -> Result<(), String> {
        // SAFETY: p is a live engine; the error buffer is ERR bytes.
        call(|e| unsafe { q4_save(self.p, session as c_int, id, e, ERR) })
    }
    pub fn restore(&mut self, session: usize, id: i32) -> Result<(), String> {
        // SAFETY: p is a live engine; the error buffer is ERR bytes.
        call(|e| unsafe { q4_restore(self.p, session as c_int, id, e, ERR) })
    }
    pub fn reset(&mut self, session: usize) -> Result<(), String> {
        // SAFETY: p is a live engine; the error buffer is ERR bytes.
        call(|e| unsafe { q4_reset(self.p, session as c_int, e, ERR) })
    }
    /// With count_experts: how often each (layer, expert) was routed since open, [layer][256].
    pub fn expert_counts(&mut self) -> Result<Vec<u64>, String> {
        let mut out = vec![0u64; 40 * 256];
        // SAFETY: p is a live engine; out has room for the 10240 counts; the error buffer is ERR bytes.
        call(|e| unsafe { q4_expert_counts(self.p, out.as_mut_ptr(), out.len(), e, ERR) })?;
        Ok(out)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: p came from q4_open and is closed once.
        unsafe { q4_close(self.p) }
    }
}
