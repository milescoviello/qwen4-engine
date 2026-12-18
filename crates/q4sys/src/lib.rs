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
    aux_ctx: c_int,
    aux_vram: c_int,
    resizable: c_int,
}

/// How a session samples: temperature 0 is greedy; top_k 1 to 32.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: c_int,
    pub top_p: f32,
    /// keep tokens with probability >= min_p x the top token's (0: off)
    pub min_p: f32,
    pub seed: u64,
    /// the token that ends a reply's reasoning: until it, the reasoning is kept from going round a loop of its own text
    /// or an earlier reply's reasoning (-1: no guard)
    pub think_end: i32,
    /// the token that opens a reasoning, to find the earlier replies'
    pub think_begin: i32,
    /// filler tokens ("Hmm"): with the guard, a reply's reasoning holds at most two of them in its last 64 tokens
    pub filler: [i32; 8],
    /// how many of filler (0: no cap)
    pub n_filler: i32,
    /// tokens that end a reply: one drawn or kept is the session's pending token and nothing after it is read, so a
    /// checkpoint after the reply is where the next prompt goes on
    pub stop: [i32; 2],
    /// how many of stop (0: none)
    pub n_stop: i32,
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
    fn q4_prompt_chunk(e: *const RawEngine) -> c_int;
    fn q4_vram_cells(e: *const RawEngine) -> c_int;
    fn q4_session_ctx(e: *const RawEngine, session: c_int, vram: *mut c_int) -> c_int;
    fn q4_cell_host_bytes(e: *const RawEngine) -> i64;
    fn q4_expert_hits(e: *const RawEngine, out: *mut u32, cap: c_int) -> c_int;
    fn q4_experts_per_layer(e: *const RawEngine) -> c_int;
    fn q4_expert_tiers(e: *const RawEngine, out: *mut u8, cap: c_int) -> c_int;
    fn q4_expert_bytes(e: *const RawEngine) -> i64;
    fn q4_expert_lookups(e: *const RawEngine, out: *mut u64) -> c_int;
    fn q4_vram_info(free_mib: *mut c_int, total_mib: *mut c_int) -> c_int;
    fn q4_disk_free(path: *const c_char) -> i64;
    fn q4_sessions(e: *const RawEngine) -> c_int;
    fn q4_position(e: *const RawEngine, session: c_int) -> c_int;
    fn q4_loop_closed(e: *const RawEngine, session: c_int) -> c_int;
    fn q4_feed(
        e: *mut RawEngine,
        s: c_int,
        t: *const i32,
        n: c_int,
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
    fn q4_wait(e: *mut RawEngine, err: *mut c_char, len: usize) -> c_int;
    fn q4_has_vision(e: *const RawEngine) -> c_int;
    fn q4_image(
        e: *mut RawEngine,
        s: c_int,
        pixels: *const f32,
        h: c_int,
        w: c_int,
        skip: c_int,
        err: *mut c_char,
        len: usize,
    ) -> c_int;
    fn q4_copy(e: *mut RawEngine, src: c_int, id: c_int, dst: c_int, err: *mut c_char, len: usize) -> c_int;
    fn q4_layout(e: *mut RawEngine, cells: *const c_int, hot: *const c_int, err: *mut c_char, len: usize) -> c_int;
    fn q4_park(
        e: *mut RawEngine,
        session: c_int,
        ids: *const c_int,
        n: c_int,
        path: *const c_char,
        err: *mut c_char,
        len: usize,
    ) -> c_int;
    fn q4_unpark(
        e: *mut RawEngine,
        session: c_int,
        path: *const c_char,
        upto: c_int,
        ids: *const c_int,
        n: c_int,
        position: *mut c_int,
        err: *mut c_char,
        len: usize,
    ) -> c_int;
}

pub struct Engine {
    p: *mut RawEngine,
}

// SAFETY: the engine has no thread affinity; Engine is not Sync, so one thread uses it at a time.
unsafe impl Send for Engine {}

/// What `Engine::open` needs.
pub struct Config<'a> {
    pub model: &'a str,
    /// The drafter pack and its vocabulary (none for a model without one).
    pub drafter: Option<&'a str>,
    pub draft_vocab: Option<&'a str>,
    pub sessions: usize,
    pub max_ctx: usize,
    pub vram_cells: usize,
    /// VRAM left free once loaded (fewer VRAM cells if needed; 0: no limit).
    pub vram_free_mib: usize,
    /// Above 0: the cells of each session after the first (short sessions for side requests), and the most K/V
    /// cells each of those keeps in VRAM.
    pub aux_ctx: usize,
    pub aux_vram: usize,
    /// Sessions sized at runtime by `layout`, each up to max_ctx (needs vram_free_mib).
    pub resizable: bool,
}

const ERR: usize = 512;
/// room for the expert counters of every model served: up to 64 layers of 512 routed experts
const EXPERT_CAP: usize = 64 * 512;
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

// a path as the C interface takes it
fn cpath(p: &std::path::Path) -> Result<CString, String> {
    let s = p.to_str().ok_or_else(|| format!("{}: not UTF-8", p.display()))?;
    CString::new(s).map_err(|e| e.to_string())
}

impl Engine {
    pub fn open(c: &Config) -> Result<Engine, String> {
        let s = |x: &str| CString::new(x).map_err(|e| e.to_string());
        let opt = |x: Option<&str>| x.map(s).transpose();
        let (m, d, v) = (s(c.model)?, opt(c.drafter)?, opt(c.draft_vocab)?);
        let ptr = |x: &Option<CString>| x.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
        let o = Options {
            model: m.as_ptr(),
            drafter: ptr(&d),
            draft_vocab: ptr(&v),
            sessions: c.sessions as c_int,
            max_ctx: c.max_ctx as c_int,
            vram_cells: c.vram_cells as c_int,
            vram_free_mib: c.vram_free_mib as c_int,
            aux_ctx: c.aux_ctx as c_int,
            aux_vram: c.aux_vram as c_int,
            resizable: c.resizable as c_int,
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
    /// The prompt tokens one feed should take (what a session reads between two rounds).
    pub fn prompt_chunk(&self) -> usize {
        // SAFETY: p is a live engine.
        unsafe { q4_prompt_chunk(self.p).max(1) as usize }
    }
    /// The K/V cells a session keeps in VRAM (fewer than asked when vram_free_mib needed the room).
    pub fn vram_cells(&self) -> usize {
        // SAFETY: p is a live engine.
        unsafe { q4_vram_cells(self.p) as usize }
    }
    /// Session i: the cells it holds and how many of them it keeps in VRAM.
    pub fn session_ctx(&self, i: usize) -> (usize, usize) {
        let mut vram: c_int = 0;
        // SAFETY: p is a live engine; vram is a valid out pointer; a bad index returns -1 and is caught below.
        let cells = unsafe { q4_session_ctx(self.p, i as c_int, &mut vram) };
        assert!(cells >= 0, "q4_session_ctx: no session {i}");
        (cells as usize, vram as usize)
    }
    /// The pinned host bytes one K/V cell takes over the attention layers.
    pub fn cell_host_bytes(&self) -> u64 {
        // SAFETY: p is a live engine.
        unsafe { q4_cell_host_bytes(self.p) as u64 }
    }
    pub fn sessions(&self) -> usize {
        // SAFETY: p is a live engine.
        unsafe { q4_sessions(self.p) as usize }
    }
    /// Tokens routed to each expert, [layer][experts_per_layer], since load (Mistral 5: on from its hits file); call
    /// between steps.
    pub fn expert_hits(&self) -> Result<Vec<u32>, String> {
        let mut v = vec![0u32; EXPERT_CAP];
        // SAFETY: p is a live engine and v holds the cap counters passed.
        let n = unsafe { q4_expert_hits(self.p, v.as_mut_ptr(), v.len() as c_int) };
        if n < 0 || n as usize > v.len() {
            return Err("q4_expert_hits failed".to_string());
        }
        v.truncate(n as usize);
        Ok(v)
    }
    /// The routed experts of a layer (a layer's row in expert_hits and expert_tiers).
    pub fn experts_per_layer(&self) -> usize {
        // SAFETY: p is a live engine.
        unsafe { q4_experts_per_layer(self.p).max(1) as usize }
    }
    /// Where each expert is now, in expert_hits' order: 0 VRAM, 1 VRAM with a copy in host RAM, 2 host RAM, 3 only the
    /// model file; call between steps.
    pub fn expert_tiers(&self) -> Result<Vec<u8>, String> {
        let mut v = vec![0u8; EXPERT_CAP];
        // SAFETY: p is a live engine and v holds the cap entries passed.
        let n = unsafe { q4_expert_tiers(self.p, v.as_mut_ptr(), v.len() as c_int) };
        if n < 0 || n as usize > v.len() {
            return Err("q4_expert_tiers failed".to_string());
        }
        v.truncate(n as usize);
        Ok(v)
    }
    /// The bytes one routed expert takes, when the engine reports it.
    pub fn expert_bytes(&self) -> Option<u64> {
        // SAFETY: p is a live engine.
        let b = unsafe { q4_expert_bytes(self.p) };
        (b > 0).then_some(b as u64)
    }
    /// Expert lookups since load served from VRAM, host RAM and the model file; None when the engine does not count
    /// them (every expert in VRAM). Call between steps.
    pub fn expert_lookups(&self) -> Option<[u64; 3]> {
        let mut v = [0u64; 3];
        // SAFETY: p is a live engine and v holds the three counters the call writes.
        (unsafe { q4_expert_lookups(self.p, v.as_mut_ptr()) } == 0).then_some(v)
    }
    /// Whether the loop guard ended the session's current reply's reasoning, stuck in a loop.
    pub fn loop_closed(&self, session: usize) -> bool {
        // SAFETY: p is a live engine; the C side checks the session.
        unsafe { q4_loop_closed(self.p, session as c_int) == 1 }
    }
    pub fn position(&self, session: usize) -> usize {
        // SAFETY: p is a live engine; the C side checks the session.
        unsafe { q4_position(self.p, session as c_int).max(0) as usize }
    }

    /// Whether the engine reads images (its model has a vision encoder).
    pub fn has_vision(&self) -> bool {
        // SAFETY: p is a live engine.
        unsafe { q4_has_vision(self.p) == 1 }
    }
    /// Encodes an image (3 x h x w preprocessed floats) for the session's next feeds, its rows from `skip` on; returns
    /// the rows kept.
    pub fn image(&mut self, session: usize, pixels: &[f32], h: usize, w: usize, skip: usize) -> Result<usize, String> {
        if pixels.len() != 3 * h * w {
            return Err(format!("image: {} floats for 3 x {h} x {w}", pixels.len()));
        }
        let mut rows = 0;
        // SAFETY: pixels holds 3 h w floats for the call; the error buffer is ERR bytes.
        call(|e| unsafe {
            rows = q4_image(
                self.p,
                session as c_int,
                pixels.as_ptr(),
                h as c_int,
                w as c_int,
                skip as c_int,
                e,
                ERR,
            );
            rows.min(0)
        })?;
        Ok(rows as usize)
    }
    /// Reads tokens into the session and returns the sampled token after them (pending).
    pub fn feed(&mut self, session: usize, tokens: &[i32], s: &Sampling) -> Result<i32, String> {
        let mut next = 0i32;
        // SAFETY: tokens and next are valid for the call; the error buffer is ERR bytes.
        call(|e| unsafe {
            q4_feed(
                self.p,
                session as c_int,
                tokens.as_ptr(),
                tokens.len() as c_int,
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
    /// Session dst as if it had read what session src read up to src's checkpoint id.
    pub fn copy_session(&mut self, src: usize, id: i32, dst: usize) -> Result<(), String> {
        // SAFETY: p is a live engine; the error buffer is ERR bytes.
        call(|e| unsafe { q4_copy(self.p, src as c_int, id, dst as c_int, e, ERR) })
    }
    /// Checkpoints ids (1 to 4) of a session to a file: the tokens to the furthest, each one's states, the cells and
    /// pooled keys.
    pub fn park(&mut self, session: usize, ids: &[i32], path: &std::path::Path) -> Result<(), String> {
        let p = cpath(path)?;
        let n = ids.len() as c_int;
        // SAFETY: p is a live engine; ids and the NUL-terminated path outlive the call; ERR bytes of error.
        call(|e| unsafe { q4_park(self.p, session as c_int, ids.as_ptr(), n, p.as_ptr(), e, ERR) })
    }
    /// A parked file into a session, as that session was at its furthest checkpoint to `upto`, the file's checkpoints
    /// to there the session's again as `ids` (the file's in order; empty: none, -1: left out); that position.
    pub fn unpark(
        &mut self,
        session: usize,
        path: &std::path::Path,
        upto: usize,
        ids: &[i32],
    ) -> Result<usize, String> {
        let p = cpath(path)?;
        let (mut pos, n): (c_int, c_int) = (0, ids.len() as c_int);
        // SAFETY: p is a live engine; the path and ids outlive the call; pos is a live int; ERR bytes of error.
        call(|e| unsafe {
            q4_unpark(
                self.p,
                session as c_int,
                p.as_ptr(),
                upto as c_int,
                ids.as_ptr(),
                n,
                &mut pos,
                e,
                ERR,
            )
        })?;
        Ok(pos as usize)
    }
    pub fn reset(&mut self, session: usize) -> Result<(), String> {
        // SAFETY: p is a live engine; the error buffer is ERR bytes.
        call(|e| unsafe { q4_reset(self.p, session as c_int, e, ERR) })
    }
    /// Waits for the engine's queued GPU work (a prompt chunk feed left running).
    pub fn wait(&mut self) -> Result<(), String> {
        // SAFETY: p is a live engine; the error buffer is ERR bytes.
        call(|e| unsafe { q4_wait(self.p, e, ERR) })
    }
    /// Resizable engines: session i holds up to cells[i] cells (0: closed and reset); the VRAM K/V goes to the
    /// sessions with hot[i]. One entry a session.
    pub fn layout(&mut self, cells: &[usize], hot: &[bool]) -> Result<(), String> {
        let n = self.sessions();
        if cells.len() != n || hot.len() != n {
            return Err(format!("layout: {n} sessions"));
        }
        let c: Vec<c_int> = cells.iter().map(|&x| x as c_int).collect();
        let h: Vec<c_int> = hot.iter().map(|&x| x as c_int).collect();
        // SAFETY: p is a live engine; c and h hold one entry per session; the error buffer is ERR bytes.
        call(|e| unsafe { q4_layout(self.p, c.as_ptr(), h.as_ptr(), e, ERR) })
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: p came from q4_open and is closed once.
        unsafe { q4_close(self.p) }
    }
}

/// Bytes free to this user on the filesystem that holds `path`.
pub fn disk_free(path: &std::path::Path) -> Result<u64, String> {
    let p = cpath(path)?;
    // SAFETY: the NUL-terminated path outlives the call.
    let n = unsafe { q4_disk_free(p.as_ptr()) };
    u64::try_from(n).map_err(|_| format!("{}: no filesystem size", path.display()))
}

/// Free and total VRAM of the device, in MiB.
pub fn vram_info() -> Result<(usize, usize), String> {
    let (mut f, mut t): (c_int, c_int) = (0, 0);
    // SAFETY: both pointers are to live locals.
    if unsafe { q4_vram_info(&mut f, &mut t) } != 0 {
        return Err("q4_vram_info failed".to_string());
    }
    Ok((f as usize, t as usize))
}
