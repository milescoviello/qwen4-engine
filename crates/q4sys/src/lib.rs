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
    expert_vram_mib: c_int,
    expert_profile: *const c_char,
    prefill_chunks: c_int,
    adapt_experts: c_int,
    cpu_experts: c_int,
    row_attention: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: c_int,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub think_end: i32,
    pub think_begin: i32,
    pub filler: [i32; 8],
    pub n_filler: i32,
    pub stop: [i32; 2],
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

pub struct Config<'a> {
    pub model: &'a str,
    pub drafter: Option<&'a str>,
    pub draft_vocab: Option<&'a str>,
    pub sessions: usize,
    pub max_ctx: usize,
    pub vram_cells: usize,
    pub vram_free_mib: usize,
    pub aux_ctx: usize,
    pub aux_vram: usize,
    pub resizable: bool,
    pub experts: Experts<'a>,
    pub row_attention: bool,
}

#[derive(Default)]
pub struct Experts<'a> {
    pub vram_mib: usize,
    pub profile: Option<&'a str>,
    pub prefill_chunks: usize,
    pub adapt: bool,
    pub cpu_threads: usize,
}

const ERR: usize = 512;
const EXPERT_CAP: usize = 64 * 512;
/// Q4_DECODE_MAX in q4.h
pub const DECODE_MAX: usize = 16;

fn message(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

fn call(f: impl FnOnce(*mut c_char) -> c_int) -> Result<(), String> {
    let mut buf = [0u8; ERR];
    if f(buf.as_mut_ptr() as *mut c_char) == 0 {
        Ok(())
    } else {
        Err(message(&buf))
    }
}

fn cpath(p: &std::path::Path) -> Result<CString, String> {
    let s = p.to_str().ok_or_else(|| format!("{}: not UTF-8", p.display()))?;
    CString::new(s).map_err(|e| e.to_string())
}

impl Engine {
    pub fn open(c: &Config) -> Result<Engine, String> {
        let s = |x: &str| CString::new(x).map_err(|e| e.to_string());
        let opt = |x: Option<&str>| x.map(s).transpose();
        let (m, d, v) = (s(c.model)?, opt(c.drafter)?, opt(c.draft_vocab)?);
        let profile = opt(c.experts.profile)?;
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
            expert_vram_mib: c.experts.vram_mib as c_int,
            expert_profile: ptr(&profile),
            prefill_chunks: c.experts.prefill_chunks as c_int,
            adapt_experts: c.experts.adapt as c_int,
            cpu_experts: c.experts.cpu_threads as c_int,
            row_attention: c.row_attention as c_int,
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
    pub fn prompt_chunk(&self) -> usize {
        // SAFETY: p is a live engine.
        unsafe { q4_prompt_chunk(self.p).max(1) as usize }
    }
    pub fn vram_cells(&self) -> usize {
        // SAFETY: p is a live engine.
        unsafe { q4_vram_cells(self.p) as usize }
    }
    pub fn session_ctx(&self, i: usize) -> (usize, usize) {
        let mut vram: c_int = 0;
        // SAFETY: p is a live engine; vram is a valid out pointer; a bad index returns -1 and is caught below.
        let cells = unsafe { q4_session_ctx(self.p, i as c_int, &mut vram) };
        assert!(cells >= 0, "q4_session_ctx: no session {i}");
        (cells as usize, vram as usize)
    }
    pub fn cell_host_bytes(&self) -> u64 {
        // SAFETY: p is a live engine.
        unsafe { q4_cell_host_bytes(self.p) as u64 }
    }
    pub fn sessions(&self) -> usize {
        // SAFETY: p is a live engine.
        unsafe { q4_sessions(self.p) as usize }
    }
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
    pub fn experts_per_layer(&self) -> usize {
        // SAFETY: p is a live engine.
        unsafe { q4_experts_per_layer(self.p).max(1) as usize }
    }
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
    pub fn expert_bytes(&self) -> Option<u64> {
        // SAFETY: p is a live engine.
        let b = unsafe { q4_expert_bytes(self.p) };
        (b > 0).then_some(b as u64)
    }
    pub fn expert_lookups(&self) -> Option<[u64; 3]> {
        let mut v = [0u64; 3];
        // SAFETY: p is a live engine and v holds the three counters the call writes.
        (unsafe { q4_expert_lookups(self.p, v.as_mut_ptr()) } == 0).then_some(v)
    }
    pub fn loop_closed(&self, session: usize) -> bool {
        // SAFETY: p is a live engine; the C side checks the session.
        unsafe { q4_loop_closed(self.p, session as c_int) == 1 }
    }
    pub fn position(&self, session: usize) -> usize {
        // SAFETY: p is a live engine; the C side checks the session.
        unsafe { q4_position(self.p, session as c_int).max(0) as usize }
    }

    pub fn has_vision(&self) -> bool {
        // SAFETY: p is a live engine.
        unsafe { q4_has_vision(self.p) == 1 }
    }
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
    pub fn copy_session(&mut self, src: usize, id: i32, dst: usize) -> Result<(), String> {
        // SAFETY: p is a live engine; the error buffer is ERR bytes.
        call(|e| unsafe { q4_copy(self.p, src as c_int, id, dst as c_int, e, ERR) })
    }
    pub fn park(&mut self, session: usize, ids: &[i32], path: &std::path::Path) -> Result<(), String> {
        let p = cpath(path)?;
        let n = ids.len() as c_int;
        // SAFETY: p is a live engine; ids and the NUL-terminated path outlive the call; ERR bytes of error.
        call(|e| unsafe { q4_park(self.p, session as c_int, ids.as_ptr(), n, p.as_ptr(), e, ERR) })
    }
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
    pub fn wait(&mut self) -> Result<(), String> {
        // SAFETY: p is a live engine; the error buffer is ERR bytes.
        call(|e| unsafe { q4_wait(self.p, e, ERR) })
    }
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

pub fn disk_free(path: &std::path::Path) -> Result<u64, String> {
    let p = cpath(path)?;
    // SAFETY: the NUL-terminated path outlives the call.
    let n = unsafe { q4_disk_free(p.as_ptr()) };
    u64::try_from(n).map_err(|_| format!("{}: no filesystem size", path.display()))
}

pub fn vram_info() -> Result<(usize, usize), String> {
    let (mut f, mut t): (c_int, c_int) = (0, 0);
    // SAFETY: both pointers are to live locals.
    if unsafe { q4_vram_info(&mut f, &mut t) } != 0 {
        return Err("q4_vram_info failed".to_string());
    }
    Ok((f as usize, t as usize))
}
