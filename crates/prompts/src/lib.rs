//! Shared by the prompt builders: a seeded generator, the source files of some directories, a captured request's body
//! and the ids `q4serve render` gives a request.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::Value;

/// xorshift64*, seeded: the same prompts for a seed on every run
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn bits(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// uniform in [0, 1)
    pub fn unit(&mut self) -> f64 {
        (self.bits() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// uniform in [lo, hi]
    pub fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.bits() % (hi - lo + 1) as u64) as usize
    }
    pub fn pick<'a, T>(&mut self, v: &'a [T]) -> &'a T {
        &v[(self.bits() % v.len() as u64) as usize]
    }
}

const SOURCE_EXT: &[&str] = &[
    "c", "h", "cc", "cpp", "hpp", "cu", "cuh", "rs", "py", "go", "ts", "js", "java", "sh",
];

/// The source files under a directory, outside hidden and build directories, in name order.
pub fn sources(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if p.is_dir() {
                if !name.starts_with('.') && !name.starts_with("build") {
                    stack.push(p);
                }
            } else if p
                .extension()
                .is_some_and(|x| SOURCE_EXT.contains(&x.to_string_lossy().as_ref()))
            {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// A captured Anthropic Messages request: the JSON object on its first line that has one (a line before it may hold
/// the request path).
pub fn captured_request(path: &str) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| die(&format!("{path}: {e}")));
    let at = text
        .find('{')
        .unwrap_or_else(|| die(&format!("{path}: no JSON object")));
    let line = text[at..].lines().next().unwrap_or("");
    serde_json::from_str(line).unwrap_or_else(|e| die(&format!("{path}: {e}")))
}

/// The token ids q4serve reads for a request (`$Q4SERVE render`), comma-separated.
pub fn render(body: &Value) -> Result<String, String> {
    let bin = std::env::var("Q4SERVE").map_err(|_| "set Q4SERVE to the q4serve binary".to_string())?;
    let mut p = Command::new(bin)
        .arg("render")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    p.stdin
        .take()
        .unwrap()
        .write_all(body.to_string().as_bytes())
        .map_err(|e| e.to_string())?;
    let out = p.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().chars().take(120).collect());
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Thinking and effort as the agent varies them: off a tenth of the time, low effort a quarter.
pub fn vary_thinking(body: &mut Value, rng: &mut Rng) {
    let r = rng.unit();
    body["thinking"] = if r < 0.1 {
        serde_json::json!({"type": "disabled"})
    } else {
        serde_json::json!({"type": "adaptive"})
    };
    body["output_config"] = serde_json::json!({"effort": if r < 0.25 { "low" } else { "high" }});
}

pub fn die(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(1)
}
