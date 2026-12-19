//! Long runs of one character class (a separator line, padding, an unbroken hex or letter string, as tool outputs
//! hold) tokenize in time that grows with their length, not its square. Needs Q4_MODEL (a GGUF).

use std::time::Instant;

use q4tok::Tokenizer;

#[test]
fn long_runs_tokenize_fast() {
    let path = std::env::var("Q4_MODEL").expect("Q4_MODEL: a GGUF");
    let tok = Tokenizer::open(&path).expect("tokenizer");
    for run in ["=".repeat(100_000), " ".repeat(100_000), "q".repeat(100_000)] {
        let t = Instant::now();
        let ids = tok.encode(&run);
        let s = t.elapsed().as_secs_f64();
        assert!(!ids.is_empty());
        assert_eq!(tok.decode(&ids), run.as_bytes(), "a long run round-trips");
        assert!(s < 2.0, "a 100,000-character run took {s:.2} s");
    }
}
