//! loop_start: where an earlier reply's reasoning went round a loop (the template cuts it there with trim_loops).

use q4tok::template::loop_start;

fn lcg(seed: &mut u64) -> u32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 33) as u32
}

#[test]
fn healthy_reasoning_is_kept_whole() {
    let mut s = 1;
    let healthy: Vec<u32> = (0..2000).map(|_| 1000 + lcg(&mut s) % 300).collect();
    let code: Vec<u32> = (0..2000).map(|_| 2000 + lcg(&mut s) % 60).collect();
    assert_eq!(loop_start(&healthy), healthy.len());
    assert_eq!(loop_start(&code), code.len());
    assert_eq!(loop_start(&healthy[..300]), 300);
}

#[test]
fn a_loop_is_cut_where_it_starts() {
    let mut s = 2;
    let mut text: Vec<u32> = (0..1000).map(|_| 1000 + lcg(&mut s) % 300).collect();
    text.extend((0..1500).map(|_| 10 + lcg(&mut s) % 12));
    let cut = loop_start(&text);
    // within a window of the loop's first token (the windows that see it are mostly loop by then)
    assert!((1000 - 256..=1000).contains(&cut), "cut at {cut}");
    let whole: Vec<u32> = (0..800).map(|_| 10 + lcg(&mut s) % 12).collect();
    assert_eq!(loop_start(&whole), 0);
}
