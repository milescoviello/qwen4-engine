//! loop_start: where an earlier reply's reasoning went round a loop (the template cuts it there with trim_loops), by
//! the engine's loop guard's rule.

use q4tok::template::loop_start;

const NL: u32 = 1; // the one break token of these texts
const DOT: u32 = 2;

fn brk(t: u32) -> bool {
    t == NL || t == DOT
}

fn lcg(seed: &mut u64) -> u32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 33) as u32
}

fn digits(mut v: u32, out: &mut Vec<u32>) {
    let mut d = Vec::new();
    loop {
        d.push(10 + v % 10);
        v /= 10;
        if v == 0 {
            break;
        }
    }
    out.extend(d.iter().rev());
}

#[test]
fn healthy_reasoning_is_kept_whole() {
    let mut s = 1;
    let healthy: Vec<u32> = (0..2000).map(|_| 1000 + lcg(&mut s) % 300).collect();
    let code: Vec<u32> = (0..2000).map(|_| 2000 + lcg(&mut s) % 60).collect();
    assert_eq!(loop_start(&healthy, brk), healthy.len());
    assert_eq!(loop_start(&code, brk), code.len());
    assert_eq!(loop_start(&healthy[..300], brk), 300);
}

#[test]
fn counting_with_few_tokens_is_kept_whole() {
    // "chunk 7: lines 1400-1600 from message 2." line after line: under 40 distinct tokens and the same phrases again,
    // but every line differs (the first stuck rule, on distinct tokens alone, cut this)
    let mut text = Vec::new();
    for k in 0..400u32 {
        text.push(100);
        digits(k, &mut text);
        text.extend([101, 102]);
        digits(200 * k, &mut text);
        text.push(103);
        digits(200 * k + 200, &mut text);
        text.extend([104, 105]);
        digits(1 + k / 4, &mut text);
        text.push(if k % 2 == 0 { DOT } else { NL });
    }
    assert_eq!(loop_start(&text, brk), text.len());
}

#[test]
fn a_loop_is_cut_where_it_starts() {
    // "Let me call it. OK. Calling the tool now." again and again after sound reasoning
    let mut s = 2;
    let mut text: Vec<u32> = (0..1000).map(|_| 1000 + lcg(&mut s) % 300).collect();
    let said = [vec![20, 21, 22, 23, DOT], vec![24, DOT], vec![25, 26, 27, 28, DOT, NL]];
    for i in 0..300 {
        text.extend(&said[i % 3]);
    }
    let cut = loop_start(&text, brk);
    // within a window of the loop's first token (the windows that see it are mostly loop by then)
    assert!((1000 - 256..=1000).contains(&cut), "cut at {cut}");
    let whole: Vec<u32> = (0..300).flat_map(|i| said[i % 3].clone()).collect();
    assert_eq!(loop_start(&whole, brk), 0);
}
