use super::{
    align, body, chunk_end, company_wait, conversation_start, hold, image_spans, learned_mark, marks, next_job,
    ram_budget, Cells, Turns, AGED, BACK, BURST, CELLS, SIDE_WAIT,
};
use crate::pixels::Image;
use std::sync::Arc;
use std::time::Duration;

#[test]
fn image_spans_follow_the_end_tokens() {
    let img = |id| {
        Arc::new(Image {
            cols: 1,
            rows: 2,
            pixels: Vec::new(),
            id,
        })
    };
    let (a, b, end, brk) = (-5, -9, 13, 12);
    let imgs = [img(a), img(b)];
    let p = [1, a, brk, a, end, 7, b, brk, b, end, a, brk, a, end];
    let spans = image_spans(&p, end, &imgs).unwrap();
    let got: Vec<(usize, usize, i32)> = spans.iter().map(|s| (s.0, s.1, s.2.id)).collect();
    assert_eq!(got, [(1, 4, a), (6, 9, b), (10, 13, a)]);
    assert!(image_spans(&[a, brk, b, end], end, &imgs).is_err());
    assert!(image_spans(&[-3, end], end, &imgs).is_err());
    assert!(image_spans(&[a, brk, a], end, &imgs).is_err());
    assert!(image_spans(&[1, 2, 3], end, &[]).unwrap().is_empty());
}

#[test]
fn a_job_that_waited_long_goes_before_the_most_reused() {
    let s = Duration::from_secs;
    let reuse = [10_000, 45_000, 30_000, 10_000];
    assert_eq!(next_job(&[s(5), s(1), s(0), s(5)], |k| reuse[k]), 1);
    assert_eq!(next_job(&[s(5), s(5), s(5), s(5)], |k| [7, 7, 7, 7][k]), 0);
    assert_eq!(next_job(&[AGED, s(1), s(0), AGED + s(3)], |k| reuse[k]), 3);
    assert_eq!(next_job(&[AGED + s(3), s(1), s(0), AGED + s(3)], |k| reuse[k]), 0);
}

#[test]
fn map_cells_sum_routes_and_take_the_slowest_quarter() {
    let n = 2 * CELLS;
    let (mut hits, mut tiers) = (vec![0u32; n], vec![0u8; n]);
    (hits[0], hits[1], tiers[1]) = (9, 1, 3);
    (hits[2], hits[3], tiers[3]) = (5, 5, 2);
    (tiers[4], tiers[5]) = (1, 3);
    let c = Cells::of(&hits, &tiers);
    assert_eq!((c.total, c.uses.len(), c.tier.len()), (n, CELLS, CELLS));
    assert_eq!((c.uses[0], c.tier[0]), (10, 0));
    assert_eq!((c.uses[1], c.tier[1]), (10, 2));
    assert_eq!((c.uses[2], c.tier[2]), (0, 3));
    assert_eq!(Cells::of(&[], &[]).total, 0);
}

#[test]
fn writers_get_their_share_of_the_time() {
    let ms = Duration::from_millis;
    let mut t = Turns::new(0.5);
    assert!(t.may_read(true));
    t.read(ms(200), true);
    assert!(!t.may_read(true));
    assert!(t.may_read(false));
    t.round(ms(120));
    assert!(!t.may_read(true));
    t.round(ms(80));
    assert!(t.may_read(true));
    t.read(ms(200), true);
    t.read(ms(200), false);
    assert!(t.may_read(true));
    let mut z = Turns::new(0.0);
    z.read(ms(200), true);
    assert!(z.may_read(true));
}

#[test]
fn the_budget_keeps_the_ram_floor() {
    const GIB: u64 = 1 << 30;
    let cell = 5760;
    assert_eq!(ram_budget(0, 1000, 20 * GIB, 4 * GIB, cell), 0);
    assert_eq!(
        ram_budget(4 << 20, 0, 20 * GIB, 4 * GIB, cell),
        (16 * GIB / cell) as usize
    );
    assert_eq!(ram_budget(1 << 20, 0, 20 * GIB, 4 * GIB, cell), 1 << 20);
    assert_eq!(ram_budget(4 << 20, 300_000, 4 * GIB, 4 * GIB, cell), 300_000);
    assert_eq!(ram_budget(4 << 20, 300_000, 3 * GIB, 4 * GIB, cell), 300_000);
}

#[test]
fn align_takes_the_history_tokens_of_the_same_bytes() {
    let bytes: Vec<Vec<u8>> = ["x", "ab", "c", "abc", "d", "e"]
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .collect();
    let h = [0, 1, 2, 4];
    assert_eq!(align(&[0, 3, 4, 5], &h, &bytes), vec![0, 1, 2, 4, 5]);
    assert_eq!(align(&[0, 3, 5], &h, &bytes), vec![0, 1, 2, 5]);
    assert_eq!(align(&[0, 4, 5], &h, &bytes), vec![0, 4, 5]);
}

#[test]
fn with_one_session_cold_requests_wait_for_company_and_side_requests_longest() {
    assert_eq!(company_wait(1, 0, 40_000, false), BURST);
    assert_eq!(
        company_wait(1, 355, 383, false),
        Duration::ZERO,
        "a short conversation goes on"
    );
    assert_eq!(company_wait(1, 30_000, 33_000, false), Duration::ZERO);
    assert_eq!(
        company_wait(1, 0, 788, true),
        SIDE_WAIT,
        "a session title waits for its turn"
    );
    assert_eq!(
        company_wait(1, 700, 788, true),
        SIDE_WAIT,
        "even when its prompt is cached"
    );
    assert_eq!(
        company_wait(4, 0, 40_000, false),
        Duration::ZERO,
        "several sessions: the title runs beside the turn"
    );
    assert_eq!(company_wait(4, 0, 788, true), Duration::ZERO);
}

#[test]
fn chunks_stop_at_marks_and_never_pass_the_chunk() {
    assert_eq!(chunk_end(0, 512, 5000, [100, 200, 4000, 4990]), 100);
    assert_eq!(chunk_end(200, 512, 5000, [100, 200, 4000, 4990]), 712);
    assert_eq!(chunk_end(3900, 512, 5000, [100, 200, 4000, 4990]), 4000);
    assert_eq!(chunk_end(4990, 512, 5000, [100, 200, 4000, 4990]), 4999);
    assert_eq!(chunk_end(4999, 512, 5000, [100, 200, 4000, 4990]), 5000);
    assert_eq!(chunk_end(21, 8192, 233_884, [0, 0, 21, 21]), 8213);
    assert_eq!(chunk_end(229_397, 8192, 233_884, [0, 0, 21, 21]), 233_883);
}

const OPEN: i32 = 1;
const SYSTEM: i32 = 9;
const USER: i32 = 8;
const REPLY: i32 = 7;

fn first(context: usize, words: &[i32]) -> Vec<i32> {
    let mut p = vec![OPEN, SYSTEM];
    p.extend(vec![20; 3000]);
    p.extend([OPEN, SYSTEM]);
    p.extend(vec![21; 500]);
    p.extend([OPEN, USER]);
    p.extend(vec![22; context]);
    p.extend(words);
    p.extend([OPEN, REPLY]);
    p
}

fn mark_of(p: &[i32], starts: &[Vec<i32>]) -> Option<usize> {
    let opens = (1..p.len()).rev().find(|&k| p[k] == OPEN).unwrap();
    learned_mark(p, body(p, &marks(p, OPEN)), opens, OPEN, starts)
}

#[test]
fn a_first_prompt_learns_where_conversations_part() {
    let (a, b) = (first(4000, &[30, 31]), first(4000, &[40, 41, 42]));
    assert_eq!(body(&b, &marks(&b, OPEN)), 3504);
    assert_eq!(
        mark_of(&b, std::slice::from_ref(&a)),
        Some(3504 + 2 + 4000 - BACK),
        "short of the user's words"
    );
    assert_eq!(mark_of(&b, &[]), None, "nothing to learn from");
    let (c, d) = (first(500, &[30]), first(500, &[40]));
    assert_eq!(mark_of(&d, &[c]), None, "too little past the system prompt");
    let mut later = b.clone();
    later.extend([50, 51, OPEN, USER, 52, OPEN, REPLY]);
    assert_eq!(
        mark_of(&later, std::slice::from_ref(&a)),
        None,
        "not a conversation's first prompt"
    );
    let starts = |p: &[i32]| {
        let opens = (1..p.len()).rev().find(|&k| p[k] == OPEN).unwrap();
        conversation_start(p, body(p, &marks(p, OPEN)), opens, OPEN)
    };
    let side = vec![OPEN, SYSTEM, 21, 21, OPEN, USER, 30, 31, OPEN, REPLY];
    assert!(
        starts(&a) && !starts(&later) && !starts(&side),
        "a start; a later prompt; a side request"
    );
}

#[test]
fn with_a_park_store_a_tool_call_holds_its_session_briefly() {
    assert_eq!(hold(true), Duration::from_secs(3));
    assert_eq!(hold(false), Duration::from_secs(30));
}
