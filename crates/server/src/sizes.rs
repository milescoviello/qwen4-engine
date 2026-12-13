//! How resizable sessions share one budget of cells: a job's session gets cells for its prompt and some reply beside
//! what the others keep. While that fits, no session changes size (a resize stops every session for tens of ms):
//! the others keep theirs and the job's session keeps a larger one. For room, idle sessions shrink to what they read,
//! then idle sessions not active give up their cache, then, for a job within its fair share
//! (the total over the active sessions), the active idle ones: those whose client is not coming back for them soon
//! first, longest unused first. A job past its fair share without
//! room is too long (the client compacts); one within it waits for the busy sessions.

use std::time::Instant;

use q4sys::DECODE_MAX;

/// Sizes change in steps of STEP cells; a job keeps room for up to REPLY tokens of its reply and needs room for
/// MIN_REPLY (or its max_tokens, if fewer).
pub const STEP: usize = 1 << 16;
const REPLY: usize = 1 << 16;
const MIN_REPLY: usize = 4096;

/// A session as the sizing sees it.
#[derive(Clone, Copy)]
pub struct Seat {
    pub busy: bool,
    /// busy, or used recently
    pub active: bool,
    /// the cells it keeps beside another job: a busy one its size, an idle one what it read, 0 without a cache
    pub kept: usize,
    pub used: Instant,
    /// its client comes back for it soon (its last reply called a tool or was cut off)
    pub back: bool,
    /// its size now
    pub cap: usize,
}

/// Where a job's session gets its cells.
#[derive(Debug, PartialEq, Eq)]
pub enum Admit {
    /// every session's new size, and the idle sessions whose cache goes to make room
    Go(Vec<usize>, Vec<usize>),
    Wait,
    /// the most prompt tokens the session could have now
    TooLong(usize),
}

pub fn up(n: usize) -> usize {
    n.div_ceil(STEP) * STEP
}

/// The sizes for a job of n prompt tokens on session i, of `total` cells for all sessions and `most` for one.
pub fn size_for(seats: &[Seat], i: usize, n: usize, max_tokens: usize, total: usize, most: usize) -> Admit {
    let floor = (n + DECODE_MAX + 1 + MIN_REPLY.min(max_tokens)).min(most);
    let want = up(n + max_tokens.min(REPLY) + DECODE_MAX + 1).clamp(floor, most.max(floor));
    let now: Vec<usize> = seats.iter().map(|s| s.cap.max(s.kept)).collect();
    let mine = want.max(seats[i].cap.min(most));
    if now.iter().sum::<usize>() - now[i] + mine <= total {
        let mut caps = now;
        caps[i] = mine;
        return Admit::Go(caps, Vec::new());
    }
    let mut caps: Vec<usize> = seats
        .iter()
        .enumerate()
        .map(|(j, s)| if j == i { 0 } else { s.kept })
        .collect();
    let room = |caps: &[usize]| total.saturating_sub(caps.iter().sum::<usize>());
    let mut idle: Vec<usize> = (0..seats.len())
        .filter(|&j| j != i && !seats[j].busy && caps[j] > 0)
        .collect();
    idle.sort_by_key(|&j| (seats[j].active, seats[j].back, seats[j].used));
    let fair = total / (1 + (0..seats.len()).filter(|&j| j != i && seats[j].active).count());
    let mut evict = Vec::new();
    for &j in &idle {
        let r = room(&caps);
        if r >= want || (seats[j].active && (r >= floor || floor > fair)) {
            break;
        }
        caps[j] = 0;
        evict.push(j);
    }
    let r = room(&caps);
    if r >= floor {
        caps[i] = want.min(r);
        Admit::Go(caps, evict)
    } else if floor > fair {
        Admit::TooLong(r.max(fair).saturating_sub(DECODE_MAX + 1 + MIN_REPLY))
    } else {
        Admit::Wait
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const M: usize = 1 << 20;
    const K: usize = 1024;

    fn seat(busy: bool, active: bool, kept: usize, ago: u64) -> Seat {
        Seat {
            busy,
            active,
            kept,
            used: Instant::now() - Duration::from_secs(ago),
            back: false,
            cap: kept,
        }
    }
    fn empty() -> Seat {
        seat(false, false, 0, 0)
    }

    #[test]
    fn a_lone_session_gets_its_prompt_and_reply() {
        let s = [empty(), empty(), empty(), empty()];
        assert_eq!(
            size_for(&s, 0, 50 * K, 32000, M, M),
            Admit::Go(vec![2 * STEP, 0, 0, 0], vec![])
        );
        assert_eq!(
            size_for(&s, 0, 900 * K, 32000, M, M),
            Admit::Go(vec![15 * STEP, 0, 0, 0], vec![])
        );
        assert_eq!(
            size_for(&s, 0, 1000 * K, 32000, M, M),
            Admit::Go(vec![M, 0, 0, 0], vec![])
        );
    }

    #[test]
    fn a_second_session_fits_beside_the_first() {
        let s = [seat(false, true, 2 * STEP, 10), empty(), empty(), empty()];
        assert_eq!(
            size_for(&s, 1, 50 * K, 32000, M, M),
            Admit::Go(vec![2 * STEP, 2 * STEP, 0, 0], vec![])
        );
    }

    #[test]
    fn sessions_not_active_give_way_first() {
        let s = [
            seat(false, false, 2 * STEP, 900),
            seat(false, true, 2 * STEP, 10),
            empty(),
            empty(),
        ];
        assert_eq!(
            size_for(&s, 2, 50 * K, 32000, 4 * STEP, M),
            Admit::Go(vec![0, 2 * STEP, 2 * STEP, 0], vec![0])
        );
    }

    #[test]
    fn within_its_fair_share_a_job_takes_the_longest_unused_active_one() {
        let s = [
            seat(false, true, 2 * STEP, 60),
            seat(false, true, 2 * STEP, 10),
            empty(),
            empty(),
        ];
        assert_eq!(
            size_for(&s, 2, 50 * K, 32000, 4 * STEP, M),
            Admit::Go(vec![0, 2 * STEP, 2 * STEP, 0], vec![0])
        );
    }

    #[test]
    fn a_session_its_client_comes_back_for_gives_way_last() {
        let mut waiting = seat(false, true, 2 * STEP, 60);
        waiting.back = true;
        let s = [waiting, seat(false, true, 2 * STEP, 10), empty(), empty()];
        assert_eq!(
            size_for(&s, 2, 50 * K, 32000, 4 * STEP, M),
            Admit::Go(vec![2 * STEP, 0, 2 * STEP, 0], vec![1])
        );
    }

    #[test]
    fn while_it_fits_no_session_changes_size() {
        let mut idle = seat(false, true, STEP, 10);
        idle.cap = 2 * STEP;
        let mut big = empty();
        big.cap = 4 * STEP;
        let s = [idle, big, empty(), empty()];
        assert_eq!(
            size_for(&s, 1, 50 * K, 32000, M, M),
            Admit::Go(vec![2 * STEP, 4 * STEP, 0, 0], vec![])
        );
    }

    #[test]
    fn idle_sessions_shrink_to_what_they_read_for_room() {
        let mut idle = seat(false, true, STEP, 10);
        idle.cap = 3 * STEP;
        let s = [idle, empty()];
        assert_eq!(
            size_for(&s, 1, 50 * K, 32000, 4 * STEP, M),
            Admit::Go(vec![STEP, 2 * STEP], vec![])
        );
    }

    #[test]
    fn as_much_as_there_is_before_taking_an_active_cache() {
        let s = [seat(false, true, 3 * STEP, 10), empty()];
        assert_eq!(
            size_for(&s, 1, 50 * K, 32000, 4 * STEP, M),
            Admit::Go(vec![3 * STEP, STEP], vec![])
        );
    }

    #[test]
    fn past_its_fair_share_without_room_a_prompt_is_too_long() {
        let s = [
            seat(false, true, 2 * STEP, 60),
            seat(false, true, 2 * STEP, 10),
            empty(),
        ];
        let fair = 4 * STEP / 3;
        let want = fair - DECODE_MAX - 1 - MIN_REPLY;
        assert_eq!(size_for(&s, 2, 150 * K, 32000, 4 * STEP, M), Admit::TooLong(want));
    }

    #[test]
    fn within_its_fair_share_a_job_waits_for_busy_sessions() {
        let s = [seat(true, true, 3 * STEP, 0), empty()];
        assert_eq!(size_for(&s, 1, 80 * K, 32000, 4 * STEP, M), Admit::Wait);
    }
}
