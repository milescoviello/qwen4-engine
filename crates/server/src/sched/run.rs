use super::*;

pub fn run(
    e: Engine,
    rx: Receiver<Work>,
    t: Tokens,
    budget: Budget,
    hot_for: Duration,
    park: Option<Store>,
    stats: Arc<Mutex<Stats>>,
) {
    let Budget {
        total,
        ram_free,
        decode_share,
    } = budget;
    let mut turns = Turns::new(decode_share);
    let n = e.sessions();
    let most = e.max_ctx();
    let cell = e.cell_host_bytes();
    let feed = e.prompt_chunk();
    let mut s = Sched {
        e,
        feed,
        t,
        s: (0..n).map(|_| Session::default()).collect(),
        stats,
        generated: 0,
        read: 0,
        probed: Instant::now() - Duration::from_secs(1),
        ended: 0,
        total,
        most,
        caps: vec![0; n],
        hot: vec![false; n],
        hot_for,
        park,
        starts: Vec::new(),
        ram_free,
        cell,
    };
    s.caps = (0..n).map(|i| s.e.session_ctx(i).0).collect();
    let mut queue: VecDeque<Job> = VecDeque::new();
    let mut seen = u64::MAX;
    let mut waiting = 0;
    let mut turn = n - 1;
    s.publish(0);
    loop {
        let mut stop = false;
        if queue.is_empty() && s.s.iter().all(|x| x.job.is_none()) {
            match rx.recv() {
                Ok(Work::Job(j)) => {
                    let j = s.aligned(j);
                    let until = Instant::now() + company_wait(n, s.reuse(&j), j.prompt.len(), j.side_request);
                    queue.push_back(j);
                    while let Ok(w) = rx.recv_timeout(until.saturating_duration_since(Instant::now())) {
                        match w {
                            Work::Job(j) => {
                                let j = s.aligned(j);
                                let goes_on = company_wait(n, s.reuse(&j), j.prompt.len(), j.side_request).is_zero();
                                queue.push_back(j);
                                if goes_on {
                                    break;
                                }
                            }
                            Work::Stop => stop = true,
                        }
                    }
                    queue.make_contiguous().sort_by_key(|j| j.side_request);
                }
                Ok(Work::Stop) => stop = true,
                Err(_) => return,
            }
        } else if seen == s.ended && waiting == queue.len() && s.s.iter().all(|x| x.job.is_none()) {
            match rx.recv_timeout(Duration::from_secs(1)) {
                Ok(Work::Job(j)) => queue.push_back(s.aligned(j)),
                Ok(Work::Stop) => stop = true,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => seen = u64::MAX,
                Err(_) => return,
            }
        }
        while let Ok(w) = rx.try_recv() {
            match w {
                Work::Job(j) => queue.push_back(s.aligned(j)),
                Work::Stop => stop = true,
            }
        }
        if stop {
            for i in 0..n {
                s.finish(i, Ok(Stop::Gone));
                s.park_session(i);
            }
            return;
        }
        queue.retain(|j| !j.tx.is_closed());
        let aged = s.s.iter().any(|x| x.job.is_none()) && queue.iter().any(|j| j.at.elapsed() >= AGED);
        if seen != s.ended || waiting != queue.len() || aged {
            while !queue.is_empty() {
                let waits: Vec<Duration> = queue.iter().map(|j| j.at.elapsed()).collect();
                let k = next_job(&waits, |k| s.reuse(&queue[k]));
                let first = queue.remove(k).unwrap();
                queue.push_front(first);
                let job = &queue[0];
                let Some(i) = s.pick(job) else { break };
                let plan = match s.total > 0 {
                    false => None,
                    true => match s.size_for(i, job.prompt.len(), job.max_tokens) {
                        Admit::Wait => break,
                        Admit::Go(caps, evict) => Some((caps, evict)),
                        Admit::TooLong(most) => {
                            let job = queue.pop_front().unwrap();
                            let m = format!("prompt is too long: {} tokens > {most} maximum", job.prompt.len());
                            let _ = job.tx.send(Gen::Refused(m));
                            continue;
                        }
                    },
                };
                let job = queue.pop_front().unwrap();
                s.start(i, job, plan);
            }
            (seen, waiting) = (s.ended, queue.len());
        }
        for i in 0..n {
            if s.s[i].job.as_ref().is_some_and(|a| a.job.tx.is_closed()) {
                s.finish(i, Ok(Stop::Gone));
            }
        }
        // one prompt chunk, the sessions reading in turn: a short tool result does not wait behind a long prompt, and
        // a long one is not put off by a stream of short ones
        let reading = |i: usize| s.s[i].job.as_ref().is_some_and(|a| a.pending.is_none());
        let writing = (0..n).any(|i| s.s[i].job.as_ref().is_some_and(|a| a.pending.is_some()));
        if turns.may_read(writing) {
            if let Some(i) = (1..=n).map(|k| (turn + k) % n).find(|&i| reading(i)) {
                let t = Instant::now();
                s.read(i);
                if writing {
                    if let Err(e) = s.e.wait() {
                        eprintln!("q4serve: waiting for a prompt chunk: {e}");
                    }
                }
                turns.read(t.elapsed(), writing);
                turn = i;
            }
        }
        let gen: Vec<usize> = (0..n)
            .filter(|&i| s.s[i].job.as_ref().is_some_and(|a| a.pending.is_some()))
            .collect();
        if !gen.is_empty() {
            let t = Instant::now();
            s.round(&gen);
            turns.round(t.elapsed());
        }
        s.publish(queue.len());
    }
}
