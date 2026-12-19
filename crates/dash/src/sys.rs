//! The host's readings from /proc: RAM, CPU load, disk reads, the CPU's name.

/// RAM in bytes: total, in use (total less available) and the page cache (cached files, not shared memory such as
/// pinned buffers)
pub struct Ram {
    pub total: u64,
    pub used: u64,
    pub cached: u64,
}

pub fn ram() -> Option<Ram> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let field = |name: &str| -> Option<u64> {
        let line = text.lines().find(|l| l.starts_with(name))?;
        let kb: u64 = line[name.len()..].trim().trim_end_matches("kB").trim().parse().ok()?;
        Some(kb << 10)
    };
    let (total, avail) = (field("MemTotal:")?, field("MemAvailable:")?);
    let cached = field("Cached:")?.saturating_sub(field("Shmem:")?);
    Some(Ram {
        total,
        used: total.saturating_sub(avail),
        cached,
    })
}

/// the CPU's jiffies since boot: all of them and the idle ones (idle and iowait)
pub fn cpu_jiffies() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/stat").ok()?;
    let v: Vec<u64> = text
        .lines()
        .next()?
        .split_whitespace()
        .skip(1)
        .filter_map(|x| x.parse().ok())
        .collect();
    (v.len() >= 5).then(|| (v.iter().sum(), v[3] + v[4]))
}

/// bytes read since boot from the whole disks (NVMe namespaces, sd and vd disks; not their partitions or mappers)
pub fn disk_read_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/diskstats").ok()?;
    let whole = |n: &str| {
        let tail_digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        n.strip_prefix("nvme")
            .and_then(|r| r.split_once('n'))
            .is_some_and(|(a, b)| tail_digits(a) && tail_digits(b))
            || ((n.starts_with("sd") || n.starts_with("vd")) && n[2..].bytes().all(|b| b.is_ascii_lowercase()))
    };
    let mut sectors = 0u64;
    for l in text.lines() {
        let f: Vec<&str> = l.split_whitespace().collect();
        if f.len() > 5 && whole(f[2]) {
            sectors += f[5].parse::<u64>().ok()?;
        }
    }
    Some(sectors * 512)
}

pub fn cpu_name() -> Option<String> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("model name"))?;
    Some(line.split_once(':')?.1.trim().to_string())
}

#[cfg(test)]
mod tests {
    #[test]
    fn readings_parse_on_this_host() {
        let r = super::ram().expect("meminfo");
        assert!(r.total > 0 && r.used <= r.total);
        let (all, idle) = super::cpu_jiffies().expect("stat");
        assert!(all >= idle);
        super::disk_read_bytes().expect("diskstats");
    }
}
