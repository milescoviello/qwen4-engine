//! Two logits files (rows of V f32) compared: mean, median and largest KL(A || B) and top-1 agreement.
//!   q4kl A.f32 B.f32 [V]

fn rows(path: &str, v: usize) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| {
        eprintln!("q4kl: {path}: {e}");
        std::process::exit(1)
    });
    let n = b.len() / 4 / v * v;
    b.as_chunks::<4>()
        .0
        .iter()
        .take(n)
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn log_softmax(r: &[f32]) -> Vec<f64> {
    let m = r.iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x)) as f64;
    let z = r.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
    r.iter().map(|&x| x as f64 - m - z).collect()
}

fn argmax(r: &[f32]) -> usize {
    r.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b })
        .0
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: q4kl A.f32 B.f32 [V]");
        std::process::exit(2);
    }
    let v: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(248_320);
    let (x, y) = (rows(&a[1], v), rows(&a[2], v));
    let n = (x.len() / v).min(y.len() / v);
    let (mut kl, mut agree) = (Vec::with_capacity(n), 0);
    for i in 0..n {
        let (ra, rb) = (&x[i * v..(i + 1) * v], &y[i * v..(i + 1) * v]);
        let (la, lb) = (log_softmax(ra), log_softmax(rb));
        kl.push(la.iter().zip(&lb).map(|(p, q)| p.exp() * (p - q)).sum::<f64>());
        agree += (argmax(ra) == argmax(rb)) as usize;
    }
    let mean = kl.iter().sum::<f64>() / n.max(1) as f64;
    let mut sorted = kl.clone();
    sorted.sort_by(|p, q| p.total_cmp(q));
    let median = if n == 0 {
        0.0
    } else if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    };
    let max = sorted.last().copied().unwrap_or(0.0);
    println!("{n} positions: KL mean {mean:.5} median {median:.5} max {max:.4}; top-1 agree {agree}/{n}");
}
