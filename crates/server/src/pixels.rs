//! Images in a request, as Mistral 5's preprocessor (mistral-common) gives them to the model: the token grid an image
//! is read as (28-pixel cells, the longer side at most 1540 pixels), its RGB resized onto that grid with cubic
//! interpolation (OpenCV's) and normalized with the CLIP statistics; and an id its tokens carry in the prompt, so that
//! the cache tells one image from another.

use serde_json::Value;

pub const CELL: usize = 28;
pub const MAX_SIDE: usize = 1540;
const MEAN: [f32; 3] = [0.481_454_67, 0.457_827_5, 0.408_210_72]; // the preprocessor's, as f32
const STD: [f32; 3] = [0.268_629_55, 0.261_302_6, 0.275_777_1];

pub struct Image {
    pub cols: usize,
    pub rows: usize,
    /// 3 x (rows CELL) x (cols CELL), normalized
    pub pixels: Vec<f32>,
    /// what its tokens are in the prompt (negative: the engine takes its rows for them)
    pub id: i32,
}

/// An image's source: an Anthropic image block's (base64 data of a PNG, JPEG, GIF or WebP), or {"type": "data_url",
/// "url": ...} for an OpenAI image_url.
pub fn of_source(src: &Value) -> Result<Image, String> {
    match src["type"].as_str() {
        Some("base64") => of_bytes(&base64(src["data"].as_str().ok_or("image: no data")?)?),
        Some("data_url") => of_url(src["url"].as_str().unwrap_or("")),
        Some(t) => Err(format!("image: a {t} source (only base64 data is read)")),
        None => Err("image: no source type".into()),
    }
}

// an OpenAI image_url: a data URL (data:image/...;base64,...)
fn of_url(url: &str) -> Result<Image, String> {
    let data = url
        .strip_prefix("data:")
        .and_then(|r| r.split_once(";base64,"))
        .ok_or("image: only data URLs are read")?
        .1;
    of_bytes(&base64(data)?)
}

pub fn of_bytes(bytes: &[u8]) -> Result<Image, String> {
    let img = image::load_from_memory(bytes).map_err(|e| format!("image: {e}"))?;
    let (w, h) = (img.width() as usize, img.height() as usize);
    let rgb = white_under(&img.to_rgba8().into_raw());
    let (cols, rows) = grid(w, h);
    let (nw, nh) = (cols * CELL, rows * CELL);
    let sized = resize_cubic(&rgb, w, h, nw, nh);
    let mut pixels = vec![0f32; 3 * nh * nw];
    for (i, px) in sized.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            pixels[c * nh * nw + i] = (px[c] / 255.0 - MEAN[c]) / STD[c];
        }
    }
    Ok(Image {
        cols,
        rows,
        pixels,
        id: id_of(bytes),
    })
}

/// the image's cells across and down: its sides scaled to fit MAX_SIDE (Python's rounding), then cells to cover them
pub fn grid(w: usize, h: usize) -> (usize, usize) {
    let ratio = (w.max(h) as f64) / MAX_SIDE as f64;
    let (w, h) = if ratio > 1.0 {
        (
            ((w as f64 / ratio).round_ties_even() as usize).max(1),
            ((h as f64 / ratio).round_ties_even() as usize).max(1),
        )
    } else {
        (w, h)
    };
    ((w - 1) / CELL + 1, (h - 1) / CELL + 1)
}

// RGBA bytes to RGB floats over a white background (transparent areas white, as the preprocessor composes them)
fn white_under(rgba: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(rgba.len() / 4 * 3);
    for px in rgba.as_chunks::<4>().0 {
        let a = px[3] as u32;
        for &v in &px[..3] {
            out.push(((v as u32 * a + 255 * (255 - a) + 127) / 255) as f32);
        }
    }
    out
}

// OpenCV's cubic weights (a = -0.75) for a tap fraction
fn cubic(f: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let w0 = ((A * (f + 1.0) - 5.0 * A) * (f + 1.0) + 8.0 * A) * (f + 1.0) - 4.0 * A;
    let w1 = ((A + 2.0) * f - (A + 3.0)) * f * f + 1.0;
    let w2 = ((A + 2.0) * (1.0 - f) - (A + 3.0)) * (1.0 - f) * (1.0 - f) + 1.0;
    [w0, w1, w2, 1.0 - w0 - w1 - w2]
}

// each output index's first tap (clamped taps follow) and weights along one side
fn taps(src: usize, dst: usize) -> Vec<([usize; 4], [f32; 4])> {
    let scale = src as f64 / dst as f64;
    (0..dst)
        .map(|d| {
            let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let s = f.floor();
            let i = s as isize;
            let at = |k: isize| (i + k).clamp(0, src as isize - 1) as usize;
            ([at(-1), at(0), at(1), at(2)], cubic(f - s))
        })
        .collect()
}

/// RGB floats (h x w x 3) resized to nh x nw with OpenCV's INTER_CUBIC (edge pixels repeated past the border)
pub fn resize_cubic(src: &[f32], w: usize, h: usize, nw: usize, nh: usize) -> Vec<f32> {
    let (tx, ty) = (taps(w, nw), taps(h, nh));
    let mut across = vec![0f32; h * nw * 3];
    for y in 0..h {
        let row = &src[y * w * 3..(y + 1) * w * 3];
        for (x, (ix, wx)) in tx.iter().enumerate() {
            for c in 0..3 {
                across[(y * nw + x) * 3 + c] = (0..4).map(|k| row[ix[k] * 3 + c] * wx[k]).sum();
            }
        }
    }
    let mut out = vec![0f32; nh * nw * 3];
    for (y, (iy, wy)) in ty.iter().enumerate() {
        for x in 0..nw * 3 {
            out[y * nw * 3 + x] = (0..4).map(|k| across[iy[k] * nw * 3 + x] * wy[k]).sum();
        }
    }
    out
}

fn base64(s: &str) -> Result<Vec<u8>, String> {
    let val = |c: u8| match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    };
    let digits: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace() && *c != b'=').collect();
    let mut out = Vec::with_capacity(digits.len() * 3 / 4);
    for q in digits.chunks(4) {
        if q.len() == 1 {
            return Err("image: base64 data of a bad length".into());
        }
        let mut n = 0u32;
        for (k, &c) in q.iter().enumerate() {
            n |= (val(c).ok_or("image: not base64 data")? as u32) << (18 - 6 * k);
        }
        out.extend_from_slice(&n.to_be_bytes()[1..q.len()]);
    }
    Ok(out)
}

// the file's FNV-1a hash as a negative id short of -1
fn id_of(bytes: &[u8]) -> i32 {
    let h = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)
    });
    -2 - (h % (i32::MAX as u64 - 1)) as i32
}

#[cfg(test)]
mod tests {
    use super::{base64, grid, id_of, of_bytes, resize_cubic, CELL};
    use serde_json::Value;

    // oracle/img-m5/pixels.jsonl (mistral-common's preprocessing of small PNGs, one with transparency, one wider than
    // 1540 pixels): the same grid, and the same pixels where it kept them (every `stride` rows and columns)
    #[test]
    fn preprocessing_matches_mistral_common() {
        let path = format!("{}/../../oracle/img-m5/pixels.jsonl", env!("CARGO_MANIFEST_DIR"));
        let perturb = std::env::var_os("Q4_PERTURB").is_some();
        for (n, line) in std::fs::read_to_string(path).unwrap().lines().enumerate() {
            let c: Value = serde_json::from_str(line).unwrap();
            let img = of_bytes(&base64(c["png"].as_str().unwrap()).unwrap()).unwrap();
            assert_eq!(
                (img.cols as u64, img.rows as u64),
                (c["cols"].as_u64().unwrap(), c["rows"].as_u64().unwrap())
            );
            let (h, w, s) = (img.rows * CELL, img.cols * CELL, c["stride"].as_u64().unwrap() as usize);
            let want: Vec<f64> = c["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let mut got = Vec::new();
            for ch in 0..3 {
                for y in (0..h).step_by(s) {
                    for x in (0..w).step_by(s) {
                        got.push(img.pixels[(ch * h + y) * w + x] as f64);
                    }
                }
            }
            if perturb && n == 0 {
                got[0] += 0.1;
            }
            assert_eq!(got.len(), want.len());
            let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(worst < 2e-4, "image {n}: off by {worst}");
        }
    }

    #[test]
    fn base64_decodes_padded_and_unpadded() {
        assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64("aGVsbG8").unwrap(), b"hello");
        assert_eq!(base64("aGk=\n").unwrap(), b"hi");
        assert!(base64("a").is_err() && base64("a*bc").is_err());
    }

    // the preprocessor's grids: small images round up to whole cells, large ones scale to 1540 first
    #[test]
    fn the_grid_covers_the_image_in_cells() {
        assert_eq!(grid(28, 28), (1, 1));
        assert_eq!(grid(29, 10), (2, 1));
        assert_eq!(grid(1540, 1540), (55, 55));
        assert_eq!(grid(3080, 1000), (55, 18)); // 1540 x 500
        assert_eq!(grid(10000, 3), (55, 1));
    }

    // a constant image stays constant; a resize to the same size is the identity
    #[test]
    fn cubic_resize_keeps_flat_images_and_same_sizes() {
        let flat = vec![7.5f32; 5 * 3 * 3];
        assert!(resize_cubic(&flat, 5, 3, 11, 7).iter().all(|&v| (v - 7.5).abs() < 1e-4));
        let ramp: Vec<f32> = (0..4 * 2 * 3).map(|i| i as f32).collect();
        assert_eq!(resize_cubic(&ramp, 4, 2, 4, 2), ramp);
    }

    #[test]
    fn ids_are_negative_and_differ() {
        let (a, b) = (id_of(b"one image"), id_of(b"another"));
        assert!(a < -1 && b < -1 && a != b);
        assert_eq!(a, id_of(b"one image"));
    }
}
