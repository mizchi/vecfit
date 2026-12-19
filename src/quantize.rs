//! 色の量子化 (k-means++)。OpenCV の cv2.kmeans に相当する処理。

pub struct Quantized {
    /// ピクセルごとのラベル。0 が最も面積の大きい色。
    pub labels: Vec<u8>,
    /// ラベル -> 色 (sRGB)
    pub palette: Vec<[u8; 3]>,
}

/// splitmix64: 依存を増やさないための小さな乱数
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn d2(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

fn nearest(c: &[f32; 3], centers: &[[f32; 3]]) -> usize {
    let mut best = (f32::MAX, 0);
    for (i, m) in centers.iter().enumerate() {
        let d = d2(c, m);
        if d < best.0 {
            best = (d, i);
        }
    }
    best.1
}

pub fn kmeans(pixels: &[[u8; 3]], k: usize, iters: usize, seed: u64) -> Quantized {
    let mut rng = Rng(seed);
    let all: Vec<[f32; 3]> = pixels
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();
    // 学習は間引いたサンプルで行う
    let step = (all.len() / 20000).max(1);
    let sample: Vec<[f32; 3]> = all.iter().step_by(step).copied().collect();

    // k-means++ 初期化
    let mut centers = vec![sample[(rng.next() as usize) % sample.len()]];
    let mut dist: Vec<f32> = sample.iter().map(|p| d2(p, &centers[0])).collect();
    while centers.len() < k {
        let total: f64 = dist.iter().map(|&d| d as f64).sum();
        if total <= 0.0 {
            break; // 色の種類が k より少ない
        }
        let mut r = rng.f64() * total;
        let mut pick = sample.len() - 1;
        for (i, &d) in dist.iter().enumerate() {
            r -= d as f64;
            if r <= 0.0 {
                pick = i;
                break;
            }
        }
        let c = sample[pick];
        centers.push(c);
        for (i, p) in sample.iter().enumerate() {
            dist[i] = dist[i].min(d2(p, &c));
        }
    }

    // Lloyd 反復
    for _ in 0..iters {
        let mut sum = vec![[0f64; 4]; centers.len()];
        for p in &sample {
            let i = nearest(p, &centers);
            for c in 0..3 {
                sum[i][c] += p[c] as f64;
            }
            sum[i][3] += 1.0;
        }
        let mut moved = 0f32;
        for (i, s) in sum.iter().enumerate() {
            if s[3] > 0.0 {
                let n = [
                    (s[0] / s[3]) as f32,
                    (s[1] / s[3]) as f32,
                    (s[2] / s[3]) as f32,
                ];
                moved = moved.max(d2(&n, &centers[i]));
                centers[i] = n;
            }
        }
        if moved < 0.01 {
            break;
        }
    }

    // 全ピクセルを割り当て、面積の大きい順にラベルを振り直す
    let raw: Vec<usize> = all.iter().map(|p| nearest(p, &centers)).collect();
    let mut count = vec![0usize; centers.len()];
    for &l in &raw {
        count[l] += 1;
    }
    let mut order: Vec<usize> = (0..centers.len()).filter(|&i| count[i] > 0).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(count[i]));
    let mut remap = vec![0u8; centers.len()];
    for (rank, &i) in order.iter().enumerate() {
        remap[i] = rank as u8;
    }
    Quantized {
        labels: raw.iter().map(|&l| remap[l]).collect(),
        palette: order
            .iter()
            .map(|&i| centers[i].map(|v| v.round().clamp(0.0, 255.0) as u8))
            .collect(),
    }
}
