//! ベクタ化の出来を測る指標。比べる 2 枚 (正解の画素と、出力 SVG を描画した画素) から計算する。
//! 定義・単位・読み方は docs/eval.md。
//!
//! - 色の差: sRGB → CIELAB (D65) に変換し、CIEDE2000 で測る (人の見た目の差に近づけた色差)
//! - 構造: 輝度の SSIM (11×11 ガウス窓, σ = 1.5)
//! - 輪郭: 正解のパレットで色ラベルを付け、ラベルの境界どうしの一致を F 値で測る (許容 r 画素)
//! - 色の領域: ラベルの一致率と、色ごとの面積のずれ

/// 2 枚の画像の比較結果
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Metrics {
    /// RGB (0〜255) の PSNR [dB]
    pub psnr: f64,
    /// 輝度の平均 SSIM (1 で一致)
    pub ssim: f64,
    /// CIEDE2000 の平均
    pub de_mean: f64,
    /// 見える差のある画素 (ΔE00 > 2) だけの ΔE00 平均 (そういう画素が無ければ 0)。再現度と組で「どれだけ違うか」を表す
    pub de_vis: f64,
    /// 再現度: ΔE00 ≤ 2 (並べて見てもほとんど区別できない) の画素の割合
    pub repro: f64,
    /// ΔE00 > 10 (はっきり違う色) の画素の割合
    pub bad: f64,
    /// 輪郭の適合率: 出力の境界画素のうち、正解の境界から r 画素以内にあるものの割合
    pub edge_p: f64,
    /// 輪郭の再現率: 正解の境界画素のうち、出力の境界から r 画素以内にあるものの割合
    pub edge_r: f64,
    /// 輪郭の F 値 (適合率と再現率の調和平均)
    pub edge_f: f64,
    /// 輪郭のずれの平均 [元の画素]: 各境界画素から、相手の最も近い境界画素までの距離を、両方向でならしたもの
    pub edge_dist: f64,
    /// 輪郭のずれの最大 [元の画素] (両方向の Hausdorff 距離)
    pub edge_max: f64,
    /// 最も近いパレット色 (ラベル) が一致する画素の割合
    pub label_agree: f64,
    /// 色ごとの面積のずれ: ラベルの面積分布の全変動距離 (0 で一致、1 で完全に別)
    pub area_err: f64,
}

impl Metrics {
    /// (列名, 値) の並び。TSV の列と表示に使う
    pub fn fields(&self) -> [(&'static str, f64); 13] {
        [
            ("repro", self.repro),
            ("bad", self.bad),
            ("de_mean", self.de_mean),
            ("de_vis", self.de_vis),
            ("psnr", self.psnr),
            ("ssim", self.ssim),
            ("edge_f", self.edge_f),
            ("edge_p", self.edge_p),
            ("edge_r", self.edge_r),
            ("edge_dist", self.edge_dist),
            ("edge_max", self.edge_max),
            ("label_agree", self.label_agree),
            ("area_err", self.area_err),
        ]
    }
}

/// 目標: 出力が満たすべきズレの上限。実装によらず、出力 SVG と元画像だけから判定する (docs/eval.md の「目標」)。
/// 目標を満たした出力のうち、バイト数が小さいほど良い
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Goal {
    /// 再現度 (ΔE00 ≤ 2 の画素の割合) の下限
    pub min_repro: f64,
    /// はっきり違う画素 (ΔE00 > 10) の割合の上限
    pub max_bad: f64,
    /// 輪郭のずれの平均の上限 [画素]
    pub max_dist: f64,
    /// 輪郭のずれの最大の上限 [画素] (図形の欠けや余分な図形を捕まえる)
    pub max_edge: f64,
}

impl Default for Goal {
    fn default() -> Self {
        Goal { min_repro: 0.98, max_bad: 0.005, max_dist: 0.10, max_edge: 2.0 }
    }
}

impl Goal {
    /// 満たしていない条件の説明 (空なら合格)
    pub fn violations(&self, m: &Metrics) -> Vec<String> {
        let mut v = Vec::new();
        if m.repro < self.min_repro {
            v.push(format!("再現度 {:.2}% < {:.2}%", m.repro * 100.0, self.min_repro * 100.0));
        }
        if m.bad > self.max_bad {
            v.push(format!("はっきり違う {:.2}% > {:.2}%", m.bad * 100.0, self.max_bad * 100.0));
        }
        if m.edge_dist > self.max_dist {
            v.push(format!("輪郭のずれ平均 {:.3}px > {:.3}px", m.edge_dist, self.max_dist));
        }
        if m.edge_max > self.max_edge {
            v.push(format!("輪郭のずれ最大 {:.2}px > {:.2}px", m.edge_max, self.max_edge));
        }
        v
    }

    pub fn passes(&self, m: &Metrics) -> bool {
        self.violations(m).is_empty()
    }

    /// 目標からのはみ出しの大きさ: 条件ごとの (超過分 / 上限) の和。満たしていれば 0
    pub fn excess(&self, m: &Metrics) -> f64 {
        let over = |v: f64, lim: f64| ((v - lim) / lim.max(1e-9)).max(0.0);
        over(1.0 - m.repro, 1.0 - self.min_repro)
            + over(m.bad, self.max_bad)
            + over(m.edge_dist, self.max_dist)
            + over(m.edge_max, self.max_edge)
    }
}

/// 再現度の閾値 (ΔE00)
pub const DE_JND: f64 = 2.0;
/// 「はっきり違う」の閾値 (ΔE00)
pub const DE_BAD: f64 = 10.0;

fn srgb_to_linear(c: u8) -> f64 {
    let v = c as f64 / 255.0;
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

/// sRGB (8bit) → CIELAB (D65 白色点)
pub fn lab(c: [u8; 3]) -> [f64; 3] {
    let [r, g, b] = c.map(srgb_to_linear);
    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;
    let d = 6.0 / 29.0;
    let f = |t: f64| if t > d * d * d { t.cbrt() } else { t / (3.0 * d * d) + 4.0 / 29.0 };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// CIEDE2000 色差 (kL = kC = kH = 1)。Sharma, Wu, Dalal (2005) の式
pub fn ciede2000(p: [f64; 3], q: [f64; 3]) -> f64 {
    let ([l1, a1, b1], [l2, a2, b2]) = (p, q);
    let pow7 = |v: f64| v.powi(7);
    let c_bar = ((a1.hypot(b1)) + (a2.hypot(b2))) / 2.0;
    let g = 0.5 * (1.0 - (pow7(c_bar) / (pow7(c_bar) + pow7(25.0))).sqrt());
    let (a1p, a2p) = ((1.0 + g) * a1, (1.0 + g) * a2);
    let (c1p, c2p) = (a1p.hypot(b1), a2p.hypot(b2));
    let hue = |b: f64, a: f64| {
        if a == 0.0 && b == 0.0 { 0.0 } else { b.atan2(a).to_degrees().rem_euclid(360.0) }
    };
    let (h1p, h2p) = (hue(b1, a1p), hue(b2, a2p));
    let zero_c = c1p * c2p == 0.0;
    let dlp = l2 - l1;
    let dcp = c2p - c1p;
    let dhp = if zero_c {
        0.0
    } else {
        let d = h2p - h1p;
        if d > 180.0 {
            d - 360.0
        } else if d < -180.0 {
            d + 360.0
        } else {
            d
        }
    };
    let dhp_big = 2.0 * (c1p * c2p).sqrt() * (dhp / 2.0).to_radians().sin();
    let lbp = (l1 + l2) / 2.0;
    let cbp = (c1p + c2p) / 2.0;
    let hbp = if zero_c {
        h1p + h2p
    } else if (h1p - h2p).abs() <= 180.0 {
        (h1p + h2p) / 2.0
    } else if h1p + h2p < 360.0 {
        (h1p + h2p + 360.0) / 2.0
    } else {
        (h1p + h2p - 360.0) / 2.0
    };
    let cosd = |deg: f64| deg.to_radians().cos();
    let t = 1.0 - 0.17 * cosd(hbp - 30.0) + 0.24 * cosd(2.0 * hbp) + 0.32 * cosd(3.0 * hbp + 6.0) - 0.20 * cosd(4.0 * hbp - 63.0);
    let dtheta = 30.0 * (-((hbp - 275.0) / 25.0).powi(2)).exp();
    let rc = 2.0 * (pow7(cbp) / (pow7(cbp) + pow7(25.0))).sqrt();
    let sl = 1.0 + 0.015 * (lbp - 50.0).powi(2) / (20.0 + (lbp - 50.0).powi(2)).sqrt();
    let sc = 1.0 + 0.045 * cbp;
    let sh = 1.0 + 0.015 * cbp * t;
    let rt = -(2.0 * dtheta).to_radians().sin() * rc;
    let (x, y, z) = (dlp / sl, dcp / sc, dhp_big / sh);
    (x * x + y * y + z * z + rt * y * z).max(0.0).sqrt()
}

/// 画素ごとの ΔE00
pub fn de_map(a: &[[u8; 3]], b: &[[u8; 3]]) -> Vec<f64> {
    let mut cache = std::collections::HashMap::new();
    let mut lab_of = |c: [u8; 3]| *cache.entry(c).or_insert_with(|| lab(c));
    a.iter().zip(b).map(|(&x, &y)| if x == y { 0.0 } else { ciede2000(lab_of(x), lab_of(y)) }).collect()
}

/// 輝度 (0〜1)。SSIM 用 (ITU-R BT.601 の係数、sRGB 値のまま)
fn luma(img: &[[u8; 3]]) -> Vec<f64> {
    img.iter().map(|c| (0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64) / 255.0).collect()
}

/// 11 タップ、σ = 1.5 のガウス窓で、縦横に分けてぼかす (端は端の値を延ばす)
fn blur(v: &[f64], w: usize, h: usize) -> Vec<f64> {
    let k: Vec<f64> = (-5..=5).map(|i: i32| (-(i * i) as f64 / (2.0 * 1.5 * 1.5)).exp()).collect();
    let s: f64 = k.iter().sum();
    let k: Vec<f64> = k.iter().map(|x| x / s).collect();
    let clamp = |i: isize, n: usize| i.clamp(0, n as isize - 1) as usize;
    let mut tmp = vec![0.0; v.len()];
    for y in 0..h {
        for x in 0..w {
            tmp[y * w + x] = (0..11).map(|t| k[t] * v[y * w + clamp(x as isize + t as isize - 5, w)]).sum();
        }
    }
    let mut out = vec![0.0; v.len()];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = (0..11).map(|t| k[t] * tmp[clamp(y as isize + t as isize - 5, h) * w + x]).sum();
        }
    }
    out
}

/// 輝度の平均 SSIM (Wang ら 2004、K1 = 0.01, K2 = 0.03, 値域 1)
pub fn ssim(a: &[[u8; 3]], b: &[[u8; 3]], w: usize, h: usize) -> f64 {
    let (ya, yb) = (luma(a), luma(b));
    let prod = |p: &[f64], q: &[f64]| p.iter().zip(q).map(|(x, y)| x * y).collect::<Vec<_>>();
    let (ma, mb) = (blur(&ya, w, h), blur(&yb, w, h));
    let (saa, sbb, sab) = (blur(&prod(&ya, &ya), w, h), blur(&prod(&yb, &yb), w, h), blur(&prod(&ya, &yb), w, h));
    let (c1, c2) = (0.01f64.powi(2), 0.03f64.powi(2));
    let total: f64 = (0..ya.len())
        .map(|i| {
            let (mx, my) = (ma[i], mb[i]);
            let (vx, vy, cxy) = (saa[i] - mx * mx, sbb[i] - my * my, sab[i] - mx * my);
            ((2.0 * mx * my + c1) * (2.0 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
        })
        .sum();
    total / ya.len() as f64
}

/// 各画素に、いちばん近いパレット色の番号を付ける (RGB の二乗距離)
pub fn labels(img: &[[u8; 3]], palette: &[[u8; 3]]) -> Vec<u8> {
    let d2 = |p: [u8; 3], q: [u8; 3]| (0..3).map(|c| (p[c] as i32 - q[c] as i32).pow(2)).sum::<i32>();
    img.iter().map(|&c| (0..palette.len()).min_by_key(|&i| d2(c, palette[i])).unwrap_or(0) as u8).collect()
}

/// ラベルの境界: 右か下の画素とラベルが違う画素
fn edges(lab: &[u8], w: usize, h: usize) -> Vec<bool> {
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            (x + 1 < w && lab[i] != lab[i + 1]) || (y + 1 < h && lab[i] != lab[i + w])
        })
        .collect()
}

/// 境界を r 画素ふくらませる (正方形の近傍、チェビシェフ距離 r 以内)
fn dilate(e: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    let mut row = vec![false; e.len()];
    for y in 0..h {
        for x in 0..w {
            row[y * w + x] = (x.saturating_sub(r)..=(x + r).min(w - 1)).any(|t| e[y * w + t]);
        }
    }
    let mut out = vec![false; e.len()];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = (y.saturating_sub(r)..=(y + r).min(h - 1)).any(|t| row[t * w + x]);
        }
    }
    out
}

/// 1 次元の二乗距離変換 (Felzenszwalb & Huttenlocher 2012)。f は各点の初期値 (境界 0、それ以外は大きな値)。
/// 結果を out に書く。v, z は作業用 (長さ n, n + 1 以上)
fn edt_1d(f: &[f64], out: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    let mut k = 0;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    let parab = |p: usize| f[p] + (p * p) as f64;
    for q in 1..n {
        // q の放物線と、いま一番下にある放物線 v[k] の交点。z[0] = −∞ なので k は 0 より下がらない
        let mut s = (parab(q) - parab(v[k])) / (2.0 * (q - v[k]) as f64);
        while s <= z[k] {
            k -= 1;
            s = (parab(q) - parab(v[k])) / (2.0 * (q - v[k]) as f64);
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    k = 0;
    for (q, o) in out.iter_mut().enumerate().take(n) {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let d = q as f64 - v[k] as f64;
        *o = d * d + f[v[k]];
    }
}

/// 境界画素からのユークリッド距離 (画素単位)。境界が無ければ None
pub fn distance_to(e: &[bool], w: usize, h: usize) -> Option<Vec<f64>> {
    if !e.iter().any(|&v| v) {
        return None;
    }
    let big = ((w * w + h * h) as f64) * 4.0;
    let mut g: Vec<f64> = e.iter().map(|&v| if v { 0.0 } else { f64::INFINITY }).collect();
    // 縦は、上からと下からの 2 回、隣の距離に 1 を足していけば求まる。行ごとに進めるので、列ごとに計算するより速い
    let nearer = |to: &mut [f64], from: &[f64]| to.iter_mut().zip(from).for_each(|(t, f)| *t = if f + 1.0 < *t { f + 1.0 } else { *t });
    for y in 1..h {
        let (up, row) = g.split_at_mut(y * w);
        nearer(&mut row[..w], &up[(y - 1) * w..]);
    }
    for y in (1..h).rev() {
        let (row, down) = g.split_at_mut(y * w);
        nearer(&mut row[(y - 1) * w..], &down[..w]);
    }
    // 境界の無い列は、どの距離の 2 乗よりも大きい値にする
    g.iter_mut().for_each(|d| *d = if *d < big { *d * *d } else { big });
    let (mut a, mut v, mut z) = (vec![0.0; w], vec![0usize; w], vec![0.0; w + 1]);
    for y in 0..h {
        a.copy_from_slice(&g[y * w..(y + 1) * w]);
        edt_1d(&a, &mut g[y * w..(y + 1) * w], &mut v, &mut z);
    }
    for d in &mut g {
        *d = d.sqrt();
    }
    Some(g)
}

/// 輪郭のずれ (平均, 最大) [画素]。両方向 (出力 → 正解、正解 → 出力) の境界画素をまとめて測る。
/// どちらにも境界が無ければ (0, 0)、片方にだけあれば (∞, ∞)
pub fn edge_distance(truth: &[u8], out: &[u8], w: usize, h: usize) -> (f64, f64) {
    let (et, eo) = (edges(truth, w, h), edges(out, w, h));
    match (distance_to(&et, w, h), distance_to(&eo, w, h)) {
        (None, None) => (0.0, 0.0),
        (Some(dt), Some(d_o)) => {
            let ds: Vec<f64> = eo
                .iter()
                .zip(&dt)
                .filter(|(e, _)| **e)
                .map(|(_, d)| *d)
                .chain(et.iter().zip(&d_o).filter(|(e, _)| **e).map(|(_, d)| *d))
                .collect();
            (ds.iter().sum::<f64>() / ds.len() as f64, ds.iter().copied().fold(0.0, f64::max))
        }
        _ => (f64::INFINITY, f64::INFINITY),
    }
}

/// 境界の一致 (適合率, 再現率, F 値)。truth が正解、out が出力。どちらにも境界が無ければ 1
pub fn edge_match(truth: &[u8], out: &[u8], w: usize, h: usize, r: usize) -> (f64, f64, f64) {
    let (et, eo) = (edges(truth, w, h), edges(out, w, h));
    let (dt, d_o) = (dilate(&et, w, h, r), dilate(&eo, w, h, r));
    let frac = |src: &[bool], near: &[bool]| {
        let n = src.iter().filter(|&&v| v).count();
        if n == 0 { 1.0 } else { src.iter().zip(near).filter(|(s, n)| **s && **n).count() as f64 / n as f64 }
    };
    let (p, rc) = (frac(&eo, &dt), frac(&et, &d_o));
    let f = if p + rc == 0.0 { 0.0 } else { 2.0 * p * rc / (p + rc) };
    (p, rc, f)
}

/// 2 枚を比べる。truth が正解 (元画像か、元の SVG を描画したもの)、out が出力 SVG を描画したもの。
/// palette は正解から作った代表色 (色ラベルに使う)。
/// scale は元の画像からの拡大率: 輪郭の F 値の許容は元の 1 画素 (= scale 画素)、輪郭のずれは元の画素単位で返す
pub fn compare(truth: &[[u8; 3]], out: &[[u8; 3]], w: usize, h: usize, palette: &[[u8; 3]], scale: usize) -> Metrics {
    assert_eq!(truth.len(), w * h);
    assert_eq!(out.len(), w * h);
    let n = (w * h) as f64;
    let mse = truth.iter().zip(out).map(|(x, y)| (0..3).map(|c| (x[c] as f64 - y[c] as f64).powi(2)).sum::<f64>()).sum::<f64>() / (n * 3.0);
    let psnr = if mse == 0.0 { f64::INFINITY } else { 10.0 * (255.0 * 255.0 / mse).log10() };
    let de = de_map(truth, out);
    let vis: Vec<f64> = de.iter().copied().filter(|&d| d > DE_JND).collect();
    let (lt, lo) = (labels(truth, palette), labels(out, palette));
    let (edge_p, edge_r, edge_f) = edge_match(&lt, &lo, w, h, scale);
    let (edge_dist, edge_max) = edge_distance(&lt, &lo, w, h);
    let mut hist = vec![0i64; palette.len().max(1)];
    for (&a, &b) in lt.iter().zip(&lo) {
        hist[a as usize] += 1;
        hist[b as usize] -= 1;
    }
    Metrics {
        psnr,
        ssim: ssim(truth, out, w, h),
        de_mean: de.iter().sum::<f64>() / n,
        de_vis: if vis.is_empty() { 0.0 } else { vis.iter().sum::<f64>() / vis.len() as f64 },
        repro: de.iter().filter(|&&d| d <= DE_JND).count() as f64 / n,
        bad: de.iter().filter(|&&d| d > DE_BAD).count() as f64 / n,
        edge_p,
        edge_r,
        edge_f,
        edge_dist: edge_dist / scale as f64,
        edge_max: edge_max / scale as f64,
        label_agree: lt.iter().zip(&lo).filter(|(a, b)| a == b).count() as f64 / n,
        area_err: hist.iter().map(|v| v.unsigned_abs()).sum::<u64>() as f64 / (2.0 * n),
    }
}

/// 正解の側で前もって計算しておけるもの。同じ正解と何度も比べる (目標モードの簡約) ときに使う
pub struct TruthPre {
    lab: Vec<[f64; 3]>,
    lt: Vec<u8>,
    et: Vec<bool>,
    /// et の立っている画素の数
    n_et: usize,
    dt: Option<Vec<f64>>,
    /// 作るたびに違う番号 (compare_goal が覚えた色の組を、別の正解・代表色と取り違えないため)
    id: u64,
    palette: Vec<[u8; 3]>,
}

/// TruthPre に振る番号
static TRUTH_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 色の組を覚える数の上限 (超えたら捨てる)
const PAIRS_MAX: usize = 1 << 18;

/// (正解の色, 出力の色) → (ΔE00, 出力の色のラベル)
type Pairs = std::collections::HashMap<u64, (f64, u8), PairHash>;

thread_local! {
    /// (TruthPre の番号, 覚えた色の組)。同じ正解と何度も比べるので、呼び出しをまたいで覚える
    static PAIRS: std::cell::RefCell<(u64, Pairs)> = Default::default();
}

impl TruthPre {
    pub fn new(truth: &[[u8; 3]], w: usize, h: usize, palette: &[[u8; 3]]) -> Self {
        let mut cache = std::collections::HashMap::new();
        let lab = truth.iter().map(|&c| *cache.entry(c).or_insert_with(|| lab(c))).collect();
        let lt = labels(truth, palette);
        let et = edges(&lt, w, h);
        let dt = distance_to(&et, w, h);
        let n_et = et.iter().filter(|&&e| e).count();
        let id = TRUTH_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        TruthPre { lab, lt, et, n_et, dt, id, palette: palette.to_vec() }
    }
}

/// 色の組 (48 bit) の鍵を混ぜるだけのハッシュ (既定の SipHash は、ここでは ΔE00 を直接求めるのと変わらないほど重い)
#[derive(Default, Clone, Copy)]
struct PairHash;

impl std::hash::BuildHasher for PairHash {
    type Hasher = PairHasher;
    fn build_hasher(&self) -> PairHasher {
        PairHasher(0)
    }
}

struct PairHasher(u64);

impl std::hash::Hasher for PairHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (v ^ v >> 29).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

/// compare のうち、目標に使う 4 つ (再現度・はっきり違う・輪郭のずれの平均と最大、拡大なし) だけを測る。
/// 値は compare と同じ。ほかの欄は 0
pub fn compare_goal(pre: &TruthPre, truth: &[[u8; 3]], out: &[[u8; 3]], w: usize, h: usize, palette: &[[u8; 3]]) -> Metrics {
    assert_eq!(out.len(), w * h);
    let n = (w * h) as f64;
    // ΔE00 と出力の色のラベルは (正解の色, 出力の色) の組ごとに覚える (同じ組は何度も出てくる)。
    // 正解と同じ色の画素は ΔE00 が 0 で、ラベルも正解のまま。ラベルが正解と違う画素だけを changed に集める
    let d2 = |p: [u8; 3], q: [u8; 3]| (0..3).map(|c| (p[c] as i32 - q[c] as i32).pow(2)).sum::<i32>();
    let key = |c: [u8; 3]| (c[0] as u64) << 16 | (c[1] as u64) << 8 | c[2] as u64;
    let (mut same, mut repro, mut bad) = (0usize, 0usize, 0usize);
    let mut changed: Vec<(usize, u8)> = Vec::new();
    PAIRS.with_borrow_mut(|(id, cache)| {
        // 覚えたラベルは代表色で決まるので、作ったときと違う代表色で呼ばれたら覚えない (次の呼び出しでも捨てる)
        let usable = palette == pre.palette.as_slice();
        if *id != pre.id || !usable || cache.len() >= PAIRS_MAX {
            *id = if usable { pre.id } else { u64::MAX };
            cache.clear();
        }
        let mut pixel = |i: usize| {
            let (x, y) = (truth[i], out[i]);
            if x == y {
                same += 1;
                return;
            }
            let (d, l) = *cache.entry(key(x) << 24 | key(y)).or_insert_with(|| {
                (ciede2000(pre.lab[i], lab(y)), (0..palette.len()).min_by_key(|&k| d2(y, palette[k])).unwrap_or(0) as u8)
            });
            repro += (d <= DE_JND) as usize;
            bad += (d > DE_BAD) as usize;
            if l != pre.lt[i] {
                changed.push((i, l));
            }
        };
        // 8 画素 (24 バイト) ずつ比べて、全部同じなら飛ばす
        let (tb, ob) = (truth.as_flattened(), out.as_flattened());
        let word = |b: &[u8], k: usize| u64::from_le_bytes(b[k..k + 8].try_into().unwrap());
        let (blocks, mut skipped) = (w * h / 8, 0);
        for b in 0..blocks {
            let k = b * 24;
            if word(tb, k) == word(ob, k) && word(tb, k + 8) == word(ob, k + 8) && word(tb, k + 16) == word(ob, k + 16) {
                skipped += 8;
            } else {
                (b * 8..b * 8 + 8).for_each(&mut pixel);
            }
        }
        (blocks * 8..w * h).for_each(pixel);
        same += skipped;
    });
    let repro = repro + same;
    // 出力のラベルと境界は、正解のものを写して、ラベルが変わった画素の近くだけ直す
    // (境界は右と下の画素と比べるので、変わった画素とその左・上が変わりうる)
    let mut lo = pre.lt.clone();
    for &(i, l) in &changed {
        lo[i] = l;
    }
    let touched = merge_sorted([
        changed.iter().filter_map(|&(i, _)| i.checked_sub(w)).collect(),
        changed.iter().filter(|&&(i, _)| i % w > 0).map(|&(i, _)| i - 1).collect(),
        changed.iter().map(|&(i, _)| i).collect(),
    ]);
    let mut eo = pre.et.clone();
    let mut n_eo = pre.n_et;
    for &j in &touched {
        let (x, y) = (j % w, j / w);
        let e = (x + 1 < w && lo[j] != lo[j + 1]) || (y + 1 < h && lo[j] != lo[j + w]);
        n_eo = n_eo + e as usize - pre.et[j] as usize;
        eo[j] = e;
    }
    let (edge_dist, edge_max) = match (&pre.dt, n_eo > 0) {
        (None, false) => (0.0, 0.0),
        (Some(dt), true) => {
            // 両方の境界に立つ画素の距離は 0 で、和も最大も変えない。0 でないのは境界が変わった画素 (touched の中) だけなので、
            // 出力の境界から正解の境界まで → 正解の境界から出力の境界まで、の順に、画素の順で足す (全画素を足すのと同じ値)。
            // 正解の境界画素から出力の境界までの距離は、近くを探して見つかればそれ (探す範囲を 3, 6, 12, 24 と広げる)、
            // 無ければ距離変換で求める (同じ値)。遠い画素はふつう数個で、全面の距離変換よりずっと安い
            let (mut sum, mut max) = (0.0f64, 0.0f64);
            for &j in &touched {
                if eo[j] && !pre.et[j] {
                    sum += dt[j];
                    max = max.max(dt[j]);
                }
            }
            let mut d_o: Option<Vec<f64>> = None;
            for &i in &touched {
                if pre.et[i] && !eo[i] {
                    let near = [3, 6, 12, 24].into_iter().find_map(|r| nearest_within(&eo, w, h, i, r));
                    let d = match near {
                        Some(d) => d,
                        None => d_o.get_or_insert_with(|| distance_to(&eo, w, h).unwrap())[i],
                    };
                    sum += d;
                    max = max.max(d);
                }
            }
            (sum / (n_eo + pre.n_et) as f64, max)
        }
        _ => (f64::INFINITY, f64::INFINITY),
    };
    Metrics { repro: repro as f64 / n, bad: bad as f64 / n, edge_dist, edge_max, ..Metrics::default() }
}

/// 昇順の列を 3 つ合わせて、重なりを除いた昇順の列にする
fn merge_sorted(lists: [Vec<usize>; 3]) -> Vec<usize> {
    let mut out = Vec::with_capacity(lists.iter().map(Vec::len).sum());
    let mut at = [0usize; 3];
    loop {
        let next = (0..3).filter_map(|k| lists[k].get(at[k]).copied()).min();
        let Some(v) = next else { break };
        for k in 0..3 {
            if lists[k].get(at[k]) == Some(&v) {
                at[k] += 1;
            }
        }
        out.push(v);
    }
    out
}

/// 画素 i から、e の立っている画素までのユークリッド距離。チェビシェフ距離 r 以内に無ければ None。
/// 見つかった最短の距離 d が r 以下なら、それより外の画素は d より遠いので、distance_to と同じ値になる
fn nearest_within(e: &[bool], w: usize, h: usize, i: usize, r: usize) -> Option<f64> {
    let (x, y) = ((i % w) as isize, (i / w) as isize);
    let mut best = usize::MAX;
    for dy in -(r as isize)..=r as isize {
        let yy = y + dy;
        if yy < 0 || yy >= h as isize {
            continue;
        }
        for dx in -(r as isize)..=r as isize {
            let xx = x + dx;
            if xx >= 0 && xx < w as isize && e[yy as usize * w + xx as usize] {
                best = best.min((dx * dx + dy * dy) as usize);
            }
        }
    }
    (best <= r * r).then(|| (best as f64).sqrt())
}

/// 誤差の分布図: 正解を薄い灰色で描き、ΔE00 が大きいほど赤くする (2 以下は灰色のまま、20 以上で真っ赤)
pub fn heatmap(truth: &[[u8; 3]], de: &[f64]) -> Vec<[u8; 3]> {
    truth
        .iter()
        .zip(de)
        .map(|(c, &d)| {
            let g = 200.0 + 55.0 * (0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64) / 255.0;
            let t = ((d - DE_JND) / (20.0 - DE_JND)).clamp(0.0, 1.0);
            [g + (220.0 - g) * t, g * (1.0 - t) + 20.0 * t, g * (1.0 - t) + 20.0 * t].map(|v| v.round() as u8)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_goal_matches_compare() {
        let (w, h) = (23, 17);
        let mut st = 7u64;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 33) as u32
        };
        let pal = [[255, 255, 255], [20, 40, 200], [200, 30, 30], [10, 10, 10]];
        let truth: Vec<[u8; 3]> = (0..w * h).map(|i| pal[((i % w) / 6 + (i / w) / 5) % 4]).collect();
        let pre = TruthPre::new(&truth, w, h, &pal);
        for k in 0..20 {
            let out: Vec<[u8; 3]> = truth
                .iter()
                .map(|&c| if rnd() % 7 < k % 4 { [(rnd() % 256) as u8, (rnd() % 256) as u8, (rnd() % 256) as u8] } else { c })
                .collect();
            let a = compare(&truth, &out, w, h, &pal, 1);
            let b = compare_goal(&pre, &truth, &out, w, h, &pal);
            assert_eq!((a.repro, a.bad, a.edge_dist, a.edge_max), (b.repro, b.bad, b.edge_dist, b.edge_max), "k {k}");
        }
        // 正解にも代表色でない色 (にじみ) が混ざる場合
        let noisy: Vec<[u8; 3]> =
            truth.iter().map(|&c| if rnd() % 5 == 0 { c.map(|v| v.wrapping_add((rnd() % 90) as u8)) } else { c }).collect();
        let pre_n = TruthPre::new(&noisy, w, h, &pal);
        for k in 0..20 {
            let out: Vec<[u8; 3]> = noisy.iter().map(|&c| if rnd() % 9 < k % 5 { pal[(rnd() % 4) as usize] } else { c }).collect();
            let a = compare(&noisy, &out, w, h, &pal, 1);
            let b = compare_goal(&pre_n, &noisy, &out, w, h, &pal);
            assert_eq!((a.repro, a.bad, a.edge_dist, a.edge_max), (b.repro, b.bad, b.edge_dist, b.edge_max), "noisy k {k}");
        }
        // 出力の境界が正解の境界から遠い (近くを探して見つからず、距離変換に戻る) 場合
        let shifted: Vec<[u8; 3]> = (0..w * h).map(|i| pal[if i % w + 2 >= w { 1 } else { 0 }]).collect();
        let a = compare(&truth, &shifted, w, h, &pal, 1);
        let b = compare_goal(&pre, &truth, &shifted, w, h, &pal);
        assert_eq!((a.repro, a.bad, a.edge_dist, a.edge_max), (b.repro, b.bad, b.edge_dist, b.edge_max));
        assert!(a.edge_max > 3.0, "{a:?}");
        // 出力の境界が小さな塊だけ: 広げて探して見つかる画素と、それでも無くて距離変換に戻る画素が混ざる
        let (w2, h2) = (90, 40);
        let truth2: Vec<[u8; 3]> = (0..w2 * h2).map(|i| pal[((i % w2) / 6 + (i / w2) / 5) % 4]).collect();
        let pre2 = TruthPre::new(&truth2, w2, h2, &pal);
        for (bx, by) in [(3, 3), (40, 20), (85, 36)] {
            let blob: Vec<[u8; 3]> = (0..w2 * h2).map(|i| pal[((i % w2).abs_diff(bx) < 3 && (i / w2).abs_diff(by) < 3) as usize]).collect();
            let a = compare(&truth2, &blob, w2, h2, &pal, 1);
            let b = compare_goal(&pre2, &truth2, &blob, w2, h2, &pal);
            assert_eq!((a.repro, a.bad, a.edge_dist, a.edge_max), (b.repro, b.bad, b.edge_dist, b.edge_max), "blob {bx},{by}");
            assert!(a.edge_max > 24.0, "{a:?}");
        }
        let blank = vec![[255, 255, 255]; w * h];
        let pre = TruthPre::new(&blank, w, h, &pal);
        let a = compare(&truth, &blank, w, h, &pal, 1);
        let b = compare_goal(&TruthPre::new(&truth, w, h, &pal), &truth, &blank, w, h, &pal);
        assert_eq!((a.repro, a.bad, a.edge_dist, a.edge_max), (b.repro, b.bad, b.edge_dist, b.edge_max));
        for out in [&blank, &truth] {
            let a = compare(&blank, out, w, h, &pal, 1);
            let b = compare_goal(&pre, &blank, out, w, h, &pal);
            assert_eq!((a.repro, a.bad, a.edge_dist, a.edge_max), (b.repro, b.bad, b.edge_dist, b.edge_max));
        }
    }

    /// Sharma, Wu, Dalal (2005) の検証用データから抜き出した組 (Lab, Lab, ΔE00)
    #[test]
    fn ciede2000_matches_published_values() {
        let cases = [
            ([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485], 2.0425),
            ([50.0, 0.0, 0.0], [50.0, -1.0, 2.0], 2.3669),
            ([50.0, 2.49, -0.001], [50.0, -2.49, 0.0009], 7.1792),
            ([50.0, 2.5, 0.0], [73.0, 25.0, -18.0], 27.1492),
            ([60.2574, -34.0099, 36.2677], [60.4626, -34.1751, 39.4387], 1.2644),
        ];
        for (p, q, want) in cases {
            let got = ciede2000(p, q);
            assert!((got - want).abs() < 1e-4, "{p:?} {q:?}: {got} (正解 {want})");
            // 対称
            assert!((ciede2000(q, p) - got).abs() < 1e-9);
        }
        assert_eq!(ciede2000([40.0, 10.0, -5.0], [40.0, 10.0, -5.0]), 0.0);
    }

    #[test]
    fn lab_of_white_and_black() {
        let w = lab([255, 255, 255]);
        assert!((w[0] - 100.0).abs() < 1e-3 && w[1].abs() < 1e-2 && w[2].abs() < 1e-2, "{w:?}");
        assert!(lab([0, 0, 0]).iter().all(|v| v.abs() < 1e-9));
        // sRGB の赤の L*a*b* はおよそ (53.2, 80.1, 67.2)
        let r = lab([255, 0, 0]);
        assert!((r[0] - 53.24).abs() < 0.05 && (r[1] - 80.09).abs() < 0.1 && (r[2] - 67.20).abs() < 0.1, "{r:?}");
    }

    /// 縦縞の画像 (幅 w、x0 より右を色 c にする)
    fn stripe(w: usize, h: usize, x0: usize, c: [u8; 3]) -> Vec<[u8; 3]> {
        (0..w * h).map(|i| if i % w >= x0 { c } else { [255, 255, 255] }).collect()
    }

    #[test]
    fn identical_images_score_perfectly() {
        let a = stripe(32, 24, 10, [30, 90, 200]);
        let m = compare(&a, &a, 32, 24, &[[255, 255, 255], [30, 90, 200]], 1);
        assert_eq!(m.psnr, f64::INFINITY);
        assert!((m.ssim - 1.0).abs() < 1e-12);
        assert_eq!((m.de_mean, m.de_vis, m.repro, m.bad), (0.0, 0.0, 1.0, 0.0));
        assert_eq!((m.edge_p, m.edge_r, m.edge_f, m.label_agree, m.area_err), (1.0, 1.0, 1.0, 1.0, 0.0));
        assert_eq!((m.edge_dist, m.edge_max), (0.0, 0.0));
    }

    #[test]
    fn shifted_edge_is_tolerated_within_r() {
        let pal = [[255, 255, 255], [30, 90, 200]];
        let a = stripe(32, 24, 10, pal[1]);
        let b1 = stripe(32, 24, 11, pal[1]);
        let b3 = stripe(32, 24, 13, pal[1]);
        // 1 画素ずれ: 許容 1 なら輪郭は一致、ずれた 1 列ぶんだけラベルが違う
        let m1 = compare(&a, &b1, 32, 24, &pal, 1);
        assert_eq!(m1.edge_f, 1.0);
        assert_eq!((m1.edge_dist, m1.edge_max), (1.0, 1.0));
        assert!((m1.label_agree - 31.0 / 32.0).abs() < 1e-12);
        assert!((m1.area_err - 1.0 / 32.0).abs() < 1e-12);
        // 3 画素ずれ: 許容 1 では輪郭が合わない
        let m3 = compare(&a, &b3, 32, 24, &pal, 1);
        assert_eq!(m3.edge_f, 0.0);
        assert_eq!((m3.edge_dist, m3.edge_max), (3.0, 3.0));
        assert!(m3.ssim < m1.ssim && m1.ssim < 1.0);
        assert!(m3.repro < m1.repro);
        assert!(m3.bad > 0.0);
        // 白と青は大きく違うので、差の見える画素の平均は大きい
        assert!(m3.de_vis > 10.0, "{}", m3.de_vis);
    }

    /// 距離変換を、全点を調べる素朴な計算と比べる
    #[test]
    fn distance_transform_matches_brute_force() {
        let (w, h) = (23, 17);
        let mut rng = crate::quantize::Rng(5);
        let e: Vec<bool> = (0..w * h).map(|_| rng.f64() < 0.03).collect();
        let d = distance_to(&e, w, h).unwrap();
        for (i, &di) in d.iter().enumerate() {
            let (x, y) = ((i % w) as f64, (i / w) as f64);
            let brute = (0..w * h)
                .filter(|&j| e[j])
                .map(|j| ((x - (j % w) as f64).powi(2) + (y - (j / w) as f64).powi(2)).sqrt())
                .fold(f64::INFINITY, f64::min);
            assert!((di - brute).abs() < 1e-9, "画素 {i}: {di} vs {brute}");
        }
        assert!(distance_to(&[false; 6], 3, 2).is_none());
    }

    /// 拡大して比べると、輪郭のずれは元の画素単位で返る
    #[test]
    fn edge_distance_is_in_source_pixels() {
        let pal = [[255, 255, 255], [30, 90, 200]];
        let (a, b) = (stripe(64, 16, 40, pal[1]), stripe(64, 16, 42, pal[1]));
        let m = compare(&a, &b, 64, 16, &pal, 4);
        assert_eq!((m.edge_dist, m.edge_max), (0.5, 0.5));
        // 許容は元の 1 画素 = 4 画素なので、2 画素のずれは輪郭として一致
        assert_eq!(m.edge_f, 1.0);
    }

    #[test]
    fn ssim_is_symmetric_and_drops_with_noise() {
        let a = stripe(24, 24, 8, [200, 40, 40]);
        let mut rng = crate::quantize::Rng(1);
        let noisy: Vec<[u8; 3]> = a.iter().map(|c| c.map(|v| (v as f64 + (rng.f64() - 0.5) * 60.0).clamp(0.0, 255.0) as u8)).collect();
        let s = ssim(&a, &noisy, 24, 24);
        assert!(s < 0.95 && s > 0.0, "{s}");
        assert!((ssim(&noisy, &a, 24, 24) - s).abs() < 1e-12);
    }

    #[test]
    fn goal_checks_each_limit() {
        let pal = [[255, 255, 255], [30, 90, 200]];
        let a = stripe(32, 24, 10, pal[1]);
        let g = Goal::default();
        assert!(g.passes(&compare(&a, &a, 32, 24, &pal, 1)));
        // 3 画素ずれ: 再現度・はっきり違う・輪郭のずれ (平均と最大) のすべてに引っかかる
        let m3 = compare(&a, &stripe(32, 24, 13, pal[1]), 32, 24, &pal, 1);
        assert_eq!(g.violations(&m3).len(), 4, "{:?}", g.violations(&m3));
        // 上限を緩めれば合格する
        let loose = Goal { min_repro: 0.5, max_bad: 0.5, max_dist: 5.0, max_edge: 5.0 };
        assert!(loose.passes(&m3));
        // はみ出しは、満たせば 0、ずれが大きいほど大きい
        assert_eq!(g.excess(&compare(&a, &a, 32, 24, &pal, 1)), 0.0);
        assert_eq!(loose.excess(&m3), 0.0);
        let m1 = compare(&a, &stripe(32, 24, 11, pal[1]), 32, 24, &pal, 1);
        assert!(g.excess(&m3) > g.excess(&m1) && g.excess(&m1) > 0.0, "{} {}", g.excess(&m3), g.excess(&m1));
        // 条件ごとに独立に効く
        for (i, tight) in [
            Goal { min_repro: 0.95, ..loose },
            Goal { max_bad: 0.01, ..loose },
            Goal { max_dist: 2.0, ..loose },
            Goal { max_edge: 2.0, ..loose },
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(tight.violations(&m3).len(), 1, "条件 {i}");
        }
    }

    #[test]
    fn heatmap_marks_only_large_errors() {
        let truth = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
        let hm = heatmap(&truth, &[0.0, 2.0, 50.0]);
        assert_eq!(hm[0], hm[1]);
        assert_eq!(hm[2], [220, 20, 20]);
    }
}
