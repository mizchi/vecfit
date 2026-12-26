//! 学習済みの画像認識モデルで、写真とみた所のうち、描いた絵を図形に直す (--model を付けたときだけ使う)。
//!
//! 色や濃淡の量では、陰影のあるイラストと写真を見分けられない (README)。何が描かれているかを見るために、
//! モデル (vit.rs) の区画ごとの特徴から写真らしさを出し、低い所を直す。図形・文字・無地とみた所は変えない

use super::segment::{Class, Segmented};
use super::text::components;
use super::veil::{LIKELY_LEAST, Veil};
use super::vit::Vit;
use std::cell::OnceCell;
use std::path::Path;

/// 読み込める重み: facebook/dinov2-small (特徴 384・attention 6 本・12 層・区画 14px・学習時は 37×37 区画)
const DIM: usize = 384;
const HEADS: usize = 6;
const DEPTH: usize = 12;
const PATCH: usize = 14;
const SIDE: usize = 37;
/// 学習時に使われた、画素の値 (0〜1) の平均と標準偏差
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
/// 特徴から写真らしさを出す重み。1 つ目が切片、残りが特徴ごとの係数
const HEAD: &str = include_str!("photo.head");

/// 写真らしさがこれより低ければ図形とする
const DRAWN: f64 = 0.2;
/// 塊の一部だけが低いときに直す広さの下限 (画像に対する割合)。写真の平らな所や文字の周りの、小さなむらを拾わない
const PART_MIN: f64 = 0.005;
/// 文字がこの割合を超える区画は、下が写真でも低く出るので、周りの区画の値で置き換える
const TEXT_MAX: f64 = 0.02;
/// 置き換えるときに見る範囲 [区画] (正規分布の標準偏差) と、文字のある区画の重み
const BLUR: f64 = 2.0;
const TEXT_WEIGHT: f64 = 1e-3;

/// 面にかかっているとみなす、区画の中の面の割合の下限と、面のすぐ外側とみなす幅 [区画]
const TOUCH: f64 = 0.05;
const RING: usize = 3;
/// 色で決めた点数に足し引きする、面をはがした絵での内外の特徴の差・内側の特徴のばらつき・もとの絵での内外の写真らしさの差の重みと、面とみなす下限
const APART: f64 = 0.5;
const SPREAD: f64 = 0.3;
const RISE: f64 = 12.0;
const OVERLAID_LEAST: f64 = 4.5;

pub struct Model {
    pub vit: Vit,
    pub head: Vec<f32>,
}

/// 区画ごとの写真らしさ (0〜1)
pub struct Grid {
    pub p: Vec<f64>,
    pub w: usize,
    pub h: usize,
}

pub fn head() -> Vec<f32> {
    HEAD.split_whitespace().map(|v| v.parse().expect("photo.head の数値")).collect()
}

impl Model {
    pub fn load(path: &Path) -> Self {
        let read = || -> Result<Self, String> {
            let file = std::fs::read(path).map_err(|e| e.to_string())?;
            let vit = Vit::read(&file, DIM, HEADS, DEPTH, PATCH, SIDE)?;
            Ok(Model { vit, head: head() })
        };
        read().unwrap_or_else(|e| {
            eprintln!("{}: {e}", path.display());
            std::process::exit(1)
        })
    }

    pub fn view<'a>(&'a self, px: &'a [[u8; 3]], w: usize, h: usize) -> View<'a> {
        View { model: self, px, w, h, first: OnceCell::new() }
    }

    /// 画像を、縦横比を保って 37×37 区画と同じ広さに伸び縮みさせてから、モデルに通す
    fn look(&self, px: &[[u8; 3]], w: usize, h: usize) -> Look {
        let p = self.vit.patch;
        let zoom = SIDE as f64 / ((w * h) as f64).sqrt();
        let [gw, gh] = [w, h].map(|v| ((v as f64 * zoom).round() as usize).max(2));
        let img = image::RgbImage::from_raw(w as u32, h as u32, px.iter().flatten().copied().collect()).unwrap();
        let img = image::imageops::resize(&img, (gw * p) as u32, (gh * p) as u32, image::imageops::FilterType::CatmullRom);
        let input: Vec<f32> = (0..3).flat_map(|c| img.pixels().map(move |v| (v[c] as f32 / 255.0 - MEAN[c]) / STD[c])).collect();
        let prob = |row: &[f32]| {
            let z = self.head[0] as f64 + row.iter().zip(&self.head[1..]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
            1.0 / (1.0 + (-z).exp())
        };
        let feats = self.vit.features(&input, gw, gh);
        Look { grid: Grid { p: feats.chunks_exact(self.vit.dim).map(prob).collect(), w: gw, h: gh }, feats }
    }
}

/// モデルの見た画像。区画ごとの特徴を並べたものと、写真らしさ
pub struct Look {
    pub feats: Vec<f32>,
    pub grid: Grid,
}

/// 1 枚の画像と、それをモデルで見たもの。見るのは、初めて要るときに 1 回だけ
pub struct View<'a> {
    model: &'a Model,
    px: &'a [[u8; 3]],
    w: usize,
    h: usize,
    first: OnceCell<Look>,
}

impl View<'_> {
    fn first(&self) -> &Look {
        self.first.get_or_init(|| self.model.look(self.px, self.w, self.h))
    }

    /// 写真とみた所のうち、写真らしさの低い所を図形に直す
    pub fn fix(&self, s: &mut Segmented) {
        if (0..self.w * self.h).any(|i| is_photo(s, i)) {
            redraw(s, self.w, self.h, &self.first().grid);
        }
    }

    /// 見つけた面が、写真に写った物ではなく、写真に重ねたものか。score は、色で決めた点数 (Veil::score)
    pub fn overlaid(&self, v: &Veil, score: f64) -> bool {
        let first = self.first();
        let under = || self.model.look(&v.peeled(self.px), self.w, self.h);
        overlaid(score, &sides(&v.face, self.w, self.h, &first.grid), first, under)
    }
}

/// 色で決めた点数に、モデルの見たものを足して、重ねた面かを決める。first はもとの絵、under は面をはがした絵を見たもの。
/// 重ねた面なら、はがした下の写真は、すぐ外の写真と同じものに見えるか、いろいろな物が写っている。
/// 写真に写った紙や壁は、はがしても一様で、外と違うものに見える。無地の上に置いた写真は、内側だけが写真らしい
pub fn overlaid(score: f64, sides: &[Vec<f64>; 2], first: &Look, under: impl FnOnce() -> Look) -> bool {
    // 面が画像のほとんどを占めていて、比べる外側が無い
    if sides[1].iter().all(|s| *s == 0.0) {
        return score >= LIKELY_LEAST;
    }
    // 輪郭が短くて点数の付かない面は、どのみち残らないので、モデルに通さない
    if score == f64::NEG_INFINITY {
        return false;
    }
    let under = under();
    score - APART * under.apart(sides) + SPREAD * under.spread(&sides[0]) - RISE * first.rise(sides) >= OVERLAID_LEAST
}

impl Look {
    /// 区画の重みの付いた、特徴の平均
    fn mean(&self, weight: &[f64]) -> Vec<f64> {
        let dim = self.feats.len() / self.grid.p.len();
        let n: f64 = weight.iter().sum();
        let mut mean = vec![0.0; dim];
        self.feats.chunks_exact(dim).zip(weight).for_each(|(f, w)| mean.iter_mut().zip(f).for_each(|(m, f)| *m += w * *f as f64 / n));
        mean
    }

    /// 面の内側とすぐ外側の、特徴の平均の差
    fn apart(&self, sides: &[Vec<f64>; 2]) -> f64 {
        let [a, b] = sides.each_ref().map(|s| self.mean(s));
        a.iter().zip(&b).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt()
    }

    /// 区画ごとの特徴の、平均からのずれ (二乗平均の平方根)
    fn spread(&self, weight: &[f64]) -> f64 {
        let mean = self.mean(weight);
        let off = |f: &[f32]| f.iter().zip(&mean).map(|(f, m)| (*f as f64 - m).powi(2)).sum::<f64>();
        let sum: f64 = self.feats.chunks_exact(mean.len()).zip(weight).map(|(f, w)| w * off(f)).sum();
        (sum / weight.iter().sum::<f64>()).sqrt()
    }

    /// 面の内側の写真らしさが、すぐ外側よりどれだけ高いか
    fn rise(&self, sides: &[Vec<f64>; 2]) -> f64 {
        let [a, b] = sides.each_ref().map(|s| s.iter().zip(&self.grid.p).map(|(s, p)| s * p).sum::<f64>() / s.iter().sum::<f64>());
        a - b
    }
}

/// 面の内側とすぐ外側を見るときの、区画ごとの重み。内側は、縁をまたぐ区画ほど軽くする
pub fn sides(face: &[bool], w: usize, h: usize, grid: &Grid) -> [Vec<f64>; 2] {
    let (gw, gh) = (grid.w, grid.h);
    let mut n = vec![[0usize; 2]; gw * gh];
    for (i, on) in face.iter().enumerate() {
        let k = (i / w * gh / h) * gw + i % w * gw / w;
        n[k] = [n[k][0] + 1, n[k][1] + *on as usize];
    }
    let cover: Vec<f64> = n.iter().map(|[all, on]| *on as f64 / *all as f64).collect();
    let on: Vec<usize> = (0..cover.len()).filter(|&k| cover[k] >= TOUCH).collect();
    let near = |k: usize| on.iter().any(|j| (k % gw).abs_diff(j % gw).pow(2) + (k / gw).abs_diff(j / gw).pow(2) <= RING * RING);
    let ring = (0..cover.len()).map(|k| (cover[k] < TOUCH && near(k)) as usize as f64).collect();
    [cover.iter().map(|c| c.powi(4)).collect(), ring]
}

fn is_photo(s: &Segmented, i: usize) -> bool {
    s.class[i] == Class::Photo && s.plain[i].is_none()
}

/// 写真とみた塊のうち、写真らしさの平均が低いものは丸ごと、そうでなければ低い所だけを、図形にする
pub fn redraw(s: &mut Segmented, w: usize, h: usize, grid: &Grid) {
    let q = pixels(&around_text(s, w, h, grid), w, h);
    let n = w * h;
    let mut drawn = vec![false; n];
    for m in components(|i| is_photo(s, i), n, w) {
        if m.iter().map(|&i| q[i]).sum::<f64>() < DRAWN * m.len() as f64 {
            m.into_iter().for_each(|i| drawn[i] = true);
        }
    }
    for m in components(|i| is_photo(s, i) && q[i] < DRAWN, n, w) {
        if m.len() as f64 >= PART_MIN * n as f64 {
            m.into_iter().for_each(|i| drawn[i] = true);
        }
    }
    for i in (0..n).filter(|&i| drawn[i]) {
        s.class[i] = Class::Graphic;
    }
    // 載っている所が図形に変わった行
    for l in s.lines.iter_mut().filter(|l| !l.on_flat) {
        let b = l.bbox;
        let ground = (b[1]..=b[3]).flat_map(|y| (b[0]..=b[2]).map(move |x| y * w + x)).filter(|&i| s.class[i] != Class::Text);
        let (all, now) = ground.fold((0, 0), |(a, b), i| (a + 1, b + drawn[i] as usize));
        l.on_flat = 2 * now > all;
    }
}

/// 文字のある区画の値を、近くの文字の無い区画の値で置き換えたもの
fn around_text(s: &Segmented, w: usize, h: usize, g: &Grid) -> Grid {
    let mut n = vec![[0usize; 2]; g.p.len()];
    for (i, c) in s.class.iter().enumerate() {
        let k = (i / w * g.h / h) * g.w + i % w * g.w / w;
        n[k] = [n[k][0] + 1, n[k][1] + (*c == Class::Text) as usize];
    }
    let texty: Vec<bool> = n.iter().map(|[all, text]| *text as f64 > TEXT_MAX * *all as f64).collect();
    let r = (4.0 * BLUR) as usize;
    let value = |k: usize| {
        if !texty[k] {
            return g.p[k];
        }
        let (x, y) = (k % g.w, k / g.w);
        let (mut sum, mut all) = (0.0, 0.0);
        for v in y.saturating_sub(r)..=(y + r).min(g.h - 1) {
            for u in x.saturating_sub(r)..=(x + r).min(g.w - 1) {
                let j = v * g.w + u;
                let d = (u.abs_diff(x).pow(2) + v.abs_diff(y).pow(2)) as f64;
                let weight = (-d / (2.0 * BLUR * BLUR)).exp() * if texty[j] { TEXT_WEIGHT } else { 1.0 };
                (sum, all) = (sum + weight * g.p[j], all + weight);
            }
        }
        sum / all
    };
    Grid { p: (0..g.p.len()).map(value).collect(), ..*g }
}

/// 区画の値を、画素の値に広げる (双 1 次補間)
fn pixels(g: &Grid, w: usize, h: usize) -> Vec<f64> {
    let taps = |i: usize, n: usize, side: usize| {
        let at = ((i as f64 + 0.5) * side as f64 / n as f64 - 0.5).clamp(0.0, (side - 1) as f64);
        (at as usize, (at as usize + 1).min(side - 1), at.fract())
    };
    let xs: Vec<_> = (0..w).map(|x| taps(x, w, g.w)).collect();
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        let (a, b, fy) = taps(y, h, g.h);
        for &(l, r, fx) in &xs {
            let row = |j: usize| g.p[j * g.w + l] * (1.0 - fx) + g.p[j * g.w + r] * fx;
            out.push(row(a) * (1.0 - fy) + row(b) * fy);
        }
    }
    out
}
