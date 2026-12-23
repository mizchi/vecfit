//! 写真に重ねた、透ける単色の面を探す。
//!
//! 不透明度 α・色 C の面を重ねると、下の写真の色 B は αC + (1 − α)B になる。写真は面の縁の両側で続いているので、
//! 縁に沿って並べた内側の色は、外側の色の 1 次式 (傾き 1 − α、切片 αC) で表せる。
//! 1. 画像を横切る直線の縁を探す (straight)
//! 2. 縁の両側の色に 1 次式を当て、傾きが小さく相関の高いものを、透ける面の縁とする (cuts, fit)
//! 3. その式に合う縁を、改めて全体から探す (sides_of)。1 本では弱い縁も、式が分かっていれば見つかる
//! 4. 式で作れる色 (αC 〜 αC + (1 − α)255) の画素を、縁からつながる所まで集める (grow)
//! 5. 集めた領域の輪郭が、式に合う直線の縁か、画像の外周でできているものだけを残す

use super::flat;

/// 縁とみなす、両側の色の差 (チャンネルの差の最大)。式に合うかを確かめるときは、少し大きめにする
const STEP: f64 = 10.0;
const STEP_SURE: f64 = 12.0;
/// 縁の傾きの範囲と刻み [度]
const TILT: i32 = 14;
const TILT_STEP: f64 = 0.5;
/// 1 枚から取り出す直線の数の上限
const LINES: usize = 40;
/// 縁の途切れの上限 [px]、縁の長さの下限 (画像の短い方に対する割合)、縁の画素が続いている割合の下限
const GAP: usize = 16;
const LENGTH: f64 = 0.25;
const LENGTH_SURE: f64 = 0.12;
const DENSITY: f64 = 0.6;
/// 透ける面の縁とみなす条件: 相関の下限 (線の全体・一部分)、傾き (1 − α) の範囲、外側の色の揺れの下限、残差の上限、C の範囲
const CORR: f64 = 0.7;
const CORR_PART: f64 = 0.85;
const SLOPE: std::ops::RangeInclusive<f64> = 0.02..=0.32;
const VARIED: f64 = 8.0;
const RESIDUAL: f64 = 12.0;
const COLOR: std::ops::RangeInclusive<f64> = -12.0..=285.0;
/// 線の外側を確かめる距離 [px]
const FAR: [usize; 4] = [4, 12, 24, 36];
/// 領域の中の穴と切れ目を埋める距離 [px]
const CLOSE: f64 = 6.0;
/// 領域の輪郭のうち、縁に乗っている割合の下限と、領域の広さの下限 (画像に対する割合)
const ON_CUT: f64 = 0.9;
const AREA: f64 = 0.03;
/// 輪郭のうち、式が成り立っている割合の下限。縁が画像を長く横切るほど、偶然では起きにくいので緩める。
/// 透ける面では中央値 0.70、写真の中の紛らわしい所では 0.26 だった
const HELD: f64 = 0.75;
const ACROSS: f64 = 0.4;

type Rgb = [f64; 3];

/// 横向きに近い直線 v = at + tilt (u − width / 2)。縦向きの線は x と y を入れ替えて表す
#[derive(Clone, Copy)]
struct Line {
    upright: bool,
    at: usize,
    tilt: f64,
    /// u 方向の画像の幅
    width: usize,
    /// 面が線の下 (右) 側か
    below: bool,
}

impl Line {
    fn v(&self, u: usize) -> usize {
        (self.at as i64 + shift(self.tilt, u, self.width)) as usize
    }
    /// 線からの符号付きの距離 (v 方向)
    fn off(&self, i: usize, w: usize) -> f64 {
        let (u, v) = if self.upright { (i / w, i % w) } else { (i % w, i / w) };
        v as f64 - self.at as f64 - self.tilt * (u as f64 - self.width as f64 / 2.0)
    }
    /// 線の、面のある側か
    fn holds(&self, i: usize, w: usize) -> bool {
        (self.off(i, w) >= 0.0) == self.below
    }
    /// 縁のすぐ内側の画素
    fn seed(&self, u: usize, w: usize) -> usize {
        let v = if self.below { self.v(u) + 3 } else { self.v(u) - 4 };
        if self.upright { u * w + v } else { v * w + u }
    }
}

fn shift(tilt: f64, u: usize, width: usize) -> i64 {
    (tilt * (u as f64 - width as f64 / 2.0)).round() as i64
}

/// 内側の色 = base + slope × 外側の色
#[derive(Clone, Copy)]
struct Mix {
    slope: f64,
    base: Rgb,
    corr: f64,
    /// 残差と、外側の色の揺れ (RMS)
    residual: f64,
    varied: f64,
}

impl Mix {
    fn is_veil(&self, corr: f64) -> bool {
        let fair = |c: &f64| COLOR.contains(&(c / (1.0 - self.slope)));
        self.corr >= corr && SLOPE.contains(&self.slope) && self.varied >= VARIED && self.residual <= RESIDUAL && self.base.iter().all(fair)
    }
    fn miss(&self, inner: &Rgb, outer: &Rgb) -> f64 {
        (0..3).map(|k| (inner[k] - self.base[k] - self.slope * outer[k]).abs()).fold(0.0, f64::max)
    }
}

impl Mix {
    /// 下の写真が何色であれ、この式で作れる色か
    fn makes(&self, c: [u8; 3]) -> bool {
        let tol = 6.0 + self.residual;
        (0..3).all(|k| (self.base[k] - tol..=self.base[k] + 255.0 * self.slope + tol).contains(&(c[k] as f64)))
    }
}

struct Cut {
    line: Line,
    /// 縁のある範囲 (u 座標、両端を含む)
    span: [usize; 2],
    mix: Mix,
}

fn step(a: &Rgb, b: &Rgb) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).abs()).fold(0.0, f64::max)
}

/// 画像を縦横に見るための入れ物。u は線に沿う向き、v は線を横切る向き
struct View {
    px: Vec<[u8; 3]>,
    w: usize,
    h: usize,
    upright: bool,
}

impl View {
    /// 線 v のすぐ (上, 下) の色。にじみの 1px (v − 1) は避け、JPEG の荒れをならすために 2〜3px を平均する
    fn beside(&self, u: usize, v: usize) -> (Rgb, Rgb) {
        let mean = |r: std::ops::Range<usize>| {
            let n = r.len() as f64;
            r.fold([0.0; 3], |a, y| std::array::from_fn(|k| a[k] + self.px[y * self.w + u][k] as f64 / n))
        };
        (mean(v - 5..v - 2), mean(v + 2..v + 5))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Mark {
    /// 縁らしい
    Hit,
    /// 縁かどうか分からない
    Blank,
    /// 縁ではない
    Miss,
}

/// 横向きに近い直線の縁を探す: 傾きと高さごとに縁らしい画素を数え、多いものから取り出す。
/// 取り出した線の縁の画素は消すので、同じ縁を少し違う傾きで何度も拾うことはない。
/// 返り値は、線の (高さ, 傾き) と、縁が続いている範囲
fn straight(mut mark: Vec<Mark>, w: usize, h: usize, length: f64) -> Vec<(usize, f64, [usize; 2])> {
    let n = (2.0 * TILT as f64 / TILT_STEP) as usize + 1;
    let shifts: Vec<Vec<i64>> = (0..n).map(|k| (0..w).map(|x| shift(tilt(k), x, w)).collect()).collect();
    let mut score = vec![0i32; n * h];
    let add = |score: &mut [i32], x: usize, y: usize, d: i32| {
        for k in 0..n {
            let v = y as i64 - shifts[k][x];
            if v >= 0 && v < h as i64 {
                score[k * h + v as usize] += d;
            }
        }
    };
    for i in (0..w * h).filter(|&i| mark[i] == Mark::Hit) {
        add(&mut score, i % w, i / w, 1);
    }
    let least = length * w.min(h) as f64;
    let mut out = Vec::new();
    for _ in 0..LINES {
        let (best, s) = score.iter().enumerate().fold((0, -1), |a, (i, &s)| if s > a.1 { (i, s) } else { a });
        if (s as f64) < DENSITY * least {
            break;
        }
        let (k, y) = (best / h, best % h);
        let v = |x: usize| y as i64 + shifts[k][x];
        // 縁でない画素が GAP を超えて続く所で区切る: [最初の縁, 最後の縁, 縁の画素の数, 縁でない画素の数]
        let mut runs: Vec<[usize; 4]> = Vec::new();
        let mut miss = GAP + 1;
        for x in 0..w {
            let m = if v(x) >= 6 && v(x) < h as i64 - 6 { mark[v(x) as usize * w + x] } else { Mark::Miss };
            match (m, runs.last_mut()) {
                (Mark::Hit, Some(r)) if miss <= GAP => {
                    (r[1], r[2], r[3]) = (x, r[2] + 1, r[3] + miss);
                    miss = 0;
                }
                (Mark::Hit, _) => {
                    runs.push([x, x, 1, 0]);
                    miss = 0;
                }
                (Mark::Miss, _) => miss += 1,
                (Mark::Blank, _) => {}
            }
        }
        for r in runs {
            if r[2] as f64 >= DENSITY * least.max((r[2] + r[3]) as f64) && (r[1] - r[0]) as f64 >= least {
                out.push((y, tilt(k), [r[0], r[1]]));
            }
        }
        for x in 0..w {
            for q in (v(x) - 3).max(0)..(v(x) + 4).min(h as i64) {
                let i = q as usize * w + x;
                if mark[i] == Mark::Hit {
                    mark[i] = Mark::Blank;
                    add(&mut score, x, q as usize, -1);
                }
            }
        }
        // 縁でない画素に数え直されないように消したので、同じ線は二度と選ばれない
        score[best] = 0;
    }
    out
}

fn tilt(k: usize) -> f64 {
    (k as f64 * TILT_STEP - TILT as f64).to_radians().tan()
}

/// 透ける面の縁を探す
fn cuts(im: &View) -> Vec<Cut> {
    let (w, h) = (im.w, im.h);
    let at = |x: usize, y: usize, c: usize| im.px[y * w + x][c] as f64;
    // にじみの 1px を挟んだ、上下の色の差
    let mut mark = vec![Mark::Miss; w * h];
    for y in 4..h - 4 {
        for x in 0..w {
            let d = |c: usize| (at(x, y, c) + at(x, y + 1, c) - at(x, y - 2, c) - at(x, y - 3, c)).abs() / 2.0;
            if (0..3).any(|c| d(c) >= STEP) {
                mark[y * w + x] = Mark::Hit;
            }
        }
    }
    let part = (LENGTH * w.min(h) as f64) as usize;
    let mut out = Vec::new();
    for (at, tilt, span) in straight(mark, w, h, LENGTH) {
        for below in [true, false] {
            let line = Line { upright: im.upright, at, tilt, width: w, below };
            let pairs: Vec<(Rgb, Rgb)> = (span[0]..=span[1])
                .map(|u| {
                    let (up, down) = im.beside(u, line.v(u));
                    if below { (down, up) } else { (up, down) }
                })
                .collect();
            if let Some(mix) = fit(&pairs, CORR) {
                out.push(Cut { line, span, mix });
                continue;
            }
            // 写真の模様が線の続きに見えて、縁より長くつながることがある。一部分ずつ試し、式に合う範囲まで延ばす
            let parts = (0..=pairs.len().saturating_sub(part)).step_by((part / 2).max(1));
            let best = parts
                .filter_map(|s| Some((s, fit(&pairs[s..(s + part).min(pairs.len())], CORR_PART)?)))
                .max_by(|a, b| a.1.corr.total_cmp(&b.1.corr));
            let Some((s, mix)) = best else { continue };
            let limit = (2.0 * mix.residual).max(8.0);
            let ok = |i: usize| mix.miss(&pairs[i].0, &pairs[i].1) <= limit;
            let (mut a, mut b) = (s, (s + part).min(pairs.len()) - 1);
            while a >= GAP && 2 * (a - GAP..a).filter(|&i| ok(i)).count() >= GAP {
                a -= GAP;
            }
            while b + GAP < pairs.len() && 2 * (b + 1..=b + GAP).filter(|&i| ok(i)).count() >= GAP {
                b += GAP;
            }
            let mix = fit(&pairs[a..=b], CORR_PART).unwrap_or(mix);
            out.push(Cut { line, span: [span[0] + a, span[0] + b], mix });
        }
    }
    out
}

/// 縁の (内側, 外側) の色に、3 チャンネル共通の傾きの 1 次式を当てる。上に載った文字などの外れた所は、2 度外して当て直す。
/// JPEG では色差がにじむので、合わなければ、傾きを明るさだけで決める
fn fit(pairs: &[(Rgb, Rgb)], corr: f64) -> Option<Mix> {
    [false, true].into_iter().map(|luma| fit_by(pairs, luma)).find(|m| m.is_veil(corr))
}

fn fit_by(pairs: &[(Rgb, Rgb)], luma: bool) -> Mix {
    let y = |c: &Rgb| [0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]; 3];
    let mut keep = vec![true; pairs.len()];
    let mut mix = Mix { slope: 0.0, base: [0.0; 3], corr: 0.0, residual: 0.0, varied: 0.0 };
    for round in 0..3 {
        let used: Vec<&(Rgb, Rgb)> = pairs.iter().zip(&keep).filter(|(_, k)| **k).map(|(s, _)| s).collect();
        let n = used.len() as f64;
        let mean = used.iter().fold([[0.0; 3]; 2], |m, s| [0, 1].map(|i| std::array::from_fn(|k| m[i][k] + [s.0, s.1][i][k] / n)));
        // 平均からのずれの積和 (内×内, 内×外, 外×外)
        let sums = |f: &dyn Fn(&Rgb) -> Rgb| {
            let (ma, mb) = (f(&mean[0]), f(&mean[1]));
            used.iter().fold([0.0; 3], |t, s| {
                let (a, b) = (f(&s.0), f(&s.1));
                (0..3).fold(t, |t, k| {
                    let (a, b) = (a[k] - ma[k], b[k] - mb[k]);
                    [t[0] + a * a, t[1] + a * b, t[2] + b * b]
                })
            })
        };
        let all = sums(&|c| *c);
        let t = if luma { sums(&y) } else { all };
        mix.slope = t[1] / t[2].max(1e-9);
        mix.base = std::array::from_fn(|k| mean[0][k] - mix.slope * mean[1][k]);
        mix.corr = t[1] / (t[0] * t[2]).sqrt().max(1e-9);
        mix.varied = (t[2] / (3.0 * n)).sqrt();
        mix.residual = ((all[0] - 2.0 * mix.slope * all[1] + mix.slope * mix.slope * all[2]).max(0.0) / (3.0 * n)).sqrt();
        if round < 2 {
            let d: Vec<f64> = pairs.iter().map(|s| mix.miss(&s.0, &s.1)).collect();
            let mut sorted = d.clone();
            sorted.sort_unstable_by(f64::total_cmp);
            // 外すのは 3 割まで
            let limit = (3.0 * sorted[d.len() / 2]).max(4.0).max(sorted[(d.len() - 1) * 7 / 10]);
            keep = d.iter().map(|v| *v <= limit).collect();
        }
    }
    mix
}

/// 式に合う縁を、画像の全体から探す
fn sides_of(mix: &Mix, im: &View) -> (Vec<Line>, [Vec<Mark>; 2]) {
    let (w, h) = (im.w, im.h);
    let limit = (2.0 * mix.residual).max(8.0);
    let made: Vec<bool> = im.px.iter().map(|c| mix.makes(*c)).collect();
    // 線の外側が、少し離れた所まで式で作れない色か。面の中の文字の列や、透けて見える模様の縁では、離れると面の色に戻る
    let outside = |u: usize, v: usize, below: bool| {
        let far = FAR.iter().filter_map(|d| if below { v.checked_sub(d + 1) } else { Some(v + d).filter(|v| *v < h) });
        let (n, out) = far.fold((0, 0), |a, v| (a.0 + 1, a.1 + !made[v * w + u] as usize));
        2 * out > n
    };
    let judge = |inner: &Rgb, outer: &Rgb, u: usize, v: usize, below: bool| {
        let (miss, step) = (mix.miss(inner, outer), step(inner, outer));
        match () {
            _ if miss > limit => Mark::Miss,
            _ if step >= STEP_SURE && step > 2.0 * miss && outside(u, v, below) => Mark::Hit,
            _ => Mark::Blank,
        }
    };
    let mut marks = [vec![Mark::Miss; w * h], vec![Mark::Miss; w * h]];
    for v in 6..h - 6 {
        for u in 0..w {
            let (up, down) = im.beside(u, v);
            marks[0][v * w + u] = judge(&down, &up, u, v, true);
            marks[1][v * w + u] = judge(&up, &down, u, v, false);
        }
    }
    let mut out = Vec::new();
    for (mark, below) in marks.iter().cloned().zip([true, false]) {
        out.extend(straight(mark, w, h, LENGTH_SURE).into_iter().map(|(at, tilt, _)| Line {
            upright: im.upright,
            at,
            tilt,
            width: w,
            below,
        }));
    }
    (out, marks)
}

/// 透ける面の画素 (上に載った文字や図は含まない) を、面ごとに返す
pub fn find(px: &[[u8; 3]], w: usize, h: usize) -> Vec<Vec<usize>> {
    if w < 32 || h < 32 {
        return Vec::new();
    }
    let turned = (0..w * h).map(|i| px[(i % h) * w + i / h]).collect();
    let views = [View { px: px.to_vec(), w, h, upright: false }, View { px: turned, w: h, h: w, upright: true }];
    let mut all: Vec<Cut> = views.iter().flat_map(cuts).collect();
    let weight = |c: &Cut| c.mix.corr * (c.span[1] - c.span[0]) as f64;
    all.sort_by(|a, b| weight(b).total_cmp(&weight(a)));
    let mut taken = vec![false; w * h];
    let mut out = Vec::new();
    for q in all {
        let mid = q.line.seed((q.span[0] + q.span[1]) / 2, w);
        if taken[mid] {
            continue;
        }
        let found = views.each_ref().map(|v| sides_of(&q.mix, v));
        let mut bounds: Vec<Line> = found.iter().flat_map(|f| &f.0).copied().filter(|l| l.holds(mid, w)).collect();
        bounds.push(q.line);
        let marks = found.map(|f| f.1);
        let Some((mut mask, mut body)) = grow(px, w, h, &q, &bounds, &marks) else { continue };
        // 透けて見える模様の縁を、面の辺と取り違えていることがある。外しても面とみなせる辺は、外して広い方を採る
        for k in (0..bounds.len() - 1).rev() {
            let l = bounds.remove(k);
            match grow(px, w, h, &q, &bounds, &marks) {
                Some((m, b)) if b.len() > body.len() => (mask, body) = (m, b),
                _ => bounds.insert(k, l),
            }
        }
        taken.iter_mut().zip(&mask).for_each(|(t, m)| *t |= m);
        out.push(body);
    }
    out
}

/// 縁 q の式で作れる色の画素を、q からつながる所まで集める。同じ式に合うほかの縁は越えない。
/// 返り値は (穴を埋めた領域, 式で作れる色の画素)。面とみなせなければ None
fn grow(px: &[[u8; 3]], w: usize, h: usize, q: &Cut, bounds: &[Line], marks: &[[Vec<Mark>; 2]; 2]) -> Option<(Vec<bool>, Vec<usize>)> {
    let fits = |i: usize| q.mix.makes(px[i]);
    let seeds: Vec<usize> = (q.span[0]..=q.span[1]).map(|u| q.line.seed(u, w)).collect();
    let open: Vec<bool> = (0..w * h).map(|i| fits(i) && bounds.iter().all(|b| b.holds(i, w))).collect();
    // 縁に一番長く接している塊を取る
    let mut seen = vec![false; w * h];
    let mut best: (usize, Vec<usize>) = (0, Vec::new());
    let mut seed = vec![false; w * h];
    seeds.iter().for_each(|&i| seed[i] = true);
    for s in seeds.into_iter().filter(|&i| open[i]) {
        if seen[s] {
            continue;
        }
        seen[s] = true;
        let mut m = vec![s];
        let mut k = 0;
        while k < m.len() {
            for j in flat::neighbors(m[k], w, h) {
                if open[j] && !seen[j] {
                    seen[j] = true;
                    m.push(j);
                }
            }
            k += 1;
        }
        let touch = m.iter().filter(|&&i| seed[i]).count();
        if touch > best.0 {
            best = (touch, m);
        }
    }
    let mut mask = vec![false; w * h];
    best.1.iter().for_each(|&i| mask[i] = true);
    // 小さな切れ目を閉じてから、穴 (上に載った文字や図) を埋める
    let wide: Vec<bool> = crate::eval::distance_to(&mask, w, h)?.iter().map(|d| *d > CLOSE).collect();
    if let Some(d) = crate::eval::distance_to(&wide, w, h) {
        mask.iter_mut().zip(&d).for_each(|(m, d)| *m |= *d > CLOSE);
    } else {
        mask.fill(true);
    }
    let mask = flat::fill_inside(&mask, w, h);
    let area = mask.iter().filter(|m| **m).count();
    // 画像の外周は、輪郭に数えない
    let edge: Vec<usize> = (0..w * h).filter(|&i| mask[i] && flat::neighbors(i, w, h).any(|j| !mask[j])).collect();
    let on = edge.iter().filter(|&&i| bounds.iter().any(|b| b.off(i, w).abs() <= 4.0)).count();
    // 輪郭のうち、辺のそばにあって、そこで式が成り立っている (Hit) 割合
    let held = |i: &&usize| {
        let near = bounds.iter().map(|b| (b.off(**i, w).abs(), b)).filter(|(d, _)| *d <= 4.0).min_by(|a, b| a.0.total_cmp(&b.0));
        near.is_some_and(|(_, b)| {
            let u = if b.upright { **i / w } else { **i % w };
            // 傾いた辺は、延ばすと画像の外へ出る。外には印が無い
            let row = usize::try_from(b.at as i64 + shift(b.tilt, u, b.width)).ok();
            row.and_then(|v| marks[b.upright as usize][!b.below as usize].get(v * b.width + u)) == Some(&Mark::Hit)
        })
    };
    let ratio = |n: usize| n as f64 / edge.len().max(1) as f64;
    let length = (q.span[1] - q.span[0] + 1) as f64 / q.line.width as f64;
    let sure = ratio(edge.iter().filter(held).count()) + ACROSS * length >= HELD;
    if (area as f64) < AREA * (w * h) as f64 || ratio(on) < ON_CUT || !sure {
        return None;
    }
    let body = (0..w * h).filter(|&i| mask[i] && fits(i)).collect();
    Some((mask, body))
}
