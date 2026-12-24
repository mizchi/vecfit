//! 描いた勾配を、SVG の勾配として表す。
//!
//! 図形の画素をなめらかにつながる面に分け、1 つの座標 (直線の向きへの射影か、円の中心からの距離) だけの関数で色を表せるものを探す。
//! 関数は折れ線にする。CSS や SVG の勾配は、止め点の間の色を直線で結ぶので、描いた勾配なら少ない止め点でそのまま表せる

use super::flat::{self, Axis};

/// 勾配として描く面の広さの下限 [px²]
const AREA: usize = 1500;
/// 1 枚の画像で探す勾配の数の上限
const COUNT: usize = 64;
/// 止め点の数の上限と、折れ線が色の平均から離れてよい幅
const STOPS: usize = 8;
const BEND: f64 = 2.0;
/// 勾配とみなす、色の散らばり (平均からの ΔE76 の 2 乗の平均) の下限。これより小さければ、1 色の塗りで足りる
const SPREAD: f64 = 2.0;
/// 折れ線にしたときに残ってよい、散らばりに対する割合。写真が透ける面では、これを超える
const OFF: f64 = 0.1;
/// 切り離された続きや縁を、同じ勾配とみなす色の差の上限
pub const SAME: i32 = 6;

pub struct Ramp {
    pub axis: Axis,
    /// 座標と色。SVG に書くのと同じ、0〜255 の整数の色で持つ
    pub stops: Vec<(f64, [u8; 3])>,
}

impl Ramp {
    pub fn color(&self, i: usize, w: usize) -> [u8; 3] {
        // 画素の中心
        let t = self.axis.at((i % w) as f64, (i / w) as f64);
        let k = self.stops.partition_point(|s| s.0 <= t).clamp(1, self.stops.len() - 1);
        let (a, b) = (&self.stops[k - 1], &self.stops[k]);
        let u = ((t - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
        std::array::from_fn(|c| (a.1[c] as f64 + u * (b.1[c] as f64 - a.1[c] as f64)).round() as u8)
    }

    /// 止め点の色
    pub fn colors(&self) -> Vec<[u8; 3]> {
        self.stops.iter().map(|s| s.1).collect()
    }

    /// SVG の勾配の定義
    pub fn svg(&self, id: &str) -> String {
        let f = |v: f64| {
            let v = (v * 10.0).round() / 10.0;
            if v == 0.0 { "0".into() } else { format!("{v}") }
        };
        // 画素の番号の座標から、画素の中心の座標へ
        let ends = [self.stops[0].0, self.stops[self.stops.len() - 1].0];
        let (tag, head, from) = match self.axis {
            Axis::Line(rad) => {
                let (s, c) = rad.sin_cos();
                let p = ends.map(|t| (f(t * c + 0.5), f(t * s + 0.5)));
                ("linearGradient", format!(r#"x1="{}" y1="{}" x2="{}" y2="{}""#, p[0].0, p[0].1, p[1].0, p[1].1), ends[0])
            }
            Axis::Circle(x, y) => ("radialGradient", format!(r#"cx="{}" cy="{}" r="{}""#, f(x + 0.5), f(y + 0.5), f(ends[1])), 0.0),
        };
        // 止め点の位置は、0.1px より細かく書く
        let unit = 10f64.powi(((ends[1] - from) * 10.0).log10().ceil() as i32);
        let stops: String = self
            .stops
            .iter()
            .map(|(t, c)| {
                let at = ((t - from) / (ends[1] - from) * unit).round() / unit;
                let at = if at == 0.0 { String::new() } else { format!(r#" offset="{at}""#) };
                format!(r#"<stop{at} stop-color="{}"/>"#, crate::svgout::hex(*c))
            })
            .collect();
        format!(r#"<{tag} id="{id}" gradientUnits="userSpaceOnUse" {head}>{stops}</{tag}>"#)
    }
}

/// 座標ごとの色の平均に、折れ線を当てる
fn stops(px: &[[u8; 3]], m: &[usize], w: usize, axis: Axis) -> Vec<(f64, [u8; 3])> {
    let t: Vec<f64> = m.iter().map(|&i| axis.at((i % w) as f64, (i / w) as f64)).collect();
    let (lo, hi) = t.iter().fold((f64::MAX, f64::MIN), |a, &v| (a.0.min(v), a.1.max(v)));
    let n = ((hi - lo).ceil() as usize).clamp(2, 512);
    let width = (hi - lo) / n as f64;
    // 区切りごとの、画素の数・座標の平均・色の平均
    let mut bins = vec![[0.0; 5]; n];
    for (&i, t) in m.iter().zip(&t) {
        let b = &mut bins[(((t - lo) / width) as usize).min(n - 1)];
        *b = [b[0] + 1.0, b[1] + t, b[2] + px[i][0] as f64, b[3] + px[i][1] as f64, b[4] + px[i][2] as f64];
    }
    let bins: Vec<[f64; 5]> =
        bins.iter().filter(|b| b[0] > 0.0).map(|b| [b[0], b[1] / b[0], b[2] / b[0], b[3] / b[0], b[4] / b[0]]).collect();
    // 一番外れている所の、外れ方と座標。折る所の近くは除く
    let worst = |at: &[f64], fit: &[[f64; 3]]| {
        let off = |b: &[f64; 5]| {
            let c = value(at, fit, b[1]);
            (0..3).map(|k| (b[2 + k] - c[k]).abs()).fold(0.0, f64::max) * (b[0] / 8.0).min(1.0)
        };
        let free = |t: f64| at.iter().all(|a| (a - t).abs() >= 2.0 * width);
        bins.iter().filter(|b| free(b[1])).map(|b| (off(b), b[1])).fold((0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a })
    };
    // 折る所を動かして合わせる
    let adjust = |at: &mut Vec<f64>| {
        let (mut fit, mut err) = solve(&bins, at);
        let mut d = (hi - lo) / 8.0;
        while d >= width {
            let mut moved = false;
            for k in 1..at.len() - 1 {
                for s in [-d, d] {
                    let mut to = at.clone();
                    to[k] += s;
                    if to[k] - to[k - 1] < width || to[k + 1] - to[k] < width {
                        continue;
                    }
                    let (f, e) = solve(&bins, &to);
                    if e < 0.999 * err {
                        (*at, fit, err, moved) = (to, f, e, true);
                    }
                }
            }
            if !moved {
                d /= 2.0;
            }
        }
        fit
    };
    let mut at = vec![lo, hi];
    let mut fit = solve(&bins, &at).0;
    while at.len() < STOPS {
        let (off, t) = worst(&at, &fit);
        if off <= BEND {
            break;
        }
        at.push(t);
        at.sort_by(f64::total_cmp);
        fit = adjust(&mut at);
    }
    at.into_iter().zip(fit.into_iter().map(|c| c.map(|v| v.round() as u8))).collect()
}

fn value(at: &[f64], fit: &[[f64; 3]], t: f64) -> [f64; 3] {
    let k = at.partition_point(|s| *s <= t).clamp(1, at.len() - 1);
    let u = (t - at[k - 1]) / (at[k] - at[k - 1]);
    std::array::from_fn(|c| fit[k - 1][c] + u * (fit[k][c] - fit[k - 1][c]))
}

/// 折る所を at に決めたときの、一番合う色と、残差の 2 乗の和 (三重対角の最小二乗)。
/// 白や黒で頭打ちになる所では、色が 0〜255 をはみ出すことがある。SVG に書ける色に直してから、残差を測る
fn solve(bins: &[[f64; 5]], at: &[f64]) -> (Vec<[f64; 3]>, f64) {
    let n = at.len();
    let (mut diag, mut side, mut rhs) = (vec![1e-6; n], vec![0.0; n], vec![[0.0; 3]; n]);
    for b in bins {
        let k = at.partition_point(|s| *s <= b[1]).clamp(1, n - 1);
        let u = (b[1] - at[k - 1]) / (at[k] - at[k - 1]);
        diag[k - 1] += b[0] * (1.0 - u) * (1.0 - u);
        diag[k] += b[0] * u * u;
        side[k - 1] += b[0] * u * (1.0 - u);
        for c in 0..3 {
            rhs[k - 1][c] += b[0] * (1.0 - u) * b[2 + c];
            rhs[k][c] += b[0] * u * b[2 + c];
        }
    }
    for k in 1..n {
        let f = side[k - 1] / diag[k - 1];
        diag[k] -= f * side[k - 1];
        rhs[k] = std::array::from_fn(|c| rhs[k][c] - f * rhs[k - 1][c]);
    }
    let mut next = [0.0; 3];
    for k in (0..n).rev() {
        next = std::array::from_fn(|c| (rhs[k][c] - side[k] * next[c]) / diag[k]);
        rhs[k] = next;
    }
    rhs.iter_mut().flatten().for_each(|v| *v = v.clamp(0.0, 255.0));
    let err = bins
        .iter()
        .map(|b| {
            let v = value(at, &rhs, b[1]);
            b[0] * (0..3).map(|c| (b[2 + c] - v[c]).powi(2)).sum::<f64>()
        })
        .sum();
    (rhs, err)
}

/// 図形の画素 on の中の勾配と、その画素 (広い順)
pub fn find(px: &[[u8; 3]], on: &[bool], w: usize, h: usize) -> Vec<(Ramp, Vec<usize>)> {
    let r3 = flat::range3(px, w, h);
    let (big, small): (Vec<_>, Vec<_>) =
        super::text::components(|i| on[i] && r3[i] <= flat::TAU, w * h, w).into_iter().partition(|m| m.len() >= AREA);
    let mut out: Vec<(Ramp, Vec<usize>)> = Vec::new();
    let mut rest = small;
    for mut m in big {
        m.sort_unstable();
        match fit(px, &m, w) {
            Some(r) => out.push((r, m)),
            None => rest.push(m),
        }
    }
    out.sort_by_key(|r| std::cmp::Reverse(r.1.len()));
    out.truncate(COUNT);
    // 線や文字で切り離された続き。大半の画素の色が合う面だけを、丸ごと加える
    let fits = |r: &Ramp, m: &[usize]| 10 * m.iter().filter(|&&i| flat::cdiff(px[i], r.color(i, w)) <= SAME).count() >= 9 * m.len();
    let mut k = 0;
    while k < out.len() {
        for (r, m) in out.split_off(k + 1) {
            let (own, part) = &mut out[k];
            if !fits(own, &m) {
                match join(px, (own, part), (&r, &m), w).filter(|j| fits(j, part) && fits(j, &m)) {
                    Some(j) => *own = j,
                    None => {
                        out.push((r, m));
                        continue;
                    }
                }
            }
            part.extend(m);
        }
        let (more, left): (Vec<_>, Vec<_>) = rest.into_iter().partition(|m| fits(&out[k].0, m));
        rest = left;
        out[k].1.extend(more.into_iter().flatten());
        k += 1;
    }
    // 平らでない画素 (縁や、JPEG の荒れの残り) は、勾配からつながっていて同じ色なら加える
    let mut free = on.to_vec();
    out.iter().map(|o| &o.1).chain(&rest).flatten().for_each(|&i| free[i] = false);
    for (r, m) in &mut out {
        let mut next = 0;
        while next < m.len() {
            let (i, x) = (m[next], m[next] % w);
            next += 1;
            let near = [(x > 0, i.wrapping_sub(1)), (x + 1 < w, i + 1), (i >= w, i.wrapping_sub(w)), (i + w < w * h, i + w)];
            for (_, j) in near.into_iter().filter(|n| n.0) {
                if free[j] && flat::cdiff(px[j], r.color(j, w)) <= SAME {
                    free[j] = false;
                    m.push(j);
                }
            }
        }
    }
    out
}

/// 帯などで分かれた 2 つの面を、1 つの勾配で表せるなら、その勾配。座標が似ていて、止め点が減るときだけ
fn join(px: &[[u8; 3]], a: (&Ramp, &[usize]), b: (&Ramp, &[usize]), w: usize) -> Option<Ramp> {
    let alike = match (a.0.axis, b.0.axis) {
        (Axis::Line(s), Axis::Line(t)) => (s - t).sin().abs() < 0.2,
        (Axis::Circle(x, y), Axis::Circle(u, v)) => (x - u).hypot(y - v) < 0.2 * a.0.stops.last()?.0,
        _ => false,
    };
    if !alike {
        return None;
    }
    let mut m = [a.1, b.1].concat();
    m.sort_unstable();
    fit(px, &m, w).filter(|r| r.stops.len() < a.0.stops.len() + b.0.stops.len())
}

/// 面 m (番号順) の色が、ほぼ 1 色でなく、折れ線の勾配で表せるなら、その勾配
fn fit(px: &[[u8; 3]], m: &[usize], w: usize) -> Option<Ramp> {
    let step = (m.len() / 4000).max(1);
    let lab = |i: usize| crate::eval::lab(px[i]);
    let labs: Vec<[f64; 3]> = m.iter().step_by(step).map(|&i| lab(i)).collect();
    let n = labs.len() as f64;
    let mean: [f64; 3] = std::array::from_fn(|c| labs.iter().map(|v| v[c]).sum::<f64>() / n);
    let d2 = |a: &[f64; 3], b: &[f64; 3]| (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f64>();
    let spread = labs.iter().map(|v| d2(v, &mean)).sum::<f64>() / n;
    if spread < SPREAD {
        return None;
    }
    let mut b = [usize::MAX, usize::MAX, 0, 0];
    for &i in m {
        b = [b[0].min(i % w), b[1].min(i / w), b[2].max(i % w), b[3].max(i / w)];
    }
    let [line, circle] = flat::ramp_axis(px, m, w, b)?;
    let axis = if circle.0 < line.0 { circle.1 } else { line.1 };
    let ramp = Ramp { axis, stops: stops(px, m, w, axis) };
    let off = m.iter().step_by(step).map(|&i| d2(&lab(i), &crate::eval::lab(ramp.color(i, w)))).sum::<f64>() / n;
    (off <= OFF * spread).then_some(ramp)
}
