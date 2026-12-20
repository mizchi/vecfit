//! 境界点列へのプリミティブ当てはめ。
//!
//! 1. 楕円/円テスト (面積モーメント) -> 通れば SVG の円弧 2 本
//! 2. Douglas–Peucker + 角度でコーナー検出 (cv2.approxPolyDP 相当)
//! 3. コーナー間の区間ごとに「直線 (TLS) か、Schneider の 3 次ベジェ再帰フィット」
//! 4. 直線同士のコーナーは 2 直線の交点に置き直す (矩形の角を正確に復元)

use std::ops::{Add, Mul, Sub};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct P {
    pub x: f64,
    pub y: f64,
}
pub fn p(x: f64, y: f64) -> P {
    P { x, y }
}
impl Add for P {
    type Output = P;
    fn add(self, o: P) -> P {
        p(self.x + o.x, self.y + o.y)
    }
}
impl Sub for P {
    type Output = P;
    fn sub(self, o: P) -> P {
        p(self.x - o.x, self.y - o.y)
    }
}
impl Mul<f64> for P {
    type Output = P;
    fn mul(self, k: f64) -> P {
        p(self.x * k, self.y * k)
    }
}
impl P {
    pub fn dot(self, o: P) -> f64 {
        self.x * o.x + self.y * o.y
    }
    pub fn cross(self, o: P) -> f64 {
        self.x * o.y - self.y * o.x
    }
    pub fn len(self) -> f64 {
        self.dot(self).sqrt()
    }
    pub fn norm(self) -> P {
        let l = self.len();
        if l < 1e-12 { p(0.0, 0.0) } else { self * (1.0 / l) }
    }
}

#[derive(Clone, Debug)]
pub enum Seg {
    Line(P),
    Cubic(P, P, P),
    Quad(P, P),
}

#[derive(Clone, Debug)]
pub enum Shape {
    /// rx >= ry。rot は度。sweep は SVG の sweep-flag。
    Ellipse {
        c: P,
        rx: f64,
        ry: f64,
        rot: f64,
        sweep: bool,
    },
    Path {
        start: P,
        segs: Vec<Seg>,
    },
}

#[derive(Clone, Copy)]
pub struct Params {
    /// 許容誤差 (px)
    pub tol: f64,
    /// これ以上曲がっていたらコーナー (度)
    pub corner_deg: f64,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub ellipses: usize,
    pub lines: usize,
    pub cubics: usize,
    pub quads: usize,
}

pub fn fit_loop(pts: &[P], area: f64, prm: &Params, st: &mut Stats) -> Shape {
    if let Some(s) = try_ellipse(pts, area, prm.tol) {
        st.ellipses += 1;
        return s;
    }
    let n = pts.len();
    let k = 3.min(n / 4).max(1);
    let dp = dp_closed(pts, prm.tol.max(1.0));
    let corners = find_corners(pts, &dp, prm, k);
    let is_corner = |i: usize| corners.contains(&i);
    // VECFIT_DEBUG="x,y" で、その点を通るループの中間結果を表示
    let dbg = std::env::var("VECFIT_DEBUG").ok().and_then(|v| {
        let (x, y) = v.split_once(',')?;
        let q = p(x.parse().ok()?, y.parse().ok()?);
        pts.iter().any(|&r| (r - q).len() < 1.5).then_some(())
    });
    if dbg.is_some() {
        for &i in &dp {
            eprintln!(
                "dp {i:4} ({:6.1},{:6.1}) corner_angle {:?} corner {}",
                pts[i].x,
                pts[i].y,
                corner_angle(pts, i, prm.tol).map(|a| a.round()),
                is_corner(i)
            );
        }
    }

    // 区切り点 = コーナー ∪ 直線区間の両端 (角丸矩形の辺と角の境目など)
    let min_run = (6.0 * prm.tol).max(12.0) as usize;
    let mut runs = straight_runs(pts, min_run, prm.tol.min(0.6), &corners, true);
    // コーナー間がまるごと直線で当てはまるなら、その中の直線区間で分割しない
    // (傾きの小さい直線はピクセル化で長い水平部分ができ、そこが直線区間として拾われる)
    if !corners.is_empty() {
        let span_is_line = |a: usize| {
            let c0 = corners.iter().copied().filter(|&c| c <= a).max().unwrap_or(*corners.last().unwrap());
            let c1 = corners.iter().copied().filter(|&c| c > a).min().unwrap_or(corners[0]);
            let len = if c1 > c0 { c1 - c0 } else { c1 + n - c0 };
            let pc: Vec<P> = (1..len).map(|t| pts[(c0 + t) % n]).collect();
            pc.len() >= 2 && fit_line(&pc, prm.tol).is_some()
        };
        runs.retain(|&(a, b)| {
            let len = if b > a { b - a } else { b + n - a };
            !span_is_line((a + len / 2) % n)
        });
    }
    let mut bps = corners.clone();
    for &(a, b) in &runs {
        bps.push(a);
        bps.push(b);
    }
    bps.sort();
    bps.dedup();
    if dbg.is_some() {
        eprintln!("runs {runs:?}");
    }

    if bps.is_empty() {
        let mut best = 0;
        let mut best_a = -1.0;
        for i in 0..n {
            let a = turn_angle(pts, i, k);
            if a > best_a {
                best_a = a;
                best = i;
            }
        }
        return smooth_closed(pts, best, prm, st);
    }

    let m = bps.len();
    let pieces: Vec<Vec<P>> = (0..m)
        .map(|j| {
            let (a, b) = (bps[j], bps[(j + 1) % m]);
            let len = if b > a { b - a } else { b + n - a };
            let len = if m == 1 { n } else { len };
            (0..=len).map(|t| pts[(a + t) % n]).collect()
        })
        .collect();
    // 直線判定: 検出済みの直線区間か、両端がコーナーで誤差内 (星形の辺など)
    let lines: Vec<Option<(P, P)>> = (0..m)
        .map(|j| {
            let pc = &pieces[j];
            let (a, b) = (bps[j], bps[(j + 1) % m]);
            if !runs.contains(&(a, b)) && !(is_corner(a) && is_corner(b)) {
                return None;
            }
            // 端点はコーナー付近で隣の辺の点を含みうるので、フィットからは外す
            let core = if pc.len() > 4 { &pc[1..pc.len() - 1] } else { &pc[..] };
            fit_line(core, prm.tol).map(|(c, d)| {
                let d = if d.dot(pc[pc.len() - 1] - pc[0]) < 0.0 { d * -1.0 } else { d };
                (c, d)
            })
        })
        .collect();

    // 区切り点の位置: 直線-直線のコーナーは交点、直線に接する点は直線上へ射影
    let pos: Vec<P> = (0..m)
        .map(|j| {
            let orig = pts[bps[j]];
            let prev = lines[(j + m - 1) % m];
            let next = lines[j];
            match (prev, next) {
                (Some((c1, d1)), Some((c2, d2))) => {
                    let den = d1.cross(d2);
                    if den.abs() > 1e-3 {
                        let t = (c2 - c1).cross(d2) / den;
                        let q = c1 + d1 * t;
                        if (q - orig).len() < 3.0 {
                            return q;
                        }
                    }
                    orig
                }
                (Some((c, d)), None) | (None, Some((c, d))) => c + d * (orig - c).dot(d),
                _ => orig,
            }
        })
        .collect();

    let mut segs = Vec::new();
    for j in 0..m {
        let (p0, p3) = (pos[j], pos[(j + 1) % m]);
        if lines[j].is_some() {
            segs.push(Seg::Line(p3));
            st.lines += 1;
        } else {
            let pc = &pieces[j];
            let jn = (j + 1) % m;
            // コーナーでない区切り点では、隣の直線の向きを接線にして G1 連続にする
            let t1 = match lines[(j + m - 1) % m] {
                Some((_, d)) if !is_corner(bps[j]) => d,
                _ => end_tangent(pc, false),
            };
            let t2 = match lines[jn] {
                Some((_, d)) if !is_corner(bps[jn]) => d * -1.0,
                _ => end_tangent(pc, true),
            };
            fit_cubic(pc, p0, p3, t1, t2, prm.tol, 0, &mut segs);
        }
    }
    finalize(pos[0], segs, prm.tol, st)
}

/// 開いた曲線 (線画の中心線) の当てはめ。戻り値は (始点, セグメント列)。
/// 鋭く曲がる点で区切り、区間ごとに直線か 3 次ベジェ (Schneider) を当てる
/// 丸い角とみなす、角の前後の直線区間の間の点の数 (下限, 上限)
const ROUND_GAP: (usize, usize) = (3, 16);
/// 丸い角とみなす、角の点と前後の直線の交点との距離の下限 [px] (90° で半径 r の円弧なら 0.41 r)
const ROUND_OFF: f64 = 0.75;

pub fn fit_open(pts: &[P], prm: &Params, st: &mut Stats) -> (P, Vec<Seg>) {
    let n = pts.len();
    if n < 3 {
        st.lines += 1;
        return (pts[0], vec![Seg::Line(pts[n - 1])]);
    }
    if fit_line(pts, prm.tol).is_some() {
        st.lines += 1;
        return (pts[0], vec![Seg::Line(pts[n - 1])]);
    }
    // 区切り点: Douglas–Peucker の頂点のうち、前後の直線のなす角が corner_deg を超えるもの
    let mut dp = vec![0, n - 1];
    dp_rec(pts, 0, n - 1, prm.tol.max(1.0), &mut dp);
    dp.sort();
    dp.dedup();
    let kk = 4;
    let mut cuts = vec![0];
    for &i in &dp[1..dp.len() - 1] {
        if i < kk || i + kk >= n {
            continue;
        }
        let (_, d1) = tls(&pts[i - kk..=i]);
        let (_, d2) = tls(&pts[i..=i + kk]);
        let d1 = if d1.dot(pts[i] - pts[i - kk]) < 0.0 { d1 * -1.0 } else { d1 };
        let d2 = if d2.dot(pts[i + kk] - pts[i]) < 0.0 { d2 * -1.0 } else { d2 };
        if d1.dot(d2).clamp(-1.0, 1.0).acos().to_degrees() > prm.corner_deg && i - cuts[cuts.len() - 1] >= 2 {
            cuts.push(i);
        }
    }
    cuts.push(n - 1);
    // 直線区間の両端でも区切る (角の丸い長方形の辺と角の境目。角の丸みは折れ角が分散して、角・直線・角を 1 本の 3 次ベジェで
    // 表すか、丸みの中ほどを尖った角とみなしてしまう)。閉じた輪郭 (fit_loop) と同じ考え方。
    let min_run = (6.0 * prm.tol).max(12.0) as usize;
    // 角への吸着は、丸い角かどうかを見てから (吸着すると、丸みの両側の直線区間が角まで届いて見える)
    let runs = straight_runs(pts, min_run, prm.tol.min(0.6), &[], false);
    // 丸い角: 角の前後に直線区間があり、その間が ROUND_GAP 点ほど空いていて、間の点が 2 本の直線の交点から ROUND_OFF 以上離れているもの。
    // 尖った角 (細線化で削られた角を戻したもの) は交点を通るので、角のまま残る
    let rounded = |c: usize| {
        let before = runs.iter().filter(|r| r.1 <= c).max_by_key(|r| r.1);
        let after = runs.iter().filter(|r| r.0 >= c).min_by_key(|r| r.0);
        let (Some(&(a0, b)), Some(&(a, b1))) = (before, after) else { return false };
        if !(ROUND_GAP.0..=ROUND_GAP.1).contains(&(a - b)) || !(b < c && c < a) {
            return false;
        }
        let ((c1, d1), (c2, d2)) = (tls(&pts[a0..=b]), tls(&pts[a..=b1]));
        let den = d1.cross(d2);
        if den.abs() < 0.2 {
            return false; // ほぼ平行 (折り返し)
        }
        let x = c1 + d1 * ((c2 - c1).cross(d2) / den);
        pts[b..=a].iter().map(|&q| (q - x).len()).fold(f64::INFINITY, f64::min) > ROUND_OFF
    };
    let corners: Vec<usize> = cuts.iter().copied().filter(|&c| c == 0 || c == n - 1 || !rounded(c)).collect();
    // 角の間がまるごと直線で当たるなら、その中は分けない (傾きの小さい直線の画素の段差を拾わない)
    let span_is_line = |a: usize, b: usize| {
        let c0 = corners.iter().copied().filter(|&c| c <= a).max().unwrap_or(0);
        let c1 = corners.iter().copied().filter(|&c| c >= b).min().unwrap_or(n - 1);
        fit_line(&pts[c0..=c1], prm.tol).is_some()
    };
    let snap = |i: usize| corners.iter().copied().find(|&c| c.abs_diff(i) <= 2).unwrap_or(i);
    let runs: Vec<(usize, usize)> =
        runs.into_iter().map(|(a, b)| (snap(a), snap(b))).filter(|&(a, b)| a < b && !span_is_line(a, b)).collect();
    if !runs.is_empty() {
        cuts = corners;
        cuts.extend(runs.iter().flat_map(|&(a, b)| [a, b]));
        cuts.sort();
        cuts.dedup();
        // 近すぎる区切り (2 点未満) は、前のものに寄せる (両端は残す)
        let mut kept = vec![0];
        for &c in &cuts[1..] {
            if c == n - 1 {
                if n - 1 - kept[kept.len() - 1] < 2 && kept.len() > 1 {
                    kept.pop();
                }
                kept.push(c);
            } else if c - kept[kept.len() - 1] >= 2 {
                kept.push(c);
            }
        }
        cuts = kept;
    }
    let mut segs = Vec::new();
    for w in cuts.windows(2) {
        let pc = &pts[w[0]..=w[1]];
        if pc.len() < 3 || fit_line(pc, prm.tol).is_some() {
            segs.push(Seg::Line(pc[pc.len() - 1]));
        } else {
            fit_cubic(pc, pc[0], pc[pc.len() - 1], end_tangent(pc, false), end_tangent(pc, true), prm.tol, 0, &mut segs);
        }
    }
    let Shape::Path { start, segs } = finalize(pts[0], segs, prm.tol, st) else { unreachable!() };
    (start, segs)
}

fn smooth_closed(pts: &[P], start: usize, prm: &Params, st: &mut Stats) -> Shape {
    let n = pts.len();
    let half = n / 2;
    let a: Vec<P> = (0..=half).map(|t| pts[(start + t) % n]).collect();
    let b: Vec<P> = (half..=n).map(|t| pts[(start + t) % n]).collect();
    let ta = center_tangent(pts, start); // 進行方向
    let tb = center_tangent(pts, (start + half) % n);
    let mut segs = Vec::new();
    fit_cubic(&a, a[0], a[half], ta, tb * -1.0, prm.tol, 0, &mut segs);
    fit_cubic(&b, b[0], b[b.len() - 1], tb, ta * -1.0, prm.tol, 0, &mut segs);
    finalize(pts[start], segs, prm.tol, st)
}

/// ほぼ直線のベジェを Line に、2 次で表せるものを Quad に落とす
fn finalize(start: P, segs: Vec<Seg>, tol: f64, st: &mut Stats) -> Shape {
    let mut cur = start;
    let mut out = Vec::with_capacity(segs.len());
    for s in segs {
        let s = match s {
            Seg::Cubic(c1, c2, e) => {
                let dl = |q: P| dist_to_segment(q, cur, e);
                if dl(c1) < tol * 0.25 && dl(c2) < tol * 0.25 {
                    Seg::Line(e)
                } else {
                    let q1 = (c1 * 3.0 - cur) * 0.5;
                    let q2 = (c2 * 3.0 - e) * 0.5;
                    if (q1 - q2).len() < tol * 0.5 { Seg::Quad((q1 + q2) * 0.5, e) } else { Seg::Cubic(c1, c2, e) }
                }
            }
            other => other,
        };
        match &s {
            Seg::Line(e) => {
                st.lines += 1;
                cur = *e
            }
            Seg::Cubic(_, _, e) => {
                st.cubics += 1;
                cur = *e
            }
            Seg::Quad(_, e) => {
                st.quads += 1;
                cur = *e
            }
        }
        out.push(s);
    }
    Shape::Path { start, segs: out }
}

fn dist_to_segment(q: P, a: P, b: P) -> f64 {
    let ab = b - a;
    let l2 = ab.dot(ab);
    if l2 < 1e-12 {
        return (q - a).len();
    }
    let t = ((q - a).dot(ab) / l2).clamp(0.0, 1.0);
    (q - (a + ab * t)).len()
}

// ---------------------------------------------------------------- 楕円

fn try_ellipse(pts: &[P], area_hint: f64, tol: f64) -> Option<Shape> {
    let n = pts.len();
    if n < 12 {
        return None;
    }
    // 多角形の面積モーメント
    let (mut a, mut cx, mut cy, mut ixx, mut iyy, mut ixy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let (p0, p1) = (pts[i], pts[(i + 1) % n]);
        let c = p0.cross(p1);
        a += c;
        cx += (p0.x + p1.x) * c;
        cy += (p0.y + p1.y) * c;
        ixx += (p0.x * p0.x + p0.x * p1.x + p1.x * p1.x) * c;
        iyy += (p0.y * p0.y + p0.y * p1.y + p1.y * p1.y) * c;
        ixy += (p0.x * p1.y + 2.0 * p0.x * p0.y + 2.0 * p1.x * p1.y + p1.x * p0.y) * c;
    }
    a /= 2.0;
    if a.abs() < 4.0 {
        return None;
    }
    cx /= 6.0 * a;
    cy /= 6.0 * a;
    let sxx = ixx / (12.0 * a) - cx * cx;
    let syy = iyy / (12.0 * a) - cy * cy;
    let sxy = ixy / (24.0 * a) - cx * cy;
    let tr = (sxx + syy) / 2.0;
    let disc = (((sxx - syy) / 2.0).powi(2) + sxy * sxy).sqrt();
    let (l1, l2) = (tr + disc, tr - disc);
    if l2 <= 0.0 {
        return None;
    }
    // 一様な楕円では分散 = 半径^2 / 4
    let (rx, ry) = (2.0 * l1.sqrt(), 2.0 * l2.sqrt());
    let th = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let (cs, sn) = (th.cos(), th.sin());
    let c = p(cx, cy);
    let mut maxe: f64 = 0.0;
    for &q in pts {
        let d = q - c;
        let u = p(d.x * cs + d.y * sn, -d.x * sn + d.y * cs);
        let r = ((u.x / rx).powi(2) + (u.y / ry).powi(2)).sqrt();
        if r < 1e-9 {
            return None;
        }
        maxe = maxe.max(d.len() * (1.0 - 1.0 / r).abs());
    }
    if maxe > tol {
        return None;
    }
    let circle = (rx - ry).abs() < 0.5;
    let rot = if circle { 0.0 } else { th.to_degrees() };
    Some(Shape::Ellipse {
        c,
        rx: if circle { (rx + ry) / 2.0 } else { rx },
        ry: if circle { (rx + ry) / 2.0 } else { ry },
        rot,
        sweep: area_hint > 0.0,
    })
}

// ---------------------------------------------------------------- コーナー

fn turn_angle(pts: &[P], i: usize, k: usize) -> f64 {
    let n = pts.len();
    let a = pts[i] - pts[(i + n - k) % n];
    let b = pts[(i + k) % n] - pts[i];
    let c = (a.dot(b) / (a.len() * b.len()).max(1e-12)).clamp(-1.0, 1.0);
    c.acos().to_degrees()
}

/// 閉多角形の Douglas–Peucker。残った頂点のインデックスを返す。
fn dp_closed(pts: &[P], eps: f64) -> Vec<usize> {
    let n = pts.len();
    let far = (0..n).max_by(|&a, &b| (pts[a] - pts[0]).len().partial_cmp(&(pts[b] - pts[0]).len()).unwrap()).unwrap();
    let mut keep = vec![0, far];
    dp_rec(pts, 0, far, eps, &mut keep);
    dp_rec(pts, far, n, eps, &mut keep);
    keep.sort();
    keep.dedup();
    keep
}

fn dp_rec(pts: &[P], a: usize, b: usize, eps: f64, keep: &mut Vec<usize>) {
    let n = pts.len();
    let (pa, pb) = (pts[a % n], pts[b % n]);
    let mut best = (0.0, 0);
    for i in a + 1..b {
        let d = dist_to_segment(pts[i % n], pa, pb);
        if d > best.0 {
            best = (d, i);
        }
    }
    if best.0 > eps {
        keep.push(best.1 % n);
        dp_rec(pts, a, best.1, eps, keep);
        dp_rec(pts, best.1, b, eps, keep);
    }
}

/// コーナー判定: 頂点の前後 K 点にそれぞれ直線を当て、次の両方を満たすときコーナーとする。
///   - 2 直線のなす角が corner_deg より大きい
///   - 2 直線の交点が実際の境界点の近く (円弧なら交点は外側に離れる)
///
/// 前後 3 点の弦で角度を測るとピクセルの階段に引きずられる。
fn corner_angle(pts: &[P], i: usize, tol: f64) -> Option<f64> {
    let n = pts.len();
    let kk = 8.min(n / 4);
    if kk < 2 {
        return None;
    }
    let back: Vec<P> = (0..=kk).map(|t| pts[(i + n - kk + t) % n]).collect();
    let fwd: Vec<P> = (0..=kk).map(|t| pts[(i + t) % n]).collect();
    let (c1, d1) = tls(&back);
    let (c2, d2) = tls(&fwd);
    let d1 = if d1.dot(back[kk] - back[0]) < 0.0 { d1 * -1.0 } else { d1 };
    let d2 = if d2.dot(fwd[kk] - fwd[0]) < 0.0 { d2 * -1.0 } else { d2 };
    // 両側とも十分まっすぐであること (小さい角丸の円弧を拾わない)
    let lim = (0.6 * tol).max(0.5);
    let res = |pc: &[P], c: P, d: P| pc.iter().map(|&q| (q - c).cross(d).abs()).fold(0.0, f64::max);
    if res(&back, c1, d1) > lim || res(&fwd, c2, d2) > lim {
        return None;
    }
    let ang = d1.dot(d2).clamp(-1.0, 1.0).acos().to_degrees();
    let den = d1.cross(d2);
    if den.abs() < 1e-6 {
        return None;
    }
    let q = c1 + d1 * ((c2 - c1).cross(d2) / den);
    ((q - pts[i]).len() < tol + 0.75).then_some(ang)
}

fn find_corners(pts: &[P], dp: &[usize], prm: &Params, k: usize) -> Vec<usize> {
    let n = pts.len();
    let m = dp.len();
    let gap = |a: usize, b: usize| if b > a { b - a } else { b + n - a };
    let cand: Vec<(usize, f64)> = (0..m)
        .filter_map(|j| {
            let i = dp[j];
            let a = corner_angle(pts, i, prm.tol)?;
            // 円弧は DP で短い辺に刻まれる。両隣の DP 辺が短い頂点は、鋭い角でなければコーナーにしない
            let short = gap(dp[(j + m - 1) % m], i).min(gap(i, dp[(j + 1) % m])) < 8;
            (a > prm.corner_deg && (!short || a > 80.0)).then_some((i, a))
        })
        .collect();
    // 近接する候補は角度最大のものだけ残す (非極大抑制)
    cand.iter()
        .filter(|&&(i, a)| {
            !cand.iter().any(|&(j, b)| {
                let d = (i as isize - j as isize).unsigned_abs();
                let d = d.min(n - d);
                j != i && d <= k && (b > a || (b == a && j < i))
            })
        })
        .map(|&(i, _)| i)
        .collect()
}

// ---------------------------------------------------------------- 直線

/// 全最小二乗 (TLS): (重心, 単位方向)
fn tls(pc: &[P]) -> (P, P) {
    let n = pc.len() as f64;
    let c = pc.iter().fold(p(0.0, 0.0), |s, &q| s + q) * (1.0 / n);
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for &q in pc {
        let d = q - c;
        sxx += d.x * d.x;
        syy += d.y * d.y;
        sxy += d.x * d.y;
    }
    let th = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    (c, p(th.cos(), th.sin()))
}

/// 全最小二乗 (TLS) で直線を当て、最大距離が tol 未満なら (重心, 方向) を返す
pub(crate) fn fit_line(pc: &[P], tol: f64) -> Option<(P, P)> {
    let n = pc.len() as f64;
    let c = pc.iter().fold(p(0.0, 0.0), |s, &q| s + q) * (1.0 / n);
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for &q in pc {
        let d = q - c;
        sxx += d.x * d.x;
        syy += d.y * d.y;
        sxy += d.x * d.y;
    }
    let th = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let dir = p(th.cos(), th.sin());
    let maxd = |d: P| pc.iter().map(|&q| (q - c).cross(d).abs()).fold(0.0, f64::max);
    // ほぼ水平/垂直なら軸に吸着 (h/v コマンドで短く書け、見た目も揃う)
    let snap = if dir.x.abs() > dir.y.abs() { p(dir.x.signum(), 0.0) } else { p(0.0, dir.y.signum()) };
    if dir.cross(snap).abs() < 1.5f64.to_radians().sin() && maxd(snap) < tol {
        return Some((c, snap));
    }
    (maxd(dir) < tol).then_some((c, dir))
}

/// 「直線区間」の判定。誤差内に収まるだけだと緩い円弧の弦も通ってしまうので、
/// 残差がほぼ 0 か、残差の符号が何度も入れ替わる (=階段状のノイズ) ことを要求する。
/// 円弧の弦では残差が「中央 +、両端 -」と偏り、符号変化が 2 回程度しかない。
/// flat は「残差がほぼ 0」とみなす上限
fn is_straight_run(run: &[P], tol: f64, flat: f64) -> bool {
    let Some((c, d)) = fit_line(run, tol) else { return false };
    let r: Vec<f64> = run.iter().map(|&q| (q - c).cross(d)).collect();
    let maxr = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if maxr < flat {
        return true;
    }
    let mut changes = 0;
    let mut last = 0.0;
    for &v in &r {
        if v.abs() < 0.1 {
            continue;
        }
        if last != 0.0 && v.signum() != last {
            changes += 1;
        }
        last = v.signum();
    }
    changes >= 4
}

/// potrace の「最長直線部分列」に近い考え方:
/// 各始点から直線のまま伸ばせる最大長を求め、長い順に重ならないものを採用する。
/// 戻り値は (始点, 終点) のインデックス対。closed でなければ (開いた曲線)、端をまたぐ区間は作らない。
fn straight_runs(pts: &[P], min_run: usize, delta: f64, corners: &[usize], closed: bool) -> Vec<(usize, usize)> {
    let n = pts.len();
    if n < if closed { 2 * min_run } else { min_run + 1 } {
        return vec![];
    }
    let ok = |a: usize, len: usize| {
        let run: Vec<P> = (0..=len).map(|t| pts[(a + t) % n]).collect();
        // 開いた曲線 (線の中心線) は均した骨格なので、本当の直線の残差はごく小さい。
        // 0.35px まで許すと、半径 50px ほどの緩い弧の一部も直線区間になってしまう
        is_straight_run(&run, delta, if closed { 0.35 } else { 0.15 })
    };
    let mut cand = Vec::new();
    for a in 0..n {
        let maxlen = if closed { n - 2 } else { n - 1 - a };
        if maxlen < min_run || !ok(a, min_run) {
            continue;
        }
        // 倍々で伸ばしてから二分探索
        let (mut lo, mut hi) = (min_run, min_run);
        loop {
            if hi >= maxlen {
                break;
            }
            let nx = (hi * 2).min(maxlen);
            if ok(a, nx) {
                lo = nx;
                hi = nx;
            } else {
                hi = nx;
                break;
            }
        }
        while hi > lo + 1 {
            let mid = (lo + hi) / 2;
            if ok(a, mid) { lo = mid } else { hi = mid }
        }
        cand.push((a, lo));
    }
    cand.sort_by_key(|&(a, len)| (std::cmp::Reverse(len), a));
    let mut interior = vec![false; n];
    let mut out = Vec::new();
    for (a, len) in cand {
        if (0..=len).any(|t| interior[(a + t) % n]) {
            continue;
        }
        for t in 1..len {
            interior[(a + t) % n] = true;
        }
        // コーナーの近く (±2) の端点はコーナーに寄せる
        let snap = |i: usize| {
            corners
                .iter()
                .copied()
                .find(|&c| {
                    let d = (c as isize - i as isize).unsigned_abs();
                    d.min(n - d) <= 2
                })
                .unwrap_or(i)
        };
        out.push((snap(a), snap((a + len) % n)));
    }
    out
}

// ---------------------------------------------------------------- Schneider

fn end_tangent(pc: &[P], at_end: bool) -> P {
    let k = 3.min(pc.len() - 1).max(1);
    if at_end { (pc[pc.len() - 1 - k] - pc[pc.len() - 1]).norm() } else { (pc[k] - pc[0]).norm() }
}

fn center_tangent(pts: &[P], i: usize) -> P {
    let n = pts.len();
    let k = 2.min(n / 4).max(1);
    (pts[(i + k) % n] - pts[(i + n - k) % n]).norm()
}

fn bez(c: &[P; 4], t: f64) -> P {
    let mt = 1.0 - t;
    c[0] * (mt * mt * mt) + c[1] * (3.0 * mt * mt * t) + c[2] * (3.0 * mt * t * t) + c[3] * (t * t * t)
}
fn bez_d1(c: &[P; 4], t: f64) -> P {
    let mt = 1.0 - t;
    (c[1] - c[0]) * (3.0 * mt * mt) + (c[2] - c[1]) * (6.0 * mt * t) + (c[3] - c[2]) * (3.0 * t * t)
}
fn bez_d2(c: &[P; 4], t: f64) -> P {
    (c[2] - c[1] * 2.0 + c[0]) * (6.0 * (1.0 - t)) + (c[3] - c[2] * 2.0 + c[1]) * (6.0 * t)
}

fn chord_params(d: &[P]) -> Vec<f64> {
    let mut u = vec![0.0; d.len()];
    for i in 1..d.len() {
        u[i] = u[i - 1] + (d[i] - d[i - 1]).len();
    }
    let total = u[d.len() - 1].max(1e-12);
    u.iter_mut().for_each(|v| *v /= total);
    u
}

/// Graphics Gems の generate_bezier: 端点と接線方向を固定し、接線長 α を最小二乗で求める
fn gen_bezier(d: &[P], u: &[f64], p0: P, p3: P, t1: P, t2: P) -> [P; 4] {
    let (mut c00, mut c01, mut c11, mut x0, mut x1) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (i, &t) in u.iter().enumerate() {
        let mt = 1.0 - t;
        let (b0, b1, b2, b3) = (mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t);
        let a0 = t1 * b1;
        let a1 = t2 * b2;
        c00 += a0.dot(a0);
        c01 += a0.dot(a1);
        c11 += a1.dot(a1);
        let tmp = d[i] - (p0 * (b0 + b1) + p3 * (b2 + b3));
        x0 += a0.dot(tmp);
        x1 += a1.dot(tmp);
    }
    let det = c00 * c11 - c01 * c01;
    let seg = (p3 - p0).len();
    let (mut al, mut ar) = if det.abs() > 1e-12 { ((x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det) } else { (0.0, 0.0) };
    if al < 1e-6 * seg || ar < 1e-6 * seg || al > 3.0 * seg || ar > 3.0 * seg {
        al = seg / 3.0;
        ar = seg / 3.0;
    }
    [p0, p0 + t1 * al, p3 + t2 * ar, p3]
}

fn max_error(d: &[P], c: &[P; 4], u: &[f64]) -> (f64, usize) {
    let mut best = (0.0, d.len() / 2);
    for i in 1..d.len() - 1 {
        let e = (bez(c, u[i]) - d[i]).len();
        if e > best.0 {
            best = (e, i);
        }
    }
    best
}

/// 区間 d を 3 次ベジェで近似し、誤差が tol を超えたら最大誤差点で分割して再帰
#[allow(clippy::too_many_arguments)]
fn fit_cubic(d: &[P], p0: P, p3: P, t1: P, t2: P, tol: f64, depth: u32, out: &mut Vec<Seg>) {
    if d.len() <= 2 || depth > 12 {
        let dist = (p3 - p0).len() / 3.0;
        out.push(Seg::Cubic(p0 + t1 * dist, p3 + t2 * dist, p3));
        return;
    }
    let mut u = chord_params(d);
    let mut c = gen_bezier(d, &u, p0, p3, t1, t2);
    let (mut err, mut split) = max_error(d, &c, &u);
    if err < tol {
        out.push(Seg::Cubic(c[1], c[2], c[3]));
        return;
    }
    if err < tol * 4.0 {
        // Newton 法でパラメータ u を再推定
        for _ in 0..4 {
            for i in 0..d.len() {
                let q = bez(&c, u[i]) - d[i];
                let q1 = bez_d1(&c, u[i]);
                let q2 = bez_d2(&c, u[i]);
                let den = q1.dot(q1) + q.dot(q2);
                if den.abs() > 1e-12 {
                    u[i] = (u[i] - q.dot(q1) / den).clamp(0.0, 1.0);
                }
            }
            c = gen_bezier(d, &u, p0, p3, t1, t2);
            (err, split) = max_error(d, &c, &u);
            if err < tol {
                out.push(Seg::Cubic(c[1], c[2], c[3]));
                return;
            }
        }
    }
    let split = split.clamp(1, d.len() - 2);
    let k = 2.min(split).min(d.len() - 1 - split);
    let tc = (d[split - k] - d[split + k]).norm(); // 後ろ向き
    let ps = d[split];
    fit_cubic(&d[..=split], p0, ps, t1, tc, tol, depth + 1, out);
    fit_cubic(&d[split..], ps, p3, tc * -1.0, t2, tol, depth + 1, out);
}

/// 区間 d を 1 本の 3 次ベジェで近似する (分割しない)。refine の統合候補づくりに使う。
/// 戻り値は (制御点, 最大誤差)
pub fn fit_one_cubic(d: &[P], p0: P, p3: P, t1: P, t2: P) -> ([P; 4], f64) {
    if d.len() < 3 {
        let dist = (p3 - p0).len() / 3.0;
        return ([p0, p0 + t1 * dist, p3 + t2 * dist, p3], 0.0);
    }
    let mut u = chord_params(d);
    let mut c = gen_bezier(d, &u, p0, p3, t1, t2);
    for _ in 0..6 {
        for i in 0..d.len() {
            let q = bez(&c, u[i]) - d[i];
            let q1 = bez_d1(&c, u[i]);
            let q2 = bez_d2(&c, u[i]);
            let den = q1.dot(q1) + q.dot(q2);
            if den.abs() > 1e-12 {
                u[i] = (u[i] - q.dot(q1) / den).clamp(0.0, 1.0);
            }
        }
        c = gen_bezier(d, &u, p0, p3, t1, t2);
    }
    let err = (0..d.len()).map(|i| (bez(&c, u[i]) - d[i]).len()).fold(0.0, f64::max);
    (c, err)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 角の丸い折れ線 (直線・半径 4 の 4 分円・直線) を開いた曲線として当てはめると、直線の区間と、角の丸みの区間に分かれる。
    /// 区間の境目は、直線と円弧の境目 (20,0) と (24,4) の近く
    #[test]
    fn fit_open_splits_rounded_corner_from_straight_runs() {
        let mut pts: Vec<P> = (0..20).map(|x| p(x as f64, 0.0)).collect();
        pts.extend((0..6).map(|k| {
            let a = -std::f64::consts::FRAC_PI_2 + std::f64::consts::FRAC_PI_2 * k as f64 / 6.0;
            p(20.0 + 4.0 * a.cos(), 4.0 + 4.0 * a.sin())
        }));
        pts.extend((4..=24).map(|y| p(24.0, y as f64)));
        let prm = Params { tol: 1.0, corner_deg: 50.0 };
        let (start, segs) = fit_open(&pts, &prm, &mut Stats::default());
        let mut ends = vec![start];
        ends.extend(segs.iter().map(|s| match s {
            Seg::Line(e) | Seg::Quad(_, e) | Seg::Cubic(_, _, e) => *e,
        }));
        for q in [p(20.0, 0.0), p(24.0, 4.0)] {
            let d = ends.iter().map(|&e| (e - q).len()).fold(f64::INFINITY, f64::min);
            assert!(d < 2.0, "{q:?} から {d:.2} ({segs:?})");
        }
        assert!(matches!(segs.first(), Some(Seg::Line(_))) && matches!(segs.last(), Some(Seg::Line(_))), "{segs:?}");
    }

    /// 尖った角 (丸みなし) の折れ線は、角で分かれた直線 2 本のまま
    #[test]
    fn fit_open_keeps_sharp_corner() {
        let mut pts: Vec<P> = (0..=24).map(|x| p(x as f64, 0.0)).collect();
        pts.extend((1..=24).map(|y| p(24.0, y as f64)));
        let prm = Params { tol: 1.0, corner_deg: 50.0 };
        let (_, segs) = fit_open(&pts, &prm, &mut Stats::default());
        assert!(matches!(segs.as_slice(), [Seg::Line(a), Seg::Line(_)] if (*a - p(24.0, 0.0)).len() < 1e-9), "{segs:?}");
    }
}
