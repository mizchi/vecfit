//! 線画の抽出: 色レイヤのマスクから、細く長い連結成分を「中心線 + 太さ」(SVG の stroke) に置き換える。
//!
//! 塗りのままだと、太さ w・長さ L の線は両側の輪郭 (長さ 2L) で書くことになる。
//! 中心線なら長さ L の開いたパス 1 本と stroke-width で済み、端も丸く (stroke-linecap="round") なる。
//!
//! 手順 (連結成分ごと):
//! 1. 距離変換で太さの上限を確かめる (太い塊は塗りのまま)
//! 2. Zhang–Suen の細線化で骨格を作り、8 近傍で最小の骨格に整える
//! 3. 骨格をグラフにする (端点・分岐点の間の画素列が辺)。短いひげ (spur) を刈り、分岐が消えた点で辺をつなぐ
//! 4. 辺ごとに中心線を開いた曲線として当てはめる (fit::fit_open)
//! 5. 太さを振って描画し、元の成分との IoU が最大の太さを選ぶ。IoU が足りなければ塗りのまま
//!
//! 太さは成分ごとに 1 つ (入り抜きのある線は平均の太さになる)。

use crate::fit::{self, P, Params, Seg, Stats, p};

/// 線画の 1 本。color はレイヤの色を使う
#[derive(Clone, Debug)]
pub struct Stroke {
    pub start: P,
    pub segs: Vec<Seg>,
    pub width: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct StrokeOpts {
    /// これより太い成分は線にしない [px]
    pub max_width: f64,
    /// 線にした描画と元の成分の IoU の下限
    pub min_iou: f64,
    /// 線にした描画と元の成分の、はみ出し・欠けの最大の幅の上限は max(max_dev [px], max_dev_ratio × 太さ)。
    /// 先が尖った線や、別の色の下にもぐる線の端 (丸い端では表せず、太さの半分ほどずれる) を塗りのまま残す。
    /// 曲がり角の丸めなど、太さに比例して仕上げで詰められるずれは通す
    pub max_dev: f64,
    pub max_dev_ratio: f64,
}

impl Default for StrokeOpts {
    fn default() -> Self {
        StrokeOpts { max_width: 32.0, min_iou: 0.8, max_dev: 2.5, max_dev_ratio: 0.35 }
    }
}

/// 8 近傍 (時計回り、上から)
const NB: [(i32, i32); 8] = [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)];

/// 局所格子 (成分の外接矩形に 1 画素の余白)
struct Grid {
    x0: i32,
    y0: i32,
    w: usize,
    h: usize,
}

impl Grid {
    fn at(&self, m: &[bool], x: i32, y: i32) -> bool {
        x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h && m[y as usize * self.w + x as usize]
    }
    fn neighbors(&self, m: &[bool], x: i32, y: i32) -> [bool; 8] {
        NB.map(|(dx, dy)| self.at(m, x + dx, y + dy))
    }
}

/// Zhang–Suen の細線化
fn thin(m: &mut [bool], g: &Grid) {
    loop {
        let mut changed = false;
        for step in 0..2 {
            let mut del = Vec::new();
            for y in 0..g.h as i32 {
                for x in 0..g.w as i32 {
                    if !g.at(m, x, y) {
                        continue;
                    }
                    let n = g.neighbors(m, x, y);
                    let b = n.iter().filter(|&&v| v).count();
                    let a = (0..8).filter(|&i| !n[i] && n[(i + 1) % 8]).count();
                    let (p2, p4, p6, p8) = (n[0], n[2], n[4], n[6]);
                    let ok = if step == 0 { !(p2 && p4 && p6) && !(p4 && p6 && p8) } else { !(p2 && p4 && p8) && !(p2 && p6 && p8) };
                    if (2..=6).contains(&b) && a == 1 && ok {
                        del.push(y as usize * g.w + x as usize);
                    }
                }
            }
            changed |= !del.is_empty();
            for i in del {
                m[i] = false;
            }
        }
        if !changed {
            break;
        }
    }
}

/// 8 近傍で冗長な画素 (消しても周りの骨格画素どうしが 8 連結のまま) を消し、1 画素幅の骨格にする。
/// 階段の角や 2×2 の塊が分岐点に見えるのを防ぐ
fn minimal(m: &mut [bool], g: &Grid) {
    loop {
        let mut changed = false;
        for y in 0..g.h as i32 {
            for x in 0..g.w as i32 {
                if !g.at(m, x, y) {
                    continue;
                }
                let n = g.neighbors(m, x, y);
                let on: Vec<usize> = (0..8).filter(|&i| n[i]).collect();
                if on.len() < 2 {
                    continue;
                }
                // 近傍の骨格画素が、中心を通らずに 8 連結か
                let mut seen = vec![on[0]];
                let mut k = 0;
                while k < seen.len() {
                    let (ax, ay) = NB[seen[k]];
                    for &j in &on {
                        let (bx, by) = NB[j];
                        if !seen.contains(&j) && (ax - bx).abs() <= 1 && (ay - by).abs() <= 1 {
                            seen.push(j);
                        }
                    }
                    k += 1;
                }
                if seen.len() == on.len() {
                    m[y as usize * g.w + x as usize] = false;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// 骨格の辺 (端点・分岐点の間の画素列。両端を含む)
struct Edge {
    px: Vec<(i32, i32)>,
}

/// 骨格をグラフの辺に分ける。分岐のない輪は始点に戻る辺にする
fn edges(m: &[bool], g: &Grid) -> Vec<Edge> {
    let deg = |x: i32, y: i32| g.neighbors(m, x, y).iter().filter(|&&v| v).count();
    let is_node = |x: i32, y: i32| deg(x, y) != 2;
    let mut used = vec![false; m.len()];
    let idx = |x: i32, y: i32| y as usize * g.w + x as usize;
    let mut out = Vec::new();
    let walk = |sx: i32, sy: i32, nx: i32, ny: i32, used: &mut Vec<bool>| -> Vec<(i32, i32)> {
        let mut px = vec![(sx, sy), (nx, ny)];
        let (mut prev, mut cur) = ((sx, sy), (nx, ny));
        while !is_node(cur.0, cur.1) && !used[idx(cur.0, cur.1)] {
            used[idx(cur.0, cur.1)] = true;
            let next = NB.iter().map(|&(dx, dy)| (cur.0 + dx, cur.1 + dy)).find(|&q| q != prev && g.at(m, q.0, q.1));
            let Some(next) = next else { break };
            if next == (sx, sy) && px.len() > 2 {
                px.push(next);
                break;
            }
            px.push(next);
            prev = cur;
            cur = next;
        }
        px
    };
    for y in 0..g.h as i32 {
        for x in 0..g.w as i32 {
            if !g.at(m, x, y) || !is_node(x, y) {
                continue;
            }
            for (dx, dy) in NB {
                let (nx, ny) = (x + dx, y + dy);
                if !g.at(m, nx, ny) || used[idx(nx, ny)] {
                    continue;
                }
                // 隣り合う分岐点どうし (長さ 1 の辺) は、両側の線の丸い端で覆われるので辺にしない
                if is_node(nx, ny) {
                    continue;
                }
                out.push(Edge { px: walk(x, y, nx, ny, &mut used) });
            }
        }
    }
    // 残りは分岐のない輪
    for y in 0..g.h as i32 {
        for x in 0..g.w as i32 {
            if g.at(m, x, y) && !used[idx(x, y)] && !is_node(x, y) {
                used[idx(x, y)] = true;
                let next = NB.iter().map(|&(dx, dy)| (x + dx, y + dy)).find(|&q| g.at(m, q.0, q.1));
                if let Some((nx, ny)) = next {
                    let mut e = walk(x, y, nx, ny, &mut used);
                    if e.last() != Some(&(x, y)) {
                        e.push((x, y));
                    }
                    out.push(Edge { px: e });
                }
            }
        }
    }
    out
}

/// 短いひげを刈り、分岐が 2 本だけになった点で辺をつなぐ
fn prune(mut es: Vec<Edge>, spur: f64) -> Vec<Edge> {
    let ends = |es: &[Edge], q: (i32, i32)| es.iter().filter(|e| e.px[0] == q || *e.px.last().unwrap() == q).count();
    loop {
        // ひげ: 片端が行き止まり (その点に他の辺が無い)、もう片端が分岐点で、短い
        let spur_at = (0..es.len()).find(|&i| {
            let e = &es[i];
            let (a, b) = (e.px[0], *e.px.last().unwrap());
            a != b && (e.px.len() as f64) < spur && ((ends(&es, a) == 1 && ends(&es, b) >= 3) || (ends(&es, b) == 1 && ends(&es, a) >= 3))
        });
        let Some(i) = spur_at else { break };
        es.remove(i);
    }
    // 2 本だけが接する点で連結する
    loop {
        let mut joined = false;
        'outer: for i in 0..es.len() {
            // 終点が、ちょうど 2 本の辺の端になっている辺だけを延ばす (辺ごとに 1 回だけ数える)
            let q = *es[i].px.last().unwrap();
            if q == es[i].px[0] || ends(&es, q) != 2 {
                continue;
            }
            for j in 0..es.len() {
                if i == j {
                    continue;
                }
                let (fj, lj) = (es[j].px[0], *es[j].px.last().unwrap());
                if fj == q || lj == q {
                    let mut tail = es[j].px.clone();
                    if lj == q {
                        tail.reverse();
                    }
                    es.remove(j);
                    let i = if j < i { i - 1 } else { i };
                    es[i].px.extend(tail.into_iter().skip(1));
                    joined = true;
                    break 'outer;
                }
            }
        }
        if !joined {
            break;
        }
    }
    es
}

/// 画素列を中心座標の点列にし、前後 2 点との平均で階段を均す (開いた線の端点は動かさない)
fn smooth(px: &[(i32, i32)], g: &Grid) -> Vec<P> {
    let pts: Vec<P> = px.iter().map(|&(x, y)| p((x + g.x0) as f64 + 0.5, (y + g.y0) as f64 + 0.5)).collect();
    let n = pts.len();
    if n > 4 && px[0] == px[n - 1] {
        // 輪: 最後の点 (= 最初の点) を除いて巡回で均し、最後に閉じる
        let m = n - 1;
        let mut out: Vec<P> = (0..m).map(|i| (0..5).fold(p(0.0, 0.0), |s, k| s + pts[(i + m + k - 2) % m]) * 0.2).collect();
        out.push(out[0]);
        return out;
    }
    (0..n)
        .map(|i| {
            let r = 2.min(i).min(n - 1 - i);
            pts[i - r..=i + r].iter().fold(p(0.0, 0.0), |s, &q| s + q) * (1.0 / (2 * r + 1) as f64)
        })
        .collect()
}

/// 線を局所格子で描き、塗られた画素 (輝度 < 0.5) のマスクを返す
fn rasterize(strokes: &[Stroke], width: f64, g: &Grid) -> Vec<bool> {
    let mut pw = crate::svgout::PathWriter::new(2, 0.0);
    for s in strokes {
        pw.open(s.start, &s.segs);
    }
    let svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="{} {} {} {}"><rect x="-1e5" y="-1e5" width="2e5" height="2e5" fill="#fff"/><path fill="none" stroke="#000" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round" d="{}"/></svg>"##,
        g.x0, g.y0, g.w, g.h, pw.d
    );
    crate::render(&svg, g.w as u32, g.h as u32).iter().map(|c| (c[0] as u32 + c[1] as u32 + c[2] as u32) < 384).collect()
}

/// a と b の食い違う画素の、相手の形からの距離の最大
fn max_dev(a: &[bool], b: &[bool], w: usize, h: usize) -> f64 {
    let (Some(da), Some(db)) = (crate::eval::distance_to(a, w, h), crate::eval::distance_to(b, w, h)) else { return f64::INFINITY };
    (0..a.len()).filter(|&i| a[i] != b[i]).map(|i| if a[i] { db[i] } else { da[i] }).fold(0.0, f64::max)
}

fn iou(a: &[bool], b: &[bool]) -> f64 {
    let (mut i, mut u) = (0usize, 0usize);
    for (&x, &y) in a.iter().zip(b) {
        i += (x && y) as usize;
        u += (x || y) as usize;
    }
    if u == 0 { 0.0 } else { i as f64 / u as f64 }
}

/// 成分 1 つを線にしてみる。線にできれば (線, 太さ, IoU)
fn try_component(px: &[usize], w: usize, prm: &Params, o: &StrokeOpts, st: &mut Stats) -> Option<(Vec<Stroke>, f64)> {
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
    for &i in px {
        let (x, y) = (i % w, i / w);
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
    }
    let g = Grid { x0: x0 as i32 - 1, y0: y0 as i32 - 1, w: x1 - x0 + 3, h: y1 - y0 + 3 };
    let mut local = vec![false; g.w * g.h];
    for &i in px {
        let (x, y) = (i % w - x0 + 1, i / w - y0 + 1);
        local[y * g.w + x] = true;
    }
    // 太さの上限: 内側の画素から外側の画素までの距離の最大
    let outside: Vec<bool> = local.iter().map(|v| !v).collect();
    let dt = crate::eval::distance_to(&outside, g.w, g.h)?;
    let max_dt = local.iter().zip(&dt).filter(|(v, _)| **v).map(|(_, d)| *d).fold(0.0, f64::max);
    if 2.0 * max_dt - 1.0 > o.max_width {
        return None;
    }
    let mut sk = local.clone();
    thin(&mut sk, &g);
    minimal(&mut sk, &g);
    let mut dts: Vec<f64> = sk.iter().zip(&dt).filter(|(v, _)| **v).map(|(_, d)| *d).collect();
    if dts.len() < 3 {
        return None;
    }
    dts.sort_by(f64::total_cmp);
    let w0 = (2.0 * dts[dts.len() / 2] - 1.0).max(1.0);
    // 細長くない (骨格の長さが太さの 3 倍に満たない) 成分は、点や塊なので塗りのまま
    if (dts.len() as f64) < 3.0 * w0 {
        return None;
    }
    let es = prune(edges(&sk, &g), w0.max(3.0));
    let mut st_local = Stats::default();
    let strokes: Vec<Stroke> = es
        .iter()
        .filter(|e| e.px.len() >= 2)
        .map(|e| {
            let pts = smooth(&e.px, &g);
            let (start, segs) = fit::fit_open(&pts, prm, &mut st_local);
            Stroke { start, segs, width: w0 }
        })
        .collect();
    if strokes.is_empty() {
        return None;
    }
    // 太さを振って、元の成分に最も重なるものを選ぶ
    let mut best = (0.0, w0);
    for k in -6..=6 {
        let wd = w0 + 0.25 * k as f64;
        if wd < 1.0 {
            continue;
        }
        let v = iou(&rasterize(&strokes, wd, &g), &local);
        if v > best.0 {
            best = (v, wd);
        }
    }
    if best.0 < o.min_iou {
        return None;
    }
    let drawn = rasterize(&strokes, best.1, &g);
    if max_dev(&drawn, &local, g.w, g.h) > o.max_dev.max(o.max_dev_ratio * best.1) {
        return None;
    }
    st.lines += st_local.lines;
    st.cubics += st_local.cubics;
    st.quads += st_local.quads;
    Some((strokes.into_iter().map(|s| Stroke { width: best.1, ..s }).collect(), best.0))
}

/// マスクから線にできる連結成分 (8 近傍) を取り出す。戻り値は (線, 線にした画素を除いたマスク)
pub fn extract(mask: &[bool], w: usize, h: usize, prm: &Params, o: &StrokeOpts, st: &mut Stats) -> (Vec<Stroke>, Vec<bool>) {
    let mut rest = mask.to_vec();
    let mut seen = vec![false; mask.len()];
    let mut out = Vec::new();
    for s in 0..mask.len() {
        if !mask[s] || seen[s] {
            continue;
        }
        let mut comp = vec![s];
        seen[s] = true;
        let mut k = 0;
        while k < comp.len() {
            let (x, y) = ((comp[k] % w) as i32, (comp[k] / w) as i32);
            for (dx, dy) in NB {
                let (nx, ny) = (x + dx, y + dy);
                if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                    let j = ny as usize * w + nx as usize;
                    if mask[j] && !seen[j] {
                        seen[j] = true;
                        comp.push(j);
                    }
                }
            }
            k += 1;
        }
        if let Some((strokes, _)) = try_component(&comp, w, prm, o, st) {
            for &i in &comp {
                rest[i] = false;
            }
            out.extend(strokes);
        }
    }
    (out, rest)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 太さ 5 の曲がった線を描いて抽出すると、1 本の線になり、太さと位置が合う
    #[test]
    fn extracts_curved_line_with_width() {
        let (w, h) = (80, 60);
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 60"><rect width="80" height="60" fill="#fff"/><path d="M10 45C25 5 55 5 70 45" fill="none" stroke="#000" stroke-width="5" stroke-linecap="round"/></svg>"##;
        let mask: Vec<bool> = crate::render(svg, w, h).iter().map(|c| c[0] < 128).collect();
        let prm = Params { tol: 1.0, corner_deg: 50.0 };
        let (strokes, rest) = extract(&mask, w as usize, h as usize, &prm, &StrokeOpts::default(), &mut Stats::default());
        assert_eq!(strokes.len(), 1, "{strokes:?}");
        assert!((strokes[0].width - 5.0).abs() <= 0.75, "{}", strokes[0].width);
        assert!(!rest.iter().any(|&v| v));
        // 端点は元の線の端点 (10,45), (70,45) から太さの半分程度まで
        let s = &strokes[0];
        let end = match s.segs.last().unwrap() {
            Seg::Line(e) | Seg::Quad(_, e) | Seg::Cubic(_, _, e) => *e,
        };
        let (a, b) = if s.start.x < end.x { (s.start, end) } else { (end, s.start) };
        assert!((a - p(10.0, 45.0)).len() < 3.5 && (b - p(70.0, 45.0)).len() < 3.5, "{a:?} {b:?}");
    }

    /// 太い塊 (円) は線にしない
    #[test]
    fn keeps_blobs_as_fills() {
        let (w, h) = (60, 60);
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 60 60"><rect width="60" height="60" fill="#fff"/><circle cx="30" cy="30" r="20"/></svg>"##;
        let mask: Vec<bool> = crate::render(svg, w, h).iter().map(|c| c[0] < 128).collect();
        let prm = Params { tol: 1.0, corner_deg: 50.0 };
        let (strokes, rest) = extract(&mask, w as usize, h as usize, &prm, &StrokeOpts::default(), &mut Stats::default());
        assert!(strokes.is_empty());
        assert_eq!(rest, mask);
    }

    /// T 字は、ひげを刈ったうえで 2 本 (または 3 本) の線になり、成分全体を覆う
    #[test]
    fn extracts_junctions() {
        let (w, h) = (70, 60);
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 70 60"><rect width="70" height="60" fill="#fff"/><path d="M8 12H62M35 12V52" fill="none" stroke="#000" stroke-width="4" stroke-linecap="round"/></svg>"##;
        let mask: Vec<bool> = crate::render(svg, w, h).iter().map(|c| c[0] < 128).collect();
        let prm = Params { tol: 1.0, corner_deg: 50.0 };
        let (strokes, _) = extract(&mask, w as usize, h as usize, &prm, &StrokeOpts::default(), &mut Stats::default());
        assert!((2..=3).contains(&strokes.len()), "{strokes:?}");
    }
}
