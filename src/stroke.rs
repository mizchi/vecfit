//! 線画の抽出: 色レイヤのマスクから、細く長い連結成分を「中心線 + 太さ」(SVG の stroke) に置き換える。
//!
//! 塗りのままだと、太さ w・長さ L の線は両側の輪郭 (長さ 2L) で書くことになる。
//! 中心線なら長さ L の開いたパス 1 本と stroke-width で済み、端も丸く (stroke-linecap="round") なる。
//!
//! 手順 (連結成分ごと):
//! 1. 距離変換で太さの上限を確かめる (太い塊は塗りのまま)
//! 2. Zhang–Suen の細線化で骨格を作り、8 近傍で最小の骨格に整える
//! 3. 骨格をグラフにする (端点・分岐点の間の画素列が辺)。短いひげ (spur) を刈り、分岐が消えた点で辺をつなぐ
//! 4. 細線化で縮んだ所を戻す: 面取りされた角を 2 直線の交点に戻し (sharpen)、
//!    行き止まりと分岐点で止まった端を延ばす (extend_ends)。閉じた線は角から始まるように回す
//! 5. 辺ごとに中心線を開いた曲線として当てはめる (fit::fit_open)
//! 6. 太さを振って描画し、元の成分との IoU が最大の太さを選ぶ。一致度 (隣の画素までの食い違いを数えない IoU) が
//!    足りない、ずれが大きい、細い線に尖った先がある、のどれかなら塗りのまま
//!
//! 太さは成分ごとに 1 つ (入り抜きのある線は平均の太さになる)。

use crate::fit::{self, P, Params, Seg, Stats, p};

/// 線画の 1 本。color はレイヤの色を使う
#[derive(Clone, Debug)]
pub struct Stroke {
    pub start: P,
    pub segs: Vec<Seg>,
    pub width: f64,
    /// 閉じた線 (輪): 終点は始点と同じ点。仕上げ・簡約でも離さない
    /// (離れると始点の近くで線が重なり、重なった区間はどちらを動かしても描画が変わりにくく、そこで止まる)
    pub closed: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct StrokeOpts {
    /// これより太い成分は線にしない [px]
    pub max_width: f64,
    /// 線にした描画と元の成分の一致度 (agreement: 隣の画素までの食い違いを一致と数えた IoU) の下限
    pub min_agree: f64,
    /// 線にした描画と元の成分の、はみ出し・欠けの最大の幅の上限は max(max_dev [px], max_dev_ratio × 太さ)。
    /// 先が尖った線や、別の色の下にもぐる線の端 (丸い端では表せず、太さの半分ほどずれる) を塗りのまま残す。
    /// 曲がり角の丸めなど、太さに比例して仕上げで詰められるずれは通す
    pub max_dev: f64,
    pub max_dev_ratio: f64,
    /// 短い成分 (骨格の長さが太さの 3 倍未満) を線にするときの、はみ出し・欠けの最大の幅の上限 [px]
    pub max_dev_short: f64,
    /// 尖った先のある細い線も線にする (先は丸くなる)
    pub tapered: bool,
    /// 覆えない画素が離れている成分も、線と塗りの残りに分ける (extract_parts の Partial)。
    /// 成分ごと塗りに戻すのと比べるのは目標モードの簡約なので、目標モードのときだけ使う
    pub partial: bool,
}

impl Default for StrokeOpts {
    fn default() -> Self {
        StrokeOpts {
            max_width: 32.0,
            min_agree: 0.95,
            max_dev: 2.5,
            max_dev_ratio: 0.35,
            max_dev_short: 1.0,
            tapered: false,
            partial: false,
        }
    }
}

impl StrokeOpts {
    /// 元の形をなぞるためではなく、中心線を取り出すための緩い判定。
    /// 先の細い線や、太さがそろわず一致度が下がる線 (絵から取り出した輪郭線に多い) も線にする
    pub fn loose() -> Self {
        StrokeOpts { min_agree: 0.6, max_dev: 6.0, max_dev_short: 6.0, tapered: true, ..Default::default() }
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
    /// 画像の座標 q での値 (画素の中心の値を双線形に補間する。格子の外は 0)
    fn value_at(&self, v: &[f64], q: P) -> f64 {
        let (fx, fy) = (q.x - self.x0 as f64 - 0.5, q.y - self.y0 as f64 - 0.5);
        let (x, y) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - x, fy - y);
        let at = |x: f64, y: f64| {
            let (x, y) = (x as i32, y as i32);
            if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h { v[y as usize * self.w + x as usize] } else { 0.0 }
        };
        (at(x, y) * (1.0 - tx) + at(x + 1.0, y) * tx) * (1.0 - ty) + (at(x, y + 1.0) * (1.0 - tx) + at(x + 1.0, y + 1.0) * tx) * ty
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

/// 短いひげを刈り、分岐が 2 本だけになった点で辺をつなぐ。dt は成分の内側から外までの距離
fn prune(mut es: Vec<Edge>, spur: f64, dt: &[f64], g: &Grid) -> Vec<Edge> {
    // 点 q に接する辺の端の数 (始点に戻る輪は 2 と数える)
    let ends =
        |es: &[Edge], q: (i32, i32)| es.iter().map(|e| (e.px[0] == q) as usize + (*e.px.last().unwrap() == q) as usize).sum::<usize>();
    let r = |q: (i32, i32)| dt[q.1 as usize * g.w + q.0 as usize];
    // 先端の円が分岐点の円にほぼ収まる (刈っても覆う範囲が変わらない) ひげだけを刈る。
    // 別の線の脇から突き出た短い線 (枝の丸い端など) は残す
    let covered = |tip: (i32, i32), node: (i32, i32)| {
        let d = (((tip.0 - node.0).pow(2) + (tip.1 - node.1).pow(2)) as f64).sqrt();
        d + r(tip) <= r(node) + 1.0
    };
    loop {
        // ひげ: 片端が行き止まり (その点に他の辺が無い)、もう片端が分岐点で、短い
        let spur_at = (0..es.len()).find(|&i| {
            let e = &es[i];
            let (a, b) = (e.px[0], *e.px.last().unwrap());
            a != b
                && (e.px.len() as f64) < spur
                && ((ends(&es, a) == 1 && ends(&es, b) >= 3 && covered(a, b)) || (ends(&es, b) == 1 && ends(&es, a) >= 3 && covered(b, a)))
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

/// 角の候補: (点の位置, 交点, 前の直線, 後の直線)。直線は (通る点, 向き)
type Corner = (isize, P, (P, P), (P, P));

/// 細線化で削られた角を戻す。
///
/// 細線化は角の内側を削るので、骨格は角を面取りした形になり、丸い継ぎ目で描いても角が欠ける。
/// 面取りの前後の画素列がまっすぐなら、2 直線の交点を角とし、面取りの点を交点 1 つに置き換える。
/// 交点は丸い継ぎ目の円の中心にあたり、外までの距離が面取りの点以上 (面取りの点は角の内側に寄る) のものだけにする。
/// 曲がり (円弧) では、交点が円弧から外側にずれた分だけ外までの距離が縮むので、角にしない
/// (ずれが 0.75px 以下の緩い曲がりは角にしても見た目がほぼ変わらない)。
/// 閉じた線 (先頭と末尾が同じ点) は巡回で調べ、角があれば角から始まるように回す
fn sharpen(pts: Vec<P>, w0: f64, dt: &[f64], g: &Grid, corner_deg: f64) -> Vec<P> {
    let closed = pts.len() > 4 && pts[0] == pts[pts.len() - 1];
    let n = if closed { pts.len() - 1 } else { pts.len() };
    let r = (w0.ceil() as usize).max(2); // 面取りの半分の長さの上限 (点の数)
    let k = ((1.5 * w0).ceil() as usize).max(5); // 角の前後で直線を当てる点の数
    if n < 2 * (r + k) + 1 {
        return pts;
    }
    let at = |i: isize| pts[i.rem_euclid(n as isize) as usize];
    let run = |a: isize, b: isize| (a..=b).map(at).collect::<Vec<P>>();
    let mut cand: Vec<Corner> = Vec::new();
    let range = if closed { 0..n as isize } else { (r + k) as isize..(n - r - k) as isize };
    for i in range {
        let (ri, ki) = (r as isize, k as isize);
        let (Some(l1), Some(l2)) = (fit::fit_line(&run(i - ri - ki, i - ri), 0.75), fit::fit_line(&run(i + ri, i + ri + ki), 0.75)) else {
            continue;
        };
        let (c1, d1) = l1;
        let (c2, d2) = l2;
        let d1 = if d1.dot(at(i - ri) - at(i - ri - ki)) < 0.0 { d1 * -1.0 } else { d1 };
        let d2 = if d2.dot(at(i + ri + ki) - at(i + ri)) < 0.0 { d2 * -1.0 } else { d2 };
        let den = d1.cross(d2);
        let turn = d1.dot(d2).clamp(-1.0, 1.0).acos();
        if den.abs() < 1e-6 || turn.to_degrees() <= corner_deg {
            continue;
        }
        let x = c1 + d1 * ((c2 - c1).cross(d2) / den);
        // 交点は前後の直線の先 (面取りの側) にあり、丸い継ぎ目の中心にあたる。
        // 面取りの深さは、太さの半分 R・角の内角 θ で R (1/sin(θ/2) - 1) ほどなので、それより遠い交点は角にしない
        let ri = g.value_at(dt, at(i));
        let depth = ri * (1.0 / ((std::f64::consts::PI - turn) / 2.0).sin().max(0.05) - 0.5) + 1.5;
        if (x - c1).dot(d1) <= 0.0
            || (x - c2).dot(d2) >= 0.0
            || (x - at(i)).len() > depth.min(2.0 * r as f64)
            || g.value_at(dt, x) < (ri - 0.75).max(1.0)
        {
            continue;
        }
        cand.push((i, x, (c1, d1), (c2, d2)));
    }
    // 同じ角の候補は、交点に最も近い点 (面取りの中ほど) のものだけ残す
    cand.sort_by(|a, b| (a.1 - at(a.0)).len().total_cmp(&(b.1 - at(b.0)).len()));
    let mut corners: Vec<Corner> = Vec::new();
    for c in cand {
        if corners.iter().all(|d| (d.1 - c.1).len() > r as f64) {
            corners.push(c);
        }
    }
    if corners.is_empty() {
        return pts;
    }
    // 面取りの点 (どちらの直線からも離れた点) を消し、角の位置に交点を置く
    let off = |q: P, (c, d): (P, P)| (q - c).cross(d).abs() > 0.5;
    let mut val: Vec<Option<P>> = (0..n).map(|i| Some(pts[i])).collect();
    let idx = |i: isize| i.rem_euclid(n as isize) as usize;
    for &(i, x, l1, l2) in &corners {
        let lim = 2 * r as isize;
        let mut a = i;
        while i - a < lim && off(at(a - 1), l1) {
            a -= 1;
        }
        let mut b = i;
        while b - i < lim && off(at(b + 1), l2) {
            b += 1;
        }
        for j in a..=b {
            val[idx(j)] = None;
        }
        val[idx(i)] = Some(x);
    }
    if !closed {
        return val.into_iter().flatten().collect();
    }
    let s = idx(corners[0].0);
    let mut out: Vec<P> = (0..n).filter_map(|t| val[(s + t) % n]).collect();
    out.push(out[0]);
    out
}

/// 開いた線の端を、細線化で縮んだ分だけ延ばす。
///
/// 骨格の端は、行き止まりでは丸い端の中心より手前で止まり、分岐点では他の線の中心へ曲がり込む
/// (枝の丸い端が他の線の脇から突き出ていても、その手前で止まる)。
/// 分岐点の側は、分岐点の円とこの線の太さの半分を合わせた距離より内の点 (分岐に引かれて曲がった所) を除いてから、
/// 端の向きにまっすぐ、外までの距離が太さの半分ほどある間だけ延ばす (丸い端の中心まで)
fn extend_ends(mut pts: Vec<P>, junction: [bool; 2], dt: &[f64], g: &Grid) -> Vec<P> {
    if pts.len() < 4 || pts[0] == pts[pts.len() - 1] {
        return pts;
    }
    let mut ds: Vec<f64> = pts.iter().map(|&q| g.value_at(dt, q)).collect();
    ds.sort_by(f64::total_cmp);
    let r = ds[ds.len() / 2];
    // 端 pts[0] を向き (pts[k] → pts[0]) にまっすぐ延ばした先。外までの距離が太さの半分ほどある間だけ進む
    let reach = |pts: &[P], extra: f64| {
        let k = (r.ceil() as usize + 1).min(pts.len() - 1).max(1);
        let t = (pts[0] - pts[k]).norm();
        let mut tip = pts[0];
        let mut s = 0.5;
        while s <= 2.0 * r + 1.0 + extra {
            let q = pts[0] + t * s;
            if g.value_at(dt, q) < r - 0.25 {
                break;
            }
            tip = q;
            s += 0.5;
        }
        tip
    };
    for (end, &junc) in junction.iter().enumerate() {
        if end == 1 {
            pts.reverse();
        }
        let q0 = pts[0];
        let mut tip = reach(&pts, 0.0);
        if junc {
            let rad = g.value_at(dt, q0) + r;
            let keep = pts.len().div_ceil(2);
            let cut = pts.iter().take(pts.len() - keep).take_while(|&&q| (q - q0).len() < rad).count();
            if cut > 0 {
                // 曲がり込みを除いて延ばし、元の端より先まで届いたときだけ置き換える
                let rest = &pts[cut..];
                let t2 = reach(rest, rad);
                let dir = (t2 - rest[0]).norm();
                if (t2 - rest[0]).dot(dir) >= (q0 - rest[0]).dot(dir) + 0.5 {
                    pts.drain(..cut);
                    tip = t2;
                }
            }
        }
        if tip != pts[0] {
            pts.insert(0, tip);
        }
        if end == 1 {
            pts.reverse();
        }
    }
    pts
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

/// 食い違いを数えない距離: 相手の形の隣の画素 (斜めを含む) まで
const NEAR: f64 = 1.5;

/// a と b の食い違い
struct Agreement {
    /// IoU の、相手の形の隣の画素までの食い違い (縁のアンチエイリアスや 1px の位置ずれ) を一致と数えたもの:
    /// (共通 + 近い食い違い) / 和集合。細い線ほど縁の画素の割合が大きく、IoU が下がるのを避ける
    agree: f64,
    /// a だけにある画素の、b からの距離の最大 (線がはみ出す側)
    dev_a: f64,
    /// b だけにある画素の、a からの距離の最大 (線が覆えない側)
    dev_b: f64,
    /// b だけにあり、a の隣の画素より遠い画素 (線が覆えない画素)
    uncovered: Vec<bool>,
}

fn agreement(a: &[bool], b: &[bool], w: usize, h: usize) -> Agreement {
    let mut r = Agreement { agree: 0.0, dev_a: f64::INFINITY, dev_b: f64::INFINITY, uncovered: vec![false; a.len()] };
    let (Some(da), Some(db)) = (crate::eval::distance_to(a, w, h), crate::eval::distance_to(b, w, h)) else { return r };
    let (mut ok, mut u) = (0usize, 0usize);
    (r.dev_a, r.dev_b) = (0.0, 0.0);
    for i in 0..a.len() {
        if !(a[i] || b[i]) {
            continue;
        }
        u += 1;
        let d = if a[i] == b[i] {
            0.0
        } else if a[i] {
            r.dev_a = r.dev_a.max(db[i]);
            db[i]
        } else {
            r.dev_b = r.dev_b.max(da[i]);
            r.uncovered[i] = da[i] >= NEAR;
            da[i]
        };
        ok += (d < NEAR) as usize;
    }
    r.agree = ok as f64 / u as f64;
    r
}

fn iou(a: &[bool], b: &[bool]) -> f64 {
    let (mut i, mut u) = (0usize, 0usize);
    for (&x, &y) in a.iter().zip(b) {
        i += (x && y) as usize;
        u += (x || y) as usize;
    }
    if u == 0 { 0.0 } else { i as f64 / u as f64 }
}

/// 成分 1 つを線にしてみる。線にできれば (線, 塗りで残す画素 (画像の添字))。
/// 線が覆えない画素がずれの上限より遠くまであっても、線がはみ出していなければ線にし、
/// 覆えない画素を 1px 広げて (線と重ねて継ぎ目を隠す) 塗りで残す。
/// 手描きの線では、筆跡の端の短いかぎ (刈った枝) などが覆えず、それだけで成分ごと塗りに戻っていた
fn try_component(px: &[usize], w: usize, prm: &Params, o: &StrokeOpts, st: &mut Stats) -> Option<(Vec<Stroke>, Vec<usize>)> {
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
    // 短い成分 (骨格の長さが太さの 3 倍に満たない): 点や塊か、両端が丸い短い線 (アイコンの「M10 2v2」など)。
    // 細線化は両端から太さの半分ずつ削るので、長さが太さほどの線でも骨格は太さの半分ほどになる。
    // 短い線は、ずれの上限を max_dev_short に絞って通す (小さい長方形の角は丸い端から 1.7px ほど外れ、塗りのまま残る)
    let short = (dts.len() as f64) < 3.0 * w0;
    if (dts.len() as f64) < 0.5 * w0 {
        return None;
    }
    let es = prune(edges(&sk, &g), w0.max(3.0), &dt, &g);
    // 辺の端が分岐点か: 近く (2 画素以内) にある辺の端の数。分岐点は隣り合う数画素に分かれることがある
    let near = |a: (i32, i32), b: (i32, i32)| (a.0 - b.0).abs().max((a.1 - b.1).abs()) <= 2;
    let node_deg = |q: (i32, i32)| es.iter().map(|e| near(e.px[0], q) as usize + near(*e.px.last().unwrap(), q) as usize).sum::<usize>();
    // 尖った先: 行き止まりの骨格の端が、外までの距離が線の中ほどの 0.6 倍に満たない所 (先へ向かって細くなる) にあるもの。
    // 丸い端なら、骨格は端の円の中心のあたりで止まり、外までの距離は線の中ほどより 1px ほど小さいだけ。
    // 一致度は隣の画素までの食い違いを数えないので、細い線では先の丸め (2px ほど) が見えず、小さい星や三角形も通してしまう。
    // そこで、ずれの上限が床 (max_dev) で決まる細い線 (太さ 7px ほどまで) だけ、ここで落とす。太い線の尖りは、ずれの上限 (太さに比例) が見る。
    // 太さほどの長さもない辺 (留め継ぎの角から出る短い枝) は見ない
    let r_mid = dts[dts.len() / 2];
    let pointed = !o.tapered
        && o.max_dev_ratio * w0 < o.max_dev
        && es.iter().any(|e| {
            let long = e.px.len() as f64 >= 2.0 * r_mid;
            long && [e.px[0], *e.px.last().unwrap()]
                .iter()
                .any(|&q| node_deg(q) == 1 && dt[q.1 as usize * g.w + q.0 as usize] < 0.6 * r_mid)
        });
    if pointed {
        return None;
    }
    let mut st_local = Stats::default();
    let strokes: Vec<Stroke> = es
        .iter()
        .filter(|e| e.px.len() >= 2)
        .map(|e| {
            let pts = sharpen(smooth(&e.px, &g), w0, &dt, &g, prm.corner_deg);
            let pts = extend_ends(pts, [e.px[0], *e.px.last().unwrap()].map(|q| node_deg(q) >= 3), &dt, &g);
            let closed = e.px.len() > 4 && e.px[0] == *e.px.last().unwrap();
            let (start, mut segs) = fit::fit_open(&pts, prm, &mut st_local);
            if closed && let Some(Seg::Line(e) | Seg::Quad(_, e) | Seg::Cubic(_, _, e)) = segs.last_mut() {
                *e = start;
            }
            Stroke { start, segs, width: w0, closed }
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
    let a = agreement(&rasterize(&strokes, best.1, &g), &local, g.w, g.h);
    let max_dev = if short { o.max_dev_short } else { o.max_dev.max(o.max_dev_ratio * best.1) };
    // 短い成分は、覆えない画素を残さない (線と塗りに分けるほどの大きさがない)
    let partial = o.partial && a.dev_b > max_dev && !short;
    if a.agree < o.min_agree || a.dev_a > max_dev || (a.dev_b > max_dev && !partial) {
        return None;
    }
    let mut rest = Vec::new();
    if partial {
        for y in 0..g.h {
            for x in 0..g.w {
                let i = y * g.w + x;
                let near_uncovered = NB.iter().chain(&[(0, 0)]).any(|&(dx, dy)| {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    nx >= 0 && ny >= 0 && (nx as usize) < g.w && (ny as usize) < g.h && a.uncovered[ny as usize * g.w + nx as usize]
                });
                if local[i] && near_uncovered {
                    rest.push((y as i32 + g.y0) as usize * w + (x as i32 + g.x0) as usize);
                }
            }
        }
    }
    st.lines += st_local.lines;
    st.cubics += st_local.cubics;
    st.quads += st_local.quads;
    Some((strokes.into_iter().map(|s| Stroke { width: best.1, ..s }).collect(), rest))
}

/// 線と塗りの残りに分けた成分 (覆えない画素を塗りで残したもの)。
/// 目標モードの簡約で、成分ごと塗りに戻す (comp を塗りにする) のと比べられるように、元の成分を持っておく
pub struct Partial {
    /// extract_parts が返す線のうち、この成分のもの
    pub strokes: std::ops::Range<usize>,
    /// 塗りで残す画素 (画像の添字)
    pub patch: Vec<usize>,
    /// 成分のすべての画素 (画像の添字)
    pub comp: Vec<usize>,
}

/// マスクから線にできる連結成分 (8 近傍) を取り出す。戻り値は (線, 線にした画素を除いたマスク)。
/// 線と塗りの残りに分けた成分の残りは、マスクに戻す (テスト用。本体は extract_parts で残りを別に扱う)
#[cfg(test)]
pub fn extract(mask: &[bool], w: usize, h: usize, prm: &Params, o: &StrokeOpts, st: &mut Stats) -> (Vec<Stroke>, Vec<bool>) {
    let (strokes, mut rest, parts) = extract_parts(mask, w, h, prm, o, st);
    for i in parts.iter().flat_map(|pt| &pt.patch) {
        rest[*i] = true;
    }
    (strokes, rest)
}

/// extract と同じだが、線と塗りの残りに分けた成分を別に返す。マスクにはその残りを含めない
pub fn extract_parts(
    mask: &[bool],
    w: usize,
    h: usize,
    prm: &Params,
    o: &StrokeOpts,
    st: &mut Stats,
) -> (Vec<Stroke>, Vec<bool>, Vec<Partial>) {
    let mut rest = mask.to_vec();
    let mut seen = vec![false; mask.len()];
    let mut out = Vec::new();
    let mut parts = Vec::new();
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
        if let Some((strokes, patch)) = try_component(&comp, w, prm, o, st) {
            for &i in &comp {
                rest[i] = false;
            }
            let n0 = out.len();
            out.extend(strokes);
            if !patch.is_empty() {
                parts.push(Partial { strokes: n0..out.len(), patch, comp });
            }
        }
    }
    (out, rest, parts)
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

    /// 線の脇のこぶ (線が覆えない画素が、ずれの上限 2.5px より遠くまである) は、成分ごと塗りに戻さず、
    /// 線にしたうえで、こぶの画素だけを塗りで残す (線と 1px 重ねる)
    #[test]
    fn keeps_uncovered_bump_as_fill() {
        let (w, h) = (80, 64);
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 64"><rect width="80" height="64" fill="#fff"/><path d="M8 32H72" stroke="#000" stroke-width="5" stroke-linecap="round"/><rect x="38" y="24.5" width="8" height="5"/></svg>"##;
        let mask: Vec<bool> = crate::render(svg, w, h).iter().map(|c| c[0] < 128).collect();
        let prm = Params { tol: 1.0, corner_deg: 50.0 };
        let o = StrokeOpts { partial: true, ..StrokeOpts::default() };
        // 分けないときは成分ごと塗りに残す
        assert!(extract(&mask, w as usize, h as usize, &prm, &StrokeOpts::default(), &mut Stats::default()).0.is_empty());
        let (strokes, rest) = extract(&mask, w as usize, h as usize, &prm, &o, &mut Stats::default());
        assert!(!strokes.is_empty(), "{strokes:?}");
        let kept: Vec<(usize, usize)> = (0..rest.len()).filter(|&i| rest[i]).map(|i| (i % w as usize, i / w as usize)).collect();
        assert!(!kept.is_empty() && kept.len() < 40, "{kept:?}");
        // 残すのはこぶ (x 38〜46、y 24.5〜29.5) と、その 1px 外 (線と重なる所) だけ
        assert!(kept.iter().all(|&(x, y)| (37..=46).contains(&x) && (24..=30).contains(&y)), "{kept:?}");
        assert!(kept.iter().all(|&(x, y)| mask[y * w as usize + x]));
    }

    /// 閉じた線 (角のある多角形・円) は始点と終点が同じ 1 本の線になる。細線化で削られた角は戻り、
    /// 多角形の頂点の近くに区間の端 (角) がくる
    #[test]
    fn extracts_closed_lines_with_corners() {
        let shapes: [(&str, &[(f64, f64)]); 3] = [
            (r##"<rect x="12" y="12" width="56" height="40"/>"##, &[(12.0, 12.0), (68.0, 12.0), (68.0, 52.0), (12.0, 52.0)]),
            (r##"<path d="M10 10L70 10L40 56Z"/>"##, &[(10.0, 10.0), (70.0, 10.0), (40.0, 56.0)]),
            (r##"<circle cx="40" cy="32" r="20"/>"##, &[]),
        ];
        for (shape, corners) in shapes {
            let (w, h) = (80, 64);
            let svg = format!(
                r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 64"><rect width="80" height="64" fill="#fff"/><g fill="none" stroke="#000" stroke-width="5" stroke-linejoin="round">{shape}</g></svg>"##
            );
            let mask: Vec<bool> = crate::render(&svg, w, h).iter().map(|c| c[0] < 128).collect();
            let prm = Params { tol: 1.0, corner_deg: 50.0 };
            let (strokes, rest) = extract(&mask, w as usize, h as usize, &prm, &StrokeOpts::default(), &mut Stats::default());
            assert!(!strokes.is_empty() && !rest.iter().any(|&v| v), "{shape}: {strokes:?}");
            assert!((strokes[0].width - 5.0).abs() <= 0.75, "{shape}: {}", strokes[0].width);
            assert!(
                strokes[0].closed
                    && strokes[0]
                        .segs
                        .last()
                        .is_some_and(|sg| matches!(sg, Seg::Line(e) | Seg::Quad(_, e) | Seg::Cubic(_, _, e) if *e == strokes[0].start)),
                "{shape}: {strokes:?}"
            );
            let mut ends = vec![strokes[0].start];
            ends.extend(strokes[0].segs.iter().map(|sg| match sg {
                Seg::Line(e) | Seg::Quad(_, e) | Seg::Cubic(_, _, e) => *e,
            }));
            for &(x, y) in corners {
                let d = ends.iter().map(|&q| (q - p(x, y)).len()).fold(f64::INFINITY, f64::min);
                assert!(d < 1.5, "{shape}: 角 ({x},{y}) から {d:.2}px ({ends:?})");
            }
        }
    }

    /// 枝の丸い端が、つながる線の脇から突き出ていても (分岐の先で止まる骨格を延ばして) 線になる
    #[test]
    fn extracts_branch_ending_past_junction() {
        let (w, h) = (70, 60);
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 70 60"><rect width="70" height="60" fill="#fff"/><path d="M20 54C20 34 34 18 58 6M28 34C12 30 8 20 12 10" fill="none" stroke="#000" stroke-width="5" stroke-linecap="round"/></svg>"##;
        let mask: Vec<bool> = crate::render(svg, w, h).iter().map(|c| c[0] < 128).collect();
        let prm = Params { tol: 1.0, corner_deg: 50.0 };
        let (strokes, rest) = extract(&mask, w as usize, h as usize, &prm, &StrokeOpts::default(), &mut Stats::default());
        assert!(!strokes.is_empty() && !rest.iter().any(|&v| v), "{strokes:?}");
    }

    /// 両端が丸い短い線 (長さが太さほど) は線になり、同じくらいの大きさの長方形・円は塗りのまま残る
    #[test]
    fn short_round_capped_lines_pass_but_small_boxes_stay_fills() {
        let (w, h) = (40, 40);
        let prm = Params { tol: 1.0, corner_deg: 50.0 };
        let run = |body: &str| {
            let svg = format!(
                r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40"><rect width="40" height="40" fill="#fff"/>{body}</svg>"##
            );
            let mask: Vec<bool> = crate::render(&svg, w, h).iter().map(|c| c[0] < 128).collect();
            extract(&mask, w as usize, h as usize, &prm, &StrokeOpts::default(), &mut Stats::default()).0
        };
        for (d, sw) in [("M20 12v8", 8), ("M14 20h12", 6), ("M16 14l8 8", 8)] {
            let s = run(&format!(r##"<path d="{d}" stroke="#000" stroke-width="{sw}" stroke-linecap="round"/>"##));
            assert_eq!(s.len(), 1, "{d}");
            assert!((s[0].width - sw as f64).abs() <= 0.75, "{d}: {}", s[0].width);
        }
        for body in [
            r##"<rect x="16" y="10" width="8" height="18"/>"##,
            r##"<rect x="12" y="16" width="16" height="8"/>"##,
            r##"<circle cx="20" cy="20" r="6"/>"##,
        ] {
            assert!(run(body).is_empty(), "{body}");
        }
    }

    /// 2.5〜4px の細い線は、縁のアンチエイリアスの拾い方 (マスクのしきい値) によらず線になる
    /// (IoU では、縁の画素の割合が大きく 0.8 をまたいで揺れていた)。同じくらいの太さの小さい星 (尖った先) は塗りのまま残る
    #[test]
    fn thin_lines_pass_but_small_stars_stay_fills() {
        let (w, h) = (48, 60);
        let mask = |body: &str, th: u8| -> Vec<bool> {
            let svg = format!(
                r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 60"><rect width="48" height="60" fill="#fff"/>{body}</svg>"##
            );
            crate::render(&svg, w, h).iter().map(|c| c[0] < th).collect()
        };
        let prm = Params { tol: 1.0, corner_deg: 50.0 };
        let o = StrokeOpts::default();
        for sw in ["2.5", "3", "3.5", "4"] {
            for th in [128, 200, 240] {
                let line = mask(
                    &format!(
                        r##"<path d="M14 6C2 22 30 34 18 54" fill="none" stroke="#000" stroke-width="{sw}" stroke-linecap="round"/>"##
                    ),
                    th,
                );
                let (strokes, rest) = extract(&line, w as usize, h as usize, &prm, &o, &mut Stats::default());
                assert_eq!(strokes.len(), 1, "太さ {sw}、しきい値 {th}");
                assert!(!rest.iter().any(|&v| v));
            }
        }
        let star = mask(r##"<path d="M24 16L27 25L36 25L29 31L32 40L24 34L16 40L19 31L12 25L21 25Z"/>"##, 200);
        let (strokes, rest) = extract(&star, w as usize, h as usize, &prm, &o, &mut Stats::default());
        assert!(strokes.is_empty(), "{strokes:?}");
        assert_eq!(rest, star);
    }

    /// 先の細い線と、途中で太さが変わる線は、既定では塗りのまま残り、緩い判定 (loose) では線になる。
    /// 中心線の節点は元の画素の上か隣にくる。太い塊は緩い判定でも塗りのまま
    #[test]
    fn loose_takes_tapered_and_uneven_lines() {
        let (w, h) = (96, 64);
        let prm = Params { tol: 1.0, corner_deg: 50.0 };
        let run = |body: &str, o: StrokeOpts| {
            let svg = format!(
                r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 64"><rect width="96" height="64" fill="#fff"/>{body}</svg>"##
            );
            let mask: Vec<bool> = crate::render(&svg, w as u32, h as u32).iter().map(|c| c[0] < 128).collect();
            let (strokes, rest) = extract(&mask, w, h, &prm, &o, &mut Stats::default());
            (mask, strokes, rest)
        };
        for body in [r##"<path d="M8 32L48 29L88 32L48 35Z"/>"##, r##"<path d="M8 30h40v2h-40zM48 27h40v8h-40z"/>"##] {
            assert!(run(body, StrokeOpts::default()).1.is_empty(), "既定: {body}");
            let (mask, strokes, rest) = run(body, StrokeOpts::loose());
            assert!(!strokes.is_empty() && !rest.iter().any(|&v| v), "{body}: {strokes:?}");
            for s in &strokes {
                let ends = s.segs.iter().map(|sg| match sg {
                    Seg::Line(e) | Seg::Quad(_, e) | Seg::Cubic(_, _, e) => *e,
                });
                for q in std::iter::once(s.start).chain(ends) {
                    let near = NB.iter().chain(&[(0, 0)]).any(|&(dx, dy)| {
                        let (x, y) = (q.x as i32 + dx, q.y as i32 + dy);
                        x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h && mask[y as usize * w + x as usize]
                    });
                    assert!(near, "{body}: {q:?} が元の画素から離れている");
                }
            }
        }
        let (mask, strokes, rest) = run(r##"<rect x="20" y="10" width="50" height="40"/>"##, StrokeOpts::loose());
        assert!(strokes.is_empty() && rest == mask);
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
