//! 平らな面 (zone): 3×3 の近傍で色がほとんど変わらない画素の連結成分と、その特徴量。
//!
//! 図形の塗り (単色・なめらかな勾配) は、画素の値がほぼ動かず、縁で急に別の色になる。
//! 写真の空・白飛び・暗い所も平らに見えるが、細かい揺らぎで穴だらけになり、縁はだらだらと色が移る。

/// 平らとみなす、3×3 の近傍での色の幅 (各チャンネルの最大 − 最小の最大) の上限
pub const TAU: u8 = 4;
/// 縁がくっきりしているとみなす色の差 (チャンネルの差の最大)
const CRISP: i32 = 30;
/// 縁の外へ、色の差を探しに行く距離 [px]
const REACH: i32 = 4;
/// 粒状性を測る区画の一辺 [px]
const TILE: usize = 12;
pub const NONE: u32 = u32::MAX;

pub const N4: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

pub fn cdiff(a: [u8; 3], b: [u8; 3]) -> i32 {
    (0..3).map(|c| (a[c] as i32 - b[c] as i32).abs()).max().unwrap()
}

/// 3×3 の近傍での色の幅
pub fn range3(px: &[[u8; 3]], w: usize, h: usize) -> Vec<u8> {
    let lohi = |a: ([u8; 3], [u8; 3]), b: ([u8; 3], [u8; 3])| {
        let mut o = a;
        for c in 0..3 {
            o.0[c] = o.0[c].min(b.0[c]);
            o.1[c] = o.1[c].max(b.1[c]);
        }
        o
    };
    // 横に 3 画素、続けて縦に 3 画素
    let row: Vec<_> = (0..w * h)
        .map(|i| {
            let x = i % w;
            let mut v = (px[i], px[i]);
            if x > 0 {
                v = lohi(v, (px[i - 1], px[i - 1]));
            }
            if x + 1 < w {
                v = lohi(v, (px[i + 1], px[i + 1]));
            }
            v
        })
        .collect();
    (0..w * h)
        .map(|i| {
            let mut v = row[i];
            if i >= w {
                v = lohi(v, row[i - w]);
            }
            if i + w < w * h {
                v = lohi(v, row[i + w]);
            }
            (0..3).map(|c| v.1[c] - v.0[c]).max().unwrap()
        })
        .collect()
}

#[derive(Clone, Debug, Default)]
pub struct Zone {
    pub area: usize,
    pub bbox: [usize; 4],
    pub color: [f64; 3],
    /// 近傍での色の幅が 1 以下の画素の割合
    pub still: f64,
    /// 多い方から 4 色が占める割合
    pub mode: f64,
    /// 縁のうち、くっきりしている割合 (画像の外周は数えない。縁が無ければ 1)
    pub crisp: f64,
    /// 粒状性: 小さな区画ごとに平面を当てた残差
    pub grain: f64,
    /// 1 つの座標だけの関数で表した残差 (ramp_residual)
    pub ramp: f64,
    /// 外側の輪郭の複雑さ (outline)。TURNS_MIN より狭い面は 0
    pub turns: f64,
    /// 外側の輪郭の中の広さの、枠に対する割合 (outline)。TURNS_MIN より狭い面は 0
    pub fill: f64,
    /// 外側の輪郭のうち、画像の外周に沿っていない長さの割合 (outline)。TURNS_MIN より狭い面は 0
    pub free: f64,
    /// 広い 1 色の面の、凸包に対する広さ (convexity)。そうでない面は 0
    pub convex: f64,
    /// 透ける面 (veil.rs) か
    pub veil: bool,
}

pub struct Zones {
    /// 画素 → 面の番号 (NONE は、どの面にも入らない画素)
    pub id: Vec<u32>,
    pub list: Vec<Zone>,
}

/// JPEG のリンギングの分だけ面を広げる距離 (8×8 のブロック 1 つ分) と、そのときの色の差の上限
const GROW: u8 = 8;
const GROW_DIFF: i32 = 16;
/// 広げた面どうしが触れたとき、1 つの面にまとめる色の差の上限
const JOIN_DIFF: i32 = 6;
/// これより小さい核は、単色かどうかを決めずに、どの面ともまとめてよいことにする [px²]。
/// JPEG では、文字に囲まれた塗りの切れ端が荒れて単色に見えない
const JOIN_ANY: usize = 1500;
/// 単色の面どうしをまとめる、基準の色の差の上限
const SAME: i32 = 2;
/// 単色とみなす粒状性の上限
pub const SOLID: f64 = 0.15;

fn find(p: &mut [u32], mut a: u32) -> u32 {
    while p[a as usize] != a {
        p[a as usize] = p[p[a as usize] as usize];
        a = p[a as usize];
    }
    a
}

pub fn neighbors(i: usize, w: usize, h: usize) -> impl Iterator<Item = usize> {
    let (x, y) = ((i % w) as i32, (i / w) as i32);
    N4.into_iter().filter_map(move |(dx, dy)| {
        let (nx, ny) = (x + dx, y + dy);
        (nx >= 0 && ny >= 0 && nx < w as i32 && ny < h as i32).then(|| ny as usize * w + nx as usize)
    })
}

/// 平らな面を作る:
/// 1. 3×3 の近傍での色の幅が TAU 以下の画素 (核) をつなぐ
/// 2. 核から GROW px まで、出発点の核の色に近い画素へ広げる (アンチエイリアスの外側と、JPEG のリンギングを取り込む)。
///    広げた先で触れた、色の近い面は 1 つにまとめる
/// 3. 面ごとに特徴量を測る。揺らぎは核だけで、縁は広げた後の形で測る
///
/// veil は、1 色に塗り直した透ける面の画素 (無ければ空)。色が近くても、ほかの面とはまとめない
pub fn zones(px: &[[u8; 3]], w: usize, h: usize, veil: &[bool]) -> Zones {
    let veiled = |i: usize| !veil.is_empty() && veil[i];
    let r3 = range3(px, w, h);
    let core = |i: usize| r3[i] <= TAU;
    let mut id = vec![NONE; w * h];
    let mut n = 0u32;
    let mut stack = Vec::new();
    for s in 0..w * h {
        if id[s] != NONE || !core(s) {
            continue;
        }
        id[s] = n;
        stack.push(s);
        while let Some(i) = stack.pop() {
            for j in neighbors(i, w, h) {
                if core(j) && id[j] == NONE && veiled(i) == veiled(j) {
                    id[j] = n;
                    stack.push(j);
                }
            }
        }
        n += 1;
    }
    // 核ごとに、単色か (写真の白い所と紙面の白のように、色が近いだけのものを 1 つにまとめないため)
    let mut cores: Vec<Vec<usize>> = vec![Vec::new(); n as usize];
    for (i, &k) in id.iter().enumerate().filter(|(_, k)| **k != NONE) {
        cores[k as usize].push(i);
    }
    let solid: Vec<Option<bool>> =
        cores.iter().map(|m| (m.len() >= JOIN_ANY).then(|| still(&r3, m) >= 0.5 && grain(px, m, w) < SOLID)).collect();
    // 単色の面の基準の色。ごく緩い勾配も小さな区画では単色に見えるので、少ない色に集まっている面だけが持つ。
    // 少しずつ色の違う面を伝って、離れた色までまとまらないようにする
    let mut base: Vec<Option<[u8; 3]>> =
        cores.iter().zip(&solid).map(|(m, k)| (*k == Some(true) && mode(px, m) >= 0.7).then(|| super::text::median_color(px, m))).collect();
    // 基準の色から離れた所は切り離す (写真の白い所が、なだらかに紙面の白へつながっていることがある)
    for (m, base) in cores.iter().zip(&base) {
        let Some(base) = *base else { continue };
        for &i in m.iter().filter(|&&i| cdiff(px[i], base) > JOIN_DIFF) {
            id[i] = NONE;
        }
    }
    let special: Vec<bool> = cores.iter().map(|m| veiled(m[0])).collect();
    // まとめた面の種類 (単色か)。単色の面とそうでない面が、小さい核を介してつながるのも防ぐ
    let mut kind = solid;
    let mut parent: Vec<u32> = (0..n).collect();
    let mut from: Vec<[u8; 3]> = px.to_vec();
    let mut front: Vec<usize> = (0..w * h).filter(|&i| id[i] != NONE).collect();
    for _ in 0..GROW {
        let mut next = Vec::new();
        for &i in &front {
            for j in neighbors(i, w, h) {
                if id[j] == NONE {
                    if cdiff(px[j], from[i]) <= GROW_DIFF && (special[id[i] as usize] || !veiled(j)) {
                        id[j] = id[i];
                        from[j] = from[i];
                        next.push(j);
                    }
                } else if id[j] != id[i] {
                    let (a, b) = (find(&mut parent, id[i]), find(&mut parent, id[j]));
                    let (ka, kb) = (kind[a as usize], kind[b as usize]);
                    let (ca, cb) = (base[a as usize], base[b as usize]);
                    let limit = if ca.is_some() && cb.is_some() { SAME } else { JOIN_DIFF };
                    let close = cdiff(ca.unwrap_or(from[i]), cb.unwrap_or(from[j])) <= limit;
                    let apart = special[a as usize] != special[b as usize];
                    if a != b && !apart && close && ka.is_none_or(|x| kb.is_none_or(|y| x == y)) {
                        parent[a.max(b) as usize] = a.min(b);
                        kind[a.min(b) as usize] = ka.or(kb);
                        base[a.min(b) as usize] = ca.or(cb);
                    }
                }
            }
        }
        front = next;
    }
    // 番号を詰めて、面ごとに画素を集める
    let mut slot = vec![NONE; n as usize];
    let mut members: Vec<Vec<usize>> = Vec::new();
    for (i, k) in id.iter_mut().enumerate().filter(|(_, k)| **k != NONE) {
        let r = find(&mut parent, *k) as usize;
        if slot[r] == NONE {
            slot[r] = members.len() as u32;
            members.push(Vec::new());
        }
        *k = slot[r];
        members[slot[r] as usize].push(i);
    }
    let to_veil = if veil.is_empty() { None } else { crate::eval::distance_to(veil, w, h) };
    let list = members
        .iter()
        .enumerate()
        .map(|(k, m)| {
            let (mut edge, mut crisp) = (0usize, 0usize);
            // 透ける面に接する所は、上に重なった面の縁で、この面の縁ではない
            let beside = |i: usize| to_veil.as_ref().is_some_and(|d| d[i] <= REACH as f64) && !veiled(m[0]);
            for &i in m {
                let (x, y) = ((i % w) as i32, (i / w) as i32);
                for (dx, dy) in N4 {
                    let at = |t: i32| {
                        let (qx, qy) = (x + dx * t, y + dy * t);
                        (qx >= 0 && qy >= 0 && qx < w as i32 && qy < h as i32).then(|| qy as usize * w + qx as usize)
                    };
                    if at(1).is_none_or(|j| id[j] == k as u32) || beside(i) {
                        continue;
                    }
                    edge += 1;
                    crisp += (1..=REACH).filter_map(at).any(|j| cdiff(from[i], px[j]) >= CRISP) as usize;
                }
            }
            let seeds: Vec<usize> = m.iter().copied().filter(|&i| core(i)).collect();
            let (turns, fill, free) = if m.len() >= TURNS_MIN { outline(m, w, h, &beside) } else { (0.0, 0.0, 0.0) };
            let z = describe(px, &r3, &seeds, w, edge, crisp);
            let convex = if m.len() as f64 >= WIDE_SOLID * (w * h) as f64 && z.mode >= SOLID_MODE { convexity(m, w, h) } else { 0.0 };
            Zone { area: m.len(), turns, fill, free, convex, veil: veiled(seeds[0]), ..z }
        })
        .collect();
    Zones { id, list }
}

/// 面 z の、画素の値による特徴量を、別の絵 px で測り直す
pub fn again(z: &Zone, m: &[usize], px: &[[u8; 3]], r3: &[u8], w: usize) -> Zone {
    Zone { still: still(r3, m), mode: mode(px, m), grain: grain(px, m, w), ramp: ramp_residual(px, m, w, z.bbox), ..z.clone() }
}

fn describe(px: &[[u8; 3]], r3: &[u8], m: &[usize], w: usize, edge: usize, crisp: usize) -> Zone {
    let n = m.len() as f64;
    let mut b = [usize::MAX, usize::MAX, 0, 0];
    let mut color = [0.0; 3];
    for &i in m {
        let (x, y) = (i % w, i / w);
        b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
        for c in 0..3 {
            color[c] += px[i][c] as f64 / n;
        }
    }
    Zone {
        area: 0,
        bbox: b,
        color,
        still: still(r3, m),
        mode: mode(px, m),
        crisp: if edge == 0 { 1.0 } else { crisp as f64 / edge as f64 },
        grain: grain(px, m, w),
        ramp: ramp_residual(px, m, w, b),
        turns: 0.0,
        fill: 0.0,
        free: 0.0,
        convex: 0.0,
        veil: false,
    }
}

/// 輪郭の複雑さを測る面の広さの下限 [px²] と、輪郭 1 本の広さの下限 [px²]
const TURNS_MIN: usize = 1500;
const LOOP_MIN: f64 = 400.0;

/// 面の外側の輪郭の (複雑さ, 枠に対する広さ, 画像の外周に沿っていない割合)。穴は埋めてから測る。
/// 紙面やパネルには文字や枠線の分だけ穴があき、JPEG ではその縁が荒れるので、穴も数えると写真と紛れる。
///
/// 複雑さは、輪郭を vecfit で直線・曲線・楕円に当てはめたときの、100px あたりの区間の数。
/// 図形の輪郭は少ない区間で表せる。写真の空や白飛びの輪郭は、木の枝や物の縁に沿って細かく曲がる
fn outline(m: &[usize], w: usize, h: usize, beside: &dyn Fn(usize) -> bool) -> (f64, f64, f64) {
    let (mut b, pad) = ([usize::MAX, usize::MAX, 0, 0], 1);
    for &i in m {
        b = [b[0].min(i % w), b[1].min(i / w), b[2].max(i % w), b[3].max(i / w)];
    }
    let (iw, ih) = (b[2] - b[0] + 1, b[3] - b[1] + 1);
    let (bw, bh) = (iw + 2 * pad, ih + 2 * pad);
    let mut mask = vec![false; bw * bh];
    for &i in m {
        mask[(i / w - b[1] + pad) * bw + i % w - b[0] + pad] = true;
    }
    let mask = fill_holes(&mask, bw, bh);
    let prm = crate::fit::Params { tol: 2.0, corner_deg: 50.0 };
    let mut st = crate::fit::Stats::default();
    crate::fill_shapes(&mask, bw, bh, LOOP_MIN, &prm, &mut st);
    let edge: usize = crate::trace::trace_loops(&mask, bw, bh).iter().filter(|l| l.area.abs() >= LOOP_MIN).map(|l| l.verts.len()).sum();
    // 楕円は 2 区間と数える
    let turns = 100.0 * (2 * st.ellipses + st.lines + st.cubics + st.quads) as f64 / edge.max(1) as f64;
    // 画像の外周と、上に重なった透ける面の縁は、この面の輪郭ではないので手がかりにならない
    let on = |i: usize| m.iter().filter(|&&j| [j % w, w - 1 - j % w, j / w, h - 1 - j / w][i] == 0).count();
    let inside = |i: usize| {
        let (x, y) = (i % w, i / w);
        x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3] && mask[(y - b[1] + pad) * bw + x - b[0] + pad]
    };
    let covered = m.iter().filter(|&&i| beside(i) && neighbors(i, w, h).any(|j| !inside(j))).count();
    let rim: usize = (0..4).map(on).sum::<usize>() + covered;
    (turns, mask.iter().filter(|v| **v).count() as f64 / (iw * ih) as f64, (1.0 - rim as f64 / edge.max(1) as f64).max(0.0))
}

/// 広い 1 色の面とみなす、画像に対する広さの下限と、上位 4 色が占める割合の下限 (JPEG では、1 色の地でも縁の近くが散る)
pub const WIDE_SOLID: f64 = 0.02;
pub const SOLID_MODE: f64 = 0.7;

/// 面の、凸包に対する広さ。穴は埋めてから測る。長方形・帯・楕円は 1 に近く、物が手前に重なってえぐれた面は小さい。
/// 輪郭の複雑さ (outline) と違って、JPEG で縁ががたついてもほとんど変わらない
pub fn convexity(m: &[usize], w: usize, h: usize) -> f64 {
    let mut mask = vec![false; w * h];
    for &i in m {
        mask[i] = true;
    }
    let mask = fill_inside(&mask, w, h);
    // 行ごとの左端と右端を、画素の角の座標で並べる (y の順)
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for (y, row) in mask.chunks(w).enumerate() {
        if let (Some(a), Some(b)) = (row.iter().position(|v| *v), row.iter().rposition(|v| *v)) {
            for y in [y, y + 1] {
                left.push([a as f64, y as f64]);
                right.push([b as f64 + 1.0, y as f64]);
            }
        }
    }
    // 上から下へ、内側に曲がる角を除いていく。side は、外側が左なら 1、右なら −1
    let chain = |v: &[[f64; 2]], side: f64| {
        let mut o: Vec<[f64; 2]> = Vec::new();
        for &c in v {
            while let [.., a, b] = o[..]
                && side * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) >= 0.0
            {
                o.pop();
            }
            o.push(c);
        }
        o
    };
    let area = |v: &[[f64; 2]]| v.windows(2).map(|p| (p[0][0] + p[1][0]) * (p[1][1] - p[0][1]) / 2.0).sum::<f64>();
    let hull = area(&chain(&right, -1.0)) - area(&chain(&left, 1.0));
    mask.iter().filter(|v| **v).count() as f64 / hull.max(1.0)
}

/// 画像の外周からつながらない所を、すべて塗る
pub fn fill_inside(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let bw = w + 2;
    let mut m = vec![false; bw * (h + 2)];
    for y in 0..h {
        m[(y + 1) * bw + 1..(y + 1) * bw + 1 + w].copy_from_slice(&mask[y * w..(y + 1) * w]);
    }
    let m = fill_holes(&m, bw, h + 2);
    (0..h).flat_map(|y| m[(y + 1) * bw + 1..(y + 1) * bw + 1 + w].to_vec()).collect()
}

/// 左上の画素 (塗られていない) からつながらない所を、すべて塗る
fn fill_holes(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut filled = vec![true; w * h];
    filled[0] = false;
    let mut todo = vec![0usize];
    while let Some(i) = todo.pop() {
        let (x, y) = ((i % w) as i32, (i / w) as i32);
        for (dx, dy) in N4 {
            let (qx, qy) = (x + dx, y + dy);
            if qx < 0 || qy < 0 || qx >= w as i32 || qy >= h as i32 {
                continue;
            }
            let j = qy as usize * w + qx as usize;
            if filled[j] && !mask[j] {
                filled[j] = false;
                todo.push(j);
            }
        }
    }
    filled
}

/// 近傍での色の幅が 1 以下の画素の割合
fn still(r3: &[u8], m: &[usize]) -> f64 {
    m.iter().filter(|&&i| r3[i] <= 1).count() as f64 / m.len() as f64
}

/// 多い方から 4 色が占める割合。JPEG の単色の塗りは、縁の近くが荒れても、残りのブロックは同じ色に戻る
fn mode(px: &[[u8; 3]], m: &[usize]) -> f64 {
    let mut v: Vec<u32> = m.iter().map(|&i| px[i].iter().fold(0, |n, c| n << 8 | *c as u32)).collect();
    v.sort_unstable();
    let mut n: Vec<usize> = v.chunk_by(|a, b| a == b).map(|c| c.len()).collect();
    n.sort_unstable_by(|a, b| b.cmp(a));
    n.iter().take(4).sum::<usize>() as f64 / m.len() as f64
}

/// 粒状性: 面の中を TILE px 四方に区切り、区画ごとに平面 (1 次式) を当てた残差の RMS の中央値。
/// 単色も勾配も、小さな区画では平面なのでほぼ 0 になる。写真の空のような所は、圧縮した後も低い周波数のむらが残る。
/// 区画が取れない小さな面は、面全体に平面を当てる
fn grain(px: &[[u8; 3]], seeds: &[usize], w: usize) -> f64 {
    let mut tiles: std::collections::BTreeMap<(usize, usize), Vec<usize>> = Default::default();
    for &i in seeds {
        tiles.entry((i / w / TILE, i % w / TILE)).or_default().push(i);
    }
    let mut r: Vec<f64> = tiles.values().filter(|t| t.len() * 4 >= TILE * TILE * 3).map(|t| plane_residual(px, t, w)).collect();
    if r.is_empty() {
        return plane_residual(px, seeds, w);
    }
    r.sort_by(f64::total_cmp);
    r[r.len() / 2]
}

/// 色 = a + bx + cy を最小二乗で当てた残差の RMS (3 チャンネルの平均)
fn plane_residual(px: &[[u8; 3]], m: &[usize], w: usize) -> f64 {
    let n = m.len() as f64;
    if n < 6.0 {
        return 0.0;
    }
    let xy = |i: usize| ((i % w) as f64, (i / w) as f64);
    let (mx, my) = m.iter().fold((0.0, 0.0), |a, &i| (a.0 + xy(i).0 / n, a.1 + xy(i).1 / n));
    let (mut sxx, mut sxy, mut syy) = (1e-9, 0.0, 1e-9);
    let mut mean = [0.0; 3];
    for &i in m {
        let (x, y) = (xy(i).0 - mx, xy(i).1 - my);
        sxx += x * x;
        sxy += x * y;
        syy += y * y;
        for c in 0..3 {
            mean[c] += px[i][c] as f64 / n;
        }
    }
    let det = sxx * syy - sxy * sxy;
    let mut sse = 0.0;
    for c in 0..3 {
        let (mut sx, mut sy, mut ss) = (0.0, 0.0, 0.0);
        for &i in m {
            let v = px[i][c] as f64 - mean[c];
            sx += (xy(i).0 - mx) * v;
            sy += (xy(i).1 - my) * v;
            ss += v * v;
        }
        let (bx, by) = if det > 1e-6 { ((sx * syy - sy * sxy) / det, (sy * sxx - sx * sxy) / det) } else { (0.0, 0.0) };
        sse += (ss - bx * sx - by * sy).max(0.0);
    }
    (sse / (3.0 * n)).sqrt()
}

/// 面の色を「1 つの座標だけの関数」で表した残差の RMS。座標は、ある向きへの射影 (直線の勾配) か、ある点からの距離 (円の勾配)。
/// 描いた勾配はこれでほぼ完全に表せる (残差は丸めと圧縮の分だけ)。写真の空は 2 次元のむらがあるので残る。
/// 座標を BINS 個に区切り、区切りごとに 1 次式を当てた残差を測る。
/// 初めの向きと中心は画素の勾配から閉じた式で求め、その周りを少しずつ細かく探す
fn ramp_residual(px: &[[u8; 3]], seeds: &[usize], w: usize, bbox: [usize; 4]) -> f64 {
    ramp_axis(px, seeds, w, bbox).map_or_else(|| plane_residual(px, seeds, w), |[line, circle]| line.0.min(circle.0))
}

/// 勾配の座標
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Axis {
    /// ある向き [rad] への射影
    Line(f64),
    /// ある点からの距離
    Circle(f64, f64),
}

impl Axis {
    pub fn at(&self, x: f64, y: f64) -> f64 {
        match *self {
            Axis::Line(rad) => x * rad.cos() + y * rad.sin(),
            Axis::Circle(cx, cy) => (x - cx).hypot(y - cy),
        }
    }
}

/// 面の色を一番よく表す、直線の座標と円の座標の、残差と座標 (円の中心が決まらなければ、残差は無限大)。画素が少なければ None
pub fn ramp_axis(px: &[[u8; 3]], seeds: &[usize], w: usize, bbox: [usize; 4]) -> Option<[(f64, Axis); 2]> {
    const BINS: usize = 32;
    let step = (seeds.len() / 2000).max(1);
    let pts: Vec<(f64, f64, [f64; 3])> =
        seeds.iter().step_by(step).map(|&i| ((i % w) as f64, (i / w) as f64, px[i].map(|v| v as f64))).collect();
    if pts.len() < 6 * BINS {
        return None;
    }
    let resid = |a: Axis| {
        let t: Vec<f64> = match a {
            Axis::Line(rad) => {
                let (s, c) = rad.sin_cos();
                pts.iter().map(|q| q.0 * c + q.1 * s).collect()
            }
            Axis::Circle(cx, cy) => pts.iter().map(|q| (q.0 - cx).hypot(q.1 - cy)).collect(),
        };
        let (lo, hi) = t.iter().fold((f64::MAX, f64::MIN), |a, &v| (a.0.min(v), a.1.max(v)));
        // 個数, Σt, Σt², 色ごとの Σv, Σvt, Σv²
        let mut acc = [[0.0; 12]; BINS];
        for (q, t) in pts.iter().zip(&t) {
            let u = (t - lo) / (hi - lo).max(1e-9) * BINS as f64;
            let b = (u as usize).min(BINS - 1);
            let (u, a) = (u - b as f64, &mut acc[b]);
            a[0] += 1.0;
            a[1] += u;
            a[2] += u * u;
            for c in 0..3 {
                a[3 + c] += q.2[c];
                a[6 + c] += q.2[c] * u;
                a[9 + c] += q.2[c] * q.2[c];
            }
        }
        // 区切りの中の画素が少ないと残差が小さく出るので、自由度で割る
        let (mut sse, mut dof) = (0.0, 0.0);
        for a in acc.iter().filter(|a| a[0] > 2.0) {
            let (n, stt) = (a[0], a[2] - a[1] * a[1] / a[0]);
            for c in 0..3 {
                let (svv, svt) = (a[9 + c] - a[3 + c] * a[3 + c] / n, a[6 + c] - a[3 + c] * a[1] / n);
                sse += (svv - if stt > 1e-9 { svt * svt / stt } else { 0.0 }).max(0.0);
            }
            dof += 3.0 * (n - 2.0);
        }
        (sse / f64::max(dof, 1.0)).sqrt()
    };
    // D px 離れた画素との差で勾配を測り、向き (構造テンソルの主軸) と中心 (勾配の直線が集まる点) を求める
    const D: usize = 6;
    let (mut j, mut a, mut b) = ([0.0; 3], [1e-9, 0.0, 1e-9], [0.0; 2]);
    for &i in seeds.iter().step_by(step) {
        let (x, y) = (i % w, i / w);
        if x < D || x + D >= w || y < D || ![i - D, i + D, i - D * w, i + D * w].iter().all(|k| seeds.binary_search(k).is_ok()) {
            continue;
        }
        // 一番大きく変わるチャンネルで測る
        let g = (0..3).map(|c| {
            let v = |k: usize| px[k][c] as f64;
            (v(i + D) - v(i - D), v(i + D * w) - v(i - D * w))
        });
        let (gx, gy) = g.max_by(|p, q| p.0.hypot(p.1).total_cmp(&q.0.hypot(q.1))).unwrap();
        j = [j[0] + gx * gx, j[1] + gx * gy, j[2] + gy * gy];
        // (x − c) と g が平行: gy (x − cx) − gx (y − cy) = 0
        let k = gy * x as f64 - gx * y as f64;
        a = [a[0] + gy * gy, a[1] - gx * gy, a[2] + gx * gx];
        b = [b[0] + gy * k, b[1] - gx * k];
    }
    let min = |a: (f64, f64), b: (f64, f64)| if b.0 < a.0 { b } else { a };
    let line = |rad: f64| (resid(Axis::Line(rad)), rad);
    let mut best = line(0.5 * (2.0 * j[1]).atan2(j[0] - j[2]));
    for d in [4f64, 2.0, 1.0, 0.5, 0.25] {
        best = [line(best.1 - d.to_radians()), line(best.1 + d.to_radians())].into_iter().fold(best, min);
    }
    let det = a[0] * a[2] - a[1] * a[1];
    let best = (best.0, Axis::Line(best.1));
    if det <= 1e-6 * a[0] * a[2] {
        return Some([best, (f64::INFINITY, Axis::Circle(0.0, 0.0))]); // 勾配の向きがそろっている (中心が決まらない)
    }
    let circle = |c: (f64, f64)| resid(Axis::Circle(c.0, c.1));
    let mut at = ((b[0] * a[2] - b[1] * a[1]) / det, (b[1] * a[0] - b[0] * a[1]) / det);
    let mut r = circle(at);
    let mut d = ((bbox[2] - bbox[0]).max(bbox[3] - bbox[1]) as f64) / 16.0;
    while d > 0.5 {
        let c0 = at;
        for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            let c = (c0.0 + dx * d, c0.1 + dy * d);
            let v = circle(c);
            if v < r {
                (r, at) = (v, c);
            }
        }
        d /= 2.0;
    }
    Some([best, (r, Axis::Circle(at.0, at.1))])
}
