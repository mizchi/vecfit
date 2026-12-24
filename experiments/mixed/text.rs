//! 文字の行の検出。
//!
//! 文字は「周りより一様に明るい (暗い) 細い筆画」が、同じ色・同じ太さ・同じ高さで並んだもの、とみなす。
//! 1. トップハット (元の明るさ − 開処理) で、幅が 2r+1 以下の明るい筆画を取り出す (暗い筆画は明るさを反転して同じことをする)
//! 2. 連結成分にし、色・太さ・大きさの近いものを横 (縦書きは縦) につなげて行にする
//! 3. 行ごとに、色と太さのそろい方、周りの地との差を確かめる。地が写真のときは条件を厳しくする
//! 4. 縁取りがあれば、縁取りも文字に含める
//!
//! 読む (OCR) ことはしない。写真に写り込んだ看板の文字も、条件に合えば文字になる。

use super::flat::{NONE, Zones, cdiff};

#[derive(Clone, Debug)]
pub struct Line {
    /// [x0, y0, x1, y1] (両端を含む)
    pub bbox: [usize; 4],
    pub vertical: bool,
    /// 文字の色と、周りの地の色
    pub color: [u8; 3],
    pub ground: [u8; 3],
    /// 縁取りの色
    pub outline: Option<[u8; 3]>,
    /// 筆画の太さ [px]
    pub stroke: f64,
    /// 筆画の連結成分の数 (文字数ではない)
    pub parts: usize,
    /// 地が平らな図形の面か (false なら写真の上)
    pub on_flat: bool,
    /// 文字の画素 (縁取りを含む)
    pub ink: Vec<usize>,
}

impl Line {
    /// 文字の大きさ: 行の高さ (縦書きは幅)
    pub fn size(&self) -> usize {
        let b = self.bbox;
        if self.vertical { b[2] - b[0] + 1 } else { b[3] - b[1] + 1 }
    }
}

struct Comp {
    b: [i32; 4],
    px: Vec<usize>,
    color: [u8; 3],
    stroke: f64,
    /// 単色の面そのもの (plates)。縁がくっきりしていることは確かめてある
    exact: bool,
    used: bool,
}

impl Comp {
    fn w(&self) -> i32 {
        self.b[2] - self.b[0] + 1
    }
    fn h(&self) -> i32 {
        self.b[3] - self.b[1] + 1
    }
    /// 縦書きを横書きと同じ手順で扱うために、x と y を入れ替えた枠
    fn frame(&self, vertical: bool) -> [i32; 4] {
        let b = self.b;
        if vertical { [b[1], b[0], b[3], b[2]] } else { b }
    }
}

/// トップハットを取るときの明るさの差の下限と、成分の中での相対的な閾値
const MIN_CONTRAST: f32 = 28.0;
const REL: f32 = 0.5;
/// 行の枠の中で筆画が占める割合の上限
const MAX_FILL: f64 = 0.62;
/// 1 文字分 (行の高さと同じ長さ) に含まれる成分の数の上限
const MAX_PARTS: f64 = 7.0;
/// 写真の上の文字に求める明るさの差
const PHOTO_CONTRAST: i32 = 60;
const EXACT_CONTRAST: i32 = 8;
/// 写真の上の行に求める点数 (accept)
const ON_PHOTO_MIN: f64 = 14.9;

fn sliding_min(v: &[f32], r: usize, out: &mut [f32]) {
    let n = v.len();
    let mut dq = std::collections::VecDeque::new();
    for i in 0..n + r {
        if i < n {
            while dq.back().is_some_and(|&j: &usize| v[j] >= v[i]) {
                dq.pop_back();
            }
            dq.push_back(i);
        }
        if i >= r {
            let c = i - r;
            while dq.front().is_some_and(|&j| j + r < c) {
                dq.pop_front();
            }
            out[c] = v[*dq.front().unwrap()];
        }
    }
}

/// (2r+1) 四方の最小値 (収縮)
fn erode(v: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut a = vec![0.0; v.len()];
    for y in 0..h {
        sliding_min(&v[y * w..(y + 1) * w], r, &mut a[y * w..(y + 1) * w]);
    }
    let (mut col, mut res) = (vec![0.0; h], vec![0.0; h]);
    let mut o = vec![0.0; v.len()];
    for x in 0..w {
        for y in 0..h {
            col[y] = a[y * w + x];
        }
        sliding_min(&col, r, &mut res);
        for y in 0..h {
            o[y * w + x] = res[y];
        }
    }
    o
}

/// 白いトップハット: 幅 2r 以下の明るい筆画だけが残る
fn top_hat(y: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let e: Vec<f32> = erode(y, w, h, r).iter().map(|v| -v).collect();
    y.iter().zip(erode(&e, w, h, r)).map(|(a, b)| a + b).collect()
}

/// 8 近傍の連結成分
pub fn components(on: impl Fn(usize) -> bool, n: usize, w: usize) -> Vec<Vec<usize>> {
    let h = n / w;
    let mut seen = vec![false; n];
    let mut out = Vec::new();
    for s in 0..n {
        if seen[s] || !on(s) {
            continue;
        }
        seen[s] = true;
        let mut m = vec![s];
        let mut k = 0;
        while k < m.len() {
            let (x, y) = (m[k] % w, m[k] / w);
            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let j = ny * w + nx;
                    if !seen[j] && on(j) {
                        seen[j] = true;
                        m.push(j);
                    }
                }
            }
            k += 1;
        }
        out.push(m);
    }
    out
}

pub fn median_color(px: &[[u8; 3]], m: &[usize]) -> [u8; 3] {
    std::array::from_fn(|c| {
        let mut v: Vec<u8> = m.iter().map(|&i| px[i][c]).collect();
        v.sort_unstable();
        v.get(v.len() / 2).copied().unwrap_or(0)
    })
}

fn strokes(px: &[[u8; 3]], t: &[f32], w: usize, h: usize, max_side: i32) -> Vec<Comp> {
    let mut out = Vec::new();
    let mut keep = vec![false; t.len()];
    for m in components(|i| t[i] >= MIN_CONTRAST, t.len(), w) {
        let mut v: Vec<f32> = m.iter().map(|&i| t[i]).collect();
        v.sort_by(f32::total_cmp);
        let peak = v[v.len() * 9 / 10];
        for &i in m.iter().filter(|&&i| t[i] >= REL * peak) {
            keep[i] = true;
        }
    }
    for m in components(|i| keep[i], t.len(), w) {
        let mut v: Vec<f32> = m.iter().map(|&i| t[i]).collect();
        v.sort_by(f32::total_cmp);
        let hi = v[v.len() * 6 / 10];
        let core: Vec<usize> = m.iter().copied().filter(|&i| t[i] >= hi).collect();
        let c = comp(px, m, &core, w, h);
        if c.px.len() >= 4 && c.w() <= max_side && c.h() <= max_side {
            out.push(c);
        }
    }
    out
}

/// 画素の集まり m を筆画の候補にする。色は芯 core で測る
fn comp(px: &[[u8; 3]], mut m: Vec<usize>, core: &[usize], w: usize, h: usize) -> Comp {
    let mut b = [i32::MAX, i32::MAX, 0, 0];
    for &i in &m {
        let (x, y) = ((i % w) as i32, (i / w) as i32);
        b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
    }
    let color = median_color(px, core);
    // 太さ = 2 × 面積 / 周長 (辺の数)
    m.sort_unstable();
    let has = |i: usize| m.binary_search(&i).is_ok();
    let edge: usize = m
        .iter()
        .map(|&i| {
            let (x, y) = (i % w, i / w);
            (x == 0 || !has(i - 1)) as usize
                + (x + 1 == w || !has(i + 1)) as usize
                + (y == 0 || !has(i - w)) as usize
                + (y + 1 == h || !has(i + w)) as usize
        })
        .sum();
    let stroke = 2.0 * m.len() as f64 / edge.max(1) as f64;
    Comp { b, px: m, color, stroke, exact: false, used: false }
}

/// 図形の面のうち、筆画らしい細さのもの
fn plates(px: &[[u8; 3]], w: usize, h: usize, zones: &Zones, graphic: &[bool], max_side: i32) -> Vec<Comp> {
    let mut m: Vec<Vec<usize>> = vec![Vec::new(); graphic.len()];
    for (i, &k) in zones.id.iter().enumerate() {
        if k != NONE && graphic[k as usize] {
            m[k as usize].push(i);
        }
    }
    let ok = |z: &super::flat::Zone, m: &[usize]| {
        let (bw, bh) = ((z.bbox[2] - z.bbox[0] + 1) as i32, (z.bbox[3] - z.bbox[1] + 1) as i32);
        m.len() >= 12 && bw < max_side && bh < max_side && z.crisp >= 0.8 && (m.len() as f64) < 0.75 * (bw * bh) as f64
    };
    zones.list.iter().zip(m).filter(|(z, m)| ok(z, m)).map(|(_, m)| Comp { exact: true, ..comp(px, m.clone(), &m, w, h) }).collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

/// 高さ (高い方) がこのとき、同じ行につなぐ隙間の上限 [px]
fn max_gap(height: f64) -> f64 {
    0.7 * height + 1.0
}

/// a と b を同じ行につなぐか (枠は行の向きを x にそろえたもの)
fn linked(a: &Comp, b: &Comp, vertical: bool) -> bool {
    let (p, q) = (a.frame(vertical), b.frame(vertical));
    let (ha, hb) = (p[3] - p[1] + 1, q[3] - q[1] + 1);
    let (hi, lo) = (ha.max(hb) as f64, ha.min(hb) as f64);
    let gap = (p[0].max(q[0]) - p[2].min(q[2])) as f64;
    let over = (p[3].min(q[3]) - p[1].max(q[1]) + 1) as f64;
    gap <= max_gap(hi)
        && lo >= 0.35 * hi
        && over >= 0.6 * lo
        && cdiff(a.color, b.color) <= 40
        && a.stroke.max(b.stroke) <= 2.0 * a.stroke.min(b.stroke) + 0.5
}

pub fn detect(px: &[[u8; 3]], w: usize, h: usize, zones: &Zones, graphic: &[bool]) -> Vec<Line> {
    let luma: Vec<f32> = px.iter().map(|c| 0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32).collect();
    let inv: Vec<f32> = luma.iter().map(|v| 255.0 - v).collect();
    let on_graphic = |i: usize| zones.id[i] != NONE && graphic[zones.id[i] as usize];
    let max_side = (w.max(h) as i32 / 2).max(24);
    let mut lines: Vec<Line> = Vec::new();
    // 太さは 2 段階で探す。大きい方は、見出しのような大きな文字のため
    let big = (w.min(h) / 24).max(14);
    let mut sources = Vec::new();
    for r in [5, big] {
        for y in [&luma, &inv] {
            sources.push(strokes(px, &top_hat(y, w, h, r), w, h, max_side));
        }
    }
    // 単色の面そのもの: 地との明るさの差が小さい文字 (影だけで見分けられる白い文字など) も拾える
    sources.push(plates(px, w, h, zones, graphic, max_side));
    for mut cs in sources {
        cs.sort_by_key(|c| c.b[0]);
        for vertical in [false, true] {
            for g in groups(&cs, vertical) {
                if let Some((l, used)) = accept(px, w, h, &cs, g, vertical, &on_graphic) {
                    for k in used {
                        cs[k].used = true;
                    }
                    lines.push(l);
                }
            }
        }
        lines.extend(labels(&cs).into_iter().flatten().filter_map(|k| single(px, w, h, &cs[k], &on_graphic)));
    }
    let mut lines = merge(lines, w);
    for l in &mut lines {
        add_outline(px, w, h, l);
    }
    chain(merge(lines, w))
}

/// つながる成分どうしを行にまとめる (使った成分は除く)
fn groups(cs: &[Comp], vertical: bool) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..cs.len()).collect();
    fn root(p: &mut [usize], mut a: usize) -> usize {
        while p[a] != a {
            p[a] = p[p[a]];
            a = p[a];
        }
        a
    }
    let main = |c: &Comp| !c.used && c.w().max(c.h()) >= 5;
    let mut order: Vec<usize> = (0..cs.len()).filter(|&i| main(&cs[i])).collect();
    order.sort_by_key(|&i| cs[i].frame(vertical)[0]);
    let tallest = order.iter().map(|&i| cs[i].frame(vertical)).map(|f| f[3] - f[1] + 1).max().unwrap_or(0);
    for (n, &i) in order.iter().enumerate() {
        let fi = cs[i].frame(vertical);
        for &j in &order[n + 1..] {
            // 一番背の高いものとでもつながらない距離。並びは手前の端の順なので、この先も全部遠い
            if (cs[j].frame(vertical)[0] - fi[2]) as f64 > max_gap(tallest as f64) {
                break;
            }
            if linked(&cs[i], &cs[j], vertical) {
                let (a, b) = (root(&mut parent, i), root(&mut parent, j));
                parent[a.max(b)] = a.min(b);
            }
        }
    }
    let mut out: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for &i in &order {
        out.entry(root(&mut parent, i)).or_default().push(i);
    }
    out.into_values().filter(|g| g.len() >= 2).collect()
}

/// 枠の外 lo〜hi px の帯の画素
fn ring(b: [i32; 4], lo: i32, hi: i32, w: usize, h: usize) -> Vec<usize> {
    let mut v = Vec::new();
    for y in (b[1] - hi).max(0)..=(b[3] + hi).min(h as i32 - 1) {
        for x in (b[0] - hi).max(0)..=(b[2] + hi).min(w as i32 - 1) {
            if x < b[0] - lo || x > b[2] + lo || y < b[1] - lo || y > b[3] + lo {
                v.push(y as usize * w + x as usize);
            }
        }
    }
    v
}

/// 枠の中で、筆画から 1 画素より離れた所 (アンチエイリアスを除いた地)
fn gaps(b: [i32; 4], ink: impl Iterator<Item = usize>, w: usize) -> Vec<usize> {
    let (bw, bh) = ((b[2] - b[0] + 3) as usize, (b[3] - b[1] + 3) as usize);
    let mut near = vec![false; bw * bh];
    for i in ink {
        let (x, y) = (i % w + 1 - b[0] as usize, i / w + 1 - b[1] as usize);
        for k in [-1isize, 0, 1].into_iter().flat_map(|dy| [-1isize, 0, 1].map(|dx| dy * bw as isize + dx)) {
            near[((y * bw + x) as isize + k) as usize] = true;
        }
    }
    (0..bw * bh)
        .filter(|k| !near[*k] && k % bw != 0 && k % bw != bw - 1 && k / bw != 0 && k / bw != bh - 1)
        .map(|k| (k / bw + b[1] as usize - 1) * w + k % bw + b[0] as usize - 1)
        .collect()
}

fn join(a: [i32; 4], b: [i32; 4]) -> [i32; 4] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}

/// 行として認めるか。認めたら、行と、行に入れた成分を返す
fn accept(
    px: &[[u8; 3]],
    w: usize,
    h: usize,
    cs: &[Comp],
    mut g: Vec<usize>,
    vertical: bool,
    on_graphic: &dyn Fn(usize) -> bool,
) -> Option<(Line, Vec<usize>)> {
    let mut b = g.iter().map(|&k| cs[k].b).reduce(join)?;
    let size = |b: [i32; 4]| if vertical { (b[3] - b[1] + 1, b[2] - b[0] + 1) } else { (b[2] - b[0] + 1, b[3] - b[1] + 1) };
    let (len, thick) = size(b);
    let tall = g.iter().map(|&k| size(cs[k].b).1).max()?;
    if thick < 6 || (len as f64) < 1.3 * thick as f64 || thick as f64 > 1.7 * tall as f64 {
        return None;
    }
    let color: [u8; 3] = std::array::from_fn(|c| median(g.iter().map(|&k| cs[k].color[c] as f64).collect()) as u8);
    let stroke = median(g.iter().map(|&k| cs[k].stroke).collect());
    let vary = median(g.iter().map(|&k| (cs[k].stroke / stroke - 1.0).abs()).collect());
    let hue = median(g.iter().map(|&k| cdiff(cs[k].color, color) as f64).collect());
    if !(0.03..=0.4).contains(&(stroke / thick as f64)) || vary > 0.4 {
        return None;
    }
    // 画像の端で切れた成分が多いのは、縞などの模様
    let cut = |b: [i32; 4]| b[0] == 0 || b[1] == 0 || b[2] == w as i32 - 1 || b[3] == h as i32 - 1;
    if 2 * g.iter().filter(|&&k| cut(cs[k].b)).count() >= g.len() {
        return None;
    }
    let boxed = (len * thick) as f64;
    let filled = g.iter().map(|&k| cs[k].px.len()).sum::<usize>() as f64;
    if filled > MAX_FILL * boxed {
        return None; // 文字を載せた下地の方を拾っている
    }
    if g.len() == 2 && filled < 0.15 * boxed {
        return None; // 枠線の切れ端が並んでいる
    }
    let around = ring(b, 3, 7, w, h);
    let ground = median_color(px, &around);
    // 地が平らな図形か: 枠の外の帯が図形の面で、枠の中の筆画でない所も、その地の色 (か、縁取りの色) でできている
    let gaps = gaps(b, g.iter().flat_map(|&k| cs[k].px.iter().copied()), w);
    let second = median_color(px, &gaps);
    let plain = gaps.iter().filter(|&&i| cdiff(px[i], ground) <= 40 || cdiff(px[i], second) <= 14).count() as f64;
    let share = |f: &dyn Fn(usize) -> bool| around.iter().filter(|&&i| f(i)).count() as f64 / around.len().max(1) as f64;
    let on_flat =
        share(on_graphic) >= 0.5 && share(&|i| on_graphic(i) || cdiff(px[i], ground) <= 12) >= 0.7 && plain >= 0.75 * gaps.len() as f64;
    // 単色の面でできた行は、影や縁取りで縁がくっきりしているので、地と色が近くてもよい
    let exact = g.iter().all(|&k| cs[k].exact);
    let contrast = if on_flat {
        MIN_CONTRAST as i32
    } else if exact {
        EXACT_CONTRAST
    } else {
        PHOTO_CONTRAST
    };
    if cdiff(ground, color) < contrast {
        return None;
    }
    // 写真の上など、地が平らな図形でない所では、写真の模様と見分ける点数をつける。重みは、合成の画像・写真・手持ちの混在画像から
    // 集めた候補に、ロジスティック回帰で合わせたもの (大きい候補ほど重く数え、図形の部品も文字でない側に入れた)
    if !on_flat {
        let of = |f: &dyn Fn(usize) -> f64| g.iter().map(|&k| f(k)).collect::<Vec<_>>();
        let high = of(&|k| size(cs[k].b).1 as f64);
        let usual = median(high.clone());
        let odd = high.iter().map(|v| (v / usual - 1.0).abs()).fold(0.0, f64::max);
        let base = of(&|k| if vertical { cs[k].b[2] } else { cs[k].b[3] } as f64);
        let foot = median(base.clone());
        let level = median(base.iter().map(|v| (v - foot).abs()).collect()) <= 0.08 * thick as f64;
        let rough = median(g.iter().flat_map(|&k| cs[k].px.iter()).map(|&i| cdiff(px[i], color) as f64).collect());
        let even = plain / gaps.len().max(1) as f64;
        let score: f64 = [
            (-0.8, hue.ln_1p()),                                        // 成分どうしの色の差
            (-0.28, hue.ln_1p() * (thick as f64 / 24.0).ln().max(0.0)), // 同じ差でも、大きい行ほど疑う
            (3.0, (cdiff(ground, color) as f64).ln_1p()),               // 地との明るさの差
            (0.87, even),                                               // 枠の中の地の色がそろっているか
            (2.2, even * share(on_graphic)),                            // そのうえで、周りが図形か
            (0.34, if level { g.len().min(12) as f64 } else { 0.0 }),   // 下 (縦書きは右) の端をそろえて並んだ数
            (-1.0, odd.min(1.0)),                                       // 高さの不ぞろい
            (-0.38, rough.ln_1p()),                                     // 字の中の色の荒れ
            (-2.4, (filled / boxed - 0.35).abs()),                      // 塗りの割合の偏り
            (-34.0, (stroke / thick as f64 - 0.22).max(0.0)),           // 文字にしては太い筆画
            (-2.8, vary),                                               // 筆画の太さのばらつき
        ]
        .iter()
        .map(|(a, b)| a * b)
        .sum();
        if score < ON_PHOTO_MIN {
            return None;
        }
    }
    // 句読点・濁点・「一」や長音のような、行をつなぐときに外れた成分を、増えなくなるまで取り込む
    loop {
        let n = g.len();
        let pad = (0.6 * thick as f64) as i32;
        let slack = 1 + thick / 8;
        let reach = if vertical {
            [b[0] - slack, b[1] - pad, b[2] + slack, b[3] + pad]
        } else {
            [b[0] - pad, b[1] - slack, b[2] + pad, b[3] + slack]
        };
        for (k, c) in cs.iter().enumerate() {
            let (cx, cy) = ((c.b[0] + c.b[2]) / 2, (c.b[1] + c.b[3]) / 2);
            let across = if vertical { c.b[0] >= reach[0] && c.b[2] <= reach[2] } else { c.b[1] >= reach[1] && c.b[3] <= reach[3] };
            // 行の向きには、端が届いていればよい
            let along = if vertical {
                c.b[1] <= reach[3] && c.b[3] >= reach[1] && c.h() <= 2 * thick
            } else {
                c.b[0] <= reach[2] && c.b[2] >= reach[0] && c.w() <= 2 * thick
            };
            let inside = cx >= b[0] && cx <= b[2] && cy >= b[1] && cy <= b[3];
            let near = cdiff(c.color, color) <= if inside { 70 } else { 40 };
            if across && along && near && !c.used && c.stroke <= 1.6 * stroke + 0.5 && !g.contains(&k) {
                g.push(k);
                b = join(b, c.b);
            }
        }
        if g.len() == n {
            break;
        }
    }
    let ink: Vec<usize> = g.iter().flat_map(|&k| cs[k].px.iter().copied()).collect();
    if ink.len() as f64 > MAX_FILL * ((b[2] - b[0] + 1) * (b[3] - b[1] + 1)) as f64 {
        return None;
    }
    let (len, thick) = size(b);
    // 草や葉の質感は、行の高さの中に細かい成分がいくつも積み重なる。文字は、画数の多い漢字でも 1 文字に数個まで
    if g.len() as f64 > MAX_PARTS * len as f64 / thick as f64 {
        return None;
    }
    let l = Line { bbox: b.map(|v| v as usize), vertical, color, ground, outline: None, stroke, parts: g.len(), on_flat, ink };
    Some((l, g))
}

/// 行にならなかった成分のうち、同じ色・同じ高さのものが間を空けて 3 つ以上並んでいるもの (軸の目盛りの数字など)
fn labels(cs: &[Comp]) -> Vec<Vec<usize>> {
    let free: Vec<usize> =
        (0..cs.len()).filter(|&k| !cs[k].used && cs[k].h() >= 6 && cs[k].h() <= 40 && cs[k].w() <= 2 * cs[k].h()).collect();
    let mut taken = vec![false; cs.len()];
    let mut out = Vec::new();
    for (n, &i) in free.iter().enumerate() {
        if taken[i] {
            continue;
        }
        let mut g = vec![i];
        for &j in &free[n + 1..] {
            let (a, b) = (&cs[*g.last().unwrap()], &cs[j]);
            let ok = !taken[j]
                && (a.h() - b.h()).abs() <= 1
                && (a.b[3] - b.b[3]).abs() <= 1
                && b.b[0] - a.b[2] <= 6 * a.h()
                && cdiff(a.color, b.color) <= 60
                && a.stroke.max(b.stroke) <= 1.8 * a.stroke.min(b.stroke);
            if ok {
                g.push(j);
            }
        }
        if g.len() >= 3 {
            for &k in &g {
                taken[k] = true;
            }
            out.push(g);
        }
    }
    out
}

/// 1 文字だけの行。隣の数字や軸の線が近いので、周りの地は色でも確かめる
fn single(px: &[[u8; 3]], w: usize, h: usize, c: &Comp, on_graphic: &impl Fn(usize) -> bool) -> Option<Line> {
    let around = ring(c.b, 3, 6, w, h);
    let ground = median_color(px, &around);
    let count = |f: &dyn Fn(usize) -> bool| around.iter().filter(|&&i| f(i)).count();
    let on_flat = 2 * count(&|i| on_graphic(i)) >= around.len() && 3 * count(&|i| cdiff(px[i], ground) <= 24) >= 2 * around.len();
    let ratio = c.stroke / c.h() as f64;
    (on_flat && cdiff(ground, c.color) >= PHOTO_CONTRAST && (0.05..=0.3).contains(&ratio)).then(|| {
        let bbox = c.b.map(|v| v as usize);
        Line { bbox, vertical: false, color: c.color, ground, outline: None, stroke: c.stroke, parts: 1, on_flat, ink: c.px.clone() }
    })
}

/// 縁取り: 文字のすぐ外の画素の色がそろっていて、その色が少し離れると無くなるなら、その色の画素も文字に含める
fn add_outline(px: &[[u8; 3]], w: usize, h: usize, l: &mut Line) {
    const FAR: i32 = 12;
    let b = l.bbox.map(|v| v as i32);
    let (x0, y0) = ((b[0] - FAR).max(0), (b[1] - FAR).max(0));
    let (x1, y1) = ((b[2] + FAR).min(w as i32 - 1), (b[3] + FAR).min(h as i32 - 1));
    let (bw, bh) = ((x1 - x0 + 1) as usize, (y1 - y0 + 1) as usize);
    let mut on = vec![false; bw * bh];
    for &i in &l.ink {
        on[(i / w - y0 as usize) * bw + (i % w - x0 as usize)] = true;
    }
    let Some(d) = crate::eval::distance_to(&on, bw, bh) else { return };
    let full = |k: usize| (k / bw + y0 as usize) * w + k % bw + x0 as usize;
    let near: Vec<usize> = (0..d.len()).filter(|&k| d[k] > 1.0 && d[k] <= 2.3).map(full).collect();
    let far: Vec<usize> = (0..d.len()).filter(|&k| d[k] > 9.0).map(full).collect();
    if near.is_empty() || far.is_empty() {
        return;
    }
    let c = median_color(px, &near);
    // 縁取りと地の色が近いとき (淡い勾配の上の白い縁など) は、地まで広がらないように絞る
    let tol = (cdiff(c, l.ground) / 2).clamp(10, 48);
    let same = |v: &[usize], t: i32| v.iter().filter(|&&i| cdiff(px[i], c) <= t).count() as f64 / v.len() as f64;
    if cdiff(c, l.color) < MIN_CONTRAST as i32 || same(&near, 40) < 0.6 || same(&far, 40) > 0.25 {
        return;
    }
    // 文字から、縁取りの色の画素だけを通って届く所
    let mut stack: Vec<usize> = (0..d.len()).filter(|&k| on[k]).collect();
    let mut add = Vec::new();
    while let Some(k) = stack.pop() {
        for (dx, dy) in super::flat::N4 {
            let (x, y) = ((k % bw) as i32 + dx, (k / bw) as i32 + dy);
            if x < 0 || y < 0 || x >= bw as i32 || y >= bh as i32 {
                continue;
            }
            let j = y as usize * bw + x as usize;
            if !on[j] && d[j] <= 9.0 && (d[j] <= 1.5 || cdiff(px[full(j)], c) <= tol) {
                on[j] = true;
                add.push(full(j));
                stack.push(j);
            }
        }
    }
    l.ink.extend(add);
    l.outline = Some(c);
}

/// 同じ所を 2 度見つけた行 (太さの 2 段階、縁取りと中身) を 1 つにする。部品の多い方を残し、画素は合わせる
fn merge(mut lines: Vec<Line>, w: usize) -> Vec<Line> {
    lines.sort_by_key(|l| std::cmp::Reverse((l.parts.min(3), l.ink.len())));
    let area = |b: [usize; 4]| ((b[2] - b[0] + 1) * (b[3] - b[1] + 1)) as f64;
    // 文字を載せた下地 (角丸のラベルなど) を文字とみなしていれば除く: 中に別の行があり、その地の色が自分の色と同じもの
    let inside = |a: [usize; 4], b: [usize; 4]| a[0] <= b[0] + 2 && a[1] <= b[1] + 2 && a[2] + 2 >= b[2] && a[3] + 2 >= b[3];
    let plate: Vec<bool> = lines
        .iter()
        .map(|a| {
            let dense = a.ink.len() as f64 > 0.45 * area(a.bbox);
            dense
                && lines.iter().any(|b| {
                    let small = b.parts > a.parts || area(a.bbox) > 1.8 * area(b.bbox);
                    inside(a.bbox, b.bbox) && small && cdiff(b.ground, a.color) <= 40 && cdiff(b.color, a.color) >= 28
                })
        })
        .collect();
    let mut keep = plate.iter();
    lines.retain(|_| !keep.next().unwrap());
    let mut out: Vec<Line> = Vec::new();
    for l in lines {
        let hit = out.iter_mut().find(|o| {
            let (a, b) = (o.bbox, l.bbox);
            let iw = (a[2].min(b[2]) + 1).saturating_sub(a[0].max(b[0]));
            let ih = (a[3].min(b[3]) + 1).saturating_sub(a[1].max(b[1]));
            (iw * ih) as f64 >= 0.5 * area(b)
        });
        match hit {
            Some(o) => {
                o.ink.extend(l.ink);
                o.outline = o.outline.or(l.outline);
            }
            None => out.push(l),
        }
    }
    for l in &mut out {
        l.ink.sort_unstable();
        l.ink.dedup();
        for &i in &l.ink {
            let (x, y) = (i % w, i / w);
            l.bbox = [l.bbox[0].min(x), l.bbox[1].min(y), l.bbox[2].max(x), l.bbox[3].max(y)];
        }
    }
    out.sort_by_key(|l| (l.bbox[1], l.bbox[0]));
    out
}

/// 同じ行の切れ端 (単語の間が空いていて、別の行になったもの) をつなぐ
fn chain(mut lines: Vec<Line>) -> Vec<Line> {
    let follows = |a: &Line, b: &Line| {
        let frame = |l: &Line| if l.vertical { [l.bbox[1], l.bbox[0], l.bbox[3], l.bbox[2]] } else { l.bbox }.map(|v| v as f64);
        let (p, q) = (frame(a), frame(b));
        let (ha, hb) = (p[3] - p[1] + 1.0, q[3] - q[1] + 1.0);
        let gap = p[0].max(q[0]) - p[2].min(q[2]);
        let over = p[3].min(q[3]) - p[1].max(q[1]) + 1.0;
        a.vertical == b.vertical
            && a.on_flat == b.on_flat
            && gap <= 1.5 * ha.max(hb)
            && over >= 0.7 * ha.min(hb)
            && ha.min(hb) >= 0.5 * ha.max(hb)
            && cdiff(a.ground, b.ground) <= 24
            && cdiff(a.color, b.color) <= 48
            && a.stroke.max(b.stroke) <= 1.6 * a.stroke.min(b.stroke) + 0.3
    };
    let mut i = 0;
    while i < lines.len() {
        let Some(j) = (0..lines.len()).find(|&j| j != i && follows(&lines[i], &lines[j])) else {
            i += 1;
            continue;
        };
        let (i0, j0) = (i.min(j), i.max(j));
        let b = lines.remove(j0);
        let a = &mut lines[i0];
        a.bbox = [a.bbox[0].min(b.bbox[0]), a.bbox[1].min(b.bbox[1]), a.bbox[2].max(b.bbox[2]), a.bbox[3].max(b.bbox[3])];
        // 色と太さは、部品の多い方のものを使う
        if b.parts > a.parts {
            (a.color, a.ground, a.stroke) = (b.color, b.ground, b.stroke);
        }
        a.outline = a.outline.or(b.outline);
        a.parts += b.parts;
        a.ink.extend(b.ink);
        a.ink.sort_unstable();
        a.ink.dedup();
        // つないで大きくなった行に、前の行がつながるかもしれない
        i = 0;
    }
    lines
}
