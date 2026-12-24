//! ラベル画像の掃除とレイヤ用マスクの生成。

use std::collections::VecDeque;

const N4: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const N8: [(i32, i32); 8] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)];

/// 小さい成分と、細い成分のうちアンチエイリアスの中間色リングに見えるものを、
/// 隣接するラベルのうち元画素の色に一番近いものへ吸収させる。
/// thin: 面積/周長 がこれ未満の成分を「細い」とみなす (幅 1px の線 ≈ 0.5)。
/// 細い成分でも、色が隣の 2 色の中間に無いもの (白地の黒い線など) は線として残す。
/// 小さいので消すはずの成分でも、斜めにつなぐ (8 近傍) と細く長い線になり、色が隣の色と
/// はっきり違うものは残す (斜めにだけつながる 1px の線は、上下左右では 1〜2 画素の成分に分かれる)
pub fn cleanup(labels: &mut [u8], orig: &[[u8; 3]], palette: &[[u8; 3]], w: usize, h: usize, min_area: f64, thin: f64) -> usize {
    cleanup_by(labels, orig, &|l, _| palette[l as usize], w, h, min_area, thin)
}

/// cleanup と同じ。ラベルの色が場所で変わる (勾配) ときのために、色を (ラベル, 画素) の関数で渡す
pub fn cleanup_by(
    labels: &mut [u8],
    orig: &[[u8; 3]],
    color: &impl Fn(u8, usize) -> [u8; 3],
    w: usize,
    h: usize,
    min_area: f64,
    thin: f64,
) -> usize {
    let mut comp = vec![u32::MAX; w * h];
    let mut bad = vec![false; w * h];
    let mut small = vec![false; w * h]; // 面積が小さいことだけで消す画素
    let mut nbad = 0;
    let mut q = VecDeque::new();
    let mut id = 0u32;
    for s in 0..w * h {
        if comp[s] != u32::MAX {
            continue;
        }
        let l = labels[s];
        let mut members = vec![s];
        let mut perim = 0usize;
        let mut nbr = Vec::new(); // 接している別のラベルと、接する所での色
        comp[s] = id;
        q.push_back(s);
        while let Some(i) = q.pop_front() {
            let (x, y) = ((i % w) as i32, (i / w) as i32);
            for (dx, dy) in N4 {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    perim += 1;
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if labels[j] != l {
                    perim += 1;
                    touch(&mut nbr, labels[j], color(labels[j], j));
                } else if comp[j] == u32::MAX {
                    comp[j] = id;
                    members.push(j);
                    q.push_back(j);
                }
            }
        }
        let area = members.len() as f64;
        let thin_between = area / perim as f64 * 1.0 < thin && between_any(mean(l, &members, color), &colors(&nbr));
        if area < min_area || thin_between {
            for &m in &members {
                bad[m] = true;
                small[m] = !thin_between;
            }
            nbad += members.len();
        }
        id += 1;
    }
    nbad -= rescue_diagonal_lines(labels, &mut bad, &small, color, (w, h), (min_area, thin));
    // 外側から 1 層ずつ吸収
    let d2 = |a: [u8; 3], b: [u8; 3]| (0..3).map(|c| (a[c] as i32 - b[c] as i32).pow(2)).sum::<i32>();
    loop {
        let mut changes = Vec::new();
        for i in 0..w * h {
            if !bad[i] {
                continue;
            }
            let (x, y) = ((i % w) as i32, (i / w) as i32);
            let mut best: Option<(i32, u8)> = None;
            for (dx, dy) in N8 {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if bad[j] {
                    continue;
                }
                let d = d2(orig[i], color(labels[j], i));
                if best.is_none_or(|b| d < b.0) {
                    best = Some((d, labels[j]));
                }
            }
            if let Some((_, l)) = best {
                changes.push((i, l));
            }
        }
        if changes.is_empty() {
            break; // 画像全体が bad (単色画像など) のときはそのまま
        }
        for (i, l) in changes {
            labels[i] = l;
            bad[i] = false;
        }
    }
    nbad
}

/// 面積が小さいことだけで消すことにした画素を、斜めにもつないだ (8 近傍) 同じ色の成分で見直す。
/// その成分が min_area 以上・細い (面積/周長 < thin)・色が隣の色の中間にも近くにも無いなら、消さずに残す。
/// 戻り値は残した画素の数
fn rescue_diagonal_lines(
    labels: &[u8],
    bad: &mut [bool],
    small: &[bool],
    color: &impl Fn(u8, usize) -> [u8; 3],
    (w, h): (usize, usize),
    (min_area, thin): (f64, f64),
) -> usize {
    let mut seen = vec![false; w * h];
    let mut kept = 0;
    for s in 0..w * h {
        if !small[s] || seen[s] {
            continue;
        }
        let l = labels[s];
        let mut members = vec![s];
        seen[s] = true;
        let (mut perim, mut nbr, mut k) = (0usize, Vec::new(), 0);
        while k < members.len() {
            let i = members[k];
            k += 1;
            let (x, y) = ((i % w) as i32, (i / w) as i32);
            for (n, (dx, dy)) in N8.into_iter().enumerate() {
                let side = n < 4; // 周長と隣の色は辺で接するものだけ数える
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    perim += side as usize;
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if labels[j] != l {
                    if side {
                        perim += 1;
                        touch(&mut nbr, labels[j], color(labels[j], j));
                    }
                } else if !seen[j] {
                    seen[j] = true;
                    members.push(j);
                }
            }
        }
        let area = members.len() as f64;
        let (c, nbr) = (mean(l, &members, color), colors(&nbr));
        if area >= min_area && area / (perim as f64) < thin && !between_any(c, &nbr) && !near_any(c, &nbr) {
            for &m in members.iter().filter(|&&m| small[m]) {
                bad[m] = false;
                kept += 1;
            }
        }
    }
    kept
}

/// 接しているラベルごとの、接する画素の数と色の和
type Touch = (u8, usize, [usize; 3]);

fn touch(nbr: &mut Vec<Touch>, l: u8, c: [u8; 3]) {
    let k = nbr.iter().position(|n| n.0 == l).unwrap_or_else(|| {
        nbr.push((l, 0, [0; 3]));
        nbr.len() - 1
    });
    nbr[k].1 += 1;
    (0..3).for_each(|b| nbr[k].2[b] += c[b] as usize);
}

/// 接しているラベルごとの、接する所での色の平均。色が場所で変わるラベルの、離れた所の色とは比べない
fn colors(nbr: &[Touch]) -> Vec<[u8; 3]> {
    nbr.iter().map(|(_, n, c)| c.map(|c| ((c + n / 2) / n) as u8)).collect()
}

/// 画素 m での、ラベル l の色の平均
fn mean(l: u8, m: &[usize], color: &impl Fn(u8, usize) -> [u8; 3]) -> [u8; 3] {
    let mut sum = Vec::new();
    m.iter().for_each(|&i| touch(&mut sum, l, color(l, i)));
    colors(&sum)[0]
}

/// 色 c が隣の色のどれかに近い: RGB の距離が 30 以下か、一番遠い隣の色までの距離の 2 割以下。
/// アンチエイリアスの一番外側・内側の画素 (背景や線の色にごく近い色) は、斜めにつなぐと長く細い成分になる
fn near_any(c: [u8; 3], nbr: &[[u8; 3]]) -> bool {
    let d: Vec<f64> = nbr.iter().map(|n| (0..3).map(|k| (c[k] as f64 - n[k] as f64).powi(2)).sum::<f64>().sqrt()).collect();
    let (lo, hi) = d.iter().fold((f64::MAX, 0f64), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    lo <= 30f64.max(0.2 * hi)
}

/// 色 c が、隣の色のどれか 2 つ (a, b) を結ぶ線分の中ほど (端から 1 割より内側) の近く (a–b の距離の 1/4 以内) にあるか。
/// アンチエイリアスの中間色リングは、内側と外側の色を混ぜた色になる
fn between_any(c: [u8; 3], nbr: &[[u8; 3]]) -> bool {
    let f = |v: [u8; 3]| v.map(|x| x as f64);
    let c = f(c);
    nbr.iter().enumerate().any(|(i, &a)| {
        nbr[i + 1..].iter().any(|&b| {
            let (a, b) = (f(a), f(b));
            let ab: Vec<f64> = (0..3).map(|k| b[k] - a[k]).collect();
            let len2: f64 = ab.iter().map(|v| v * v).sum();
            if len2 < 1.0 {
                return false;
            }
            let t = (0..3).map(|k| (c[k] - a[k]) * ab[k]).sum::<f64>() / len2;
            let d2: f64 = (0..3).map(|k| (c[k] - a[k] - t * ab[k]).powi(2)).sum();
            (0.1..=0.9).contains(&t) && d2 <= len2 / 16.0
        })
    })
}

/// レイヤ rank のマスク:
///   自分の色の画素
/// + 自分より上 (rank が大きい) の色だけで埋まった穴 → 上から塗られるので埋めて穴を消す
/// + 上の色との境界で 1px 膨張 → アンチエイリアスの継ぎ目 (seam) を隠す
pub fn layer_mask(labels: &[u8], rank: u8, w: usize, h: usize, dilate: bool) -> Vec<bool> {
    if rank == 0 {
        return vec![true; w * h]; // 最背面は全面を塗る (1 つの矩形で済む)
    }
    let mut mask: Vec<bool> = labels.iter().map(|&l| l == rank).collect();
    if !mask.iter().any(|&m| m) {
        return mask;
    }
    // 補集合の 4 連結成分のうち、外周に触れず、全画素が rank より上なら穴として埋める
    let mut seen = vec![false; w * h];
    let mut q = VecDeque::new();
    for s in 0..w * h {
        if mask[s] || seen[s] {
            continue;
        }
        seen[s] = true;
        q.push_back(s);
        let mut members = vec![];
        let (mut border, mut all_above) = (false, true);
        while let Some(i) = q.pop_front() {
            members.push(i);
            all_above &= labels[i] > rank;
            let (x, y) = ((i % w) as i32, (i / w) as i32);
            for (dx, dy) in N4 {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    border = true;
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if !mask[j] && !seen[j] {
                    seen[j] = true;
                    q.push_back(j);
                }
            }
        }
        if !border && all_above {
            for m in members {
                mask[m] = true;
            }
        }
    }
    if dilate {
        let base = mask.clone();
        for i in 0..w * h {
            if base[i] || labels[i] <= rank {
                continue;
            }
            let (x, y) = ((i % w) as i32, (i / w) as i32);
            mask[i] = N4.iter().any(|&(dx, dy)| {
                let (nx, ny) = (x + dx, y + dy);
                nx >= 0 && ny >= 0 && nx < w as i32 && ny < h as i32 && base[ny as usize * w + nx as usize]
            });
        }
    }
    mask
}

/// 画像の外周で一番多い色をランク 0 (最背面) にする。残りは面積順のまま。
pub fn background_first(q: &mut crate::quantize::Quantized, w: usize, h: usize) {
    let mut cnt = vec![0usize; q.palette.len()];
    for x in 0..w {
        cnt[q.labels[x] as usize] += 1;
        cnt[q.labels[(h - 1) * w + x] as usize] += 1;
    }
    for y in 0..h {
        cnt[q.labels[y * w] as usize] += 1;
        cnt[q.labels[y * w + w - 1] as usize] += 1;
    }
    let bg = (0..cnt.len()).max_by_key(|&i| cnt[i]).unwrap() as u8;
    if bg == 0 {
        return;
    }
    let c = q.palette.remove(bg as usize);
    q.palette.insert(0, c);
    for l in q.labels.iter_mut() {
        *l = if *l == bg {
            0
        } else if *l < bg {
            *l + 1
        } else {
            *l
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 白地に幅 1px の黒い線: 細いが、隣の色の中間の色ではないので線として残す
    #[test]
    fn cleanup_keeps_thin_lines() {
        let (w, h) = (20, 20);
        let palette = [[255, 255, 255], [0, 0, 0]];
        let mut labels: Vec<u8> = (0..w * h).map(|i| (i % w == 10 && (2..18).contains(&(i / w))) as u8).collect();
        let orig: Vec<[u8; 3]> = labels.iter().map(|&l| palette[l as usize]).collect();
        let before = labels.clone();
        assert_eq!(cleanup(&mut labels, &orig, &palette, w, h, 4.0, 0.6), 0);
        assert_eq!(labels, before);
    }

    /// 白地に斜めにだけつながる幅 1px の黒い線 (階段): 上下左右では 1 画素ずつの成分だが、斜めにつないで線として残す
    #[test]
    fn cleanup_keeps_diagonal_thin_lines() {
        let (w, h) = (20, 20);
        let palette = [[255, 255, 255], [0, 0, 0]];
        let mut labels: Vec<u8> = (0..w * h).map(|i| (i % w == i / w && (2..18).contains(&(i / w))) as u8).collect();
        let orig: Vec<[u8; 3]> = labels.iter().map(|&l| palette[l as usize]).collect();
        let before = labels.clone();
        assert_eq!(cleanup(&mut labels, &orig, &palette, w, h, 4.0, 0.6), 0);
        assert_eq!(labels, before);
        // 孤立した 1〜2 画素の点は今まで通り消す
        let mut dots = vec![0u8; w * h];
        dots[3 * w + 3] = 1;
        dots[10 * w + 10] = 1;
        dots[11 * w + 11] = 1;
        let orig: Vec<[u8; 3]> = dots.iter().map(|&l| palette[l as usize]).collect();
        assert_eq!(cleanup(&mut dots, &orig, &palette, w, h, 4.0, 0.6), 3);
    }

    /// 細い線の色が、勾配の離れた所の色に近くても (黒い斜めの線)、背景との中間でも (灰色の縦の線)、接する所の色と違えば残す
    #[test]
    fn cleanup_ignores_the_color_of_a_gradient_far_from_the_line() {
        let (w, h) = (120, 120);
        // 白地、下へ黒から白に変わる勾配、灰色、黒
        let color = |l: u8, i: usize| [[255; 3], [(i / w * 255 / 119) as u8; 3], [128; 3], [0; 3]][l as usize];
        let upright = |x: usize, y: usize| if x == 60 { 2 } else { (x >= 70 || x > 60 && y >= 60) as u8 };
        let diagonal = |x: usize, y: usize| if x == y { 3 } else { (x >= 60) as u8 };
        for line in [&upright as &dyn Fn(usize, usize) -> u8, &diagonal] {
            let mut labels: Vec<u8> = (0..w * h).map(|i| line(i % w, i / w)).collect();
            let orig: Vec<[u8; 3]> = (0..w * h).map(|i| color(labels[i], i)).collect();
            let before = labels.clone();
            assert_eq!(cleanup_by(&mut labels, &orig, &color, w, h, 4.0, 0.6), 0);
            assert_eq!(labels, before);
        }
    }

    /// 白地の黒い四角の縁にある灰色の 1px のリング (アンチエイリアス): 白と黒の中間の色なので吸収する
    /// 色が場所で変わるラベルには、その場所での色が近いときに吸収する
    #[test]
    fn cleanup_uses_the_color_at_each_pixel() {
        let (w, h) = (100, 40);
        // ラベル 0 は左の黒から右の白へ変わり、下の半分のラベル 1 は灰色。境目に、右端は白に近い、左端は灰色に近い 1 画素を置く
        let color = |l: u8, i: usize| [[(i % w * 255 / 99) as u8; 3], [128; 3], [255, 0, 0]][l as usize];
        let mut labels: Vec<u8> = (0..w * h).map(|i| (i / w >= 20) as u8).collect();
        let mut orig: Vec<[u8; 3]> = (0..w * h).map(|i| color(labels[i], i)).collect();
        let at = [19 * w + 95, 20 * w + 5];
        (orig[at[0]], orig[at[1]]) = ([235; 3], [100; 3]);
        at.iter().for_each(|&i| labels[i] = 2);
        assert_eq!(cleanup_by(&mut labels, &orig, &color, w, h, 4.0, 0.6), 2);
        assert_eq!(at.map(|i| labels[i]), [0, 1]);
    }

    #[test]
    fn cleanup_absorbs_antialias_rings() {
        let (w, h) = (20, 20);
        let palette = [[255, 255, 255], [0, 0, 0], [128, 128, 128]];
        let mut labels: Vec<u8> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as i32, (i / w) as i32);
                let d = (x - 10).abs().max((y - 10).abs());
                match d {
                    0..=4 => 1,
                    5 => 2,
                    _ => 0,
                }
            })
            .collect();
        let orig: Vec<[u8; 3]> = labels.iter().map(|&l| palette[l as usize]).collect();
        assert_eq!(cleanup(&mut labels, &orig, &palette, w, h, 4.0, 0.6), 40);
        assert!(!labels.contains(&2));
    }
}
