//! ラベル画像の掃除とレイヤ用マスクの生成。

use std::collections::VecDeque;

const N4: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const N8: [(i32, i32); 8] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)];

/// 小さい成分と細い成分 (アンチエイリアスの中間色リングなど) を、
/// 隣接するラベルのうち元画素の色に一番近いものへ吸収させる。
/// thin: 面積/周長 がこれ未満の成分を「細い」とみなす (幅 1px の線 ≈ 0.5)
pub fn cleanup(labels: &mut [u8], orig: &[[u8; 3]], palette: &[[u8; 3]], w: usize, h: usize, min_area: f64, thin: f64) -> usize {
    let mut comp = vec![u32::MAX; w * h];
    let mut bad = vec![false; w * h];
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
                } else if comp[j] == u32::MAX {
                    comp[j] = id;
                    members.push(j);
                    q.push_back(j);
                }
            }
        }
        let area = members.len() as f64;
        if area < min_area || area / perim as f64 * 1.0 < thin {
            for &m in &members {
                bad[m] = true;
            }
            nbad += members.len();
        }
        id += 1;
    }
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
                let d = d2(orig[i], palette[labels[j] as usize]);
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
