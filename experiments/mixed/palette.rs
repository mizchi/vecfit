//! 図形の色を選ぶ。
//!
//! 色を 1 つずつ足して、画素の色との差を減らしていき、足しても差があまり減らず、はっきり別の色も残っていなければ止める。
//! 乱数を使わず、足す色はいつも一番効果の大きいものなので、画素の色がわずかに違っても、同じ色が選ばれる。
//! 塗りの色を選びたいので、周りと色の違う画素 (縁のアンチエイリアスなど) は軽く数える。
//! 色の差は Lab で測る。RGB では、淡い色どうしの色相の違いが小さく出て、別の色が 1 つにまとまりやすい

use std::collections::BTreeMap;

/// 周りと色の違う画素の重み。周りと同じ色の画素を 1 とする
const EDGE: f64 = 0.1;
/// 色を 1 つ足すのに求める効果: 1 画素あたりの、色の差の 2 乗 (ΔE76²) の減り
const GAIN: f64 = 0.5;
/// 効果が GAIN に満たなくても、重みがこれ以上あって、選んだどの色ともこれだけ違う (ΔE76) 色は足す。小さくても、はっきり別の色の塗り
const SPOT: f64 = 200.0;
const FAR: f64 = 8.0;
/// 足す色の候補は、Lab をこの幅の升に区切った、画素の多い方から CELLS 個の升の平均
const CELL: f64 = 6.0;
const CELLS: usize = 256;
/// まとめた画素のうち、同じ色のものがこの割合より多ければ、1 色の塗りとみる
const PURE: f64 = 0.3;

type Lab = [f64; 3];

fn d2(a: &Lab, b: &Lab) -> f64 {
    (0..3).map(|c| (a[c] - b[c]).powi(2)).sum()
}

/// 一番近い色の番号と、差の 2 乗
fn nearest(p: &Lab, colors: &[Lab]) -> (usize, f64) {
    colors.iter().map(|c| d2(p, c)).enumerate().fold((0, f64::INFINITY), |a, b| if b.1 < a.1 { b } else { a })
}

/// 重みつきの平均
fn mean(points: &[(Lab, f64)]) -> Lab {
    let all: f64 = points.iter().map(|p| p.1).sum();
    std::array::from_fn(|c| points.iter().map(|(p, w)| w * p[c]).sum::<f64>() / all)
}

/// 選んだ色を、その色に一番近い画素の平均に合わせ直す (Lloyd 法)
fn adjust(points: &[(Lab, f64)], colors: &mut [Lab], times: usize) {
    for _ in 0..times {
        let mut near = vec![Vec::new(); colors.len()];
        points.iter().for_each(|p| near[nearest(&p.0, colors).0].push(*p));
        let mut moved = 0.0f64;
        for (c, near) in colors.iter_mut().zip(&near).filter(|(_, near)| !near.is_empty()) {
            let to = mean(near);
            moved = moved.max(d2(c, &to));
            *c = to;
        }
        if moved < 1e-3 {
            break;
        }
    }
}

/// 色と重みの組を代表する色。塗りなら一番多い色で、縁の画素に引かれない。どの色も多くなければ (勾配など) 平均
fn represent(m: &[([u8; 3], f64)]) -> [u8; 3] {
    let all: f64 = m.iter().map(|c| c.1).sum();
    let top = m.iter().fold(([0; 3], 0.0), |a, b| if b.1 > a.1 { *b } else { a });
    if top.1 > PURE * all {
        return top.0;
    }
    std::array::from_fn(|c| (m.iter().map(|(v, w)| w * v[c] as f64).sum::<f64>() / all).round() as u8)
}

/// 画素 px を k 色までで表す。still は、周りも同じ色の画素か。done は、ほかの塗り (勾配) で表した画素の数で、効果を 1 画素あたりにするときに数える。
/// 返り値は、画素ごとの色の番号と、色 (画素の多い順)
pub fn choose(px: &[[u8; 3]], still: &[bool], done: usize, k: usize) -> (Vec<u8>, Vec<[u8; 3]>) {
    // 同じ色の画素は、まとめて 1 点とみる。値は、画素の数と重み
    let mut kinds: BTreeMap<[u8; 3], (usize, f64)> = BTreeMap::new();
    for (c, still) in px.iter().zip(still) {
        let kind = kinds.entry(*c).or_default();
        *kind = (kind.0 + 1, kind.1 + if *still { 1.0 } else { EDGE });
    }
    let points: Vec<(Lab, f64)> = kinds.iter().map(|(c, v)| (crate::eval::lab(*c), v.1)).collect();
    let total: f64 = done as f64 + points.iter().map(|p| p.1).sum::<f64>();

    let mut cells: BTreeMap<[i32; 3], Vec<(Lab, f64)>> = BTreeMap::new();
    points.iter().for_each(|p| cells.entry(p.0.map(|v| (v / CELL).floor() as i32)).or_default().push(*p));
    let mut cells: Vec<(Lab, f64)> = cells.values().map(|m| (mean(m), m.iter().map(|p| p.1).sum())).collect();
    cells.sort_by(|a, b| b.1.total_cmp(&a.1));
    cells.truncate(CELLS);

    let mut colors = vec![mean(&points)];
    while colors.len() < k {
        let now: Vec<f64> = points.iter().map(|p| nearest(&p.0, &colors).1).collect();
        let gain = |c: &Lab| points.iter().zip(&now).map(|((p, w), now)| w * (now - d2(p, c)).max(0.0)).sum::<f64>();
        let best = |m: &mut dyn Iterator<Item = &(Lab, f64)>| m.map(|c| (gain(&c.0), c.0)).reduce(|a, b| if b.0 > a.0 { b } else { a });
        // 一番効果の大きい色。その効果が足りなければ、はっきり別の色だけから選び直す。同じ升に別の色が入ることもあるので、元の色からも探す
        let spot = |c: &&(Lab, f64)| c.1 >= SPOT && nearest(&c.0, &colors).1 >= FAR * FAR;
        let next = best(&mut cells.iter()).filter(|c| c.0 > GAIN * total);
        let Some((_, next)) = next.or_else(|| best(&mut cells.iter().chain(&points).filter(spot))) else { break };
        colors.push(next);
        adjust(&points, &mut colors, 5);
    }
    adjust(&points, &mut colors, 30);

    // 色ごとの、画素の数と、色の一覧。画素の多い順に並べる
    let mut groups = vec![(0, Vec::new()); colors.len()];
    for ((c, (n, w)), p) in kinds.iter().zip(&points) {
        let g = &mut groups[nearest(&p.0, &colors).0];
        g.0 += n;
        g.1.push((*c, *w));
    }
    groups.retain(|g| g.0 > 0);
    groups.sort_by_key(|g| std::cmp::Reverse(g.0));
    let label: BTreeMap<[u8; 3], u8> = groups.iter().enumerate().flat_map(|(l, g)| g.1.iter().map(move |c| (c.0, l as u8))).collect();
    (px.iter().map(|c| label[c]).collect(), groups.iter().map(|g| represent(&g.1)).collect())
}
