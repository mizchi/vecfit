//! 画像を、写真・図形・文字に分ける。
//!
//! 1. 平らな面 (flat.rs) のうち、単色か、1 つの座標だけの関数で表せる勾配で、縁がくっきりしていて輪郭がなめらかなものを図形とする
//! 2. 文字の行を探す (text.rs)
//! 3. どちらでもない画素のうち、縁のにじみより厚みがあって十分に広い塊を写真とする
//! 4. 残りの画素 (縁のにじみなど) は、色の変わり目を越えずに届く方の種類にする
//! 5. 写真の背景か図形の地かを画素から決められない、広い 1 色の面 (無地) に印を付ける。種類は付けたまま残す

use super::flat::{self, NONE, Zone, Zones};
use super::model::View;
use super::text::{self, Line};
use super::veil::Veil;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Class {
    Photo,
    Graphic,
    Text,
}

pub struct Segmented {
    pub class: Vec<Class>,
    pub lines: Vec<Line>,
    /// 無地の所の、地の色 (plains)。class は、強いて決めればどちらかを表す
    pub plain: Vec<Option<[u8; 3]>>,
    /// 写真に重ねた、下が透けて見える面
    pub veils: Vec<Veil>,
}

/// 描いた図形とみなす、凸包に対する広さ (flat::convexity) の下限
const CONVEX: f64 = 0.92;
/// 同じ色の地とみなす色の差の上限
const PLAIN_SAME: i32 = 4;

/// 勾配とみなす、1 つの座標の関数からの残差の上限 (画像の RAMP_AREA 以上の広い面・それより狭い面)。
/// 狭い面では写真の一部でも関数 1 つで表せてしまうので、厳しくする
const RAMP_AREA: f64 = 0.1;
const RAMP_WIDE: f64 = 1.1;
const RAMP_SMALL: f64 = 0.7;
/// 勾配の面の輪郭の複雑さの上限 (flat::turns)
const RAMP_TURNS: f64 = 7.0;
/// 広い面の下限 (画像に対する割合)。ここから上は、種類を間違えると面積の割合が大きくずれる
const WIDE: f64 = 0.08;
/// 白飛び・黒つぶれを、輪郭の複雑さで厳しく見分ける広さの下限 (画像に対する割合)
const CLIPPED: f64 = 0.02;
/// 整った輪郭とみなす、複雑さの上限と、長方形らしさ (枠に対する広さ) の下限。広い面では、図形の 9 割と写真の 0 個が NEAT_TURNS 以下
const NEAT_TURNS: f64 = 3.5;
const NEAT_FILL: f64 = 0.9;
/// ほとんど直線だけの輪郭とみなす複雑さの上限。写真の広い面では 2.3 以上だった
const STRAIGHT_TURNS: f64 = 1.5;
/// 整っているかを輪郭の複雑さで決めてよい、画像の外周に沿っていない輪郭の割合の下限
const FREE_MIN: f64 = 0.15;
/// 白飛び・黒つぶれと紛れる色 (全部のチャンネルが WHITE 以上か BLACK 以下)
const WHITE: f64 = 244.0;
const BLACK: f64 = 20.0;
/// 細い線で切り離された面を探しに行く距離 [px]
const CUT_REACH: f64 = 16.0;
/// 透ける面のうち、すでに図形になっている割合がこれ以上なら、そのままにする
const VEIL_KNOWN: f64 = 0.8;
/// 縁のにじみとみなす厚みの半分 [px]
const FRINGE: f64 = 4.0;
/// 写真とみなす塊の、一番厚い所の厚みの半分の下限 [px]。JPEG は縁から 1 ブロック (色差は 16px) の帯が荒れる
const BODY: f64 = 9.0;
/// 写真とみなす塊の広さの下限 [px²] と、画像全体に対する割合
const PHOTO_MIN: f64 = 900.0;
const PHOTO_MIN_RATIO: f64 = 0.002;

/// 荒れを戻した絵の面のうち、戻す前の値では図形と言えないものに求める、上位 4 色の割合の下限。
/// 描いた塗りでは中央値 0.96、写真の広いなめらかな所では 0.24〜0.48 だった。描いた勾配も色が集まらないので、輪郭の整った勾配には求めない
const RESTORED_MODE: f64 = 0.4;
/// 同じく、狭い面 (画像に対する広さが ISLAND 未満) に求める、周りの図形の割合の下限と、周りを見る距離 [px]
const ISLAND: f64 = 0.01;
const COMPANY: f64 = 0.3;
const ISLAND_REACH: i32 = 6;

/// 面が図形の塗りか。しきい値は dev の 3 つの split の面 (約 1700 個) で決めた
fn is_graphic(z: &Zone, w: usize, h: usize) -> bool {
    let share = z.area as f64 / (w * h) as f64;
    let neat = is_neat(z, w, h);
    // ほぼ 1 色。薄い縞のように、隣の面との色の差が小さくてもよい
    if z.mode >= 0.98 && z.still >= 0.9 {
        return true;
    }
    if is_veil(z, share, neat, inset(z, w, h)) {
        return true;
    }
    let (white, black) = (is_white(z), is_black(z));
    // 写真の白飛び・黒つぶれは、輪郭が細かく曲がる。広い面ほど輪郭が長く、測った値が確かなので厳しくする。
    // 黒いパネルは、暗い写真に溶けて縁が入り組んで見えるので、白より緩める
    let rough = match () {
        _ if share >= WIDE && white => 5.0,
        _ if share >= CLIPPED => 6.5,
        _ => 7.5,
    };
    // 凸形の広い白は、縁ががたついていても紙面やカード (JPEG)。狭いものには、写真の白い窓や電灯の笠もある
    if white && share >= WIDE && z.mode >= 0.85 && z.convex >= CONVEX {
        return true;
    }
    if (white || black) && !neat && z.turns >= rough && z.mode < 0.98 {
        return false;
    }
    // 単色 (JPEG では縁の近くだけが荒れる)
    if z.grain < flat::SOLID && z.still >= 0.5 && z.crisp >= if share >= 0.02 { 0.15 } else { 0.5 } {
        return true;
    }
    // JPEG で全体が荒れた単色: 上位 4 色に集まっている。写真でここまで集まるのは、白飛びと黒つぶれだけ
    // (輪郭の整った色付きの面は、散っていてもよい)
    let need = match () {
        _ if black || white && z.turns > 6.5 || z.area < 600 => 0.85,
        _ if neat && !white && z.area >= 1500 => 0.5,
        _ if neat && z.crisp >= 0.9 && z.area >= 1500 => 0.55,
        _ => 0.7,
    };
    if z.area >= 300 && z.mode >= need && z.ramp <= 1.3 && (z.crisp >= 0.4 || !white && !black && z.area >= 600) {
        return true;
    }
    // 勾配
    if z.turns > RAMP_TURNS {
        return false;
    }
    if share >= RAMP_AREA { z.ramp <= RAMP_WIDE && z.crisp >= 0.5 } else { z.area >= 1500 && z.ramp <= RAMP_SMALL && z.crisp >= 0.7 }
}

/// 外側の輪郭が整っているか: 少ない区間で表せるか、画像の外周に触れない長方形 (JPEG では縁ががたつく)
fn is_neat(z: &Zone, w: usize, h: usize) -> bool {
    z.turns <= NEAT_TURNS && z.free >= FREE_MIN || inset(z, w, h) && z.fill >= NEAT_FILL
}
fn inset(z: &Zone, w: usize, h: usize) -> bool {
    z.bbox[0] > 0 && z.bbox[1] > 0 && z.bbox[2] + 1 < w && z.bbox[3] + 1 < h
}
fn is_white(z: &Zone) -> bool {
    z.color.iter().all(|v| *v >= WHITE)
}
fn is_black(z: &Zone) -> bool {
    z.color.iter().all(|v| *v <= BLACK)
}

/// 下の写真がわずかに透ける面か。色は少し動くが、写真の空などより同じ色に集まっていて、縁がくっきりしている
fn is_veil(z: &Zone, share: f64, neat: bool, inset: bool) -> bool {
    let like = |mode: f64, crisp: f64, turns: f64| z.mode >= mode && z.crisp >= crisp && z.ramp <= 3.2 && z.turns <= turns;
    let any = f64::MAX;
    // 色の付いた広い面: 写真では、晴れた空でも上位 4 色は 0.25 まで
    let chroma = z.color.iter().fold(0.0, |a: f64, v| a.max(*v)) - z.color.iter().fold(any, |a, v| a.min(*v));
    // 輪郭がほとんど直線だけの広い面: 下の写真が強く透けていてもよい
    // (縁から離れた矩形は、切り抜いた写真の空かもしれないので、色が 1 つに集まっているときだけ)
    let straight = share >= WIDE && (!inset || z.mode >= 0.5) && z.turns <= STRAIGHT_TURNS && z.free >= FREE_MIN && z.crisp >= 0.7;
    let tinted = share >= WIDE && chroma >= 35.0 && z.ramp <= 2.6 && like(0.32, 0.5, any);
    let framed = neat && (share >= WIDE && like(0.18, 0.7, any) || share >= 0.03 && like(0.4, 0.7, any));
    // 黒つぶれは、写真でも同じ色に集まる
    !is_black(z) && (straight || tinted || framed)
}

#[cfg(test)]
pub fn segment(px: &[[u8; 3]], w: usize, h: usize) -> Segmented {
    segment_restored(px, None, w, h, None)
}

/// raw は、px が荒れを戻した絵 (jpeg.rs) のときの、戻す前の画素。view は、画像を画像認識モデルで見たもの
pub fn segment_restored(px: &[[u8; 3]], raw: Option<&[[u8; 3]]>, w: usize, h: usize, view: Option<&View>) -> Segmented {
    let n = w * h;
    let (mut zones, mut graphic) = fills(px, raw, w, h, &[]);
    // 写真に重ねた透ける面のうち、まだ図形になっていないものは、1 色に塗り直してから、ほかの塗りと同じように扱う
    // 塗り直すのは面の全体。図形と分かった部分を除いて塗ると、1 つの面が割れて、残りが写真に戻ることがある
    // 荒れを戻すと、透けて見える下の模様も均されて式が当てられなくなるので、戻す前の画素で探す
    let veils = match view {
        Some(v) => super::veil::find_by(raw.unwrap_or(px), w, h, &|veil, score| v.overlaid(veil, score)),
        None => super::veil::find(raw.unwrap_or(px), w, h),
    };
    let known = |m: &[usize]| m.iter().filter(|&&i| zones.id[i] != NONE && graphic[zones.id[i] as usize]).count() as f64;
    let new: Vec<&Vec<usize>> = veils.iter().map(|v| &v.body).filter(|m| known(m) < VEIL_KNOWN * m.len() as f64).collect();
    let mut flattened = px.to_vec();
    let mut read = raw.unwrap_or(px).to_vec();
    if !new.is_empty() {
        let mut veil = vec![false; n];
        for m in new {
            let c = text::median_color(px, m);
            for &i in m {
                (flattened[i], read[i], veil[i]) = (c, c, true);
            }
        }
        (zones, graphic) = fills(&flattened, raw, w, h, &veil);
    }
    let veils = super::veil::join(veils.into_iter().filter(|v| v.shows(px, w, h)));
    let px = &flattened;
    // 行を選ぶ点数は、戻す前の JPEG で合わせたもの。戻すと細い筆画の濃さや太さが変わるので、文字も戻す前の画素で探す
    let lines = text::detect(&read, w, h, &zones, &graphic);
    let plains = plains(&zones, &graphic, w, h);
    let mut ink = vec![false; n];
    // 図形の面に載った文字の周りの、地の色に近い画素。値は、その地が無地ならその色
    let mut ground: Vec<Option<Option<[u8; 3]>>> = vec![None; n];
    let mut covered: Vec<bool> = zones.id.iter().map(|&k| k != NONE && graphic[k as usize]).collect();
    for l in &lines {
        for &i in &l.ink {
            ink[i] = true;
            covered[i] = true;
        }
        if l.on_flat {
            // 図形の面に載った文字の周り (JPEG のリンギングを含む) は、写真の手がかりにしない
            let b = l.bbox;
            // 行に重なる無地の色。離れた所にある同じ色の無地は見ない
            let under = |z: &Zone| z.bbox[0] <= b[2] && z.bbox[1] <= b[3] && z.bbox[2] >= b[0] && z.bbox[3] >= b[1];
            let near = zones.list.iter().zip(&plains).filter(|(z, _)| under(z)).filter_map(|(_, c)| *c);
            let plain = near.into_iter().find(|c| flat::cdiff(*c, l.ground) <= PLAIN_SAME);
            for y in b[1].saturating_sub(8)..=(b[3] + 8).min(h - 1) {
                for x in b[0].saturating_sub(8)..=(b[2] + 8).min(w - 1) {
                    covered[y * w + x] = true;
                    if flat::cdiff(px[y * w + x], l.ground) <= 40 {
                        ground[y * w + x] = Some(plain);
                    }
                }
            }
        }
    }
    // 写真の上の行の枠に収まる小さな単色の面は、太い縁取りの一部か、拾い損ねた筆画。文字の画素よりずっと広いものは、文字を載せたパネル
    let over_photo: Vec<&Line> = lines.iter().filter(|l| !l.on_flat).collect();
    let trim: Vec<bool> = zones
        .list
        .iter()
        .zip(&graphic)
        .map(|(z, g)| {
            *g && over_photo.iter().any(|l| {
                let (b, m) = (l.bbox, 10);
                let inside = z.bbox[0] + m >= b[0] && z.bbox[1] + m >= b[1] && z.bbox[2] <= b[2] + m && z.bbox[3] <= b[3] + m;
                inside && z.area < (2 * l.size() * l.size()).min(2 * l.ink.len())
            })
        })
        .collect();
    for i in 0..n {
        ink[i] |= zones.id[i] != NONE && trim[zones.id[i] as usize];
    }
    let photo = photo_cores(&covered, w, h);
    let mut class = vec![None; n];
    for i in 0..n {
        let zone = (zones.id[i] != NONE).then(|| zones.id[i] as usize);
        let plain = zone.map_or(ground[i].flatten(), |k| plains[k]);
        class[i] = if photo[i] {
            Some((Class::Photo, plain))
        } else if (zone.is_some_and(|k| graphic[k]) || ground[i].is_some()) && !ink[i] {
            Some((Class::Graphic, plain))
        } else {
            None
        };
    }
    spread(px, w, h, &mut class);
    let (class, plain) = (0..n).map(|i| if ink[i] { (Class::Text, None) } else { class[i].unwrap_or((Class::Photo, None)) }).unzip();
    Segmented { class, lines, plain, veils }
}

/// 無地の面と、その地の色。
/// 白い背景で撮った写真の白と、その下の白い地のように、広い 1 色の面は、どちらのものかが画素に残らない。手がかりは形だけで、
/// 長方形や帯のように凸形なら、描いた図形と分かる。手前の物や絵の形にえぐれているものと、画像いっぱいに広がるものを無地とする。
/// 図形とみた面のうち、無地の枠の中にある同じ色のもの (線や文字で切り離された続き) も含める
fn plains(zones: &Zones, graphic: &[bool], w: usize, h: usize) -> Vec<Option<[u8; 3]>> {
    let color = |z: &Zone| z.color.map(|v| v.round() as u8);
    let is_plain = |z: &Zone| z.convex > 0.0 && !z.veil && (z.bbox == [0, 0, w - 1, h - 1] || z.convex < CONVEX);
    let mut plain: Vec<usize> = (0..zones.list.len()).filter(|&k| is_plain(&zones.list[k])).collect();
    plain.sort_by_key(|&k| std::cmp::Reverse(zones.list[k].area));
    let within = |a: [usize; 4], b: [usize; 4]| a[0] >= b[0] && a[1] >= b[1] && a[2] <= b[2] && a[3] <= b[3];
    let of = |k: usize| {
        let (z, own) = (&zones.list[k], plain.contains(&k));
        let like = |p: &&Zone| flat::cdiff(color(p), color(z)) <= PLAIN_SAME && (own || graphic[k] && !z.veil && within(z.bbox, p.bbox));
        plain.iter().map(|&p| &zones.list[p]).find(like).map(color)
    };
    (0..zones.list.len()).map(of).collect()
}

/// 平らな面と、それぞれが図形の塗りか
fn fills(px: &[[u8; 3]], raw: Option<&[[u8; 3]]>, w: usize, h: usize, veil: &[bool]) -> (Zones, Vec<bool>) {
    let zones = flat::zones(px, w, h, veil);
    let mut graphic: Vec<bool> = zones.list.iter().map(|z| z.veil || is_graphic(z, w, h)).collect();
    if let Some(raw) = raw {
        drop_smooth(&zones, &mut graphic, raw, w, h);
    }
    drop_sky(&zones, &mut graphic, w * h);
    join_cut(&zones, &mut graphic, w, h);
    (zones, graphic)
}

/// 荒れを戻した絵 (jpeg.rs) で図形とみた面のうち、戻す前の画素 raw の値では図形と言えず、写真らしいものを図形から外す。
/// 写真の空・壁・ぼけた背景のようになめらかな所も、戻すと平らになるため。描いた塗りは、戻すとほとんど 1 色になる。
/// 狭い面は、写真の中では、ほかの図形から離れて散らばる
fn drop_smooth(zones: &Zones, graphic: &mut [bool], raw: &[[u8; 3]], w: usize, h: usize) {
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); zones.list.len()];
    for (i, &k) in zones.id.iter().enumerate().filter(|(_, k)| **k != NONE) {
        members[k as usize].push(i);
    }
    // 面の外側 ISLAND_REACH px の所のうち、ほかの図形の面が占める割合
    let company = |k: usize| {
        let around = members[k].iter().flat_map(|&i| {
            flat::N4.map(|(dx, dy)| {
                let (x, y) = ((i % w) as i32 + ISLAND_REACH * dx, (i / w) as i32 + ISLAND_REACH * dy);
                (x >= 0 && y >= 0 && x < w as i32 && y < h as i32).then(|| zones.id[y as usize * w + x as usize])
            })
        });
        let (mut all, mut near) = (0, 0);
        for j in around.flatten().filter(|&j| j != k as u32) {
            all += 1;
            near += (j != NONE && graphic[j as usize]) as usize;
        }
        near as f64 / all.max(1) as f64
    };
    let r3 = flat::range3(raw, w, h);
    let drop: Vec<usize> = (0..graphic.len())
        .filter(|&k| {
            let z = &zones.list[k];
            let small = (z.area as f64) < ISLAND * (w * h) as f64;
            let mixed = z.mode < RESTORED_MODE && !(z.ramp <= RAMP_WIDE && z.turns <= NEAT_TURNS);
            graphic[k]
                && !z.veil
                && (mixed || small && company(k) < COMPANY)
                && !is_graphic(&flat::again(z, &members[k], raw, &r3, w), w, h)
        })
        .collect();
    drop.into_iter().for_each(|k| graphic[k] = false);
}

/// 狭い勾配の面のうち、色の近い、図形でない面がそばにあるものは、図形から外す。
/// 写真の空が手前の物で区切られると、小さい方は 1 つの勾配で表せてしまうことがある
fn drop_sky(zones: &Zones, graphic: &mut [bool], n: usize) {
    let gap = |a: &Zone, b: &Zone| {
        let f = |k: usize| a.bbox[k].max(b.bbox[k]) as i64 - a.bbox[k + 2].min(b.bbox[k + 2]) as i64;
        f(0).max(f(1))
    };
    let near = |a: &Zone, b: &Zone| (0..3).all(|c| (a.color[c] - b.color[c]).abs() <= 25.0) && gap(a, b) <= 40;
    let drop: Vec<usize> = (0..graphic.len())
        .filter(|&k| {
            let z = &zones.list[k];
            let flat_color = z.grain < flat::SOLID || z.mode >= 0.7 && !is_white(z) && !is_black(z);
            let small_ramp = graphic[k] && !flat_color && (z.area as f64) < RAMP_AREA * n as f64;
            small_ramp && zones.list.iter().zip(graphic.iter()).any(|(o, g)| !g && 2 * o.area >= z.area && near(z, o))
        })
        .collect();
    for k in drop {
        graphic[k] = false;
    }
}

/// 枠線や文字の列で切り離された、図形の面の続きを図形にする。色がほとんど同じ面のうち、次のどちらか:
/// - 縁がくっきりしていて、大半が図形の面のすぐ隣にあるもの (枠線の外側に残る細い帯)
/// - 図形の面の隣にある、長方形に近いもの (文字の列で分かれたパネルの片側)
fn join_cut(zones: &Zones, graphic: &mut [bool], w: usize, h: usize) {
    let (zs, n) = (&zones.list, w * h);
    let like = |a: &Zone, b: &Zone| (0..3).all(|c| (a.color[c] - b.color[c]).abs() <= 4.0);
    let is_band = |z: &Zone| z.crisp >= 0.85 && z.turns <= 6.5;
    let is_block = |z: &Zone| !is_black(z) && z.crisp >= 0.7 && z.mode >= 0.2 && z.fill >= 0.85 && inset(z, w, h);
    let cut: Vec<(usize, usize)> = (0..zs.len())
        .filter(|&k| !graphic[k] && zs[k].area >= 1500 && (is_band(&zs[k]) || is_block(&zs[k])))
        .filter_map(|k| {
            let of = (0..zs.len()).filter(|&g| {
                graphic[g] && !zs[g].veil && zs[g].area > zs[k].area && zs[g].area as f64 >= WIDE * n as f64 && like(&zs[k], &zs[g])
            });
            of.max_by_key(|&g| zs[g].area).map(|g| (k, g))
        })
        .collect();
    for (k, g) in cut {
        let body: Vec<bool> = zones.id.iter().map(|&i| i == g as u32).collect();
        let Some(d) = crate::eval::distance_to(&body, w, h) else { continue };
        let near = (0..n).filter(|&i| zones.id[i] == k as u32 && d[i] <= CUT_REACH).count();
        graphic[k] = is_band(&zs[k]) && 2 * near >= zs[k].area || is_block(&zs[k]) && near > 0;
    }
}

/// 種類の決まった画素から、色の変わり目を越えるほど高くつく道のりで広げて、残りの画素を埋める。
/// 文字の画素も通り抜ける。縁のにじみは近い色の側に付き、JPEG で荒れた塗りの縁に写真が食い込まない
fn spread<T: Copy>(px: &[[u8; 3]], w: usize, h: usize, class: &mut [Option<T>]) {
    // 道のりは整数なので、値ごとの桶に入れて小さい順に取り出す
    let mut buckets: std::collections::BTreeMap<u32, Vec<(usize, T)>> = Default::default();
    let push = |b: &mut std::collections::BTreeMap<u32, Vec<(usize, T)>>, i: usize, d: u32, c: T, class: &[Option<T>]| {
        for j in flat::neighbors(i, w, h) {
            if class[j].is_none() {
                b.entry(d + 1 + flat::cdiff(px[i], px[j]) as u32).or_default().push((j, c));
            }
        }
    };
    for i in 0..class.len() {
        if let Some(c) = class[i] {
            push(&mut buckets, i, 0, c, class);
        }
    }
    while let Some((d, v)) = buckets.pop_first() {
        for (i, c) in v {
            if class[i].is_none() {
                class[i] = Some(c);
                push(&mut buckets, i, d, c, class);
            }
        }
    }
}

/// 覆われていない画素を FRINGE だけ削って残った塊のうち、広いもの (削った分は spread が埋める)
fn photo_cores(covered: &[bool], w: usize, h: usize) -> Vec<bool> {
    let n = w * h;
    let Some(d) = crate::eval::distance_to(covered, w, h) else { return vec![true; n] };
    let mut out = vec![false; n];
    let min = PHOTO_MIN.max(PHOTO_MIN_RATIO * n as f64);
    for m in super::text::components(|i| d[i] > FRINGE, n, w) {
        if m.len() as f64 >= min && m.iter().any(|&i| d[i] >= BODY) {
            for i in m {
                out[i] = true;
            }
        }
    }
    out
}
