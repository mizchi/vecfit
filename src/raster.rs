//! 書き出す SVG を resvg で描くのと同じ画素を、SVG の文字列を usvg で読まずに描く。
//!
//! usvg は path の d を svgtypes::SimplifyingPathParser で読み、座標を f32 にして tiny-skia のパスにする。
//! resvg は塗りを fill_path (nonzero、アンチエイリアスあり、不透明の単色)、線を stroke_path で描く。
//! ここでも同じ d の文字列を同じ手順で読み、同じ tiny-skia の呼び出しで描くので、画素は同じになる。
//! 速くなるのは、XML・属性・スタイルの読み込みを省くことと、読んだパスと線の輪郭を d の文字列ごとに覚えておくこと
//! (局所最適化では、動かさない図形・線の d は反復の間で変わらない)。
//! また、同じ矩形に前回描いた命令を覚えておき、前から同じ命令が続く所までは、そのとき覚えた画素から描き始める (draw)。

use crate::LayerPaths;
use resvg::tiny_skia as sk;
use std::cell::RefCell;
use std::collections::HashMap;

/// 覚えておくパスの数の上限 (超えたら捨てる)
const CACHE_MAX: usize = 4096;

#[derive(Default)]
struct Cache {
    paths: HashMap<String, Option<sk::Path>>,
    /// (太さの文字列, d) → 線の輪郭 (stroke_path が太さ > 1px のときに作って塗るもの)
    outlines: HashMap<(String, String), Option<sk::Path>>,
}

thread_local! {
    static CACHE: RefCell<Cache> = RefCell::new(Cache::default());
}

/// usvg の convert_path_data と同じ
fn parse_d(d: &str) -> Option<sk::Path> {
    let mut b = sk::PathBuilder::new();
    for seg in svgtypes::SimplifyingPathParser::from(d) {
        let Ok(seg) = seg else { break };
        match seg {
            svgtypes::SimplePathSegment::MoveTo { x, y } => b.move_to(x as f32, y as f32),
            svgtypes::SimplePathSegment::LineTo { x, y } => b.line_to(x as f32, y as f32),
            svgtypes::SimplePathSegment::Quadratic { x1, y1, x, y } => b.quad_to(x1 as f32, y1 as f32, x as f32, y as f32),
            svgtypes::SimplePathSegment::CurveTo { x1, y1, x2, y2, x, y } => {
                b.cubic_to(x1 as f32, y1 as f32, x2 as f32, y2 as f32, x as f32, y as f32)
            }
            svgtypes::SimplePathSegment::ClosePath => b.close(),
        }
    }
    b.finish()
}

/// 座標が整数の、軸に沿った長方形 (x0, y0, x1, y1) なら返す。
/// そういう長方形は、どの画素も全部覆うか全く覆わないので、アンチエイリアスの塗りは「中の画素をその色にする」と同じ
fn int_rect(path: &sk::Path) -> Option<(f32, f32, f32, f32)> {
    use sk::PathSegment::{Close, LineTo, MoveTo};
    let segs: Vec<sk::PathSegment> = path.segments().collect();
    let pts: Vec<sk::Point> = match segs.as_slice() {
        [MoveTo(a), LineTo(b), LineTo(c), LineTo(d), Close] => vec![*a, *b, *c, *d],
        [MoveTo(a), LineTo(b), LineTo(c), LineTo(d), LineTo(e), Close] if e == a => vec![*a, *b, *c, *d],
        _ => return None,
    };
    if pts.iter().any(|q| q.x.fract() != 0.0 || q.y.fract() != 0.0 || q.x.abs() > 1e6 || q.y.abs() > 1e6) {
        return None;
    }
    // 4 辺が交互に横・縦 (どちらから始まってもよい)
    let axis = |a: sk::Point, b: sk::Point| (a.y == b.y, a.x == b.x);
    let e: Vec<(bool, bool)> = (0..4).map(|i| axis(pts[i], pts[(i + 1) % 4])).collect();
    let alt = (e[0] == (true, false) && e[1] == (false, true) && e[2] == (true, false) && e[3] == (false, true))
        || (e[0] == (false, true) && e[1] == (true, false) && e[2] == (false, true) && e[3] == (true, false));
    if !alt {
        return None;
    }
    let b = path.bounds();
    Some((b.left(), b.top(), b.right(), b.bottom()))
}

/// 整数の長方形を、平行移動 (tx, ty) して不透明の色で塗る (tiny-skia の fill_path と同じ画素)
fn fill_int_rect(pm: &mut sk::Pixmap, (x0, y0, x1, y1): (f32, f32, f32, f32), (tx, ty): (f32, f32), color: [u8; 3]) {
    let (w, h) = (pm.width() as i64, pm.height() as i64);
    let cl = |v: f32, n: i64| (v as i64).clamp(0, n) as usize;
    let (ax, bx) = (cl(x0 + tx, w), cl(x1 + tx, w));
    let (ay, by) = (cl(y0 + ty, h), cl(y1 + ty, h));
    let px = [color[0], color[1], color[2], 255];
    let w = w as usize;
    let data = pm.data_mut();
    for y in ay..by {
        for c in data[(y * w + ax) * 4..(y * w + bx) * 4].chunks_exact_mut(4) {
            c.copy_from_slice(&px);
        }
    }
}

fn stroke_of(wd: &str) -> sk::Stroke {
    // usvg: stroke-width は Length として読み、数値を f32 にする。miterlimit の既定は 4
    let width = wd.parse::<svgtypes::Length>().map(|l| l.number as f32).unwrap_or(1.0);
    sk::Stroke { width, miter_limit: 4.0, line_cap: sk::LineCap::Round, line_join: sk::LineJoin::Round, dash: None }
}

/// 描く命令 1 つ: (塗りなら None、線なら太さの文字列, 色, d)
type Op<'a> = (Option<&'a str>, [u8; 3], &'a str);

/// ある矩形に前回描いた命令と、いくつかの命令を描き終えた時点の画素 (命令の番号の昇順)
struct Prefix {
    rect: (u32, u32, u32, u32),
    ops: Vec<(Option<String>, [u8; 3], String)>,
    snaps: Vec<(usize, Vec<u8>)>,
}

/// 矩形ごとに覚える数
const PREFIX_MAX: usize = 6;
/// 1 つの矩形で覚える画素の量の上限 (バイト)。超えたら、その先は覚えない
const PREFIX_BYTES: usize = 8 << 20;

thread_local! {
    /// 最近描いた矩形 (新しい順)
    static PREFIXES: RefCell<Vec<Prefix>> = const { RefCell::new(Vec::new()) };
}

/// viewBox が 0 0 w h の SVG のうち、矩形 (x0, y0, 幅, 高さ) の画素を白背景に描く (try_render_rect と同じ画素)。
///
/// 描く命令 (塗り・線) を順に重ねるだけなので、ある命令を描いた後の画素は、矩形とそこまでの命令だけで決まる。
/// そこで、同じ矩形に前回描いたときの命令と、いくつかの時点の画素を覚えておき、前から同じ命令が続く所までは覚えた画素を使い、
/// その先だけを描く (局所最適化では、動かす図形より下のレイヤは反復の間で変わらない)。
/// 画素を覚えるのは、前回と食い違った命令の直前だけ (次もそこで食い違うことが多い。ほかの時点の写しは取らない)
pub fn draw(lps: &[LayerPaths], rect: (u32, u32, u32, u32)) -> sk::Pixmap {
    let (x0, y0, rw, rh) = rect;
    let ops: Vec<Op> = lps
        .iter()
        .flat_map(|l| {
            let fill = l.fill.as_deref().map(|d| (None, l.color, d));
            fill.into_iter().chain(l.strokes.iter().map(|(wd, d)| (Some(wd.as_str()), l.color, d.as_str())))
        })
        .collect();
    let size = sk::IntSize::from_wh(rw, rh).unwrap();
    let mut pm = None;
    // try_render_rect と同じ変換 (拡大率は w / w = 1 で、平行移動だけ)
    let tf = sk::Transform::from_translate(-(x0 as f32), -(y0 as f32));
    PREFIXES.with_borrow_mut(|prefixes| {
        // 同じ矩形のうち、前から同じ命令が最も長く続くものを使う (全面の描画は、桁数の違う 2 種類の呼び出しが交互に来る)
        let common = |p: &Prefix| p.ops.iter().zip(&ops).take_while(|(a, b)| a.0.as_deref() == b.0 && a.1 == b.1 && a.2 == b.2).count();
        let best = prefixes
            .iter()
            .enumerate()
            .filter(|(_, p)| p.rect == rect)
            .map(|(k, p)| (common(p), k))
            .max_by_key(|&(n, k)| (n, usize::MAX - k));
        let (same, mut pre) = match best {
            Some((n, k)) if n > 0 => (n, prefixes.remove(k)),
            _ => (0, Prefix { rect, ops: Vec::new(), snaps: Vec::new() }),
        };
        pre.ops.truncate(same);
        pre.snaps.retain(|(k, _)| *k < same);
        // 0 で埋めてから塗り直さずに、はじめから覚えた画素か白 (乗算済みの RGBA で 4 バイトとも 255) で作る
        let (data, start) = match pre.snaps.last() {
            Some((k, px)) => (px.clone(), k + 1),
            None => (vec![255u8; size.width() as usize * size.height() as usize * 4], 0),
        };
        let pm = pm.insert(sk::Pixmap::from_vec(data, size).unwrap());
        let room = pre.snaps.len() * pm.data().len() < PREFIX_BYTES;
        CACHE.with_borrow_mut(|c| {
            if c.paths.len() + c.outlines.len() > CACHE_MAX {
                c.paths.clear();
                c.outlines.clear();
            }
            for (k, op) in ops.iter().enumerate().skip(start) {
                draw_op(pm, c, *op, tf);
                if k + 1 == same && room {
                    pre.snaps.push((k, pm.data().to_vec()));
                }
            }
        });
        pre.ops.extend(ops[same..].iter().map(|op| (op.0.map(str::to_string), op.1, op.2.to_string())));
        prefixes.insert(0, pre);
        prefixes.truncate(PREFIX_MAX);
    });
    pm.unwrap()
}

/// 命令 1 つを描く (resvg と同じ呼び出し)
fn draw_op(pm: &mut sk::Pixmap, c: &mut Cache, (wd, color, d): Op, tf: sk::Transform) {
    let mut paint = sk::Paint::default();
    paint.set_color_rgba8(color[0], color[1], color[2], 255);
    let Some(wd) = wd else {
        let path = c.paths.entry(d.to_string()).or_insert_with(|| parse_d(d));
        // resvg の fill_path: 幅か高さが 0 のパスは描かない
        if let Some(path) = path.as_ref().filter(|p| p.bounds().width() != 0.0 && p.bounds().height() != 0.0) {
            match int_rect(path) {
                // 背景の全面の長方形など。4×4 の標本で塗らずに、中の画素を埋める
                Some(r) => fill_int_rect(pm, r, (tf.tx, tf.ty), color),
                None => pm.fill_path(path, &paint, sk::FillRule::Winding, tf, None),
            }
        }
        return;
    };
    let stroke = stroke_of(wd);
    if stroke.width <= 1.0 {
        // 1px 以下は tiny-skia が輪郭を作らずに描く (hairline)。そのまま呼ぶ
        let path = c.paths.entry(d.to_string()).or_insert_with(|| parse_d(d));
        if let Some(path) = path {
            pm.stroke_path(path, &paint, &stroke, tf, None);
        }
        return;
    }
    // stroke_path は、平行移動だけの変換では、輪郭 (path.stroke(stroke, 1.0)) を作って nonzero で塗る
    let key = (wd.to_string(), d.to_string());
    if !c.outlines.contains_key(&key) {
        let path = c.paths.entry(d.to_string()).or_insert_with(|| parse_d(d));
        let outline = path.as_ref().and_then(|p| p.stroke(&stroke, 1.0));
        c.outlines.insert(key.clone(), outline);
    }
    if let Some(outline) = &c.outlines[&key] {
        pm.fill_path(outline, &paint, sk::FillRule::Winding, tf, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 塗り (相対・省略形・弧を含む d)、太さ 1px 以下と超の線、2 種類の太さを、全体と一部の矩形で描いて、
    /// SVG を resvg で描いたものと画素が同じか
    #[test]
    fn same_pixels_as_resvg() {
        let lps = vec![
            LayerPaths {
                color: [200, 40, 30],
                fill: Some("M3.5 4h20.25v14.5H3.5zM8 8l5 1.5 1 6-6.5-1z".into()),
                strokes: vec![("2.4".into(), "M2 30C10 20 20 40 38 28".into())],
            },
            LayerPaths {
                color: [20, 90, 220],
                fill: Some("M30 6a7.3 5.1 20 1 0 1 0zm-4 20q6-8 9 0t5 6".into()),
                strokes: vec![("0.8".into(), "M1 1L39 39".into()), ("3.15".into(), "M5 36h10l3-3M20 20l.4.3".into())],
            },
        ];
        let (w, h) = (40, 40);
        let mut lps = lps;
        // 整数の長方形 (全面の背景、はみ出すもの、向きと始点の違うもの)。長方形でない 4 点の多角形も混ぜる
        let rects = ["M0 0h40v40h-40z", "M30 -5v20h20v-20z", "M5 12h7v3h-7v-3z", "M2 2h5l1 5h-6z", "M10.5 1h3v3h-3z"];
        for (i, d) in rects.iter().enumerate() {
            lps.insert(
                i * 2 % (lps.len() + 1),
                LayerPaths { color: [60 + 30 * i as u8, 160, 90], fill: Some(d.to_string()), strokes: vec![] },
            );
        }
        let svg = crate::svg_of(&lps, w as usize, h as usize);
        for rect in [(0, 0, w, h), (3, 5, 17, 11), (25, 0, 15, 40)] {
            let want = crate::try_render_rect(&svg, w, h, rect).unwrap();
            let got: Vec<[u8; 3]> = draw(&lps, rect).data().chunks(4).map(|c| [c[0], c[1], c[2]]).collect();
            assert!(want.iter().filter(|c| **c != [255; 3]).count() > 20, "{rect:?}");
            assert_eq!(want, got, "{rect:?}");
            // 2 回目は覚えたパスで描く
            let again: Vec<[u8; 3]> = draw(&lps, rect).data().chunks(4).map(|c| [c[0], c[1], c[2]]).collect();
            assert_eq!(want, again, "{rect:?}");
        }
        // 前回と途中まで同じ命令を続けて描く (覚えた画素から続きを描く) ときも、resvg と同じ画素になる。
        // 後ろだけ変える・前だけ変える・増やす・減らす・線の太さだけ変える
        let mut variants = vec![lps.clone()];
        let mut v = lps.clone();
        v.last_mut().unwrap().fill = Some("M28 5a7 5 20 1 0 1 0z".into());
        variants.push(v.clone());
        v[0].fill = Some("M1 1h30v30h-30z".into());
        variants.push(v.clone());
        v.push(LayerPaths { color: [5, 5, 5], fill: None, strokes: vec![("1.5".into(), "M3 3L30 20".into())] });
        variants.push(v.clone());
        v.last_mut().unwrap().strokes[0].0 = "2".into();
        variants.push(v.clone());
        v.truncate(3);
        variants.push(v.clone());
        variants.push(lps.clone());
        for rect in [(0, 0, w, h), (3, 5, 17, 11)] {
            for v in &variants {
                let svg = crate::svg_of(v, w as usize, h as usize);
                let want = crate::try_render_rect(&svg, w, h, rect).unwrap();
                let got: Vec<[u8; 3]> = draw(v, rect).data().chunks(4).map(|c| [c[0], c[1], c[2]]).collect();
                assert_eq!(want, got, "{rect:?}");
            }
        }
    }
}
