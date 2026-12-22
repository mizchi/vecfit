//! 書き出す SVG を resvg で描くのと同じ画素を、SVG の文字列を usvg で読まずに描く。
//!
//! usvg は path の d を svgtypes::SimplifyingPathParser で読み、座標を f32 にして tiny-skia のパスにする。
//! resvg は塗りを fill_path (nonzero、アンチエイリアスあり、不透明の単色)、線を stroke_path で描く。
//! ここでも同じ d の文字列を同じ手順で読み、同じ tiny-skia の呼び出しで描くので、画素は同じになる。
//! 速くなるのは、XML・属性・スタイルの読み込みを省くことと、読んだパスと線の輪郭を d の文字列ごとに覚えておくこと
//! (局所最適化では、動かさない図形・線の d は反復の間で変わらない)。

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

/// viewBox が 0 0 w h の SVG のうち、矩形 (x0, y0, 幅, 高さ) の画素を白背景に描く (try_render_rect と同じ画素)
pub fn draw(lps: &[LayerPaths], (x0, y0, rw, rh): (u32, u32, u32, u32)) -> sk::Pixmap {
    let mut pm = sk::Pixmap::new(rw, rh).unwrap();
    pm.fill(sk::Color::WHITE);
    // try_render_rect と同じ変換 (拡大率は w / w = 1 で、平行移動だけ)
    let tf = sk::Transform::from_translate(-(x0 as f32), -(y0 as f32));
    CACHE.with_borrow_mut(|c| {
        if c.paths.len() + c.outlines.len() > CACHE_MAX {
            c.paths.clear();
            c.outlines.clear();
        }
        for l in lps {
            let mut paint = sk::Paint::default();
            paint.set_color_rgba8(l.color[0], l.color[1], l.color[2], 255);
            if let Some(d) = &l.fill {
                let path = c.paths.entry(d.clone()).or_insert_with(|| parse_d(d));
                // resvg の fill_path: 幅か高さが 0 のパスは描かない
                if let Some(path) = path.as_ref().filter(|p| p.bounds().width() != 0.0 && p.bounds().height() != 0.0) {
                    match int_rect(path) {
                        // 背景の全面の長方形など。4×4 の標本で塗らずに、中の画素を埋める
                        Some(r) => fill_int_rect(&mut pm, r, (tf.tx, tf.ty), l.color),
                        None => pm.fill_path(path, &paint, sk::FillRule::Winding, tf, None),
                    }
                }
            }
            for (wd, d) in &l.strokes {
                let stroke = stroke_of(wd);
                if stroke.width <= 1.0 {
                    // 1px 以下は tiny-skia が輪郭を作らずに描く (hairline)。そのまま呼ぶ
                    let path = c.paths.entry(d.clone()).or_insert_with(|| parse_d(d));
                    if let Some(path) = path {
                        pm.stroke_path(path, &paint, &stroke, tf, None);
                    }
                    continue;
                }
                // stroke_path は、平行移動だけの変換では、輪郭 (path.stroke(stroke, 1.0)) を作って nonzero で塗る
                let key = (wd.clone(), d.clone());
                if !c.outlines.contains_key(&key) {
                    let path = c.paths.entry(d.clone()).or_insert_with(|| parse_d(d));
                    let outline = path.as_ref().and_then(|p| p.stroke(&stroke, 1.0));
                    c.outlines.insert(key.clone(), outline);
                }
                if let Some(outline) = &c.outlines[&key] {
                    pm.fill_path(outline, &paint, sk::FillRule::Winding, tf, None);
                }
            }
        }
    });
    pm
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
    }
}
