//! 手続き的に作った小さな画像での確認。

use super::jpeg;
use super::measure::{self, contrast};
use super::model::{self, Grid, Look, Model};
use super::palette;
use super::ramp;
use super::segment::{Class, Segmented, segment, segment_restored};
use super::veil::{Tint, Veil};
use super::vit::Vit;

const W: usize = 320;
const H: usize = 240;

type Px = Vec<[u8; 3]>;

/// 写真の代わり: なだらかな色むらに、細かい揺らぎを乗せたもの
fn grainy(seed: u64) -> impl FnMut(usize, usize) -> [u8; 3] {
    let mut rng = crate::quantize::Rng(seed);
    move |x, y| {
        let (x, y) = (x as f64, y as f64);
        let base = [
            120.0 + 60.0 * (x / 23.0).sin() * (y / 31.0).cos(),
            110.0 + 50.0 * (x / 17.0 + y / 29.0).sin(),
            90.0 + 40.0 * (y / 19.0).cos(),
        ];
        let n = 24.0 * (rng.f64() - 0.5);
        base.map(|v| (v + n + 6.0 * (rng.f64() - 0.5)).clamp(0.0, 255.0) as u8)
    }
}

fn fill(px: &mut Px, [x0, y0, x1, y1]: [usize; 4], mut f: impl FnMut(usize, usize) -> [u8; 3]) {
    for y in y0..y1 {
        for x in x0..x1 {
            px[y * W + x] = f(x, y);
        }
    }
}

/// 文字の代わり: 太さ 3px の「E」に似た形を n 個並べる (1 文字 12×20px、間隔 4px)
fn letters(px: &mut Px, x0: usize, y0: usize, n: usize, c: [u8; 3]) {
    letters_every(px, x0, y0, n, 16, c);
}

fn letters_every(px: &mut Px, x0: usize, y0: usize, n: usize, step: usize, c: [u8; 3]) {
    for k in 0..n {
        let x = x0 + step * k;
        fill(px, [x, y0, x + 3, y0 + 20], |_, _| c);
        for y in [y0, y0 + 8, y0 + 17] {
            fill(px, [x, y, x + 12, y + 3], |_, _| c);
        }
    }
}

fn share(class: &[Class], [x0, y0, x1, y1]: [usize; 4], c: Class) -> f64 {
    let n = (y0..y1).flat_map(|y| (x0..x1).map(move |x| y * W + x)).filter(|&i| class[i] == c).count();
    n as f64 / ((x1 - x0) * (y1 - y0)) as f64
}

/// 白地に、写真・単色の四角・文字を並べた画像
fn page() -> Px {
    let mut px = vec![[255; 3]; W * H];
    fill(&mut px, [20, 20, 160, 140], grainy(1));
    fill(&mut px, [200, 40, 280, 120], |_, _| [20, 99, 200]);
    letters(&mut px, 30, 180, 8, [40, 40, 40]);
    px
}

#[test]
fn separates_photo_solid_and_text() {
    let s = segment(&page(), W, H);
    assert!(share(&s.class, [22, 22, 158, 138], Class::Photo) > 0.99);
    assert!(share(&s.class, [200, 40, 280, 120], Class::Graphic) > 0.99);
    assert!(share(&s.class, [165, 0, 195, 170], Class::Graphic) > 0.99);
    assert_eq!(s.lines.len(), 1, "{:?}", s.lines.iter().map(|l| l.bbox).collect::<Vec<_>>());
    let l = &s.lines[0];
    assert_eq!((l.bbox, l.size(), l.on_flat, l.vertical), ([30, 180, 153, 199], 20, true, false));
    assert_eq!((l.color, l.ground), ([40; 3], [255; 3]));
}

/// 手前の物でえぐれた 1 色の地は無地、同じ画像のパネルと四角は図形のまま
#[test]
fn ground_behind_a_subject_is_plain_but_panels_are_not() {
    let mut px = vec![[250, 250, 250]; W * H];
    fill(&mut px, [0, 0, 90, H], |_, _| [20, 99, 200]);
    fill(&mut px, [110, 30, 150, 60], |_, _| [220, 60, 40]);
    let mut photo = grainy(7);
    for y in 60..H {
        for x in 170..300 {
            let (dx, dy) = ((x as f64 - 235.0) / 60.0, (y as f64 - 160.0) / 95.0);
            if dx * dx + dy * dy < 1.0 {
                px[y * W + x] = photo(x, y);
            }
        }
    }
    letters(&mut px, 105, 100, 3, [30, 30, 30]);
    let s = segment(&px, W, H);
    let plain = |b: [usize; 4]| {
        let v: Vec<_> = (b[1]..b[3]).flat_map(|y| (b[0]..b[2]).map(move |x| y * W + x)).map(|i| s.plain[i]).collect();
        v.iter().filter(|c| c.is_some_and(|c| c == [250; 3])).count() as f64 / v.len() as f64
    };
    assert!(plain([95, 5, 315, 28]) > 0.99);
    // 文字のすぐ周りも地に含め、文字は含めない
    assert!(plain([100, 122, 160, 235]) > 0.99);
    assert!(s.class.iter().zip(&s.plain).all(|(c, p)| *c != Class::Text || p.is_none()));
    assert_eq!((plain([2, 2, 86, H - 2]), plain([113, 33, 147, 57]), plain([210, 100, 260, 220])), (0.0, 0.0, 0.0));
    let r = measure::measure(&px, &px, W, H, &s, 4);
    assert_eq!(r.area.iter().sum::<usize>() + r.plain.iter().map(|p| p.1[0]).sum::<usize>(), W * H);
    assert_eq!((r.plain.len(), r.plain[0].0), (1, [250; 3]));
}

/// 枠線で切り離された地の続きも無地。離れた所にある同じ色のパネルは含めない
#[test]
fn plain_ground_continues_inside_a_frame() {
    let mut px = vec![[255; 3]; W * H];
    fill(&mut px, [40, 40, 280, 200], |_, _| [30, 30, 30]);
    fill(&mut px, [43, 43, 277, 197], |_, _| [255; 3]);
    let s = segment(&px, W, H);
    assert!(s.plain[120 * W + 160].is_some() && s.plain[10 * W + 10].is_some());
    // 左の白いパネル (凸形) と、右の写真の中の白い背景 (えぐれた形)
    let mut px = vec![[255; 3]; W * H];
    fill(&mut px, [130, 0, W, H], grainy(3));
    fill(&mut px, [150, 0, W, 90], |x, y| if (200..260).contains(&x) && y > 30 { [90, 60, 40] } else { [255; 3] });
    let s = segment(&px, W, H);
    assert!(s.plain[20 * W + 170].is_some());
    assert!(s.plain[120 * W + 60].is_none());
    // パネルの文字の周りが荒れていても (JPEG)、離れた所の無地とは数えない
    fill(&mut px, [18, 58, 118, 84], |x, y| [255 - 9 * ((x + y) % 2) as u8; 3]);
    letters(&mut px, 22, 62, 6, [40, 40, 40]);
    let s = segment(&px, W, H);
    assert!(s.plain[20 * W + 170].is_some());
    assert_eq!((0..W * H).filter(|&i| i % W < 128 && s.plain[i].is_some()).count(), 0);
}

/// 写真の横の白い紙面は、JPEG で縁ががたつき、縁の近くの色が散っていても図形
#[test]
fn white_card_with_ragged_edge_is_graphic() {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], grainy(11));
    let mut rng = crate::quantize::Rng(2);
    let edge: Vec<usize> = (0..H).map(|_| 150 + (12.0 * rng.f64()) as usize).collect();
    for y in 0..H {
        let e = edge[y / 6];
        fill(&mut px, [0, y, e, y + 1], |x, _| [if x + 24 > e { 250 + ((x / 3 + y / 3) % 4) as u8 } else { 255 }; 3]);
    }
    assert!(share(&segment(&px, W, H).class, [0, 0, 145, H], Class::Graphic) > 0.99);
}

#[test]
fn convexity_tells_panels_from_notched_ground() {
    let of = |on: &dyn Fn(usize, usize) -> bool| super::flat::convexity(&(0..W * H).filter(|i| on(i % W, i / W)).collect::<Vec<_>>(), W, H);
    assert!((of(&|x, y| x < 100 && y >= 20) - 1.0).abs() < 1e-9);
    // 穴は数えない
    assert!((of(&|x, y| x < 100 && !((20..60).contains(&x) && (50..90).contains(&y))) - 1.0).abs() < 1e-9);
    assert!(of(&|x, y| (x as f64 - 160.0).hypot(y as f64 - 120.0) < 80.0) > 0.98);
    assert!(of(&|x, y| (x as f64) < 200.0 - 0.3 * y as f64) > 0.98);
    // 縁が 1 ブロックおきに 5px ずつ引っ込んでも、ほとんど変わらない
    assert!(of(&|x, y| x < 200 - 5 * (y / 8 % 2)) > 0.97);
    // 240 × 240 のうち、右下の 120 × 120 が欠けた形
    let v = of(&|x, y| x < 240 && !(x >= 120 && y >= 120));
    assert!((v - 6.0 / 7.0).abs() < 1e-3, "{v}");
}

#[test]
fn text_on_photo_is_a_line_over_photo() {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], grainy(2));
    letters(&mut px, 40, 100, 8, [255; 3]);
    let s = segment(&px, W, H);
    assert_eq!(s.lines.len(), 1);
    assert!(!s.lines[0].on_flat);
    assert_eq!(s.lines[0].color, [255; 3]);
    assert!(share(&s.class, [0, 0, W, 90], Class::Photo) > 0.99);
}

/// 写真の上でも、はっきりした色でそろっていれば 2 文字で行になる
#[test]
fn two_clear_letters_on_photo_are_a_line() {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], grainy(2));
    letters(&mut px, 40, 100, 2, [220; 3]);
    let lines = segment(&px, W, H).lines;
    assert_eq!(lines.iter().map(|l| (l.bbox, l.on_flat)).collect::<Vec<_>>(), [([40, 100, 67, 119], false)]);
}

/// 明るい線が 5 つ並んでいても、高さも下の端も不ぞろいで色が荒れていれば、写真の模様
#[test]
fn uneven_marks_in_photo_are_not_a_line() {
    let mut rng = crate::quantize::Rng(11);
    let mut mark = |_, _| {
        let n = 30.0 * (rng.f64() - 0.5);
        [195.0, 195.0, 170.0].map(|v| (v + n) as u8)
    };
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], grainy(2));
    for (k, (y, h)) in [(100, 20), (105, 12), (98, 17), (104, 21), (101, 13)].into_iter().enumerate() {
        let x = 40 + 14 * k;
        fill(&mut px, [x, y, x + 3 + k % 2, y + h], &mut mark);
        fill(&mut px, [x, y + h / 2, x + 10, y + h / 2 + 3], &mut mark);
    }
    assert_eq!(segment(&px, W, H).lines.len(), 0);
}

/// 写真の上のパネルに引いた枠線が切れていて、枠の外の余白が 2 つの切れ端になっても、パネルまで文字にはしない
#[test]
fn broken_frame_does_not_turn_the_panel_into_text() {
    // 枠の外の余白の幅。4 は塗りの割合で行から外れ、7 は行になっても、中の面は残る
    for m in [4, 7] {
        let (yellow, white) = ([255, 230, 27], [255; 3]);
        let mut px = vec![[0; 3]; W * H];
        fill(&mut px, [0, 0, W, H], grainy(2));
        fill(&mut px, [40, 20, 130, 170], |_, _| yellow);
        fill(&mut px, [40 + m, 20 + m, 130 - m, 170 - m], |_, _| white);
        fill(&mut px, [43 + m, 23 + m, 127 - m, 167 - m], |_, _| yellow);
        fill(&mut px, [40, 90, 41 + m, 94], |_, _| white);
        fill(&mut px, [129 - m, 86, 130, 90], |_, _| white);
        let s = segment(&px, W, H);
        assert_eq!(share(&s.class, [43 + m, 23 + m, 127 - m, 167 - m], Class::Graphic), 1.0, "余白 {m}");
        assert!(m == 7 || s.lines.is_empty(), "余白 {m}");
    }
}

/// 写真だけ・図形だけの画像に、ほかの種類は出ない
#[test]
fn plain_images_have_one_class() {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], grainy(3));
    assert!(segment(&px, W, H).class.iter().all(|&c| c == Class::Photo));
    let px = vec![[240, 200, 90]; W * H];
    assert!(segment(&px, W, H).class.iter().all(|&c| c == Class::Graphic));
}

/// 直線の勾配と円の勾配は図形。勾配にむらと揺らぎを乗せたもの (空のような所) は写真
#[test]
fn rendered_gradient_is_graphic_but_uneven_one_is_not() {
    let mut px = vec![[0; 3]; W * H];
    let lin = |x: usize, y: usize| (x as f64 * 0.3 + y as f64 * 0.4) as u8;
    fill(&mut px, [0, 0, W, H], |x, y| [40 + lin(x, y), 90 + lin(x, y) / 2, 200]);
    assert!(share(&segment(&px, W, H).class, [0, 0, W, H], Class::Graphic) > 0.99);
    fill(&mut px, [0, 0, W, H], |x, y| {
        let r = (x as f64 - 100.0).hypot(y as f64 - 90.0);
        [(250.0 - 0.6 * r) as u8, (220.0 - 0.5 * r) as u8, 160]
    });
    assert!(share(&segment(&px, W, H).class, [0, 0, W, H], Class::Graphic) > 0.99);
    let mut rng = crate::quantize::Rng(4);
    fill(&mut px, [0, 0, W, H], |x, y| {
        let (x, y) = (x as f64, y as f64);
        let v = 0.4 * y + 5.0 * (x / 37.0).sin() * (y / 23.0).cos() + 2.0 * rng.f64();
        [(90.0 + v) as u8, (140.0 + v) as u8, (200.0 + v / 2.0) as u8]
    });
    assert!(share(&segment(&px, W, H).class, [0, 0, W, H], Class::Photo) > 0.99);
}

/// 薄い 2 色の縞は、隣との色の差が小さくても図形で、文字の行にもならない
#[test]
fn pale_stripes_are_graphic() {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], |x, y| if (x + y) / 34 % 2 == 0 { [243, 248, 238] } else { [233, 228, 216] });
    let s = segment(&px, W, H);
    assert!(s.class.iter().all(|&c| c == Class::Graphic));
    assert!(s.lines.is_empty());
}

/// 写真がわずかに (2%) 透ける白い面は図形。透け方が強いと、下の写真の揺らぎが残って写真になる
#[test]
fn veil_over_photo_is_graphic() {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], grainy(5));
    let below = px.clone();
    fill(&mut px, [40, 60, 280, 200], |x, y| below[y * W + x].map(|v| (0.98 * 255.0 + 0.02 * v as f64).round() as u8));
    let s = segment(&px, W, H);
    assert!(share(&s.class, [44, 64, 276, 196], Class::Graphic) > 0.99);
    assert!(share(&s.class, [0, 0, W, 54], Class::Photo) > 0.99);
}

/// 写真の中の白飛び (輪郭が細かく曲がる、ほぼ白の所) は、同じ色に集まっていても図形にしない
#[test]
fn blown_out_area_is_not_graphic() {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], grainy(6));
    let mut rng = crate::quantize::Rng(7);
    let edge = |t: f64| 9.0 * (t / 5.0).sin() + 7.0 * (t / 2.3).cos() + 5.0 * (t / 1.1).sin();
    fill(&mut px, [60, 40, 260, 200], |x, y| {
        let (dx, dy) = (x as f64 - 160.0, y as f64 - 120.0);
        let inside = dx.hypot(dy) < 60.0 + edge(dy.atan2(dx) * 60.0);
        let v = 250 + (rng.f64() * 5.0) as u8;
        if inside { [v, 252, v] } else { [110, 120, 90].map(|c| c + (rng.f64() * 30.0) as u8) }
    });
    assert!(segment(&px, W, H).class.iter().all(|&c| c != Class::Graphic));
}

/// 輪郭の複雑さは外側だけで測る: 紙面に、縁の入り組んだ写真がいくつ載っていても、紙面は長方形
#[test]
fn holes_do_not_make_the_outline_complex() {
    let mut px = vec![[250, 246, 240]; W * H];
    let mut photo = grainy(8);
    for (cx, cy) in [(60.0, 60.0), (160.0, 120.0), (260.0, 180.0)] {
        for y in 0..H {
            for x in 0..W {
                let (dx, dy) = (x as f64 - cx, y as f64 - cy);
                if dx.hypot(dy) < 34.0 + 9.0 * (dy.atan2(dx) * 13.0).sin() {
                    px[y * W + x] = photo(x, y);
                }
            }
        }
    }
    let zones = super::flat::zones(&px, W, H, &[]).list;
    let page = zones.iter().max_by_key(|z| z.area).unwrap();
    assert!(page.turns <= 1.0, "{page:?}");
}

/// 端まで敷いた、透ける (12%) 白い面は、下の写真の濃淡が見えていても図形。
/// 同じ形でも、上の写真と色の続きの無い、ほぼ黒の暗がりは写真のまま
#[test]
fn straight_sheet_is_graphic_unless_crushed_black() {
    let photo = |x: usize, y: usize| {
        let (x, y) = (x as f64, y as f64);
        [130.0 + 100.0 * (x / 40.0).sin(), 130.0 + 100.0 * (y / 33.0).sin(), 120.0 + 90.0 * ((x + y) / 50.0).cos()].map(|v| v as u8)
    };
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], photo);
    let mut dark = px.clone();
    blend(&mut px, 0.88, [255.0; 3], |_, y| y >= 140);
    fill(&mut dark, [0, 140, W, H], |x, y| photo(W - x, 2 * y).map(|v| (v as f64 * 0.06) as u8));
    for (px, want) in [(px, Class::Graphic), (dark, Class::Photo)] {
        assert!(share(&segment(&px, W, H).class, [0, 146, W, H], want) > 0.99, "{want:?}");
    }
}

/// ごく緩い勾配 (JPEG では広い段になる) は、小さな区画では単色に見えるが、端の色を切り離さない
#[test]
fn gentle_gradient_stays_whole() {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], |x, _| [16, 24, 32].map(|v| v + 3 * (x / 54) as u8));
    assert_eq!(super::flat::zones(&px, W, H, &[]).list.iter().map(|z| z.area).collect::<Vec<_>>(), [W * H]);
}

/// 写真の代わりに、向きの違う縞を重ねた、色のはっきり変わる模様。2 割に薄めても平らにならないように、画素ごとの粒を乗せる
fn vivid(x: usize, y: usize) -> [u8; 3] {
    let grain = (x * 7919 + y * 104729 + x * y * 31) % 61;
    let (x, y) = (x as f64, y as f64);
    let v = [(x / 18.0 + y / 80.0).sin(), (x / 28.0 - y / 22.0).sin(), (x / 42.0).cos() * (y / 26.0).sin()];
    v.map(|v| (98.0 + 95.0 * v + grain as f64) as u8)
}

/// 色 c の面を、不透明度 a で重ねる
fn blend(px: &mut Px, a: f64, c: [f64; 3], inside: impl Fn(usize, usize) -> bool) {
    for (_, p) in px.iter_mut().enumerate().filter(|(i, _)| inside(i % W, i / W)) {
        *p = std::array::from_fn(|k| (a * c[k] + (1.0 - a) * p[k] as f64).round() as u8);
    }
}

/// 下の写真が 2 割透ける面も図形にする。端まで敷いた面・宙に浮いた長方形・斜めの帯のどれでも、載せた文字は文字のまま
#[test]
fn translucent_shapes_are_graphic() {
    for name in ["端まで", "長方形", "斜め"] {
        let inside = |x: usize, y: usize| match name {
            "端まで" => y >= 130,
            "長方形" => (60..260).contains(&x) && (90..210).contains(&y),
            _ => (90.0..190.0).contains(&(y as f64 - 0.12 * (x as f64 - 160.0))),
        };
        for (c, ink) in [([20.0, 40.0, 90.0], [255; 3]), ([250.0, 250.0, 245.0], [30; 3])] {
            let mut px = vec![[0; 3]; W * H];
            fill(&mut px, [0, 0, W, H], vivid);
            blend(&mut px, 0.8, c, inside);
            letters(&mut px, 100, 145, 7, ink);
            let s = segment(&px, W, H);
            let of = |want: bool, c: Class| {
                let v: Vec<Class> = (0..W * H).filter(|i| inside(i % W, i / W) == want).map(|i| s.class[i]).collect();
                v.iter().filter(|v| **v == c).count() as f64 / v.len() as f64
            };
            assert!(
                of(true, Class::Photo) < 0.02 && of(false, Class::Photo) > 0.97,
                "{name} {c:?}: {:.3} {:.3}",
                of(true, Class::Photo),
                of(false, Class::Photo)
            );
            assert_eq!(s.lines.iter().map(|l| l.bbox).collect::<Vec<_>>(), [[100, 145, 207, 164]], "{name} {c:?}");
        }
    }
}

/// 透ける面として見つけた画素が、inside とどれだけ重なるか (IoU)
fn veil_overlap(px: &[[u8; 3]], inside: impl Fn(usize, usize) -> bool) -> f64 {
    let mut found = vec![false; W * H];
    super::veil::find(px, W, H).iter().flat_map(|v| &v.body).for_each(|&i| found[i] = true);
    let both = (0..W * H).filter(|&i| found[i] && inside(i % W, i / W)).count() as f64;
    let either = (0..W * H).filter(|&i| found[i] || inside(i % W, i / W)).count() as f64;
    both / either
}

/// 急に傾いた (25〜60°) 帯も、透ける面として見つける。
/// 帯は画像の端から端まで渡るので、辺は 2 本しかない。上に載った文字が帯からはみ出し、色をたどっても囲めないことがある
#[test]
fn steep_translucent_band_is_found() {
    for angle in [25.0f64, 30.0, 45.0, 60.0] {
        let (sin, cos) = angle.to_radians().sin_cos();
        let inside = |x: usize, y: usize| ((y as f64 - 120.0) * cos + (x as f64 - 160.0) * sin).abs() < 45.0;
        for (c, with_bar) in [([20.0, 40.0, 90.0], false), ([250.0, 250.0, 245.0], false), ([20.0, 40.0, 90.0], true)] {
            let bar = |x: usize, y: usize| with_bar && (110..125).contains(&y) && (60..260).contains(&x);
            let mut px = vec![[0; 3]; W * H];
            fill(&mut px, [0, 0, W, H], vivid);
            blend(&mut px, 0.8, c, inside);
            blend(&mut px, 1.0, [220.0, 60.0, 40.0], bar);
            let v = veil_overlap(&px, |x, y| inside(x, y) && !bar(x, y));
            assert!(v > 0.93, "{angle} {c:?} {with_bar}: {v:.3}");
        }
    }
}

/// 画像の端で切れる斜めの広い帯も、不透明な帯で切れていて色をたどるだけでは囲めないときは、向かい合う 2 辺で見つける。
/// 縁を伸ばした先が画像の外に出る所は、式に合わない所とは数えない
#[test]
fn diagonal_band_cut_by_the_image_edge_is_found_by_its_sides() {
    let inside = |x: usize, y: usize| (190..390).contains(&(x + y));
    let bar = |x: usize, y: usize| (y as i64 - x as i64 + 20).abs() < 12;
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], vivid);
    blend(&mut px, 0.85, [20.0, 40.0, 90.0], inside);
    blend(&mut px, 1.0, [220.0, 60.0, 40.0], |x, y| inside(x, y) && bar(x, y));
    let v = veil_overlap(&px, |x, y| inside(x, y) && !bar(x, y));
    assert!(v > 0.9, "{v:.3}");
}

/// 透ける面が、上に載った不透明な帯で切れていて、色をたどるだけでは囲めなくても、4 辺がそろっていれば見つける
#[test]
fn card_split_by_an_opaque_bar_is_found_by_its_sides() {
    let card = |x: usize, y: usize| (60..260).contains(&x) && (50..200).contains(&y);
    let bar = |y: usize| (110..130).contains(&y);
    for c in [[20.0, 40.0, 90.0], [250.0, 250.0, 245.0]] {
        let mut px = vec![[0; 3]; W * H];
        fill(&mut px, [0, 0, W, H], vivid);
        blend(&mut px, 0.85, c, card);
        blend(&mut px, 1.0, [220.0, 60.0, 40.0], |x, y| card(x, y) && bar(y));
        let v = veil_overlap(&px, |x, y| card(x, y) && !bar(y));
        assert!(v > 0.95, "{c:?}: {v:.3}");
    }
}

/// 両端の丸い面のように、輪郭の半分ほどしか直線の縁に乗っていなくても、輪郭に沿った色が式に合えば見つける。
/// 形と色が同じでも、中に見えるのが離れた所の写真なら、輪郭の内と外で色が続かないので、面とはみなさない
#[test]
fn face_with_round_ends_is_found_by_its_outline() {
    let inside = |x: usize, y: usize| (x as f64 - (x as f64).clamp(110.0, 210.0)).hypot(y as f64 - 120.0) < 60.0;
    for c in [[20.0, 40.0, 90.0], [250.0, 250.0, 245.0]] {
        let mut px = vec![[0; 3]; W * H];
        fill(&mut px, [0, 0, W, H], vivid);
        let photo = px.clone();
        blend(&mut px, 0.85, c, inside);
        let v = veil_overlap(&px, inside);
        assert!(v > 0.97, "{c:?}: {v:.3}");
        // 透けているのが、離れた所の写真のとき
        let mut px = photo.clone();
        for i in (0..W * H).filter(|&i| inside(i % W, i / W)) {
            px[i] = mix(photo[(i + 60 * W + 90) % (W * H)], c.map(|v| v as u8), 0.85);
        }
        assert!(super::veil::find(&px, W, H).is_empty(), "{c:?}");
    }
}

/// 上の辺だけがまっすぐで、下が波や弧になった面も、輪郭に沿った色で見つける。
/// 2 つめと 3 つめは、下の写真の模様を面の辺と取り違えて途中で切れるので、その辺を外して確かめる。
#[test]
fn faces_with_one_straight_side_are_found_by_their_outline() {
    let wave = |x: usize, y: usize| y >= 110 && (y as f64) < 190.0 + 12.0 * (x as f64 / 14.0).sin();
    let bowl = |x: usize, y: usize| x >= 100 && ((x as f64 - 100.0) / 130.0).hypot((y as f64 - 120.0) / 90.0) < 1.0;
    type Shape<'a> = &'a dyn Fn(usize, usize) -> bool;
    let cases: [(Shape, [f64; 3], f64); 3] =
        [(&wave, [250.0, 250.0, 245.0], 0.85), (&wave, [200.0, 60.0, 50.0], 0.85), (&bowl, [250.0, 250.0, 245.0], 0.75)];
    for (k, (inside, c, a)) in cases.into_iter().enumerate() {
        let mut px = vec![[0; 3]; W * H];
        fill(&mut px, [0, 0, W, H], vivid);
        blend(&mut px, a, c, inside);
        let v = veil_overlap(&px, inside);
        assert!(v > 0.93, "{k}: {v:.3}");
    }
}

/// 写真に写った黒い物の縁でも、なだらかな明るさの変化は内と外で同じになる。細かい模様も続いているときだけ面とみなす
#[test]
fn object_under_the_same_light_is_not_translucent() {
    let wave = |x: usize, y: usize| y >= 110 && (y as f64) < 190.0 + 12.0 * (x as f64 / 14.0).sin();
    let light = |x: usize, y: usize| 120.0 + 80.0 * (x as f64 / 40.0 + y as f64 / 200.0).sin();
    // 幅 16 px の、明るさのまちまちな縦縞
    let stripes = |seed: u64| {
        let mut rng = crate::quantize::Rng(seed);
        let v: Vec<f64> = (0..W).map(|_| 60.0 * (rng.f64() - 0.5)).collect();
        move |x: usize| v[x / 16]
    };
    let (outside, inside) = (stripes(3), stripes(4));
    for through in [true, false] {
        let mut px = vec![[0; 3]; W * H];
        fill(&mut px, [0, 0, W, H], |x, y| [(light(x, y) + outside(x)) as u8; 3]);
        for i in (0..W * H).filter(|&i| wave(i % W, i / W)) {
            let (x, y) = (i % W, i / W);
            let below = light(x, y) + if through { outside(x) } else { inside(x) };
            px[i] = [(0.85 * 30.0 + 0.15 * below).round() as u8; 3];
        }
        let v = veil_overlap(&px, wave);
        assert!(if through { v > 0.9 } else { v == 0.0 }, "{through}: {v:.3}");
    }
}

/// 写真に重ねた太い枠線も、縁では透ける面と同じ式に合う。線の奥が外と同じ写真なら、囲まれた写真を面とみなさない
#[test]
fn photo_inside_a_translucent_frame_is_not_a_face() {
    let depth = |x: usize, y: usize| (x.min(320 - x) as f64 - 50.0).min(y.min(240 - y) as f64 - 50.0);
    // 白っぽい写真の所々に、暗い所がある
    let photo = |x: usize, y: usize| {
        let dark = (x as f64 / 16.0).sin() * (y as f64 / 16.0 + 0.8).sin() > 0.5;
        vivid(x, y).map(|v| if dark { v / 2 } else { 196 + v / 5 })
    };
    for width in [f64::MAX, 10.0, 6.0] {
        let mut px = vec![[0; 3]; W * H];
        fill(&mut px, [0, 0, W, H], photo);
        blend(&mut px, 0.85, [250.0; 3], |x, y| (0.0..width).contains(&depth(x, y)));
        let v = veil_overlap(&px, |x, y| depth(x, y) >= 0.0);
        assert!(if width == f64::MAX { v > 0.97 } else { v == 0.0 }, "{width}: {v:.3}");
    }
}

/// 描いた面の縁は 1〜2 px で切り替わる。輪郭の色が式に合っていても、縁がぼけて広がっていれば、写真に写った物とみなす
#[test]
fn soft_outline_is_not_a_face() {
    let mut rng = crate::quantize::Rng(3);
    let stripes: Vec<f64> = (0..W).map(|_| 60.0 * (rng.f64() - 0.5)).collect();
    let photo = |x: usize, y: usize| {
        let light = 120.0 + 80.0 * (x as f64 / 40.0 + y as f64 / 200.0).sin();
        [(light + stripes[x / 16]) as u8; 3]
    };
    let depth = |x: usize, y: usize| (y as f64 - 110.0).min(190.0 + 12.0 * (x as f64 / 14.0).sin() - y as f64);
    for (soft, found) in [(1.0, true), (4.0, false), (8.0, false)] {
        let mut px = vec![[0; 3]; W * H];
        fill(&mut px, [0, 0, W, H], photo);
        for (i, p) in px.iter_mut().enumerate() {
            let a = (depth(i % W, i / W) / soft + 0.5).clamp(0.0, 1.0);
            *p = mix(*p, [30; 3], 0.85 * a);
        }
        let v = veil_overlap(&px, |x, y| depth(x, y) > 0.0);
        assert!(if found { v > 0.9 } else { v == 0.0 }, "{soft}: {v:.3}");
    }
}

/// 写真の代わり: 細かい揺らぎの無い、くっきりした模様
fn leafy(x: usize, y: usize) -> [u8; 3] {
    let (x, y) = (x as f64, y as f64);
    let v = [(x / 9.0 + y / 19.0).sin(), (y / 11.0 - x / 23.0).sin(), (x / 12.0).cos() * (y / 10.0).sin()];
    v.map(|v| (128.0 + 80.0 * v) as u8)
}

/// 両端の丸い横長の形。半分の長さ half、半径 r
fn pill(half: f64, r: f64) -> impl Fn(usize, usize) -> bool {
    move |x, y| (x as f64 - (x as f64).clamp(160.0 - half, 160.0 + half)).hypot(y as f64 - 120.0) < r
}

/// 直線の縁の無い小さい面は、色の近い塊として見つける。上に載った文字が塊を切っていてもよい。
/// 形と色が同じでも、中に見えるのが離れた所の写真なら、面とはみなさない
#[test]
fn small_faces_are_found_from_their_color() {
    for (c, half, r) in [([20.0, 40.0, 90.0], 40.0, 22.0), ([250.0, 250.0, 245.0], 60.0, 25.0), ([240.0, 210.0, 40.0], 0.0, 45.0)] {
        let inside = pill(half, r);
        let mut px = vec![[0; 3]; W * H];
        fill(&mut px, [0, 0, W, H], leafy);
        let photo = px.clone();
        blend(&mut px, 0.85, c, &inside);
        let before = px.clone();
        letters(&mut px, 130, 110, 4, [200, 30, 40]);
        // 文字の画素は、面の画素に数えない
        let v = veil_overlap(&px, |x, y| inside(x, y) && px[y * W + x] == before[y * W + x]);
        assert!(v > 0.97, "{c:?}: {v:.3}");
        let mut px = photo.clone();
        for i in (0..W * H).filter(|&i| inside(i % W, i / W)) {
            px[i] = mix(photo[(i + 60 * W + 90) % (W * H)], c.map(|v| v as u8), 0.85);
        }
        assert!(super::veil::find(&px, W, H).is_empty(), "{c:?}");
    }
}

/// 写真に写った物の後ろで背景が 2 つの色に分かれていて、物の色もそこで変わっていると、その境目だけで内と外の相関は高くなる。
/// 輪郭のほかの所で細かい模様が続いていなければ、面とはみなさない
#[test]
fn object_across_two_backgrounds_is_not_translucent() {
    let inside = pill(0.0, 45.0);
    let far = |x: usize, y: usize| leafy(x + 70, y + 50);
    for (texture, found) in [(&leafy as &dyn Fn(usize, usize) -> [u8; 3], true), (&far, false)] {
        let mut px = vec![[0; 3]; W * H];
        let two = |x: usize, c: [u8; 3]| c.map(|v| if x < 185 { 130 + v / 5 } else { 40 + v / 5 });
        fill(&mut px, [0, 0, W, H], |x, y| if inside(x, y) { mix(two(x, texture(x, y)), [200, 60, 50], 0.8) } else { two(x, leafy(x, y)) });
        assert_eq!(!super::veil::find(&px, W, H).is_empty(), found);
    }
}

/// 内と外の色が揃うのが輪郭のそばだけで、奥が 1 色なら、縁のにじみを見ているだけなので、塊を透ける面とはみなさない
#[test]
fn blob_with_a_blank_middle_is_not_translucent() {
    for (deep, found) in [(45.0, true), (6.0, false)] {
        let mut px = vec![[0; 3]; W * H];
        fill(&mut px, [0, 0, W, H], leafy);
        blend(&mut px, 0.85, [200.0, 60.0, 50.0], pill(0.0, 45.0));
        blend(&mut px, 1.0, [200.0, 60.0, 50.0], pill(0.0, 45.0 - deep));
        assert_eq!(!super::veil::find(&px, W, H).is_empty(), found, "{deep}");
    }
}

/// 直線の縁から見つけた面を、同じ面を色で集めた塊で置き換えない。塊には、縁に接した写真の中の、面と似た色の物も入る
#[test]
fn blob_does_not_widen_a_face_found_from_its_edges() {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], leafy);
    fill(&mut px, [100, 122, 110, 130], |_, _| [43, 63, 123]);
    blend(&mut px, 0.85, [40.0, 60.0, 120.0], |_, y| y >= 130);
    let found = super::veil::find(&px, W, H);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].face.iter().take(129 * W).filter(|f| **f).count(), 0);
}

/// 縁の先に、面の色では作れない所が広く残っていれば、1 本の縁から外周までが面とはみなさない。
/// 帯の全体と、載った絵で切れた片方を、2 つの面として数えることもない
#[test]
fn band_that_ends_before_the_border_is_not_extended() {
    for (c, end, x0) in [([20.0, 40.0, 90.0], 170, 130), ([250.0, 250.0, 245.0], 200, 60)] {
        let inside = |_: usize, y: usize| (90..end).contains(&y);
        let bar = |x: usize, y: usize| inside(x, y) && (x0..x0 + 40).contains(&x);
        let mut px = vec![[0; 3]; W * H];
        fill(&mut px, [0, 0, W, H], vivid);
        blend(&mut px, 0.85, c, inside);
        blend(&mut px, 1.0, [220.0, 60.0, 40.0], bar);
        let all = super::veil::find(&px, W, H);
        assert_eq!(all.len(), 1, "{c:?}");
        let face = all[0].face.iter().filter(|f| **f).count() as f64 / (W * (end - 90)) as f64;
        assert!((face - 1.0).abs() < 0.05, "{c:?}: {face:.3}");
    }
}

/// 縁が 1 本しか見えない帯が、上に載った絵で 2 つに切れていても、1 本の縁から外周まで広げて見つける
#[test]
fn band_split_by_a_picture_is_found_by_its_only_edge() {
    // 2 つめは、切れた片方だけでも面とみなせる
    for (c, top, x0, x1) in
        [([20.0, 40.0, 90.0], 120, 130, 170), ([250.0, 250.0, 245.0], 120, 130, 170), ([20.0, 40.0, 90.0], 160, 240, 260)]
    {
        let inside = |_: usize, y: usize| y >= top;
        let bar = |x: usize, y: usize| y >= top && (x0..x1).contains(&x);
        let mut px = vec![[0; 3]; W * H];
        fill(&mut px, [0, 0, W, H], vivid);
        blend(&mut px, 0.85, c, inside);
        blend(&mut px, 1.0, [220.0, 60.0, 40.0], bar);
        let v = veil_overlap(&px, |x, y| inside(x, y) && !bar(x, y));
        assert!(v > 0.95, "{c:?}: {v:.3}");
        let all = super::veil::find(&px, W, H);
        assert_eq!(all.len(), 1);
        // 切れた 2 つの片方だけではなく、絵の下も含めた帯の全体
        let face = all[0].face.iter().filter(|f| **f).count() as f64 / (W * (H - top)) as f64;
        assert!((face - 1.0).abs() < 0.01, "{c:?}: {face:.3}");
    }
}

/// 縁の外側の写真も、ほとんどが面の色で作れるときは、縁が 1 本だけでは面とみなさない
#[test]
fn edge_between_similar_colors_is_not_a_band() {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], |x, y| [if (x / 20 + y / 60) % 2 == 0 { 112 } else { 158 } + (x * 7919 + y * 104729) as u8 % 3; 3]);
    blend(&mut px, 0.8, [135.0; 3], |_, y| y >= 130);
    assert!(super::veil::find(&px, W, H).is_empty());
}

/// 写真の上に描いた細い枠線の中は、写真のまま。線の縁では、線と写真の混ざった色が、透ける面と同じ 1 次式になる
#[test]
fn thin_frame_on_photo_is_not_translucent() {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], |x, y| vivid(x, y).map(|v| 185 + v / 4));
    // 幅 4px の白い線。内側の縁は 1px にじんでいる
    let deep = |x: usize, y: usize| (x.min(W - 1 - x)).min(y.min(H - 1 - y));
    blend(&mut px, 1.0, [255.0; 3], |x, y| (30..34).contains(&deep(x, y)));
    blend(&mut px, 0.5, [255.0; 3], |x, y| deep(x, y) == 34);
    assert!(super::veil::find(&px, W, H).is_empty());
}

/// 傾いた辺が画像の外へ抜ける所のすぐそばで、縦の辺と交わる面でも、止まらずに見つける
#[test]
fn sides_leaving_the_image_do_not_panic() {
    for (tilt, row, left, flip) in [(0.055, -5.0, 100, false), (0.055, 1.0, 40, true), (0.11, -6.0, 40, false), (0.11, -5.0, 70, true)] {
        for (seed, c) in [(0, [20.0, 40.0, 90.0]), (37, [250.0, 250.0, 245.0]), (74, [250.0, 250.0, 245.0])] {
            let inside = |x: usize, y: usize| {
                let y = if flip { H - 1 - y } else { y };
                x >= left && y as f64 >= row + tilt * (x as f64 - left as f64)
            };
            let mut px = vec![[0; 3]; W * H];
            fill(&mut px, [0, 0, W, H], |x, y| vivid(x + seed, y));
            blend(&mut px, 0.8, c, inside);
            let mut found = vec![false; W * H];
            super::veil::find(&px, W, H).iter().flat_map(|v| &v.body).for_each(|&i| found[i] = true);
            let both = (0..W * H).filter(|&i| found[i] && inside(i % W, i / W)).count() as f64;
            let either = (0..W * H).filter(|&i| found[i] || inside(i % W, i / W)).count() as f64;
            assert!(both / either > 0.9, "{tilt} {row} {left} {flip} {seed}: {:.3}", both / either);
        }
    }
}

/// 木目のような、縁の幅より細かい模様の上に浮いた、角の丸い透ける面も図形にする。
/// 縁の両側の色は 1 画素ごとには対応しないので、縁 1 本の相関ではなく、囲んだ輪郭の全体で確かめる
#[test]
fn translucent_card_over_fine_texture_is_graphic() {
    // ゆるい濃淡に、横に 2px ・縦に 5px ほどで変わる筋を重ねる
    let mut rng = crate::quantize::Rng(11);
    let streaks: Vec<f64> = (0..(W / 2 + 1) * (H / 5 + 1)).map(|_| 90.0 * (rng.f64() - 0.5)).collect();
    let wood = |x: usize, y: usize| {
        let v = 34.0 * (x as f64 / 21.0).sin() + 30.0 * (y as f64 / 17.0).cos() + streaks[y / 5 * (W / 2 + 1) + x / 2];
        [140.0, 105.0, 75.0].map(|c| (c + v).clamp(0.0, 255.0) as u8)
    };
    // 角の丸み 20px の長方形
    let card = |x: usize, y: usize| {
        let (dx, dy) = ((x as f64 - 160.0).abs() - 90.0, (y as f64 - 125.0).abs() - 45.0);
        dx.max(0.0).hypot(dy.max(0.0)) <= 20.0
    };
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], wood);
    blend(&mut px, 0.85, [235.0, 235.0, 222.0], card);
    // 面のうち図形とした割合と、面の外のうち写真とした割合
    let score = |class: &[Class]| {
        [(true, Class::Graphic), (false, Class::Photo)].map(|(want, c)| {
            let v: Vec<Class> = (0..W * H).filter(|i| card(i % W, i / W) == want).map(|i| class[i]).collect();
            v.iter().filter(|v| **v == c).count() as f64 / v.len() as f64
        })
    };
    let s = score(&segment(&px, W, H).class);
    assert!(s[0] > 0.95 && s[1] > 0.97, "{s:.3?}");

    // 荒れを戻した絵で、透けて見える模様が崩れていても、戻す前の画素で見つける
    let mut clean = vec![[0; 3]; W * H];
    fill(&mut clean, [0, 0, W, H], |x, y| wood((x + 57) % W, (y + 91) % H));
    blend(&mut clean, 0.85, [235.0, 235.0, 222.0], card);
    (0..W * H).filter(|i| !card(i % W, i / W)).for_each(|i| clean[i] = px[i]);
    let (alone, both) = (score(&segment(&clean, W, H).class), score(&segment_restored(&clean, Some(&px), W, H, None).class));
    assert!(alone[0] < 0.5 && both[0] > 0.95 && both[1] > 0.97, "{alone:.3?} {both:.3?}");
}

/// 写真の中のまっすぐな縁が、たまたま同じ式に合っても (暗い壁の色が、明るい戸口のおよそ 2 割)、そこで透ける面を切らない
#[test]
fn straight_edge_in_the_photo_does_not_split_the_sheet() {
    // 粒の並びによって起きる。直す前に切れていた 3 通り
    for seed in [2, 3, 13] {
        let mut rng = crate::quantize::Rng(seed);
        let mut px = vec![[0; 3]; W * H];
        fill(&mut px, [0, 0, W, H], |x, y| {
            // 戸口は明るく、模様は弱い。壁の模様は、戸口とは関係が無い
            let grain = 14.0 * rng.f64();
            if (90..210).contains(&x) {
                vivid(x, y).map(|v| 110 + v / 6)
            } else {
                vivid(3 * y, x).map(|v| (24.0 + 0.12 * v as f64 + grain) as u8)
            }
        });
        blend(&mut px, 0.8, [0.0; 3], |_, y| y < 90);
        let class = segment(&px, W, H).class;
        let (sheet, photo) = (share(&class, [0, 0, W, 84], Class::Graphic), share(&class, [0, 96, W, H], Class::Photo));
        assert!(sheet > 0.97 && photo > 0.97, "{seed}: {sheet:.3} {photo:.3}");
    }
}

/// 暗い写真に暗い面を重ねると、縁の多くは両側の色が近くて見えない。見える所だけで確かめる
#[test]
fn dark_sheet_over_dark_photo_is_graphic() {
    let mut rng = crate::quantize::Rng(5);
    let mut px = vec![[0; 3]; W * H];
    // 上の 3 割だけ明るい写真。暗い所は別の模様で、重ねた面とほとんど同じ明るさ
    fill(&mut px, [0, 0, W, H], |x, y| {
        let grain = 24.0 * rng.f64();
        if y < 72 { vivid(x, y) } else { vivid(3 * y, x).map(|v| (2.0 + v as f64 / 6.0 + grain) as u8) }
    });
    blend(&mut px, 0.85, [24.0; 3], |x, _| x >= 180);
    let class = segment(&px, W, H).class;
    let (sheet, photo) = (share(&class, [186, 0, W, H], Class::Graphic), share(&class, [0, 0, 174, H], Class::Photo));
    assert!(sheet > 0.97 && photo > 0.97, "{sheet:.3} {photo:.3}");
}

/// まっすぐな縁で並んだ 2 枚の写真は、縁の両側の色が無関係なので、透ける面とみなさない
#[test]
fn photos_side_by_side_are_not_translucent() {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, 120], vivid);
    // 下は、暗くて色の変化の小さい別の写真
    fill(&mut px, [0, 120, W, H], |x, y| vivid(3 * y, x + 50).map(|v| 30 + v / 5));
    assert!(super::veil::find(&px, W, H).is_empty());
    assert!(segment(&px, W, H).class.iter().all(|&c| c == Class::Photo));
}

/// 2 色の地にまたがって置いた淡い写真は、地の境目に合わせて明るさが変わっていても、透ける面とはみなさない。
/// 同じ形の透ける面は、下が多彩な写真なら見つかる
#[test]
fn photo_across_two_flat_colors_is_not_translucent() {
    let inside = |x: usize, y: usize| (60..260).contains(&x) && (50..200).contains(&y);
    for (top, low) in [([255; 3], [196, 158, 96]), ([240, 240, 236], [60, 70, 90])] {
        let mut px = vec![[0; 3]; W * H];
        fill(&mut px, [0, 0, W, H], |_, y| if y < 140 { top } else { low });
        fill(&mut px, [60, 50, 260, 200], |x, y| sky(x, y).map(|v| if y < 140 { v } else { v - 16 }));
        assert!(super::veil::find(&px, W, H).is_empty(), "{top:?} {low:?}");
        let mut px = vec![[0; 3]; W * H];
        fill(&mut px, [0, 0, W, H], leafy);
        blend(&mut px, 0.85, top.map(f64::from), inside);
        assert!(veil_overlap(&px, inside) > 0.97, "{top:?}");
    }
}

/// 暗い写真に重ねた黒い面は、外の色が面の色とはっきり違う所がほとんど無くても、面とみなす
#[test]
fn dark_face_on_a_dark_photo_is_translucent() {
    let inside = |x: usize, y: usize| (60..260).contains(&x) && (50..200).contains(&y);
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], |x, y| {
        let c = leafy(x, y);
        // 粒のある、暗い所と少し明るい所
        [c[0], c[1], c[0]].map(|v| v / 24 + if v > 128 { 60 } else { 0 } + ((x * 7 + y * 13) % 7) as u8)
    });
    blend(&mut px, 0.8, [37.0; 3], inside);
    // JPEG の荒れの代わり
    (0..W * H).for_each(|i| px[i] = px[i].map(|v| v + ((i % W * 11 + i / W * 5) % 6) as u8));
    let v = veil_overlap(&px, inside);
    assert!(v > 0.95, "{v:.3}");
}

/// 面らしいかは、1 本の縁から決めた不透明度が外れていても、後から描いた帯が面の端を隠していても変わらない
#[test]
fn likely_face_survives_a_wrong_guess() {
    let inside = |x: usize, y: usize| (60..260).contains(&x) && (50..200).contains(&y);
    let face: Vec<bool> = (0..W * H).map(|i| inside(i % W, i / W)).collect();
    for (opacity, bar) in [(0.75, 0), (0.88, 100)] {
        let mut px = vec![[0; 3]; W * H];
        fill(&mut px, [0, 0, W, H], |x, y| [leafy(x, y)[0]; 3]);
        blend(&mut px, 0.88, [250.0; 3], inside);
        fill(&mut px, [0, 0, bar, H], |_, _| [0; 3]);
        let paint = super::veil::Tint { color: [250; 3], opacity };
        let veil = super::veil::Veil { body: Vec::new(), face: face.clone(), paint };
        assert!(veil.score(&px, W, H) >= super::veil::LIKELY_LEAST, "{opacity} {bar}");
    }
}

/// 輪郭の見え方が同じでも、画像に占める広さが小さい面は、写真に写った物とみなす
#[test]
fn small_share_of_the_image_is_less_likely_a_face() {
    let likely = |scale: usize| {
        let (w, h) = (W * scale, H * scale);
        let inside = |x: usize, y: usize| (90..230).contains(&x) && (50..190).contains(&y);
        // 面のまわりだけが細かい模様で、残りは無地
        let mut px = vec![[90; 3]; w * h];
        for (x, y) in (0..W * H).map(|i| (i % W, i / W)) {
            let c = [leafy(x, y)[0]; 3];
            px[y * w + x] = if inside(x, y) { c.map(|v| (0.3 * v as f64 + 0.7 * 250.0).round() as u8) } else { c };
        }
        let paint = super::veil::Tint { color: [250; 3], opacity: 0.7 };
        let face = (0..w * h).map(|i| inside(i % w, i / w)).collect();
        super::veil::Veil { body: Vec::new(), face, paint }.score(&px, w, h) >= super::veil::LIKELY_LEAST
    };
    assert!(likely(1));
    assert!(!likely(4));
}

/// 写真の空の代わり: 明るく、ゆっくり色の変わる、細かい粒のある所
fn sky(x: usize, y: usize) -> [u8; 3] {
    let grain = (x * 7919 + y * 104729 + x * y * 31) % 5;
    let v = 10.0 * (x as f64 / 60.0 + y as f64 / 90.0).sin() + 14.0 * (y as f64 / 70.0).cos();
    [206.0, 211.0, 213.0].map(|c| (c + v + grain as f64) as u8)
}

/// 紙面に載せた長方形の写真は、空だけが写っていて輪郭がまっすぐでも、写真のまま
#[test]
fn framed_sky_is_photo() {
    for page in [[0; 3], [250, 246, 240]] {
        let mut px = vec![page; W * H];
        fill(&mut px, [30, 20, 290, 170], sky);
        let class = segment(&px, W, H).class;
        let (photo, sheet) = (share(&class, [36, 26, 284, 164], Class::Photo), share(&class, [0, 180, W, H], Class::Graphic));
        assert!(photo > 0.98 && sheet > 0.98, "{page:?}: {photo:.3} {sheet:.3}");
    }
}

/// 透ける面のまっすぐな縁は、その下の写真の輪郭ではない: 上が空だけ、下が細かい絵の写真に幕を敷いても、
/// 残りの空を、縁が整っているからと図形にしない
#[test]
fn edge_of_translucent_sheet_is_not_the_outline_below() {
    let mut px = vec![[0; 3]; W * H];
    let wavy = |x: usize, y: usize| sky(x, y).map(|v| (v as f64 - 14.0 * (x as f64 / 24.0).sin()) as u8);
    fill(&mut px, [0, 0, W, H], |x, y| if y < 165 { wavy(x, y) } else { vivid(x, y) });
    blend(&mut px, 0.75, [20.0, 40.0, 90.0], |_, y| y >= 150);
    let class = segment(&px, W, H).class;
    let (photo, sheet) = (share(&class, [0, 0, W, 144], Class::Photo), share(&class, [0, 156, W, H], Class::Graphic));
    assert!(photo > 0.98 && sheet > 0.98, "{photo:.3} {sheet:.3}");
}

/// 縦長の文字が、文字の幅より広く空いていても 1 行につながる (上限は高さの 0.7 倍)
#[test]
fn wide_spaced_tall_letters_are_one_line() {
    for transpose in [false, true] {
        let mut px = vec![[255; 3]; W * H];
        letters_every(&mut px, 30, 60, 2, 12 + 14, [20, 20, 20]);
        if transpose {
            let src = px.clone();
            fill(&mut px, [0, 0, H, H], |x, y| src[x * W + y]);
        }
        let lines = segment(&px, W, H).lines;
        let want = if transpose { [60, 30, 79, 67] } else { [30, 60, 67, 79] };
        assert_eq!(lines.iter().map(|l| l.bbox).collect::<Vec<_>>(), [want]);
    }
}

#[test]
fn output_names_do_not_collide() {
    let names = |f: &[&str]| super::out_names(&f.iter().map(std::path::PathBuf::from).collect::<Vec<_>>());
    assert_eq!(names(&["x/a.png", "x/a.jpg"]), ["a_png", "a_jpg"]);
    assert_eq!(names(&["x/a.png", "y/a.png", "z/a.png"]), ["a_png", "a_png-2", "a_png-3"]);
    assert_eq!(names(&["a.b.png", "a_b.png"]), ["a_b_png", "a_b_png-2"]);
    // 番号を付けた名前と同じ名前の画像があるとき
    assert_eq!(names(&["x/a", "y/a", "a-2"]), ["a", "a-3", "a-2"]);
}

#[test]
fn measures_shares_and_vectorizes_only_flat_parts() {
    let px = page();
    let s = segment(&px, W, H);
    let r = measure::measure(&px, &px, W, H, &s, 4);
    // 白地は、写真の背景か紙面かを決められない無地
    let [(ground, [plain, _])] = r.plain[..] else { panic!("{:?}", r.plain) };
    assert_eq!((ground, r.area.iter().sum::<usize>() + plain), ([255; 3], W * H));
    assert!((r.area[1] as f64 / 6400.0 - 1.0).abs() < 0.02, "{}", r.area[1]);
    let photo = r.area[0] as f64 / (140.0 * 120.0);
    assert!((photo - 1.0).abs() < 0.02, "{photo}");
    assert_eq!(r.photos.len(), 1);
    // 図形は白地と青の 2 色、文字は 1 色
    assert_eq!((r.graphic.colors, r.text.colors), (2, 1));
    assert_eq!(r.colors[0].color, [255; 3]);
    assert!(r.de.unwrap() < 0.5, "{:?}", r.de);
    // 写真の所は何も描かない: 描いても背景の白のまま
    let out = crate::render(&r.svg, W as u32, H as u32);
    assert!((40..120).all(|y| (40..140).all(|x| out[y * W + x] == [255; 3])));
    // 塗りの path も写真の所を通らない (白で塗っていない)
    let black = r.svg.replacen("<g ", r##"<rect width="320" height="240" fill="#000"/><g "##, 1);
    let out = crate::render(&black, W as u32, H as u32);
    assert!((40..120).all(|y| (40..140).all(|x| out[y * W + x] == [0; 3])));
}

/// 色 a から b へ、割合 u で混ぜた色
fn mix(a: [u8; 3], b: [u8; 3], u: f64) -> [u8; 3] {
    std::array::from_fn(|c| (a[c] as f64 + u.clamp(0.0, 1.0) * (b[c] as f64 - a[c] as f64)).round() as u8)
}

/// 分けて量った結果のうち、図形の塗り (代表の色、画素数、勾配なら止め点の色) と SVG、色の差
fn painted(px: &Px) -> measure::Report {
    measure::measure(px, px, W, H, &segment(px, W, H), 16)
}

fn assert_near(a: &[[u8; 3]], b: &[[u8; 3]], tol: u8) {
    assert!(a.len() == b.len() && a.iter().flatten().zip(b.iter().flatten()).all(|(a, b)| a.abs_diff(*b) <= tol), "{a:?} {b:?}");
}

/// 勾配は、上に図形や文字が載って切り離されても 1 つの塗りになり、端の色が戻る。JPEG でも同じ
#[test]
fn drawn_gradient_becomes_one_fill() {
    let (a, b) = ([250, 240, 210], [220, 80, 120]);
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], |x, y| mix(a, b, (x as f64 + 2.0 * y as f64) / (W + 2 * H - 3) as f64));
    // 端から端までの帯と、内側にも勾配が見える枠
    fill(&mut px, [0, 100, W, 112], |_, _| [30, 60, 160]);
    for r in [[200, 150, 260, 156], [200, 204, 260, 210], [200, 150, 206, 210], [254, 150, 260, 210]] {
        fill(&mut px, r, |_, _| [30, 60, 160]);
    }
    letters(&mut px, 30, 40, 8, [20; 3]);
    // 縁のなめらかな円
    for (i, p) in px.iter_mut().enumerate() {
        let d = ((i % W) as f64 - 90.0).hypot((i / W) as f64 - 178.0);
        *p = mix(*p, [30, 60, 160], (40.0 - d) / 2.0 + 0.5);
    }
    let (file, noisy) = to_jpeg(&px, 85);
    let clean = jpeg::restore(&noisy, W, H, &jpeg::tables(&file).unwrap());
    let s = segment_restored(&clean, Some(&noisy), W, H, None);
    for (r, tol, de) in
        [(measure::measure(&px, &px, W, H, &segment(&px, W, H), 1), 2, 0.4), (measure::measure(&noisy, &clean, W, H, &s, 16), 6, 1.0)]
    {
        let ramps: Vec<_> = r.colors.iter().filter(|c| !c.stops.is_empty()).collect();
        assert_eq!((ramps.len(), r.graphic.colors), (1, 2), "{:?}", r.colors);
        assert_near(&ramps[0].stops, &[a, b], tol);
        assert!(ramps[0].area as f64 > 0.9 * (W * H - W * 12 - 4 * 60 * 6 - 8 * 240 - 5000) as f64, "{}", ramps[0].area);
        // 縁のにじみは、選んだ色 (上限が 1 色のとき、青だけ) と勾配の、近い方に分かれる
        let blue = (W * 12 + 2 * 60 * 6 + 2 * 48 * 6) as f64 + 40f64.powi(2) * std::f64::consts::PI;
        assert!((r.colors[1].area as f64 / blue - 1.0).abs() < 0.01, "{} {blue}", r.colors[1].area);
        assert!(r.de.unwrap() < de, "{:?}", r.de);
        assert_eq!((r.svg.matches("<linearGradient").count(), r.svg.matches("url(#").count()), (1, 1));
        assert!(r.graphic.bytes < 450, "{}", r.graphic.bytes);
    }
}

/// 円の勾配と、途中で折れる勾配も、止め点の色が戻る
#[test]
fn radial_and_bent_gradients_keep_their_stops() {
    let c = [[255, 220, 120], [240, 90, 60], [60, 20, 80]];
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], |x, y| mix(c[0], c[1], (x as f64 - 120.0).hypot(y as f64 - 100.0) / 240.0));
    let r = painted(&px);
    let far = (W as f64 - 121.0).hypot(H as f64 - 101.0) / 240.0;
    assert_near(&r.colors[0].stops, &[c[0], mix(c[0], c[1], far)], 3);
    assert!(r.svg.contains("<radialGradient") && r.colors.len() == 1 && r.de.unwrap() < 0.4, "{:?} {:?}", r.colors, r.de);
    // はっきり折れるものと、少しだけ折れるもの
    for c in [c, [[240, 150, 110], [190, 100, 90], [130, 60, 80]]] {
        fill(
            &mut px,
            [0, 0, W, H],
            |_, y| if y < 80 { mix(c[0], c[1], y as f64 / 80.0) } else { mix(c[1], c[2], (y - 80) as f64 / 159.0) },
        );
        let r = painted(&px);
        assert_near(&r.colors[0].stops, &c, 4);
        assert!(r.colors.len() == 1 && r.de.unwrap() < 0.5, "{:?} {:?}", r.colors, r.de);
    }
}

/// 端で黒に、途中から白に張り付く勾配も、当てたとおりの色で SVG に書く (止め点の色は 0〜255 をはみ出さず、位置は 0.1px より細かい)
#[test]
fn gradient_is_written_as_it_was_fitted() {
    let (w, h) = (4096, 16);
    let gray = |v: f64| [v.clamp(0.0, 255.0).round() as u8; 3];
    let px: Px = (0..w * h).map(|i| gray((i % w) as f64 - 16.0)).collect();
    let [(ramp, _)] = &ramp::find(&px, &vec![true; w * h], w, h)[..] else { panic!() };
    let svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">{}<path fill="url(#a)" d="M0 0H{w}V{h}H0z"/></svg>"##,
        ramp.svg("a")
    );
    let off = crate::render(&svg, w as u32, h as u32).iter().enumerate().map(|(i, c)| super::flat::cdiff(*c, ramp.color(i, w))).max();
    assert!(off <= Some(1), "{off:?}");
}

/// 写真が透ける面は、透けて見える模様を描かずに、不透明度のある 1 色で塗る。色と不透明度、面を除いた下の写真が戻る
#[test]
fn translucent_face_becomes_one_translucent_fill() {
    let mut photo = vec![[0; 3]; W * H];
    fill(&mut photo, [0, 0, W, H], vivid);
    for (c, a) in [([20, 40, 90], 0.8), ([250, 250, 245], 0.9)] {
        let mut px = photo.clone();
        blend(&mut px, a, c.map(|v: u8| v as f64), |_, y| y >= 110);
        // 見えている面より広い、不透明なカード
        blend(&mut px, 1.0, [220.0, 60.0, 40.0], |x, y| (90..310).contains(&x) && (135..230).contains(&y));
        letters(&mut px, 4, 150, 5, if c[0] < 128 { [250; 3] } else { [20; 3] });
        let r = painted(&px);
        let [card, face] = &r.colors[..] else { panic!("{:?}", r.colors) };
        assert!(card.opacity.is_none() && face.area < card.area, "{:?}", r.colors);
        assert!((face.opacity.unwrap() - a).abs() < 0.02, "{a} {face:?}");
        assert_near(&[face.color], &[c], 5);
        assert!(r.graphic.bytes < 450 && r.de.unwrap() < 0.5, "{} {:?}", r.graphic.bytes, r.de);
        // 上に載ったものから離れた所の、下の写真。面の色の四捨五入のずれは、1 / (1 − 不透明度) 倍になる
        let off = |i: usize| super::flat::cdiff(r.under[i].unwrap(), photo[i]);
        assert!((114 * W..132 * W).map(off).sum::<i32>() < 15 * 18 * W as i32);
        assert!((0..106 * W).all(|i| r.under[i].is_none()));
        // 上に載ったものの下も埋まっている
        assert!((114 * W..W * H).all(|i| r.under[i].is_some()));
    }
}

/// 透ける面に載った文字の縁のにじみと、JPEG の荒れには、新しい色を使わない
#[test]
fn text_on_a_translucent_face_adds_no_colors() {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], vivid);
    blend(&mut px, 0.85, [20.0, 40.0, 90.0], |_, y| y >= 110);
    let plain = px.clone();
    for y in [130, 160, 190] {
        letters(&mut px, 40, y, 14, [250; 3]);
    }
    // 筆画の周りの 1px は、半分だけ塗る
    let ink: Vec<bool> = px.iter().map(|p| *p == [250; 3]).collect();
    for i in (0..W * H).filter(|&i| !ink[i] && super::flat::neighbors(i, W, H).any(|j| ink[j])) {
        px[i] = mix(plain[i], [250; 3], 0.5);
    }
    let (file, noisy) = to_jpeg(&px, 80);
    let clean = jpeg::restore(&noisy, W, H, &jpeg::tables(&file).unwrap());
    let s = segment_restored(&clean, Some(&noisy), W, H, None);
    for (r, bytes) in [(painted(&px), 260), (measure::measure(&noisy, &clean, W, H, &s, 16), 450)] {
        assert_eq!((r.lines.len(), r.colors.len()), (3, 1), "{:?}", r.colors);
        assert!((r.colors[0].opacity.unwrap() - 0.85).abs() < 0.03, "{:?}", r.colors);
        assert!(r.graphic.bytes < bytes, "{}", r.graphic.bytes);
    }
    // 下の写真は、荒れを戻した絵から求める。読んだままの画素からだと、荒れが 1 / (1 − 不透明度) 倍に強まる
    let r = measure::measure(&noisy, &clean, W, H, &s, 16);
    let paint = Tint { color: r.colors[0].color, opacity: r.colors[0].opacity.unwrap() };
    let off = |q: &Px| (212 * W..236 * W).map(|i| super::flat::cdiff(paint.over(r.under[i].unwrap()), q[i])).sum::<i32>();
    assert!(4 * off(&clean) < off(&noisy), "{} {}", off(&clean), off(&noisy));
}

/// 200 画素のうち、x の範囲を占める面
fn veil(x: std::ops::Range<usize>, opacity: f64) -> Veil {
    Veil { body: x.clone().collect(), face: (0..200).map(|i| x.contains(&i)).collect(), paint: Tint { color: [9; 3], opacity } }
}

/// 面をはがすと下の写真に戻る。ほとんど不透明な面でも、値が範囲を超えて回り込まない
#[test]
fn peeling_a_face_restores_the_photo_below() {
    let inside = |x: usize, y: usize| (60..260).contains(&x) && (50..200).contains(&y);
    let mut photo = vec![[0; 3]; W * H];
    fill(&mut photo, [0, 0, W, H], leafy);
    for opacity in [0.3, 0.8, 1.0] {
        let mut px = photo.clone();
        blend(&mut px, opacity, [250.0, 30.0, 90.0], inside);
        let face: Vec<bool> = (0..W * H).map(|i| inside(i % W, i / W)).collect();
        let peeled = Veil { body: Vec::new(), face: face.clone(), paint: Tint { color: [250, 30, 90], opacity } }.peeled(&px);
        for i in 0..W * H {
            // 下の色は、丸めの誤差が 1 / (1 − opacity) 倍に広がる分だけずれる
            let (want, tol) = match opacity {
                _ if !face[i] => (photo[i], 0),
                1.0 => ([250, 30, 90], 0),
                _ => (photo[i], (0.5 / (1.0 - opacity)) as u8 + 1),
            };
            assert!((0..3).all(|k| peeled[i][k].abs_diff(want[k]) <= tol), "{opacity} {i}: {:?} {want:?}", peeled[i]);
        }
    }
}

/// 後から見つけた面は、輪郭が同じかそれ以上に式に合うときだけ、その一部だった面と置き換える。
/// 加えないときは、面の並びも変えない。置き換えたら、前の面だけが占めていた所は空く
#[test]
fn later_face_replaces_its_part_only_when_it_fits_as_well() {
    let settled = |new: std::ops::Range<usize>, hit| {
        let mut out = vec![(veil(0..100, 0.8), 0.7), (veil(95..200, 0.5), 0.9)];
        let mut taken = vec![true; 200];
        super::veil::settle(&mut out, &mut taken, veil(new, 0.6), hit);
        let free: Vec<usize> = (0..200).filter(|&i| !taken[i]).collect();
        (out.iter().map(|(v, _)| (v.body[0]..v.body[v.body.len() - 1] + 1, v.paint.opacity)).collect::<Vec<_>>(), free)
    };
    let before = vec![(0..100, 0.8), (95..200, 0.5)];
    assert_eq!(settled(10..105, 0.6), (before.clone(), vec![]));
    assert_eq!(settled(10..105, 0.7), (vec![(95..200, 0.5), (10..105, 0.6)], (0..10).collect()));
    // 先に見つけた面の中に収まるものは、どれだけ式に合っても加えない
    assert_eq!(settled(20..60, 1.0), (before, vec![]));
}

/// 同じ面を 2 度見つけたら 1 つにまとめ、面の一部に重なるだけの小さい面は別に残す
#[test]
fn face_found_twice_is_one_veil() {
    let out = super::veil::join([veil(0..100, 0.8), veil(10..105, 0.7), veil(60..90, 0.6), veil(95..200, 0.5)]);
    let on = |f: &[bool]| (0..200).filter(|&i| f[i]).collect::<Vec<usize>>();
    assert!(out.iter().all(|v| v.body == on(&v.face)));
    let out: Vec<_> = out.into_iter().map(|v| (v.body, v.paint.opacity)).collect();
    assert_eq!(out, [((0..105).collect(), 0.8), ((60..90).collect(), 0.6), ((95..200).collect(), 0.5)]);
}

/// 細かい模様の上では、縁の内と外で下の写真の色がずれるが、不透明度は大きめに出ない
#[test]
fn opacity_is_right_over_coarse_grain() {
    let mut rng = crate::quantize::Rng(3);
    let grain: Vec<f64> = (0..W * H).map(|_| 110.0 * rng.f64() - 55.0).collect();
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], |x, y| vivid(x, y).map(|v| (v as f64 + grain[y / 5 * W + x / 5]).clamp(0.0, 255.0) as u8));
    blend(&mut px, 0.8, [20.0, 40.0, 90.0], |_, y| y >= 110);
    let r = painted(&px);
    let found: Vec<f64> = r.colors.iter().filter_map(|c| c.opacity).collect();
    assert!(found.len() == 1 && (found[0] - 0.8).abs() < 0.015, "{:?}", r.colors);
}

/// 隣り合う面と、面に囲まれた面は、重ねずに並べる。下の絵の上に描くと、元の画像に戻る
#[test]
fn translucent_fills_do_not_overlap() {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], vivid);
    let tints = [([20, 40, 90], 0.6), ([250, 250, 245], 0.7), ([200, 30, 60], 0.5)];
    // 左右に並んだ 2 つと、左の中にある 1 つ
    let of = |i: usize| match (i % W, i / W) {
        (60..120, 80..160) => 2,
        (x, _) => (x >= W / 2) as usize,
    };
    let veils: Vec<Veil> = tints
        .iter()
        .enumerate()
        .map(|(k, &(color, opacity))| Veil {
            body: (0..W * H).filter(|&i| of(i) == k).collect(),
            face: (0..W * H).map(|i| of(i) == k).collect(),
            paint: Tint { color, opacity },
        })
        .collect();
    for (k, (c, a)) in tints.into_iter().enumerate() {
        blend(&mut px, a, c.map(|v| v as f64), |x, y| of(y * W + x) == k);
    }
    let s = Segmented { class: vec![Class::Graphic; W * H], lines: Vec::new(), plain: vec![None; W * H], veils };
    let r = measure::measure(&px, &px, W, H, &s, 16);
    assert_eq!((r.colors.len(), r.svg.matches("fill-opacity").count()), (3, 3));
    let under: Px = r.under.iter().map(|c| c.unwrap()).collect();
    let out = crate::render_over(&r.svg, &under, W as u32, H as u32);
    // 面どうしの境目の 1px は、アンチエイリアスで少しずれる
    let worst = (0..W * H).filter(|&i| super::flat::neighbors(i, W, H).all(|j| of(j) == of(i)));
    let worst = worst.map(|i| super::flat::cdiff(out[i], px[i])).max();
    assert!(worst <= Some(2) && r.de.unwrap() < 0.3, "{worst:?} {:?}", r.de);
}

/// 縁の近くだけに隣の写真の色がにじんだ不透明な面は、透ける面と同じ式に合うが、下の写真は見えないので、不透明な色で塗る
#[test]
fn solid_face_with_bleeding_edges_stays_opaque() {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], vivid);
    let photo = px.clone();
    blend(&mut px, 1.0, [40.0, 90.0, 160.0], |_, y| y >= 100);
    for y in 100..107 {
        for x in 0..W {
            px[y * W + x] = mix(px[y * W + x], photo[(199 - y) * W + x], 0.1);
        }
    }
    assert!(!super::veil::find(&px, W, H).is_empty());
    let r = painted(&px);
    assert!(r.colors.len() == 1 && r.colors[0].opacity.is_none() && r.under.iter().all(Option::is_none), "{:?}", r.colors);
}

/// 面の中に、外の写真と続いていない模様があっても、下の写真が見えているとはみなさない。
/// 縁取りの線がすぐ外にあっても、ほかの辺の外に関係のない絵があっても、見えているとみなす
#[test]
fn only_a_pattern_that_continues_outside_shows_through() {
    let color = [40u8, 90, 160];
    let stripe = |y: usize| (y / 7 % 2 * 255) as u8;
    // 90 行目より下、x0 より右に、inner の模様が透けた面を置く。その左は縞模様で、bar の行には白い帯を敷く
    let shows = |x0: usize, bar: std::ops::Range<usize>, inner: &dyn Fn(usize, usize) -> [u8; 3]| {
        let mut px = vec![[0; 3]; W * H];
        fill(&mut px, [0, 0, W, H], vivid);
        fill(&mut px, [0, bar.start, W, bar.end], |_, _| [250; 3]);
        fill(&mut px, [0, 90, x0, H], |_, y| [stripe(y); 3]);
        fill(&mut px, [x0, 90, W, H], |x, y| mix(inner(x, y), color, 0.85));
        let face: Vec<bool> = (0..W * H).map(|i| i / W >= 90 && i % W >= x0).collect();
        let body = (0..W * H).filter(|&i| face[i]).collect();
        Veil { body, face, paint: Tint { color, opacity: 0.85 } }.shows(&px, W, H)
    };
    assert!(shows(0, 0..0, &vivid));
    // 面のすぐ外に線があるときと、写真が面のすぐ外にしか無いとき
    assert!(shows(0, 84..90, &vivid));
    assert!(shows(0, 0..85, &vivid));
    assert!(shows(W * 3 / 4, 0..0, &vivid));
    // 外の色とは関係なく変わる、4 px の粒
    let mut rng = crate::quantize::Rng(5);
    let grain: Vec<f64> = (0..W * H).map(|_| rng.f64() - 0.5).collect();
    // 写真の色を a 倍に縮め、振れ幅 b の粒を足した模様
    let blur = |a: f64, b: f64| {
        let grain = &grain;
        move |x: usize, y: usize| vivid(x, y).map(|v| (128.0 + a * (v as f64 - 128.0) + b * grain[y / 4 * W + x / 4]).round() as u8)
    };
    // 同じ写真の離れた所の模様、粒だけの模様、写真の色が薄く残る粒、写真の色より粒がずっと強い模様
    assert!(!shows(0, 0..0, &|x, y| vivid(x + 60, y)));
    assert!(!shows(0, 0..0, &blur(0.0, 200.0)));
    assert!(!shows(0, 0..0, &blur(0.14, 80.0)));
    assert!(!shows(0, 0..0, &blur(0.2, 255.0)));
    // 左の縁の近くの一部だけに、隣の縞がにじんだ面
    let bleed = |x, y| if x < 38 && y >= 170 { mix([128; 3], [stripe(y); 3], 0.6) } else { [128; 3] };
    assert!(!shows(20, 0..0, &bleed));
}

/// 斜めの縁や角のある面でも、一番近い面の外の画素が見つかる
#[test]
fn nearest_pixel_outside_a_slanted_face_is_exact() {
    let (w, h) = (40, 40);
    let slope = 22f64.to_radians().tan();
    let face: Vec<bool> = (0..w * h).map(|i| (i / w) as f64 - 12.0 + slope * ((i % w) as f64 - 20.0) >= 0.0 && i % w >= 6).collect();
    let depth = crate::eval::distance_to(&face.iter().map(|f| !f).collect::<Vec<_>>(), w, h).unwrap();
    let body: Vec<usize> = (0..w * h).filter(|&i| face[i]).collect();
    let veil = Veil { body: body.clone(), face, paint: Tint { color: [9; 3], opacity: 0.8 } };
    for i in body {
        let (dx, dy) = veil.nearest(i, depth[i], w, h).unwrap();
        let (x, y) = ((i % w) as f64, (i / w) as f64);
        assert!(!veil.face[(y + dy) as usize * w + (x + dx) as usize]);
        let far = |j: usize| ((j % w) as f64 - x).hypot((j / w) as f64 - y);
        let best = (0..w * h).filter(|&j| !veil.face[j]).map(far).fold(f64::MAX, f64::min);
        assert!((dx.hypot(dy) - best).abs() < 1e-9, "({x}, {y})");
    }
}

/// ほぼ 1 色の面は 1 色で、1 つの座標だけでは表せないむらのある面は色の段で塗る
#[test]
fn faint_or_uneven_faces_do_not_become_gradients() {
    let solid = |px: &Px| {
        let class = segment(px, W, H).class;
        assert!(share(&class, [0, 0, W, H], Class::Graphic) > 0.9);
        painted(px).colors.iter().all(|c| c.stops.is_empty())
    };
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], |x, _| [100 + (x / 80) as u8, 150, 200]);
    assert!(solid(&px));
    // 縦にも横にも別々に変わる
    fill(&mut px, [0, 0, W, H], |x, y| [120 + (x / 5) as u8, 120 + (y / 4) as u8, 160]);
    let on = vec![true; W * H];
    assert!(ramp::find(&px, &on, W, H).is_empty());
    // 向きの違う波が乗った勾配
    fill(&mut px, [0, 0, W, H], |x, y| {
        let v = 0.2 * y as f64 + 9.0 * (x as f64 / 30.0).sin();
        [(120.0 + v) as u8, (130.0 + v) as u8, 160]
    });
    assert!(ramp::find(&px, &on, W, H).is_empty());
}

#[test]
fn contrast_ratio_matches_wcag() {
    assert!((contrast([0; 3], [255; 3]) - 21.0).abs() < 1e-9);
    assert!((contrast([119; 3], [255; 3]) - 4.48).abs() < 0.01);
    assert_eq!(contrast([10, 20, 30], [10, 20, 30]), 1.0);
}

/// 小さなモデル (特徴 4・attention 2 本・1 層・区画 2px・2×2 区画) の重みのファイル。値は通し番号 i の sin(0.7i)
fn tiny_weights() -> Vec<u8> {
    let layer = |s: &str| format!("encoder.layer.0.{s}");
    let mut list = vec![
        ("embeddings.cls_token".to_string(), vec![1, 1, 4]),
        ("embeddings.position_embeddings".into(), vec![1, 5, 4]),
        ("embeddings.patch_embeddings.projection.weight".into(), vec![4, 3, 2, 2]),
        ("embeddings.patch_embeddings.projection.bias".into(), vec![4]),
    ];
    for (name, output, input) in [
        ("attention.attention.query", 4, 4),
        ("attention.attention.key", 4, 4),
        ("attention.attention.value", 4, 4),
        ("attention.output.dense", 4, 4),
        ("mlp.fc1", 16, 4),
        ("mlp.fc2", 4, 16),
    ] {
        list.push((layer(&format!("{name}.weight")), vec![output, input]));
        list.push((layer(&format!("{name}.bias")), vec![output]));
    }
    for name in ["norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias", "layer_scale1.lambda1", "layer_scale2.lambda1"] {
        list.push((layer(name), vec![4]));
    }
    list.push(("layernorm.weight".into(), vec![4]));
    list.push(("layernorm.bias".into(), vec![4]));
    let (mut header, mut data) = (vec![r#""__metadata__": {"format": "pt"}"#.to_string()], Vec::new());
    for (name, shape) in list {
        let from = data.len();
        for _ in 0..shape.iter().product() {
            data.extend(((0.7 * (data.len() / 4) as f64).sin() as f32).to_le_bytes());
        }
        header.push(format!(r#""{name}": {{"dtype": "F32", "shape": {shape:?}, "data_offsets": [{from}, {}]}}"#, data.len()));
    }
    let header = format!("{{{}}}", header.join(", "));
    [&(header.len() as u64).to_le_bytes(), header.as_bytes(), &data].concat()
}

fn read_tiny(file: &[u8]) -> Result<Vit, String> {
    Vit::read(file, 4, 2, 1, 2, 2)
}

#[test]
fn image_model_matches_reference() {
    // 期待値は、numpy で別に書いた計算の結果。その計算は、本物の重みで onnxruntime と合うことを確かめてある
    let want = [
        [-0.0539, 1.8827, 0.3414, 0.1675],
        [-0.1952, 1.9909, 0.5108, 0.3358],
        [-0.3583, 1.9281, 0.7132, 0.686],
        [-0.0735, 1.912, 0.3034, 0.2218],
        [-0.172, 1.9712, 0.5603, 0.2555],
        [-0.3085, 1.9381, 0.9041, 0.4089],
    ];
    let input: Vec<f32> = (0..3 * 4 * 6).map(|i| (0.3 * i as f64).cos() as f32).collect();
    let got = read_tiny(&tiny_weights()).unwrap().features(&input, 3, 2);
    assert_eq!(got.len(), 24);
    for (g, w) in got.iter().zip(want.as_flattened()) {
        assert!((g - w).abs() < 2e-4, "{got:?}");
    }
}

#[test]
fn broken_weights_are_errors() {
    let file = tiny_weights();
    let error = |f: &[u8]| read_tiny(f).err().unwrap();
    for f in [&b""[..], b"\x89PNG\r\n\x1a\n    ", &[255; 32], &file[..100]] {
        assert!(error(f).contains("safetensors のファイルではない"), "{}", error(f));
    }
    // 値が途中で切れたファイル
    assert!(error(&file[..file.len() - 4]).contains("layernorm.bias の値が足りない"));
    // 層の数・特徴の数の違うモデル
    assert!(Vit::read(&file, 4, 2, 2, 2, 2).err().unwrap().contains("encoder.layer.1"));
    assert!(Vit::read(&file, 8, 2, 1, 2, 2).err().unwrap().contains("合わない"));
}

#[test]
fn head_has_one_weight_per_feature() {
    assert_eq!(model::head().len(), 1 + 384);
}

/// 32px 角の区画ごとの写真らしさ
fn grid(f: impl Fn(usize, usize) -> f64) -> Grid {
    let (w, h) = (W / 32, H / 32);
    Grid { p: (0..w * h).map(|k| f(k % w * 32 + 16, k / w * 32 + 16)).collect(), w, h }
}

#[test]
fn model_turns_only_the_drawn_photo_into_graphic() {
    let mut px = page();
    fill(&mut px, [180, 140, 300, 230], grainy(2));
    let first = segment(&px, W, H);
    let (a, b) = ([30, 30, 150, 130], [190, 150, 290, 220]);
    assert!(share(&first.class, a, Class::Photo) > 0.99 && share(&first.class, b, Class::Photo) > 0.99);

    // 写真らしさの低い塊だけが図形になり、文字・無地・ほかの写真は変わらない
    let mut s = segment(&px, W, H);
    model::redraw(&mut s, W, H, &grid(|x, y| if x > 160 && y > 130 { 0.05 } else { 0.9 }));
    assert!(share(&s.class, a, Class::Photo) > 0.99 && share(&s.class, b, Class::Graphic) > 0.99);
    let only_photo = |i: usize| s.class[i] == first.class[i] || first.class[i] == Class::Photo && s.class[i] == Class::Graphic;
    assert!((0..W * H).all(only_photo) && s.plain == first.plain);

    // どこも写真らしければ、何も変わらない
    let mut s = segment(&px, W, H);
    model::redraw(&mut s, W, H, &grid(|_, _| 0.9));
    assert_eq!(s.class, first.class);
}

/// 面の内側は、縁をまたぐ区画ほど軽く、外側は、面にかからない近くの区画だけを見る
#[test]
fn face_is_compared_with_the_patches_just_outside() {
    // 左から 3 列半
    let face: Vec<bool> = (0..W * H).map(|i| i % W < 112).collect();
    let g = grid(|_, _| 0.0);
    let [inner, outer] = model::sides(&face, W, H, &g);
    let row = |v: &[f64]| v[g.w..2 * g.w].to_vec();
    assert_eq!(row(&inner), [1.0, 1.0, 1.0, 0.0625, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(row(&outer), [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
    // 画像全体が面なら、外側は無い
    assert!(model::sides(&vec![true; W * H], W, H, &g)[1].iter().all(|v| *v == 0.0));
}

/// 同じ点数の面でも、はがした下が外の写真と同じものに見えるか、いろいろな物が写っていれば残り、
/// 一様で外と違うものに見えるか、内側だけが写真らしければ外れる
#[test]
fn model_tells_overlaid_faces_from_objects_in_the_photo() {
    let left = |i: usize| i % W < 112;
    // 内側の特徴の平均は外側と apart だけ違い、区画ごとに ±spread だけ揺れる
    let look = |apart: f32, spread: f32, p: [f64; 2]| {
        let grid = grid(|x, _| p[(x >= 112) as usize]);
        let inner = |k: usize| k % grid.w < 4;
        let feats =
            (0..grid.p.len()).flat_map(|k| if inner(k) { [apart, if k / grid.w % 2 == 0 { spread } else { -spread }] } else { [0.0; 2] });
        Look { feats: feats.collect(), grid }
    };
    let sides = |all: bool| model::sides(&(0..W * H).map(|i| all || left(i)).collect::<Vec<_>>(), W, H, &grid(|_, _| 0.0));
    let kept = |score, [apart, spread]: [f32; 2], p, all| {
        model::overlaid(score, &sides(all), &look(0.0, 0.0, p), || look(apart, spread, [0.5; 2]))
    };
    let same = [0.8, 0.8];
    assert!(kept(7.0, [15.0, 20.0], same, false));
    assert!(!kept(7.0, [30.0, 20.0], same, false));
    assert!(kept(7.0, [30.0, 45.0], same, false));
    // 内側だけが写真らしい。逆に、外側だけが写真らしいのは、重ねた面でよくある
    assert!(!kept(7.0, [15.0, 20.0], [0.8, 0.2], false));
    assert!(kept(7.0, [30.0, 20.0], [0.2, 0.8], false));
    // 輪郭が短くて点数の付かない面は残さない。比べる外側が無ければ、点数だけで決める
    assert!(!kept(f64::NEG_INFINITY, [0.0, 99.0], same, false));
    assert!(kept(7.0, [99.0, 0.0], same, true) && !kept(6.0, [0.0, 99.0], same, true));
}

/// モデルを渡したときは、色の点数だけなら外れる面も、モデルの見たものと合わせて決める
#[test]
fn faces_are_judged_with_the_model_when_given() {
    let inside = |x: usize, y: usize| (60..260).contains(&x) && (50..200).contains(&y);
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], |_, y| if y < 140 { [255; 3] } else { [196, 158, 96] });
    fill(&mut px, [60, 50, 260, 200], |x, y| sky(x, y).map(|v| if y < 140 { v } else { v - 16 }));
    // 写真らしさがどこも同じで、特徴の差が小さいモデル
    let model = Model { vit: read_tiny(&tiny_weights()).unwrap(), head: vec![3.0, 0.0, 0.0, 0.0, 0.0] };
    let view = model.view(&px, W, H);
    let found =
        |s: &Segmented| s.veils.iter().any(|v| v.face.iter().enumerate().filter(|(i, on)| **on && inside(i % W, i / W)).count() > 25_000);
    assert!(!found(&segment(&px, W, H)));
    assert!(found(&segment_restored(&px, None, W, H, Some(&view))));
}

#[test]
fn model_ignores_small_parts_and_text() {
    // 全面の写真に文字。文字のある区画の値が低くても、下の写真は写真のまま
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], grainy(3));
    letters(&mut px, 40, 100, 10, [255; 3]);
    let first = segment(&px, W, H);
    assert!(share(&first.class, [0, 0, W, H], Class::Text) > 0.01);
    let mut s = segment(&px, W, H);
    model::redraw(&mut s, W, H, &grid(|x, y| if (32..224).contains(&x) && (96..128).contains(&y) { 0.0 } else { 0.9 }));
    assert_eq!(s.class, first.class);

    // 1 区画だけが少し低いのは、むらとみる。広く低ければ、そこだけを直す
    let mut s = segment(&px, W, H);
    model::redraw(&mut s, W, H, &grid(|x, y| if x == 272 && y == 176 { 0.15 } else { 0.9 }));
    assert_eq!(s.class, first.class);
    model::redraw(&mut s, W, H, &grid(|x, _| if x > 240 { 0.0 } else { 0.9 }));
    assert!(share(&s.class, [270, 0, W, H], Class::Graphic) > 0.99 && share(&s.class, [0, 130, 230, H], Class::Photo) > 0.99);
}

#[test]
fn text_on_redrawn_photo_is_text_on_graphic() {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], grainy(3));
    letters(&mut px, 40, 100, 10, [255; 3]);
    let mut s = segment(&px, W, H);
    assert!(!s.lines.is_empty() && s.lines.iter().all(|l| !l.on_flat));
    model::redraw(&mut s, W, H, &grid(|_, _| 0.05));
    assert!(s.lines.iter().all(|l| l.on_flat) && s.class.iter().all(|c| *c != Class::Photo));
}

fn to_jpeg(px: &Px, quality: u8) -> (Vec<u8>, Px) {
    let mut file = Vec::new();
    let flat: Vec<u8> = px.iter().flatten().copied().collect();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut file, quality);
    encoder.encode(&flat, W as u32, H as u32, image::ExtendedColorType::Rgb8).unwrap();
    let back = image::load_from_memory(&file).unwrap().to_rgb8().pixels().map(|p| p.0).collect();
    (file, back)
}

/// 緑の地に、地と近い色の細い斜めの線を敷き詰めた柄。どの 8×8 のブロックにも線が通る
fn hatched() -> Px {
    let mut px = vec![[0; 3]; W * H];
    fill(&mut px, [0, 0, W, H], |x, y| if (x + y / 2) % 13 < 2 { [70, 150, 110] } else { [40, 120, 90] });
    px
}

/// JPEG で荒れた塗りは、元の色で平らに戻る。写真の揺らぎは残る
#[test]
fn jpeg_noise_on_fills_is_removed() {
    let rough = |px: &Px| super::flat::range3(px, W, H).iter().map(|r| *r as f64).collect::<Vec<_>>();
    let art = hatched();
    let (file, noisy) = to_jpeg(&art, 60);
    let clean = jpeg::restore(&noisy, W, H, &jpeg::tables(&file).unwrap());
    // 元の絵で平らな所の、周りとの色の差と、元の色とのずれ
    let calm: Vec<usize> = rough(&art).iter().enumerate().filter(|(_, r)| **r == 0.0).map(|(i, _)| i).collect();
    let mean = |v: &dyn Fn(usize) -> f64| calm.iter().map(|&i| v(i)).sum::<f64>() / calm.len() as f64;
    let (a, b) = (rough(&noisy), rough(&clean));
    let off = |px: &Px| mean(&|i| super::flat::cdiff(px[i], art[i]) as f64);
    assert!(mean(&|i| b[i]) < 0.25 * mean(&|i| a[i]) && off(&clean) < 0.7 * off(&noisy));

    let mut photo = vec![[0; 3]; W * H];
    fill(&mut photo, [0, 0, W, H], grainy(3));
    let (file, noisy) = to_jpeg(&photo, 80);
    let clean = jpeg::restore(&noisy, W, H, &jpeg::tables(&file).unwrap());
    let busy = rough(&clean).iter().filter(|r| **r > super::flat::TAU as f64).count() as f64 / (W * H) as f64;
    assert!(busy > 0.95, "{busy:.3}");
}

/// 戻した絵の係数は、読んだ絵の係数から、量子化の幅の半分までしか動かない
#[test]
fn restored_coefficients_stay_within_the_quantization_step() {
    let mut px = hatched();
    fill(&mut px, [160, 0, W, H], grainy(5));
    let (file, noisy) = to_jpeg(&px, 60);
    let t = jpeg::tables(&file).unwrap();
    let clean = jpeg::restore(&noisy, W, H, &t);
    let cosine = |k: usize, x: usize| {
        let scale = if k == 0 { 0.125f64 } else { 0.25 }.sqrt();
        scale * ((2 * x + 1) as f64 * k as f64 * std::f64::consts::PI / 16.0).cos()
    };
    let luma = |c: [u8; 3]| 0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64;
    // 幅の半分を超えて動いた分の最大。整数に丸めた分は超える
    let mut over = 0.0f64;
    for block in 0..(W / 8) * (H / 8) {
        let (x0, y0) = (block % (W / 8) * 8, block / (W / 8) * 8);
        let d: Vec<f64> = (0..64).map(|i| (y0 + i / 8) * W + x0 + i % 8).map(|i| luma(clean[i]) - luma(noisy[i])).collect();
        for k in 0..64 {
            let c: f64 = d.iter().enumerate().map(|(i, d)| d * cosine(k / 8, i / 8) * cosine(k % 8, i % 8)).sum();
            over = over.max(c.abs() - t.q[0][k] as f64 / 2.0);
        }
    }
    assert!(over < 4.0, "{over:.2}");
}

/// 細い線の柄は、JPEG では写真のように荒れるが、戻せば図形と分かる。隣の写真は写真のまま
#[test]
fn restored_jpeg_is_split_like_the_original() {
    let mut px = hatched();
    fill(&mut px, [160, 0, W, H], grainy(5));
    let (file, noisy) = to_jpeg(&px, 60);
    let clean = jpeg::restore(&noisy, W, H, &jpeg::tables(&file).unwrap());
    let art = |class: &[Class]| share(class, [0, 0, 152, H], Class::Graphic);
    let before = segment(&noisy, W, H).class;
    let after = segment_restored(&clean, Some(&noisy), W, H, None).class;
    assert!(art(&before) < 0.5 && art(&after) > 0.95, "{:.3} {:.3}", art(&before), art(&after));
    assert!(share(&after, [168, 0, W, H], Class::Photo) > 0.95, "{:.3}", share(&after, [168, 0, W, H], Class::Photo));
}

/// 戻した絵でだけ図形に見える所のうち、色の散った入り組んだ面と、写真の中に離れてある狭い面は、写真のまま
#[test]
fn smooth_photo_parts_are_not_graphic_after_restoration() {
    let sky = |x: usize, y: usize| (y as f64) < 120.0 + 34.0 * (x as f64 / 9.0).sin();
    let spot = |x: usize, y: usize| (x as f64 - 250.0).hypot(y as f64 - 200.0) < 13.0;
    let mut grain = grainy(9);
    let mut rng = crate::quantize::Rng(11);
    let (mut clean, mut raw) = (vec![[0; 3]; W * H], vec![[0; 3]; W * H]);
    for y in 0..H {
        for x in 0..W {
            let g = grain(x, y);
            let n = 9.0 * (rng.f64() - 0.5);
            let c = match () {
                _ if sky(x, y) => [90.0 + 0.5 * y as f64, 130.0 + 0.4 * y as f64, 200.0],
                _ if spot(x, y) => [60.0, 70.0, 150.0],
                _ => g.map(|v| v as f64),
            };
            clean[y * W + x] = c.map(|v| v as u8);
            raw[y * W + x] = if sky(x, y) || spot(x, y) { c.map(|v| (v + n) as u8) } else { g };
        }
    }
    let graphic = |s: &[Class], f: &dyn Fn(usize, usize) -> bool| {
        let of: Vec<usize> = (0..W * H).filter(|i| f(i % W, i / W)).collect();
        of.iter().filter(|i| s[**i] == Class::Graphic).count() as f64 / of.len() as f64
    };
    let (alone, checked) = (segment(&clean, W, H).class, segment_restored(&clean, Some(&raw), W, H, None).class);
    let same = segment_restored(&clean, Some(&clean), W, H, None).class;
    for part in [&sky as &dyn Fn(usize, usize) -> bool, &spot] {
        assert!(graphic(&alone, part) > 0.8 && graphic(&same, part) > 0.8 && graphic(&checked, part) < 0.05);
    }
}

/// 戻した絵からベクタにすると、JPEG の荒れの分の形が減る。色の差は、読んだ画素との差のまま
#[test]
fn restored_jpeg_is_vectorized_with_fewer_segments() {
    // 近い色の帯を並べた絵。荒れると、隣の帯の色とみなされる画素が出る
    let mut art = vec![[250, 240, 220]; W * H];
    fill(&mut art, [40, 30, 280, 210], |x, y| [[226, 214, 196], [238, 227, 208], [214, 202, 184]][(x + y / 2) / 20 % 3]);
    let (file, noisy) = to_jpeg(&art, 60);
    let clean = jpeg::restore(&noisy, W, H, &jpeg::tables(&file).unwrap());
    let s = segment(&art, W, H);
    let [a, b] = [&noisy, &clean].map(|c| measure::measure(&noisy, c, W, H, &s, 16));
    assert!(10 * b.graphic.segments < 7 * a.graphic.segments, "{} {}", a.graphic.segments, b.graphic.segments);
    let de =
        |r: &measure::Report| crate::eval::de_map(&art, &crate::render(&r.svg, W as u32, H as u32)).iter().sum::<f64>() / (W * H) as f64;
    assert!(de(&b) < 1.1 * de(&a), "{:.3} {:.3}", de(&a), de(&b));
}

/// 量子化の表は、行が縦の周波数。壊れたファイルでも止まらない
#[test]
fn quantization_tables_are_read() {
    let (file, _) = to_jpeg(&hatched(), 50);
    let t = jpeg::tables(&file).unwrap();
    // 規格の付録の輝度の表 (品質 50 ではそのまま使われる) の先頭
    assert_eq!((t.q[0][..4].to_vec(), t.q[0][8]), (vec![16.0, 11.0, 10.0, 16.0], 12.0));
    assert_eq!(t.sub, [1, 1]);
    assert!(jpeg::tables(b"\x89PNG\r\n").is_none());
    // Adobe の印 (APP14) の最後のバイトは色空間。1 が YCbCr、0 は変換なし (RGB か CMYK)
    let marked = |space: u8| [&file[..2], b"\xFF\xEE\x00\x0EAdobe\x00\x64\x00\x00\x00\x00", &[space], &file[2..]].concat();
    assert!(jpeg::tables(&marked(1)).is_some() && jpeg::tables(&marked(0)).is_none());
    // 印が無くても、成分の名前が R・G・B なら RGB
    let mut named = file.clone();
    let frame = file.windows(2).position(|b| b == [0xFF, 0xC0]).unwrap();
    b"RGB".iter().enumerate().for_each(|(i, c)| named[frame + 10 + 3 * i] = *c);
    assert!(jpeg::tables(&named).is_none());
    for n in 0..700.min(file.len()) {
        jpeg::tables(&file[..n]);
        for v in [0x00, 0x01, 0xDB, 0xFF] {
            let mut broken = file.clone();
            broken[n] = v;
            jpeg::tables(&broken);
        }
    }
}

/// わずかに違う色の塗りは 1 色にそろえ、勾配は変えない
#[test]
fn nearly_equal_colors_are_settled() {
    let (w, h) = (40, 20);
    let wave = |i: usize| if i % w < 20 { 50.0 + 0.2 * ((i / 7) % 2) as f32 } else { 80.0 + 0.2 * (i % w) as f32 };
    let before: [Vec<f32>; 3] = std::array::from_fn(|c| (0..w * h).map(|i| if c == 0 { wave(i) } else { 0.0 }).collect());
    let mut after = before.clone();
    jpeg::settle(&mut after, w, h);
    let left = (0..w * h).filter(|i| i % w < 20).map(|i| after[0][i]).collect::<Vec<_>>();
    assert!(left.iter().all(|v| *v == left[0]) && (left[0] - 50.1).abs() < 0.02);
    assert!((0..w * h).filter(|i| i % w >= 20).all(|i| after[0][i] == before[0][i]));
}

/// 戻して薄れた文字も、読んだままの画素から見つける
#[test]
fn text_is_read_from_the_pixels_as_they_are() {
    let clean = vec![[250, 240, 220]; W * H];
    let mut raw = clean.clone();
    letters(&mut raw, 40, 100, 10, [60, 50, 40]);
    assert_eq!(segment_restored(&clean, Some(&raw), W, H, None).lines.len(), 1);
}

/// JPEG のファイルだけを戻す
#[test]
fn only_jpeg_files_are_restored() {
    let (file, noisy) = to_jpeg(&hatched(), 60);
    let dir = std::env::temp_dir().join(format!("vecfit-mixed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (jpg, png) = (dir.join("a.jpg"), dir.join("a.png"));
    std::fs::write(&jpg, &file).unwrap();
    super::write_png(&png, &noisy, W, H);
    let art = |path| {
        let (s, clean) = super::split(path, &noisy, W, H, None);
        (share(&s.class, [0, 0, W, H], Class::Graphic), clean)
    };
    let (a, b) = (art(&jpg), art(&png));
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(a.0 > 0.95 && a.1.is_some_and(|c| c != noisy) && b.0 < 0.5 && b.1.is_none(), "{:.3} {:.3}", a.0, b.0);
}

/// 間引いた色差を 3:1 で混ぜて広げ、平均で縮めた値から、間引いた値を求め直せる
#[test]
fn chroma_upsampling_is_undone() {
    let (w, h) = (12, 10);
    let p: Vec<f32> = (0..w * h).map(|i| ((i * 7919) % 97) as f32).collect();
    let at = |x: i64, y: i64| p[y.clamp(0, h as i64 - 1) as usize * w + x.clamp(0, w as i64 - 1) as usize];
    let mean = |i: usize| {
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        let row = |y: i64| (6.0 * at(x, y) + at(x - 1, y) + at(x + 1, y)) / 8.0;
        (6.0 * row(y) + row(y - 1) + row(y + 1)) / 8.0
    };
    let back = jpeg::unblur((0..w * h).map(mean).collect(), w, h, [2, 2]);
    assert!(p.iter().zip(&back).all(|(a, b)| (a - b).abs() < 0.5));
}

/// 色差を縦や横に間引いた JPEG でも、色差だけの細かい模様は、平らにならずに残る
#[test]
fn subsampled_chroma_keeps_its_pattern() {
    for sub in [[1, 1], [2, 1], [1, 2], [2, 2]] {
        // 間引いた色差で 4px 四方の市松模様。明るさは一定
        let [w, h] = [W / sub[0], H / sub[1]];
        let small: Vec<f64> = (0..w * h).map(|i| if (i % w / 4 + i / w / 4) % 2 == 0 { 20.0 } else { -20.0 }).collect();
        // 読み込むときと同じに、近い方の隣と 3:1 で混ぜて広げる
        let near = |v: usize, s: usize, n: usize| if s == 1 { [v; 2] } else { [v / 2, (v / 2 + v % 2 * 2).saturating_sub(1).min(n - 1)] };
        let px: Px = (0..W * H)
            .map(|i| {
                let ([x, x2], [y, y2]) = (near(i % W, sub[0], w), near(i / W, sub[1], h));
                let row = |y: usize| 0.75 * small[y * w + x] + 0.25 * small[y * w + x2];
                let c = 0.75 * row(y) + 0.25 * row(y2);
                [128.0 - 1.402 * c, 128.0 + (0.714 - 0.344) * c, 128.0 + 1.772 * c].map(|v| v.round() as u8)
            })
            .collect();
        let clean = jpeg::restore(&px, W, H, &jpeg::Tables { q: [[4.0; 64]; 3], sub });
        let mut back = vec![0.0; w * h];
        for (i, [r, g, b]) in clean.iter().map(|c| c.map(|v| v as f64)).enumerate() {
            back[i / W / sub[1] * w + i % W / sub[0]] += (0.5 * b - 0.331 * g - 0.169 * r) / (sub[0] * sub[1]) as f64;
        }
        let off = small.iter().zip(&back).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(off < 6.0, "{sub:?} {off:.2}");
    }
}

/// 縦と横を入れ替えた絵を戻すと、縦と横の入れ替わった同じ絵になる。計算は横の帯ごとに進めるが、帯の境目は結果に出ない
#[test]
fn restoration_does_not_depend_on_the_direction() {
    let mut px = hatched();
    fill(&mut px, [160, 0, W, H], grainy(5));
    let noisy = to_jpeg(&px, 60).1;
    let turn = |px: &Px, w: usize, h: usize| -> Px { (0..w * h).map(|i| px[i % h * w + i / h]).collect() };
    for [sx, sy] in [[1, 1], [2, 1], [2, 2]] {
        let t = |sub| jpeg::Tables { q: [[24.0; 64]; 3], sub };
        let a = jpeg::restore(&noisy, W, H, &t([sx, sy]));
        let b = turn(&jpeg::restore(&turn(&noisy, W, H), H, W, &t([sy, sx])), H, W);
        let off = a.iter().zip(&b).filter(|(a, b)| super::flat::cdiff(**a, **b) > 1).count();
        assert!(off < W * H / 1000, "{sx}×{sy}: {off}");
    }
}

/// 周りの最小値を、範囲の画素を全部調べる素朴な計算と比べる。範囲が絵より大きいときも含む
#[test]
fn erosion_matches_brute_force() {
    let (w, h) = (17, 11);
    let v: Vec<f32> = (0..w * h).map(|i| (1 + i * 7919 % 97) as f32).collect();
    for r in [1, 2, 5, 14] {
        let least = |i: usize| {
            let near = |j: &usize| (j % w).abs_diff(i % w) <= r && (j / w).abs_diff(i / w) <= r;
            (0..w * h).filter(near).map(|j| v[j]).fold(f32::INFINITY, f32::min)
        };
        assert_eq!(super::text::erode(&v, w, r), (0..w * h).map(least).collect::<Vec<_>>(), "{r}");
    }
}

/// 色を選ぶ。周りと同じ色かは、3×3 の近傍で見る
fn choose(px: &Px, k: usize) -> Vec<[u8; 3]> {
    let still: Vec<bool> = super::flat::range3(px, W, H).iter().map(|r| *r <= super::flat::TAU).collect();
    palette::choose(px, &still, 0, k).1
}

/// 塗りの色が、縁のにじみに引かれずに、そのままの色で選ばれる。小さくてもはっきり違う色と、近くても広い色は残り、ほとんど同じ色は 1 つにまとまる
#[test]
fn palette_is_the_colors_of_the_fills() {
    let mut px = vec![[255; 3]; W * H];
    fill(&mut px, [0, 0, W, 60], |x, _| [255 - (x % 5) as u8; 3]);
    let fills = [
        ([20, 80, 150, 200], [30, 90, 150]),
        ([170, 80, 290, 200], [214, 196, 198]),
        ([60, 206, 300, 236], [248, 245, 238]),
        ([20, 210, 40, 230], [198, 204, 198]),
    ];
    for (at, c) in fills {
        fill(&mut px, at, |x, y| {
            let rim = x == at[0] || y == at[1] || x + 1 == at[2] || y + 1 == at[3];
            if rim { c.map(|v: u8| v / 2 + 127) } else { c }
        });
    }
    // 広い順に並ぶ
    assert_eq!(choose(&px, 16), [[255; 3], fills[0].1, fills[1].1, fills[2].1, fills[3].1]);
    assert_eq!(choose(&px, 2).len(), 2);
    // ほかの塗りで表した画素が多ければ、同じ効果でも 1 画素あたりでは小さくなり、近い色は足さない
    let two: Px = (0..1000).map(|i| if i < 900 { [200, 210, 220] } else { [212, 222, 232] }).collect();
    assert_eq!([0, 100_000].map(|done| palette::choose(&two, &[true; 1000], done, 16).1.len()), [2, 1]);
    // 候補を作る升 (Lab で 1 辺 6) が同じでも、はっきり違う色は分かれる
    let mut px = vec![[72, 161, 122]; W * H];
    fill(&mut px, [100, 100, 120, 120], |_, _| [77, 178, 126]);
    assert_eq!(choose(&px, 16), [[72, 161, 122], [77, 178, 126]]);
}

/// 画素の色がわずかに違っても、同じ色が選ばれる
#[test]
fn palette_does_not_change_with_small_differences() {
    let mut px = hatched();
    fill(&mut px, [0, 0, W, 90], |x, y| [240 - (x / 8) as u8, 200, 120 + (y / 2) as u8]);
    fill(&mut px, [200, 60, 300, 200], |_, _| [250, 246, 240]);
    let colors = choose(&px, 16);
    for seed in 0..8 {
        let mut rng = crate::quantize::Rng(seed);
        let near: Px = px.iter().map(|c| c.map(|v| if rng.f64() < 0.01 { v ^ 1 } else { v })).collect();
        let other = choose(&near, 16);
        // 広さがほとんど同じ色は、順番が入れ替わることがある
        let found = |c: &[u8; 3]| other.iter().any(|o| super::flat::cdiff(*c, *o) <= 1);
        assert!(colors.len() == other.len() && colors.iter().all(found), "{colors:?} {other:?}");
    }
}
