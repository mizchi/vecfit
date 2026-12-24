//! 分けた結果を量る。
//!
//! - 面積の割合 (写真・図形・文字・無地)。無地は、写真の背景か図形の地かを決められない 1 色の面 (segment.rs) で、ほかの 3 つには含めない
//! - 写真: 領域ごとの枠・面積・長方形らしさ・細かさ
//! - 文字: 行ごとの枠・大きさ・色・地とのコントラスト比・太さ・載っている所
//! - 図形と文字: 写真の所を透明にして vecfit でベクタ化したときの、色数・区間の数・バイト数・元の画像との色の差

use super::flat;
use super::palette;
use super::ramp::{self, Ramp};
use super::segment::{Class, Segmented};
use super::text::{self, Line};
use super::veil::{Tint, Veil};
use std::path::{Path, PathBuf};

/// 写真の領域として数える広さの下限 [px²]
const REGION_MIN: usize = 900;
/// 行ごとの文字の色のうち、同じ色とみなす差の上限 (アンチエイリアスと圧縮で、同じ色でも少しずれる)
const TEXT_SAME: i32 = 32;
/// 勾配と透ける面の、縁のにじみとみなす幅 [px]
const RIM: usize = 3;
/// 文字の縁のにじみとみなす、文字の画素からの距離 [px]
const FRINGE: f64 = 2.0;

pub struct Region {
    pub bbox: [usize; 4],
    pub area: usize,
    /// 平らでない画素 (3×3 の近傍での色の幅が flat::TAU を超える) の割合
    pub detail: f64,
}

/// 種類 1 つ分のベクタ化の量
#[derive(Default)]
pub struct Cost {
    pub colors: usize,
    pub segments: usize,
    pub bytes: usize,
}

/// 図形に使った色
#[derive(Debug)]
pub struct Used {
    pub color: [u8; 3],
    /// 画素数
    pub area: usize,
    /// 勾配なら、止め点の色
    pub stops: Vec<[u8; 3]>,
    /// 透ける面なら、不透明度
    pub opacity: Option<f64>,
}

pub struct Report {
    pub w: usize,
    pub h: usize,
    /// 写真・図形・文字の画素数 (無地を除く)
    pub area: [usize; 3],
    /// 無地の色ごとの、画素数と、そのうち写真寄りとみた画素数 (広い順)
    pub plain: Vec<([u8; 3], [usize; 2])>,
    pub photos: Vec<Region>,
    pub lines: Vec<Line>,
    /// ベクタ化した図形の色 (広い順)。図形寄りとみた無地も含む
    pub colors: Vec<Used>,
    pub graphic: Cost,
    pub text: Cost,
    /// ベクタ化した所の、元の画像との色の差 (ΔE00) の平均。透ける面は、下の絵に重ねて比べる。写真に接する画素は除く。写真しか無ければ None
    pub de: Option<f64>,
    pub svg: String,
    /// 透ける面の所の、面を除いた下の絵 (JPEG は荒れを戻した絵から)。ほかの所は None
    pub under: Vec<Option<[u8; 3]>>,
}

/// WCAG のコントラスト比 (1〜21)
pub fn contrast(a: [u8; 3], b: [u8; 3]) -> f64 {
    let lum = |c: [u8; 3]| {
        let f = |v: u8| {
            let v = v as f64 / 255.0;
            if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
        };
        0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2]) + 0.05
    };
    let (a, b) = (lum(a), lum(b));
    a.max(b) / a.min(b)
}

/// clean は、JPEG の荒れを戻した絵 (jpeg.rs)。JPEG でなければ px と同じもの
pub fn measure(px: &[[u8; 3]], clean: &[[u8; 3]], w: usize, h: usize, s: &Segmented, k: usize) -> Report {
    let is = |i: usize, c: Class| s.class[i] == c && s.plain[i].is_none();
    let area = [Class::Photo, Class::Graphic, Class::Text].map(|c| (0..w * h).filter(|&i| is(i, c)).count());
    let mut plain: std::collections::BTreeMap<[u8; 3], [usize; 2]> = Default::default();
    for (c, p) in s.class.iter().zip(&s.plain) {
        if let Some(p) = p {
            let n = plain.entry(*p).or_default();
            *n = [n[0] + 1, n[1] + (*c == Class::Photo) as usize];
        }
    }
    let mut plain: Vec<_> = plain.into_iter().collect();
    plain.sort_by_key(|p| std::cmp::Reverse(p.1[0]));
    let r3 = flat::range3(px, w, h);
    let photos = text::components(|i| is(i, Class::Photo), w * h, w)
        .into_iter()
        .filter(|m| m.len() >= REGION_MIN)
        .map(|m| {
            let mut b = [usize::MAX, usize::MAX, 0, 0];
            for &i in &m {
                b = [b[0].min(i % w), b[1].min(i / w), b[2].max(i % w), b[3].max(i / w)];
            }
            Region { bbox: b, area: m.len(), detail: m.iter().filter(|&&i| r3[i] > flat::TAU).count() as f64 / m.len() as f64 }
        })
        .collect();
    let v = vectorize(px, clean, w, h, s, k);
    Report {
        w,
        h,
        area,
        plain,
        photos,
        lines: s.lines.clone(),
        colors: v.colors,
        graphic: v.graphic,
        text: v.text,
        de: v.de,
        svg: v.svg,
        under: v.under,
    }
}

struct Vectorized {
    colors: Vec<Used>,
    graphic: Cost,
    text: Cost,
    de: Option<f64>,
    svg: String,
    under: Vec<Option<[u8; 3]>>,
}

/// 図形の塗り
enum Paint {
    Solid([u8; 3]),
    /// 勾配と、その代表の色
    Ramp(Ramp, [u8; 3]),
    /// 透ける面
    Veil(Tint),
}

impl Paint {
    fn main(&self) -> [u8; 3] {
        match self {
            Paint::Solid(c) | Paint::Ramp(_, c) => *c,
            Paint::Veil(t) => t.color,
        }
    }

    /// 画素 i での色。透ける面なら、作れる色のうち、画素の色に一番近いもの
    fn at(&self, px: &[[u8; 3]], i: usize, w: usize) -> [u8; 3] {
        match self {
            Paint::Solid(c) => *c,
            Paint::Ramp(r, _) => r.color(i, w),
            Paint::Veil(t) => t.over(t.below(px[i])),
        }
    }
}

/// 図形の画素の塗りを決める。透ける面、勾配の順に取り出し、残りの色を選ぶ。
/// 返り値は、画素と塗りの番号、塗り (透ける面が先。それぞれ広い順)
fn paints(px: &[[u8; 3]], class: &[Class], veils: &[Veil], w: usize, h: usize, k: usize) -> (Vec<(usize, u8)>, Vec<Paint>) {
    const NONE: usize = usize::MAX;
    let mut on: Vec<bool> = class.iter().map(|&c| c == Class::Graphic).collect();
    let m: Vec<usize> = (0..w * h).filter(|&i| on[i]).collect();
    let mut inside = vec![NONE; w * h];
    let mut all = Vec::new();
    for v in veils {
        for &i in &v.body {
            if std::mem::take(&mut on[i]) {
                inside[i] = all.len();
            }
        }
        all.push(Paint::Veil(v.paint));
    }
    for (r, part) in ramp::find(px, &on, w, h) {
        part.iter().for_each(|&i| inside[i] = all.len());
        let main = text::median_color(px, &part);
        all.push(Paint::Ramp(r, main));
    }
    let n = all.len();
    // 近く (縁) にある透ける面と勾配のうち、画素の色に一番近いものと、色の差
    let rim = |i: usize| {
        let (x, y) = (i % w, i / w);
        let rows = (y.saturating_sub(RIM)..=(y + RIM).min(h - 1)).map(|y| y * w);
        let near = rows.flat_map(|r| &inside[r + x.saturating_sub(RIM)..=r + (x + RIM).min(w - 1)]);
        let mut near: Vec<usize> = near.copied().filter(|&r| r != NONE).collect();
        near.dedup();
        near.into_iter().map(|r| (flat::cdiff(px[i], all[r].at(px, i, w)), r)).min()
    };
    let mut of = inside.clone();
    // 近くの面とほぼ同じ色の画素と、文字の縁のにじみは、色を選ばずに、その面に入れる
    let r3 = flat::range3(px, w, h);
    if n > 0 {
        let by_text = crate::eval::distance_to(&class.iter().map(|&c| c == Class::Text).collect::<Vec<_>>(), w, h);
        let fringe = |i: usize| r3[i] > flat::TAU && by_text.as_ref().is_some_and(|d| d[i] <= FRINGE);
        for &i in &m {
            if of[i] == NONE {
                of[i] = rim(i).filter(|r| r.0 <= ramp::SAME || fringe(i)).map_or(NONE, |r| r.1);
            }
        }
    }
    let rest: Vec<usize> = m.iter().copied().filter(|&i| of[i] == NONE).collect();
    if !rest.is_empty() {
        let (c, still): (Vec<_>, Vec<_>) = rest.iter().map(|&i| (px[i], r3[i] <= flat::TAU)).unzip();
        let (label, colors) = palette::choose(&c, &still, m.len() - rest.len(), k);
        for (&i, l) in rest.iter().zip(label) {
            // 選んだ色より近くの面の色に近い画素は、その面に入れる
            of[i] = rim(i).filter(|r| r.0 < flat::cdiff(px[i], colors[l as usize])).map_or(n + l as usize, |r| r.1);
        }
        all.extend(colors.into_iter().map(Paint::Solid));
    }
    let mut count = vec![0; all.len()];
    m.iter().for_each(|&i| count[of[i]] += 1);
    let mut all: Vec<(usize, Paint)> = all.into_iter().enumerate().filter(|(k, _)| count[*k] > 0).collect();
    all.sort_by_key(|(k, p)| (!matches!(p, Paint::Veil(_)), std::cmp::Reverse(count[*k])));
    let mut rank = vec![0; count.len()];
    all.iter().enumerate().for_each(|(r, (k, _))| rank[*k] = r as u8);
    (m.iter().map(|&i| (i, rank[of[i]])).collect(), all.into_iter().map(|p| p.1).collect())
}

/// 図形は、透ける面・勾配・選んだ色で、文字は行ごとの色 (文字と縁取り) で塗り分け、1 つの重ね順にしてベクタ化する。
/// 小さい文字を図形と同じように分けると、筆画がにじみの色ごとに割れて切れ切れになる。
/// 色と形は荒れを戻した絵から取る。荒れたままだと、線や文字の周りのにじみが細かい形になって残る。
/// 写真は一番下 (ランク 0) の色として扱い、書き出さない。vecfit のレイヤは下の色の上にはみ出さないので、写真の所は透明になる。
/// 透ける面は、写真のすぐ上に、互いに重ならないように置く。下に写真のほかの色を敷くと、透けて色が変わる
fn vectorize(px: &[[u8; 3]], clean: &[[u8; 3]], w: usize, h: usize, s: &Segmented, k: usize) -> Vectorized {
    let class = &s.class;
    let pick = |c: Class| (0..w * h).filter(|&i| class[i] == c).collect::<Vec<usize>>();
    let mut palette = vec![text::median_color(clean, &pick(Class::Photo))];
    let mut labels = vec![0u8; w * h];
    let (of, paints) = paints(clean, class, &s.veils, w, h, k);
    for (i, k) in of {
        labels[i] = 1 + k;
    }
    palette.extend(paints.iter().map(Paint::main));
    let veils = paints.iter().filter(|p| matches!(p, Paint::Veil(_))).count();
    let last_graphic = palette.len() - 1;
    // 縁取りは文字の下に敷くので、先に並べる
    for c in s.lines.iter().filter_map(|l| l.outline).chain(s.lines.iter().map(|l| l.color)) {
        if palette.len() < 256 && palette[last_graphic + 1..].iter().all(|p| flat::cdiff(*p, c) > TEXT_SAME) {
            palette.push(c);
        }
    }
    // 行に入らない文字の画素 (写真の上の太い縁取りなど) に、近い色が無ければ足す
    let far = |i: &usize| palette[last_graphic + 1..].iter().all(|p| flat::cdiff(*p, clean[*i]) > 2 * TEXT_SAME);
    let rest: Vec<usize> = pick(Class::Text).into_iter().filter(far).collect();
    if !rest.is_empty() && palette.len() < 256 {
        palette.insert(last_graphic + 1, text::median_color(clean, &rest));
    }
    let nearest = |c: [u8; 3], of: &dyn Fn(usize) -> bool| {
        (last_graphic + 1..palette.len()).filter(|&r| of(r)).min_by_key(|&r| flat::cdiff(palette[r], c)).unwrap_or(0) as u8
    };
    for i in pick(Class::Text) {
        labels[i] = nearest(clean[i], &|_| true);
    }
    for l in &s.lines {
        let own = [Some(l.color), l.outline].map(|c| c.map(|c| nearest(c, &|_| true) as usize));
        for &i in &l.ink {
            labels[i] = nearest(clean[i], &|r| own.contains(&Some(r)));
        }
    }
    let color = |l: u8, i: usize| match (l as usize).checked_sub(1).and_then(|k| paints.get(k)) {
        Some(p) => p.at(clean, i, w),
        None => palette[l as usize],
    };
    crate::layers::cleanup_by(&mut labels, clean, &color, w, h, 4.0, 0.6);
    for (l, _) in labels.iter_mut().zip(class).filter(|(_, c)| **c == Class::Photo) {
        *l = 0;
    }
    let prm = crate::fit::Params { tol: 1.0, corner_deg: 50.0 };
    let (mut groups, mut cost) = ([String::new(), String::new()], [Cost::default(), Cost::default()]);
    let mut colors = Vec::new();
    let mut under = vec![None; w * h];
    for (rank, &color) in palette.iter().enumerate().skip(1) {
        let g = (rank > last_graphic) as usize;
        let tint = if let Some(Paint::Veil(t)) = paints.get(rank - 1) { Some(*t) } else { None };
        let mask = if tint.is_some() {
            // ほかの透ける面の下には広げない
            let apart: Vec<u8> = labels.iter().map(|&l| if l as usize <= veils && l as usize != rank { 0 } else { l }).collect();
            crate::layers::layer_mask(&apart, rank as u8, w, h, true)
        } else {
            crate::layers::layer_mask(&labels, rank as u8, w, h, true)
        };
        let shapes = crate::fill_shapes(&mask, w, h, 4.0, &prm, &mut Default::default());
        if shapes.is_empty() {
            continue;
        }
        let layer = [crate::Layer { color, shapes, strokes: Vec::new(), groups: Vec::new() }];
        let st = crate::count(&layer);
        let path = crate::svg_of(&[crate::layer_paths(&layer[0], 1, 1.0)], w, h);
        // <svg …> と </svg> の間
        let mut path = path[path.find('>').unwrap() + 1..path.len() - "</svg>".len()].to_string();
        let mut stops = Vec::new();
        if let Some(Paint::Ramp(r, _)) = paints.get(rank - 1) {
            stops = r.colors();
            let id = format!("ramp{rank}");
            path = r.svg(&id) + &path.replacen(&format!(r#"fill="{}""#, crate::svgout::hex(color)), &format!(r#"fill="url(#{id})""#), 1);
        }
        if let Some(t) = tint {
            path = path.replacen(" fill=", &format!(r#" fill-opacity="{}" fill="#, t.opacity), 1);
            // 下の絵。上に載った文字などの下は、一番近い所の色で埋める
            let mut near: std::collections::VecDeque<usize> = (0..w * h).filter(|&i| labels[i] == rank as u8).collect();
            near.iter().for_each(|&i| under[i] = Some(t.below(clean[i])));
            while let Some(i) = near.pop_front() {
                for j in flat::neighbors(i, w, h).filter(|&j| mask[j]) {
                    if under[j].is_none() {
                        under[j] = under[i];
                        near.push_back(j);
                    }
                }
            }
        }
        cost[g].colors += 1;
        cost[g].segments += st.ellipses + st.lines + st.cubics + st.quads;
        cost[g].bytes += path.len();
        groups[g] += &path;
        if g == 0 {
            let area = labels.iter().filter(|&&l| l == rank as u8).count();
            colors.push(Used { color, area, stops, opacity: tint.map(|t| t.opacity) });
        }
    }
    colors.sort_by_key(|c| std::cmp::Reverse(c.area));
    let [a, b] = groups;
    let svg = format!(r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"><g id="graphic">{a}</g><g id="text">{b}</g></svg>"#);
    // 透ける面は、下の絵に重ねて比べる。
    // 写真の縁の画素は、透明な所と混ざるので比べない。掃除で写真のラベルに吸収された図形の画素は、描けなかった分として数える
    let photo: Vec<bool> = class.iter().map(|&c| c == Class::Photo).collect();
    let far = crate::eval::distance_to(&photo, w, h);
    let inner: Vec<usize> = (0..w * h).filter(|&i| far.as_ref().is_none_or(|d| d[i] > 1.5)).collect();
    let below: Vec<[u8; 3]> = under.iter().map(|c| c.unwrap_or([255; 3])).collect();
    let de = (!inner.is_empty()).then(|| {
        let de = crate::eval::de_map(px, &crate::render_over(&svg, &below, w as u32, h as u32));
        inner.iter().map(|&i| de[i]).sum::<f64>() / inner.len() as f64
    });
    let [graphic, text] = cost;
    Vectorized { colors, graphic, text, de, svg, under }
}

impl Report {
    fn pct(&self, n: usize) -> f64 {
        100.0 * n as f64 / (self.w * self.h) as f64
    }

    const COLUMNS: &str = "画像\t写真%\t図形%\t文字%\t無地%\t無地の色\t写真の領域\t文字の行\tうち写真の上\t文字の大きさ px\t最小コントラスト比\t図形の色数\t図形の区間\t図形 B\t文字 B\tΔE";

    fn row(&self, name: &str) -> String {
        let [p, g, t] = self.area.map(|n| self.pct(n));
        let plain = self.pct(self.plain.iter().map(|p| p.1[0]).sum());
        let color = self.plain.first().map_or("-".into(), |p| crate::svgout::hex(p.0));
        let sizes = || self.lines.iter().map(Line::size);
        let size = sizes().min().zip(sizes().max()).map_or("-".into(), |(a, b)| format!("{a}-{b}"));
        let ratio = self.lines.iter().map(|l| contrast(l.color, l.ground)).reduce(f64::min).map_or("-".into(), |v| format!("{v:.1}"));
        let de = self.de.map_or("-".into(), |v| format!("{v:.2}"));
        let over = self.lines.iter().filter(|l| !l.on_flat).count();
        format!(
            "{name}\t{p:.1}\t{g:.1}\t{t:.1}\t{plain:.1}\t{color}\t{}\t{}\t{over}\t{size}\t{ratio}\t{}\t{}\t{}\t{}\t{de}",
            self.photos.len(),
            self.lines.len(),
            self.graphic.colors,
            self.graphic.segments,
            self.graphic.bytes,
            self.text.bytes,
        )
    }

    fn json(&self) -> String {
        let hex = crate::svgout::hex;
        let list = |v: Vec<String>| if v.is_empty() { "[]".into() } else { format!("[\n    {}\n  ]", v.join(",\n    ")) };
        let [p, g, t] = self.area.map(|n| self.pct(n));
        let plain = self.plain.iter().map(|(c, [n, photo])| {
            let guess = if 2 * photo > *n { "photo" } else { "graphic" };
            format!(r#"{{"color": "{}", "area_pct": {:.2}, "guess": "{guess}"}}"#, hex(*c), self.pct(*n))
        });
        let plain_pct = self.pct(self.plain.iter().map(|p| p.1[0]).sum());
        let photos = self.photos.iter().map(|r| {
            let b = r.bbox;
            let rect = r.area as f64 / ((b[2] - b[0] + 1) * (b[3] - b[1] + 1)) as f64;
            format!(r#"{{"bbox": {b:?}, "area_pct": {:.2}, "rectangularity": {rect:.3}, "detail": {:.3}}}"#, self.pct(r.area), r.detail)
        });
        let lines = self.lines.iter().map(|l| {
            format!(
                r#"{{"bbox": {:?}, "vertical": {}, "on": "{}", "size_px": {}, "size_pct": {:.2}, "stroke_px": {:.1}, "color": "{}", "outline": {}, "ground": "{}", "contrast": {:.2}, "ink_pct": {:.3}}}"#,
                l.bbox,
                l.vertical,
                if l.on_flat { "graphic" } else { "photo" },
                l.size(),
                100.0 * l.size() as f64 / self.w.min(self.h) as f64,
                l.stroke,
                hex(l.color),
                l.outline.map_or("null".into(), |c| format!("\"{}\"", hex(c))),
                hex(l.ground),
                contrast(l.color, l.ground),
                self.pct(l.ink.len()),
            )
        });
        let colors = self.colors.iter().map(|c| {
            let stops: Vec<String> = c.stops.iter().map(|c| format!("\"{}\"", hex(*c))).collect();
            let gradient = if stops.is_empty() { String::new() } else { format!(r#", "gradient": [{}]"#, stops.join(", ")) };
            let opacity = c.opacity.map_or(String::new(), |a| format!(r#", "opacity": {a}"#));
            format!(r#"{{"color": "{}", "area_pct": {:.2}{gradient}{opacity}}}"#, hex(c.color), self.pct(c.area))
        });
        let cost = |c: &Cost| format!(r#"{{"colors": {}, "segments": {}, "bytes": {}}}"#, c.colors, c.segments, c.bytes);
        format!(
            "{{\n  \"width\": {}, \"height\": {},\n  \"area_pct\": {{\"photo\": {p:.2}, \"graphic\": {g:.2}, \"text\": {t:.2}, \"plain\": {plain_pct:.2}}},\n  \"plain\": {},\n  \"photos\": {},\n  \"lines\": {},\n  \"graphic_colors\": {},\n  \"vector\": {{\"graphic\": {}, \"text\": {}, \"delta_e\": {}}}\n}}\n",
            self.w,
            self.h,
            list(plain.collect()),
            list(photos.collect()),
            list(lines.collect()),
            list(colors.collect()),
            cost(&self.graphic),
            cost(&self.text),
            self.de.map_or("null".into(), |v| format!("{v:.3}")),
        )
    }
}

/// 一部の画素だけを残し、ほかを透明にした PNG
fn write_part(path: &Path, px: &[[u8; 3]], keep: impl Fn(usize) -> bool, w: usize, h: usize) {
    let buf: Vec<u8> = px.iter().enumerate().flat_map(|(i, p)| if keep(i) { [p[0], p[1], p[2], 255] } else { [0; 4] }).collect();
    image::save_buffer(path, &buf, w as u32, h as u32, image::ColorType::Rgba8).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

pub fn run(images: &[PathBuf], out_dir: Option<&Path>, k: usize, model: Option<&super::model::Model>, threads: usize) {
    let names = super::out_names(images);
    let rows = crate::par_map(images.len(), threads, |i| {
        let (px, w, h) = crate::read_image(&images[i]);
        let (s, clean) = super::split(&images[i], &px, w, h, model);
        let r = measure(&px, clean.as_deref().unwrap_or(&px), w, h, &s, k);
        if let Some(d) = out_dir {
            let d = d.join(&names[i]);
            std::fs::create_dir_all(&d).unwrap_or_else(|e| panic!("{}: {e}", d.display()));
            for (name, c) in [("photo", Class::Photo), ("graphic", Class::Graphic), ("text", Class::Text)] {
                write_part(&d.join(format!("{name}.png")), &px, |i| s.class[i] == c && s.plain[i].is_none(), w, h);
            }
            write_part(&d.join("plain.png"), &px, |i| s.plain[i].is_some(), w, h);
            let under: Vec<[u8; 3]> = r.under.iter().map(|c| c.unwrap_or_default()).collect();
            write_part(&d.join("under.png"), &under, |i| r.under[i].is_some(), w, h);
            super::write_png(&d.join("classes.png"), &super::overlay(&px, &s), w, h);
            for (name, body) in [("flat.svg", &r.svg), ("report.json", &r.json())] {
                std::fs::write(d.join(name), body).unwrap_or_else(|e| panic!("{}: {e}", d.join(name).display()));
            }
        }
        r.row(&images[i].file_name().unwrap().to_string_lossy())
    });
    println!("{}", Report::COLUMNS);
    for r in rows {
        println!("{r}");
    }
}
