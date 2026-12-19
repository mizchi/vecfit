//! 学習データ用の合成画像。ランダムな図形を並べた SVG を作り、resvg で描画して入力にする。
//! 矩形・角丸矩形・円・回転楕円・多角形 (星を含む)・太いストローク・なめらかな塊を混ぜる。

use crate::quantize::Rng;
use std::fmt::Write;

impl Rng {
    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.f64()
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const PALETTE: [&str; 14] = [
    "#e53e3e", "#dd6b20", "#d69e2e", "#38a169", "#319795", "#3182ce", "#5a67d8", "#805ad5", "#d53f8c", "#1a202c", "#4a5568", "#a0aec0",
    "#f6e05e", "#9ae6b4",
];
const BACKGROUNDS: [&str; 4] = ["#ffffff", "#f7fafc", "#f4efe6", "#edf2f7"];

pub fn scene(seed: u64, size: usize) -> String {
    let mut r = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03);
    let s = size as f64;
    let mut svg = format!(r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}">"#);
    let _ = write!(svg, r#"<rect width="{size}" height="{size}" fill="{}"/>"#, BACKGROUNDS[r.pick(4)]);
    // 色は図形ごとに選ぶが、種類は最大 6 色に絞る (量子化の k=8 に収まるように)
    let colors: Vec<&str> = (0..6).map(|_| PALETTE[r.pick(PALETTE.len())]).collect();
    let n = 3 + r.pick(6);
    for _ in 0..n {
        let col = colors[r.pick(colors.len())];
        let (cx, cy) = (r.range(0.15, 0.85) * s, r.range(0.15, 0.85) * s);
        let sz = r.range(0.08, 0.3) * s;
        match r.pick(7) {
            0 => {
                let (w, h) = (sz * r.range(0.5, 1.5), sz * r.range(0.3, 1.2));
                let rot = if r.f64() < 0.3 { r.range(-40.0, 40.0) } else { 0.0 };
                let _ = write!(
                    svg,
                    r#"<rect x="{:.1}" y="{:.1}" width="{w:.1}" height="{h:.1}" transform="rotate({rot:.1} {cx:.1} {cy:.1})" fill="{col}"/>"#,
                    cx - w / 2.0,
                    cy - h / 2.0
                );
            }
            1 => {
                let (w, h) = (sz * r.range(0.6, 1.6), sz * r.range(0.4, 1.2));
                let rx = r.range(2.0, w.min(h) / 2.0);
                let _ = write!(
                    svg,
                    r#"<rect x="{:.1}" y="{:.1}" width="{w:.1}" height="{h:.1}" rx="{rx:.1}" fill="{col}"/>"#,
                    cx - w / 2.0,
                    cy - h / 2.0
                );
            }
            2 => {
                let _ = write!(svg, r#"<circle cx="{cx:.1}" cy="{cy:.1}" r="{:.1}" fill="{col}"/>"#, sz / 2.0);
            }
            3 => {
                let _ = write!(
                    svg,
                    r#"<ellipse cx="{cx:.1}" cy="{cy:.1}" rx="{:.1}" ry="{:.1}" transform="rotate({:.1} {cx:.1} {cy:.1})" fill="{col}"/>"#,
                    sz / 2.0,
                    sz / 2.0 * r.range(0.3, 0.9),
                    r.range(-90.0, 90.0)
                );
            }
            4 => {
                // 凸多角形か星
                let k = 3 + r.pick(5);
                let star = r.f64() < 0.5;
                let m = if star { 2 * k } else { k };
                let a0 = r.range(0.0, 6.3);
                let pts: Vec<String> = (0..m)
                    .map(|i| {
                        let rad = if star && i % 2 == 1 { sz / 2.0 * r.range(0.35, 0.55) } else { sz / 2.0 };
                        let a = a0 + i as f64 * std::f64::consts::TAU / m as f64;
                        format!("{:.1},{:.1}", cx + rad * a.cos(), cy + rad * a.sin())
                    })
                    .collect();
                let _ = write!(svg, r#"<polygon points="{}" fill="{col}"/>"#, pts.join(" "));
            }
            5 => {
                // 太いストローク (緩い曲線)
                let p = |r: &mut Rng| (r.range(0.1, 0.9) * s, r.range(0.1, 0.9) * s);
                let (a, b, c, d) = (p(&mut r), p(&mut r), p(&mut r), p(&mut r));
                let _ = write!(
                    svg,
                    r#"<path d="M{:.1} {:.1}C{:.1} {:.1} {:.1} {:.1} {:.1} {:.1}" fill="none" stroke="{col}" stroke-width="{:.1}" stroke-linecap="round"/>"#,
                    a.0,
                    a.1,
                    b.0,
                    b.1,
                    c.0,
                    c.1,
                    d.0,
                    d.1,
                    r.range(3.0, 10.0)
                );
            }
            _ => {
                // なめらかな塊: 半径をゆらした点列を 3 次ベジェで閉じる
                let m = 4 + r.pick(3);
                let pts: Vec<(f64, f64)> = (0..m)
                    .map(|i| {
                        let a = i as f64 * std::f64::consts::TAU / m as f64;
                        let rad = sz / 2.0 * r.range(0.6, 1.0);
                        (cx + rad * a.cos(), cy + rad * a.sin())
                    })
                    .collect();
                let mut d = format!("M{:.1} {:.1}", pts[0].0, pts[0].1);
                for i in 0..m {
                    // Catmull-Rom → ベジェ
                    let p0 = pts[(i + m - 1) % m];
                    let p1 = pts[i];
                    let p2 = pts[(i + 1) % m];
                    let p3 = pts[(i + 2) % m];
                    let c1 = (p1.0 + (p2.0 - p0.0) / 6.0, p1.1 + (p2.1 - p0.1) / 6.0);
                    let c2 = (p2.0 - (p3.0 - p1.0) / 6.0, p2.1 - (p3.1 - p1.1) / 6.0);
                    let _ = write!(d, "C{:.1} {:.1} {:.1} {:.1} {:.1} {:.1}", c1.0, c1.1, c2.0, c2.1, p2.0, p2.1);
                }
                let _ = write!(svg, r#"<path d="{d}Z" fill="{col}"/>"#);
            }
        }
    }
    svg + "</svg>"
}

#[cfg(test)]
mod tests {
    #[test]
    fn same_seed_same_scene() {
        assert_eq!(super::scene(42, 160), super::scene(42, 160));
        assert_ne!(super::scene(42, 160), super::scene(43, 160));
    }
}
