//! 正解つきの画像 (scenes.mjs) での採点。
//!
//! 正解の PNG は 写真 = 赤・図形 = 緑・文字 = 青で塗ってあり、混ざった色 (縁) は一番強い成分の種類とする。
//! 文字は細いので、画素の IoU に加えて、行の枠の単位でも測る。

use super::segment::{Class, Segmented};
use std::path::{Path, PathBuf};

#[derive(Default, Clone, Debug)]
pub struct Score {
    /// 種類ごとの (共通, 正解, 出力) の画素数。順は写真・図形・文字
    pub px: [[f64; 3]; 3],
    pub total: f64,
    /// 無地の画素数と、そのうち種類が正解と同じもの
    pub plain: [f64; 2],
    /// 文字の行の枠: (見つけた正解の行, 正解の行, 合っていた出力の行, 出力の行)
    pub lines: [f64; 4],
    /// 種類ごとの面積の割合の誤差の和 (画像ごとの |出力 − 正解|)
    pub share_err: [f64; 3],
    pub images: f64,
}

impl Score {
    pub fn add(&mut self, o: &Score) {
        for (a, b) in self.px.iter_mut().flatten().zip(o.px.iter().flatten()) {
            *a += b;
        }
        for (a, b) in self.lines.iter_mut().zip(o.lines) {
            *a += b;
        }
        for (a, b) in self.share_err.iter_mut().zip(o.share_err) {
            *a += b;
        }
        for (a, b) in self.plain.iter_mut().zip(o.plain) {
            *a += b;
        }
        self.total += o.total;
        self.images += o.images;
    }
    pub fn iou(&self, c: usize) -> f64 {
        let [i, t, o] = self.px[c];
        if t + o == 0.0 { 1.0 } else { i / (t + o - i) }
    }
    pub fn accuracy(&self) -> f64 {
        self.px.iter().map(|p| p[0]).sum::<f64>() / self.total
    }
    /// 無地を除いた画素の正解率
    pub fn accuracy_outside_plain(&self) -> f64 {
        let [n, right] = self.plain;
        if n == self.total { 1.0 } else { (self.px.iter().map(|p| p[0]).sum::<f64>() - right) / (self.total - n) }
    }
    pub fn line_pr(&self) -> (f64, f64) {
        let f = |a: f64, b: f64| if b == 0.0 { 1.0 } else { a / b };
        (f(self.lines[2], self.lines[3]), f(self.lines[0], self.lines[1]))
    }
}

fn truth_class(c: [u8; 3]) -> Class {
    if c[0] >= c[1] && c[0] >= c[2] {
        Class::Photo
    } else if c[1] >= c[2] {
        Class::Graphic
    } else {
        Class::Text
    }
}

fn read_lines(path: &Path) -> Vec<[f64; 4]> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines()
        .skip(1)
        .map(|l| {
            let v: Vec<f64> = l.split('\t').map(|v| v.parse().expect("lines.tsv の数値")).collect();
            [v[0], v[1], v[0] + v[2], v[1] + v[3]]
        })
        .collect()
}

/// 画像 a.png や a.jpg の正解: 種類ごとに塗った a.truth.png と、文字の行の枠 a.lines.tsv
fn files(image: &Path) -> [PathBuf; 2] {
    ["truth.png", "lines.tsv"].map(|e| image.with_extension(e))
}

/// 採点に要るのに無いファイル (画像と正解)
pub fn missing(images: &[PathBuf]) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = images.iter().flat_map(|f| [f.clone()].into_iter().chain(files(f))).filter(|f| !f.is_file()).collect();
    // a.png と a.jpg の正解は同じファイル
    out.sort();
    out.dedup();
    out
}

pub fn score(s: &Segmented, w: usize, h: usize, image: &Path) -> Score {
    let [colored, lines] = files(image);
    let (truth, tw, th) = crate::read_image(&colored);
    assert_eq!((w, h), (tw, th), "{}: 正解の大きさが違う", colored.display());
    let mut r = Score { total: (w * h) as f64, images: 1.0, ..Default::default() };
    for ((&c, plain), t) in s.class.iter().zip(&s.plain).zip(&truth) {
        let (c, t) = (c as usize, truth_class(*t) as usize);
        r.px[t][1] += 1.0;
        r.px[c][2] += 1.0;
        r.px[c][0] += (c == t) as u8 as f64;
        if plain.is_some() {
            r.plain[0] += 1.0;
            r.plain[1] += (c == t) as u8 as f64;
        }
    }
    for c in 0..3 {
        r.share_err[c] = (r.px[c][2] - r.px[c][1]).abs() / r.total;
    }
    // 出力の行は、正解の枠を合わせたもので枠の半分以上が覆われていれば合っていたとする
    let clip = |b: [f64; 4]| [b[0].max(0.0), b[1].max(0.0), b[2].min(w as f64), b[3].min(h as f64)];
    let t: Vec<_> = read_lines(&lines).into_iter().map(clip).filter(|b| b[2] > b[0] && b[3] > b[1]).collect();
    let o: Vec<_> = s.lines.iter().map(|l| [l.bbox[0] as f64, l.bbox[1] as f64, l.bbox[2] as f64 + 1.0, l.bbox[3] as f64 + 1.0]).collect();
    // 枠の中の画素
    let inside = |b: &[f64; 4]| {
        let (x0, x1) = (b[0] as usize, (b[2].ceil() as usize).min(w));
        (b[1] as usize..(b[3].ceil() as usize).min(h)).flat_map(move |y| y * w + x0..y * w + x1)
    };
    let mut boxes = vec![false; w * h];
    for i in t.iter().flat_map(inside) {
        boxes[i] = true;
    }
    let half = |it: &mut dyn Iterator<Item = bool>| {
        let (n, k) = it.fold((0, 0), |(n, k), v| (n + 1, k + v as usize));
        n > 0 && 2 * k >= n
    };
    let right = o.iter().filter(|b| half(&mut inside(b).map(|i| boxes[i]))).count() as f64;
    // 正解の行は、その枠の中の正解の文字の画素が半分以上文字になっていれば見つけたとする (枠は字面より大きいため)
    let is_text = |i: &usize| truth_class(truth[*i]) == Class::Text;
    let found = t.iter().filter(|b| half(&mut inside(b).filter(is_text).map(|i| s.class[i] == Class::Text))).count() as f64;
    r.lines = [found, t.len() as f64, right, o.len() as f64];
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mixed::text::Line;

    /// 左半分が写真・右半分が図形の画像に、文字の行が 2 本。1 本は見つけ、1 本は写真とし、ほかに 1 本を誤って出したとき
    #[test]
    fn scores_pixels_and_lines() {
        let (w, h) = (40, 20);
        let dir = std::env::temp_dir().join(format!("vecfit-mixed-score-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let hit = |x: usize, y: usize| (24..36).contains(&x) && (4..8).contains(&y);
        let miss = |x: usize, y: usize| (4..16).contains(&x) && (12..16).contains(&y);
        let extra = |x: usize, y: usize| (24..36).contains(&x) && (14..18).contains(&y);
        let at = |f: &dyn Fn(usize, usize) -> [u8; 3]| (0..w * h).flat_map(|i| f(i % w, i / w)).collect::<Vec<u8>>();
        let truth = at(&|x, y| {
            if hit(x, y) || miss(x, y) {
                [0, 0, 255]
            } else if x < 20 {
                [255, 0, 0]
            } else {
                [0, 255, 0]
            }
        });
        image::save_buffer(dir.join("a.truth.png"), &truth, w as u32, h as u32, image::ColorType::Rgb8).unwrap();
        std::fs::write(dir.join("a.lines.tsv"), "x\ty\tw\th\n24\t4\t12\t4\n4\t12\t12\t4\n").unwrap();
        let class = (0..w * h)
            .map(|i| match (i % w, i / w) {
                (x, y) if hit(x, y) || extra(x, y) => Class::Text,
                (x, _) if x < 20 => Class::Photo,
                _ => Class::Graphic,
            })
            .collect();
        let line = |bbox| Line {
            bbox,
            vertical: false,
            color: [0; 3],
            ground: [255; 3],
            outline: None,
            stroke: 1.0,
            parts: 3,
            on_flat: true,
            ink: vec![],
        };
        // 左上の 10 × 10 は無地 (正解は写真で、種類も写真)
        let plain = (0..w * h).map(|i| (i % w < 10 && i / w < 10).then_some([255; 3])).collect();
        let r = score(
            &Segmented { plain, class, veils: Vec::new(), lines: vec![line([24, 4, 35, 7]), line([24, 14, 35, 17])] },
            w,
            h,
            &dir.join("a.png"),
        );
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(r.lines, [1.0, 2.0, 1.0, 2.0]);
        assert_eq!(r.line_pr(), (0.5, 0.5));
        // 写真は 400 − 48 画素が正解で、見落とした 48 画素を余分に含む
        assert_eq!(r.px, [[352.0, 352.0, 400.0], [304.0, 352.0, 304.0], [48.0, 96.0, 96.0]]);
        assert_eq!(r.iou(0), 0.88);
        assert_eq!(r.accuracy(), 704.0 / 800.0);
        assert_eq!((r.plain, r.accuracy_outside_plain()), ([100.0, 100.0], 604.0 / 700.0));
        assert_eq!(r.share_err, [0.06, 0.06, 0.0]);
    }

    /// 採点に要るファイルのうち、無いものだけを、1 つずつ挙げる
    #[test]
    fn missing_answers_are_listed_once() {
        let dir = std::env::temp_dir().join(format!("vecfit-mixed-missing-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["a.png", "a.jpg", "a.truth.png", "a.lines.tsv", "b.x.png", "b.x.jpg", "b.x.lines.tsv"] {
            std::fs::write(dir.join(f), "").unwrap();
        }
        let find = |f: &[&str]| missing(&f.iter().map(|f| dir.join(f)).collect::<Vec<_>>());
        let (whole, part) = (find(&["a.png", "a.jpg"]), find(&["c.png", "a.png", "b.x.png", "b.x.jpg"]));
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(whole.is_empty(), "{whole:?}");
        assert_eq!(part, ["b.x.truth.png", "c.lines.tsv", "c.png", "c.truth.png"].map(|f| dir.join(f)));
    }
}
