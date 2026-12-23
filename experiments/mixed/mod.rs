//! 写真と図形・文字が混ざった画像 (mixed raster content) を分けて、種類ごとに量る実験。
mod flat;
mod measure;
mod segment;
#[cfg(test)]
mod tests;
mod text;
mod truth;
use segment::Class;
use std::path::PathBuf;

#[derive(clap::Subcommand)]
pub enum Cmd {
    /// 写真・図形・文字に分けて量り、画像ごとに 1 行の TSV を出す
    Measure {
        #[arg(required = true)]
        images: Vec<PathBuf>,
        /// 分けた画像 (photo.png, graphic.png, text.png)、色分け (classes.png)、写真以外のベクタ化 (flat.svg)、
        /// 領域ごと・行ごとの値 (report.json) を、画像ごとのディレクトリに書く
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// ベクタ化するときの、図形の色数
        #[arg(short, long, default_value_t = 8, value_parser = clap::value_parser!(u8).range(1..=64))]
        k: u8,
        #[arg(long, default_value_t = 4, value_parser = crate::positive)]
        threads: usize,
    },
    /// 正解つきの画像で採点する
    Eval {
        #[arg(required = true)]
        images: Vec<PathBuf>,
        /// 分けた結果を色分けした PNG を書くディレクトリ
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 4, value_parser = crate::positive)]
        threads: usize,
    },
}

/// 種類の色分け: 写真は薄い赤、図形は薄い緑、文字は青を元の画像に重ねる
fn overlay(px: &[[u8; 3]], s: &segment::Segmented) -> Vec<[u8; 3]> {
    let tint = |c: Class| match c {
        Class::Photo => [255, 60, 60],
        Class::Graphic => [60, 220, 90],
        Class::Text => [30, 60, 255],
    };
    px.iter()
        .zip(&s.class)
        .map(|(p, &c)| {
            let (t, a) = (tint(c), if c == Class::Text { 90 } else { 55 });
            std::array::from_fn(|k| ((p[k] as u32 * (100 - a) + t[k] as u32 * a) / 100) as u8)
        })
        .collect()
}

/// 書き出す先の名前: 拡張子だけが違う画像 (a.png と a.jpg) が重ならないように、拡張子も残す
fn out_name(f: &std::path::Path) -> String {
    f.file_name().unwrap().to_string_lossy().replace('.', "_")
}

fn write_png(path: &std::path::Path, px: &[[u8; 3]], w: usize, h: usize) {
    let buf: Vec<u8> = px.iter().flatten().copied().collect();
    image::save_buffer(path, &buf, w as u32, h as u32, image::ColorType::Rgb8).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

pub fn run(cmd: Cmd) {
    match cmd {
        Cmd::Measure { images, out_dir, k, threads } => measure::run(&images, out_dir.as_deref(), k as usize, threads),
        Cmd::Eval { images, out_dir, threads } => {
            if let Some(d) = &out_dir {
                std::fs::create_dir_all(d).unwrap();
            }
            let r = crate::par_map(images.len(), threads, |i| {
                let f = &images[i];
                let (px, w, h) = crate::read_image(f);
                let t = std::time::Instant::now();
                let s = segment::segment(&px, w, h);
                let sec = t.elapsed().as_secs_f64();
                if let Some(d) = &out_dir {
                    write_png(&d.join(format!("{}.png", out_name(f))), &overlay(&px, &s), w, h);
                }
                (truth::score(&s, w, h, f), sec)
            });
            println!("画像\t写真 IoU\t図形 IoU\t文字 IoU\t正解率\t行の適合率\t行の再現率\t秒");
            let row = |name: &str, s: &truth::Score, sec: f64| {
                let (p, r) = s.line_pr();
                println!("{name}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{p:.2}\t{r:.2}\t{sec:.2}", s.iou(0), s.iou(1), s.iou(2), s.accuracy());
            };
            let mut all = truth::Score::default();
            let mut sec = 0.0;
            for (f, (s, t)) in images.iter().zip(&r) {
                row(&f.file_name().unwrap().to_string_lossy(), s, *t);
                all.add(s);
                sec += t;
            }
            row("全体", &all, sec / images.len() as f64);
            let e = all.share_err.map(|v| v / all.images * 100.0);
            println!("面積の割合の誤差 (平均, ポイント): 写真 {:.2} 図形 {:.2} 文字 {:.2}", e[0], e[1], e[2]);
        }
    }
}
