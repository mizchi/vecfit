//! 写真と図形・文字が混ざった画像 (mixed raster content) を分けて、種類ごとに量る実験。
mod flat;
mod jpeg;
mod measure;
mod model;
mod palette;
mod ramp;
mod segment;
#[cfg(test)]
mod tests;
mod text;
mod truth;
mod veil;
mod vit;
use segment::Class;
use std::path::{Path, PathBuf};

#[derive(clap::Subcommand)]
pub enum Cmd {
    /// 写真・図形・文字と、どちらとも決められない無地に分けて量り、画像ごとに 1 行の TSV を出す
    Measure {
        #[arg(required = true)]
        images: Vec<PathBuf>,
        /// 分けた画像 (photo.png, graphic.png, text.png, plain.png)、透ける面の下の絵 (under.png)、色分け (classes.png)、
        /// 写真以外のベクタ化 (flat.svg)、領域ごと・行ごとの値 (report.json) を、画像ごとのディレクトリに書く
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// ベクタ化するときの、図形の色数の上限 (勾配と透ける面は数えない)
        #[arg(short, long, default_value_t = 16, value_parser = clap::value_parser!(u8).range(1..=64))]
        k: u8,
        /// 学習済みの画像認識モデル (DINOv2-small の model.safetensors)。写真とみた所のうち、描いた絵を図形に直す
        #[arg(long)]
        model: Option<PathBuf>,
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
        /// 学習済みの画像認識モデル (DINOv2-small の model.safetensors)。写真とみた所のうち、描いた絵を図形に直す
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value_t = 4, value_parser = crate::positive)]
        threads: usize,
    },
}

/// 種類の色分け: 写真は薄い赤、図形は薄い緑、文字は青、無地は薄い黄を元の画像に重ねる
fn overlay(px: &[[u8; 3]], s: &segment::Segmented) -> Vec<[u8; 3]> {
    px.iter()
        .zip(s.class.iter().zip(&s.plain))
        .map(|(p, (c, plain))| {
            let (t, a) = match c {
                _ if plain.is_some() => ([255, 210, 0], 55),
                Class::Photo => ([255, 60, 60], 55),
                Class::Graphic => ([60, 220, 90], 55),
                Class::Text => ([30, 60, 255], 90),
            };
            std::array::from_fn(|k| ((p[k] as u32 * (100 - a) + t[k] as u32 * a) / 100) as u8)
        })
        .collect()
}

/// 書き出す先の名前 (画像と同じ順)。拡張子だけが違う画像 (a.png と a.jpg) が重ならないように、拡張子も残す。
/// それでも重なるもの (x/a.png と y/a.png など) には、2 つ目から番号を付ける
fn out_names(images: &[std::path::PathBuf]) -> Vec<String> {
    let base: Vec<String> = images.iter().map(|f| f.file_name().unwrap().to_string_lossy().replace('.', "_")).collect();
    let mut used: std::collections::HashSet<String> = Default::default();
    let mut names = base.clone();
    for (i, b) in base.iter().enumerate() {
        // 番号を付けた名前が、ほかの画像のもとの名前と重なるのも避ける
        let mut n = 2;
        while used.contains(&names[i]) || names[i] != *b && base.contains(&names[i]) {
            names[i] = format!("{b}-{n}");
            n += 1;
        }
        used.insert(names[i].clone());
    }
    names
}

fn write_png(path: &Path, px: &[[u8; 3]], w: usize, h: usize) {
    let buf: Vec<u8> = px.iter().flatten().copied().collect();
    image::save_buffer(path, &buf, w as u32, h as u32, image::ColorType::Rgb8).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

fn load(path: Option<PathBuf>) -> Option<model::Model> {
    path.map(|p| model::Model::load(&p))
}

/// 画像 px を分ける。path はその画像のファイルで、JPEG なら荒れを戻してから分け、戻した絵も返す。モデルがあれば、写真とみた所を直す
fn split(path: &Path, px: &[[u8; 3]], w: usize, h: usize, model: Option<&model::Model>) -> (segment::Segmented, Option<Vec<[u8; 3]>>) {
    let clean = std::fs::read(path).ok().and_then(|f| jpeg::tables(&f)).map(|t| jpeg::restore(px, w, h, &t));
    let view = model.map(|m| m.view(px, w, h));
    let mut s = segment::segment_restored(clean.as_deref().unwrap_or(px), clean.is_some().then_some(px), w, h, view.as_ref());
    if let Some(v) = &view {
        v.fix(&mut s);
    }
    (s, clean)
}

pub fn run(cmd: Cmd) {
    match cmd {
        Cmd::Measure { images, out_dir, k, model, threads } => {
            measure::run(&images, out_dir.as_deref(), k as usize, load(model).as_ref(), threads)
        }
        Cmd::Eval { images, out_dir, model, threads } => {
            // 測った後で採点できないと分かると、ほかの画像の結果まで失う
            let missing = truth::missing(&images);
            if !missing.is_empty() {
                missing.iter().for_each(|f| eprintln!("{}: 採点に要るファイルが無い", f.display()));
                std::process::exit(2);
            }
            let model = load(model);
            if let Some(d) = &out_dir {
                std::fs::create_dir_all(d).unwrap();
            }
            let names = out_names(&images);
            let r = crate::par_map(images.len(), threads, |i| {
                let f = &images[i];
                let (px, w, h) = crate::read_image(f);
                let t = std::time::Instant::now();
                let (s, _) = split(f, &px, w, h, model.as_ref());
                let sec = t.elapsed().as_secs_f64();
                if let Some(d) = &out_dir {
                    write_png(&d.join(format!("{}.png", names[i])), &overlay(&px, &s), w, h);
                }
                (truth::score(&s, w, h, f), sec)
            });
            println!("画像\t写真 IoU\t図形 IoU\t文字 IoU\t正解率\t無地%\t無地を除く正解率\t行の適合率\t行の再現率\t秒");
            let row = |name: &str, s: &truth::Score, sec: f64| {
                let (p, r) = s.line_pr();
                let (plain, rest) = (100.0 * s.plain[0] / s.total, s.accuracy_outside_plain());
                println!(
                    "{name}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{plain:.1}\t{rest:.3}\t{p:.2}\t{r:.2}\t{sec:.2}",
                    s.iou(0),
                    s.iou(1),
                    s.iou(2),
                    s.accuracy()
                );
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
