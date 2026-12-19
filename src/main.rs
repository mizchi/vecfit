mod fit;
mod layers;
mod quantize;
mod refine;
mod svgout;
mod trace;

use clap::{Parser, Subcommand};
use fit::{Params, Shape, Stats, p};
use std::io::Write;
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "ラスタ画像を小さな SVG に当てはめる古典的パイプラインの試作")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// 画像を SVG に変換する
    Vectorize {
        input: PathBuf,
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// 色数
        #[arg(short, long, default_value_t = 8)]
        k: usize,
        /// フィットの許容誤差 (px)
        #[arg(short, long, default_value_t = 1.0)]
        tol: f64,
        /// コーナー判定の角度 (度)
        #[arg(long, default_value_t = 50.0)]
        corner: f64,
        /// 座標の小数桁数
        #[arg(long, default_value_t = 1)]
        prec: u32,
        /// これより小さい領域 (px^2) は捨てる
        #[arg(long, default_value_t = 4.0)]
        min_area: f64,
        /// 線分・制御点を重ねたデバッグ SVG も出す
        #[arg(long)]
        debug: bool,
        /// 面積/周長 がこれ未満の細い領域を隣の色に吸収 (0 で無効)
        #[arg(long, default_value_t = 0.6)]
        thin: f64,
        /// 上の色との境界で 1px 膨張させない
        #[arg(long)]
        no_dilate: bool,
        /// 微分可能レンダリングによる仕上げの反復回数 (0 で無効)
        #[arg(long, default_value_t = 0)]
        refine: usize,
        /// Adam の学習率 (px)
        #[arg(long, default_value_t = 0.1)]
        lr: f64,
        /// 簡約の重み: 目的関数 = SSE + λ·bytes (0 で簡約しない)
        #[arg(long, default_value_t = 0.0)]
        lambda: f64,
        /// 簡約候補ごとの局所最適化の反復回数
        #[arg(long, default_value_t = 30)]
        local_iters: usize,
        /// tol を振ってレート歪み表を出す (SVG は最後の値で出力)
        #[arg(long, value_delimiter = ',')]
        sweep: Vec<f64>,
    },
    /// SVG を PNG に描画する (テスト画像の生成用)
    Render { svg: PathBuf, png: PathBuf },
}

struct Layer {
    color: [u8; 3],
    shapes: Vec<Shape>,
}

/// 面積の大きい色から順に塗り重ねる。マスクの作り方は layers::layer_mask を参照。
fn build_layers(q: &quantize::Quantized, w: usize, h: usize, prm: &Params, min_area: f64, dilate: bool, st: &mut Stats) -> Vec<Layer> {
    let mut layers = Vec::new();
    for (rank, &color) in q.palette.iter().enumerate() {
        let mask = layers::layer_mask(&q.labels, rank as u8, w, h, dilate);
        let mut shapes = Vec::new();
        for lp in trace::trace_loops(&mask, w, h) {
            if lp.area.abs() < min_area {
                continue;
            }
            // 辺の中点列 = 階段状の境界の良い推定
            let n = lp.verts.len();
            let pts: Vec<fit::P> = (0..n)
                .map(|i| {
                    let (a, b) = (lp.verts[i], lp.verts[(i + 1) % n]);
                    p((a.0 + b.0) as f64 / 2.0, (a.1 + b.1) as f64 / 2.0)
                })
                .collect();
            shapes.push(fit::fit_loop(&pts, lp.area, prm, st));
        }
        if !shapes.is_empty() {
            layers.push(Layer { color, shapes });
        }
    }
    layers
}

fn to_svg(layers: &[Layer], w: usize, h: usize, prec: u32, tol: f64) -> String {
    let mut s = format!(r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">"#);
    for l in layers {
        let mut pw = svgout::PathWriter::new(prec, tol);
        for sh in &l.shapes {
            pw.shape(sh);
        }
        s += &format!(r#"<path fill="{}" d="{}"/>"#, svgout::hex(l.color), pw.d);
    }
    s + "</svg>"
}

fn to_debug_svg(layers: &[Layer], w: usize, h: usize, base: &str) -> String {
    let mut s = base.trim_end_matches("</svg>").to_string();
    s += r##"<g fill="none" stroke="#f0f" stroke-width=".3">"##;
    let mut dots = String::new();
    for l in layers {
        let mut pw = svgout::PathWriter::new(2, 0.0);
        for sh in &l.shapes {
            pw.shape(sh);
            let mut dot = |q: fit::P, c: &str| {
                dots += &format!(r##"<circle cx="{:.2}" cy="{:.2}" r=".6" fill="{c}"/>"##, q.x, q.y)
            };
            match sh {
                Shape::Ellipse { c, .. } => dot(*c, "#0a0"),
                Shape::Path { start, segs } => {
                    dot(*start, "#f00");
                    for sg in segs {
                        match sg {
                            fit::Seg::Line(e) => dot(*e, "#f00"),
                            fit::Seg::Cubic(_, _, e) => dot(*e, "#00f"),
                            fit::Seg::Quad(_, e) => dot(*e, "#0aa"),
                        }
                    }
                }
            }
        }
        s += &format!(r#"<path d="{}"/>"#, pw.d);
    }
    let _ = (w, h);
    s + "</g>" + &dots + "</svg>"
}

fn count(layers: &[Layer]) -> Stats {
    let mut st = Stats::default();
    for s in layers.iter().flat_map(|l| &l.shapes) {
        match s {
            Shape::Ellipse { .. } => st.ellipses += 1,
            Shape::Path { segs, .. } => {
                for sg in segs {
                    match sg {
                        fit::Seg::Line(_) => st.lines += 1,
                        fit::Seg::Cubic(..) => st.cubics += 1,
                        fit::Seg::Quad(..) => st.quads += 1,
                    }
                }
            }
        }
    }
    st
}

fn render(svg: &str, w: u32, h: u32) -> Vec<[u8; 3]> {
    let tree = resvg::usvg::Tree::from_str(svg, &resvg::usvg::Options::default(), &resvg::usvg::Resolvers::default()).expect("svg parse");
    let mut pm = resvg::tiny_skia::Pixmap::new(w, h).unwrap();
    pm.fill(resvg::tiny_skia::Color::WHITE);
    let sz = tree.size();
    let tf = resvg::tiny_skia::Transform::from_scale(w as f32 / sz.width(), h as f32 / sz.height());
    resvg::render(&tree, tf, &mut pm.as_mut());
    pm.data().chunks(4).map(|c| [c[0], c[1], c[2]]).collect()
}

fn psnr(a: &[[u8; 3]], b: &[[u8; 3]]) -> f64 {
    let mse: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (0..3).map(|c| (x[c] as f64 - y[c] as f64).powi(2)).sum::<f64>())
        .sum::<f64>()
        / (a.len() * 3) as f64;
    if mse == 0.0 { f64::INFINITY } else { 10.0 * (255.0 * 255.0 / mse).log10() }
}

fn gzip_len(s: &str) -> usize {
    let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    e.write_all(s.as_bytes()).unwrap();
    e.finish().unwrap().len()
}

fn main() {
    match Cli::parse().cmd {
        Cmd::Render { svg, png } => {
            let s = std::fs::read_to_string(&svg).unwrap();
            let tree = resvg::usvg::Tree::from_str(&s, &resvg::usvg::Options::default(), &resvg::usvg::Resolvers::default()).unwrap();
            let (w, h) = (tree.size().width().ceil() as u32, tree.size().height().ceil() as u32);
            let px = render(&s, w, h);
            let img = image::RgbImage::from_raw(w, h, px.concat()).unwrap();
            img.save(&png).unwrap();
            println!("{} -> {} ({w}x{h}, svg {} B)", svg.display(), png.display(), s.len());
        }
        Cmd::Vectorize { input, output, k, tol, corner, prec, min_area, thin, no_dilate, refine, lr, lambda, local_iters, debug, sweep } => {
            let img = image::open(&input).expect("open image").to_rgba8();
            let (w, h) = (img.width() as usize, img.height() as usize);
            // 透過は白背景に合成
            let orig: Vec<[u8; 3]> = img
                .pixels()
                .map(|px| {
                    let a = px[3] as u32;
                    [0, 1, 2].map(|c| ((px[c] as u32 * a + 255 * (255 - a)) / 255) as u8)
                })
                .collect();
            let mut q = quantize::kmeans(&orig, k, 30, 1);
            layers::background_first(&mut q, w, h);
            let nbad = layers::cleanup(&mut q.labels, &orig, &q.palette, w, h, min_area, thin);
            let quant: Vec<[u8; 3]> = q.labels.iter().map(|&l| q.palette[l as usize]).collect();
            println!(
                "{}: {w}x{h}, 色数 {}, 吸収した画素 {nbad} (量子化だけの PSNR {:.2} dB)",
                input.display(),
                q.palette.len(),
                psnr(&orig, &quant)
            );

            let tols = if sweep.is_empty() { vec![tol] } else { sweep };
            println!(
                "{:>5} {:>8} {:>8} {:>9} {:>9}  {:>4} {:>4} {:>4} {:>4}",
                "tol", "bytes", "gzip", "PSNR/orig", "PSNR/quant", "line", "cub", "quad", "ell"
            );
            let mut last = None;
            for &t in &tols {
                let prm = Params { tol: t, corner_deg: corner };
                let mut st = Stats::default();
                let mut layers = build_layers(&q, w, h, &prm, min_area, !no_dilate, &mut st);
                let row = |label: &str, layers: &[Layer]| {
                    let svg = to_svg(layers, w, h, prec, t);
                    let out = render(&svg, w as u32, h as u32);
                    let st = count(layers);
                    println!(
                        "{:>5.2} {:>8} {:>8} {:>9.2} {:>10.2}  {:>4} {:>4} {:>4} {:>4}  {label}",
                        t,
                        svg.len(),
                        gzip_len(&svg),
                        psnr(&orig, &out),
                        psnr(&quant, &out),
                        st.lines,
                        st.cubics,
                        st.quads,
                        st.ellipses
                    );
                    svg
                };
                let mut svg = row("fit", &layers);
                if refine > 0 {
                    let target: Vec<[f32; 3]> = orig.iter().map(|c| c.map(|v| v as f32 / 255.0)).collect();
                    let ctx = refine::Ctx { w, h, target: &target, prec, tol: t };
                    let mut m = refine::Model::from_layers(&layers);
                    let t0 = std::time::Instant::now();
                    refine::optimize(&ctx, &mut m, refine, lr, true, true, None);
                    refine::snap_axis(&mut m);
                    layers = m.to_layers();
                    svg = row(&format!("refine ({:.1}s)", t0.elapsed().as_secs_f64()), &layers);
                    if lambda > 0.0 {
                        let t0 = std::time::Instant::now();
                        let rs = refine::reduce(&ctx, &mut m, lambda, local_iters, 4.0, lr);
                        refine::snap_axis(&mut m);
                        layers = m.to_layers();
                        svg = row(
                            &format!("reduce λ={lambda} (試行 {} / 統合 {} / 曲線化 {} / 丸め {} / 削除 {}, {:.1}s)", rs.tried, rs.merged, rs.curved, rs.rounded, rs.removed, t0.elapsed().as_secs_f64()),
                            &layers,
                        );
                    }
                }
                last = Some((layers, svg));
            }
            let (layers, svg) = last.unwrap();
            let out_path = output.unwrap_or_else(|| input.with_extension("vec.svg"));
            std::fs::write(&out_path, &svg).unwrap();
            println!("-> {}", out_path.display());
            if debug {
                let dp = out_path.with_extension("debug.svg");
                std::fs::write(&dp, to_debug_svg(&layers, w, h, &svg)).unwrap();
                println!("-> {}", dp.display());
            }
        }
    }
}
