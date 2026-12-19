mod fit;
mod layers;
mod mlp;
mod quantize;
mod refine;
mod synth;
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
        /// 簡約候補の採否を予測する学習済みモデル (train で作る)
        #[arg(long)]
        model: Option<PathBuf>,
        /// 採否の決め方: render (全部描画で確認) / filter (予測で絞ってから描画で確認) / trust (予測を信じる)
        #[arg(long, default_value = "filter")]
        oracle: String,
        /// filter の余裕幅 (asinh(ΔSSE) の空間)
        #[arg(long, default_value_t = 1.0)]
        ml_margin: f64,
        /// tol を振ってレート歪み表を出す (SVG は最後の値で出力)
        #[arg(long, value_delimiter = ',')]
        sweep: Vec<f64>,
    },
    /// 合成画像で簡約を実行し、候補ごとの (特徴量, 実際の ΔSSE) を TSV に書き出す
    GenData {
        out: PathBuf,
        #[arg(long, default_value_t = 300)]
        n: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 160)]
        size: usize,
        #[arg(long, default_value_t = 100)]
        refine: usize,
        #[arg(long, default_value_t = 4)]
        threads: usize,
    },
    /// gen-data の TSV から ΔSSE を予測する MLP を学習する
    Train {
        data: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, default_value_t = 300)]
        epochs: usize,
        #[arg(long, default_value_t = 1e-3)]
        lr: f64,
        #[arg(long, value_delimiter = ',', default_value = "32,32")]
        hidden: Vec<usize>,
    },
    /// 学習に使っていない合成画像で、render / filter / trust の 3 方式を比べる
    Bench {
        model: PathBuf,
        #[arg(long, default_value_t = 24)]
        n: usize,
        #[arg(long, default_value_t = 100000)]
        seed: u64,
        #[arg(long, default_value_t = 160)]
        size: usize,
        #[arg(long, default_value_t = 0.05)]
        lambda: f64,
        #[arg(long, default_value_t = 100)]
        refine: usize,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        /// 合成画像に加えて評価する画像 (カンマ区切り)
        #[arg(long, value_delimiter = ',')]
        extra: Vec<PathBuf>,
    },
    /// 学習用の合成シーンを SVG で書き出す (確認用)
    Synth {
        out: PathBuf,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 160)]
        size: usize,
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

/// 画像 1 枚を、量子化 → 当てはめ → 微分可能レンダリングまで進める (gen-data と bench 用、既定値で)
fn prepare(orig: &[[u8; 3]], w: usize, h: usize, refine_iters: usize, target: &[[f32; 3]]) -> refine::Model {
    let mut q = quantize::kmeans(orig, 8, 30, 1);
    layers::background_first(&mut q, w, h);
    layers::cleanup(&mut q.labels, orig, &q.palette, w, h, 4.0, 0.6);
    let prm = Params { tol: 1.0, corner_deg: 50.0 };
    let layers = build_layers(&q, w, h, &prm, 4.0, true, &mut Stats::default());
    let ctx = refine::Ctx { w, h, target, prec: 1, tol: 1.0 };
    let mut m = refine::Model::from_layers(&layers);
    refine::optimize(&ctx, &mut m, refine_iters, 0.1, true, false, None);
    refine::snap_axis(&mut m);
    m
}

fn synth_image(seed: u64, size: usize) -> Vec<[u8; 3]> {
    render(&synth::scene(seed, size), size as u32, size as u32)
}

fn to_target(orig: &[[u8; 3]]) -> Vec<[f32; 3]> {
    orig.iter().map(|c| c.map(|v| v as f32 / 255.0)).collect()
}

/// 0..n を threads 本のスレッドに分けて f を実行し、結果を番号順に返す
fn par_map<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out: Vec<(usize, T)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let f = &f;
                sc.spawn(move || (t..n).step_by(threads).map(|i| (i, f(i))).collect::<Vec<_>>())
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    out.sort_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

fn read_image(path: &std::path::Path) -> (Vec<[u8; 3]>, usize, usize) {
    let img = image::open(path).expect("open image").to_rgba8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let px = img
        .pixels()
        .map(|px| {
            let a = px[3] as u32;
            [0, 1, 2].map(|c| ((px[c] as u32 * a + 255 * (255 - a)) / 255) as u8)
        })
        .collect();
    (px, w, h)
}

fn main() {
    match Cli::parse().cmd {
        Cmd::Synth { out, seed, size } => std::fs::write(out, synth::scene(seed, size)).unwrap(),
        Cmd::GenData { out, n, seed, size, refine, threads } => gen_data(&out, n, seed, size, refine, threads),
        Cmd::Train { data, out, epochs, lr, hidden } => train(&data, &out, epochs, lr, &hidden),
        Cmd::Bench { model, n, seed, size, lambda, refine, threads, extra } => bench(&model, n, seed, size, lambda, refine, threads, &extra),
        Cmd::Render { svg, png } => {
            let s = std::fs::read_to_string(&svg).unwrap();
            let tree = resvg::usvg::Tree::from_str(&s, &resvg::usvg::Options::default(), &resvg::usvg::Resolvers::default()).unwrap();
            let (w, h) = (tree.size().width().ceil() as u32, tree.size().height().ceil() as u32);
            let px = render(&s, w, h);
            let img = image::RgbImage::from_raw(w, h, px.concat()).unwrap();
            img.save(&png).unwrap();
            println!("{} -> {} ({w}x{h}, svg {} B)", svg.display(), png.display(), s.len());
        }
        Cmd::Vectorize { input, output, k, tol, corner, prec, min_area, thin, no_dilate, refine, lr, lambda, local_iters, model, oracle, ml_margin, debug, sweep } => {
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
                        let net = model.as_ref().map(|p| mlp::Mlp::load(&std::fs::read_to_string(p).expect("read model")));
                        let oracle = match (&net, oracle.as_str()) {
                            (None, _) | (_, "render") => refine::Oracle::Render,
                            (Some(n), "trust") => refine::Oracle::Trust(n),
                            (Some(n), _) => refine::Oracle::Filter(n, ml_margin),
                        };
                        let opts = refine::ReduceOpts { lambda, local_iters, max_dev: 4.0, lr, oracle };
                        let rs = refine::reduce(&ctx, &mut m, &opts, None);
                        refine::snap_axis(&mut m);
                        layers = m.to_layers();
                        svg = row(
                            &format!(
                                "reduce λ={lambda} (予測 {} / 描画で確認 {} / 統合 {} / 曲線化 {} / 丸め {} / 削除 {}, {:.1}s)",
                                rs.predicted,
                                rs.tried,
                                rs.merged,
                                rs.curved,
                                rs.rounded,
                                rs.removed,
                                t0.elapsed().as_secs_f64()
                            ),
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

const LAMBDAS: [f64; 4] = [0.01, 0.03, 0.1, 0.3];

fn gen_data(out: &std::path::Path, n: usize, seed: u64, size: usize, refine_iters: usize, threads: usize) {
    let t0 = std::time::Instant::now();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let rows = par_map(n, threads, |i| {
        let orig = synth_image(seed + i as u64, size);
        let target = to_target(&orig);
        let mut m = prepare(&orig, size, size, refine_iters, &target);
        let ctx = refine::Ctx { w: size, h: size, target: &target, prec: 1, tol: 1.0 };
        // 画像ごとに λ を変えて、いろいろな状態の候補を集める
        let lambda = LAMBDAS[i % LAMBDAS.len()];
        let opts = refine::ReduceOpts { lambda, local_iters: 30, max_dev: 4.0, lr: 0.1, oracle: refine::Oracle::Render };
        let mut log = Vec::new();
        refine::reduce(&ctx, &mut m, &opts, Some(&mut log));
        let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if k % 20 == 0 {
            eprintln!("  {k}/{n} 枚 ({:.0}s)", t0.elapsed().as_secs_f64());
        }
        log.into_iter()
            .map(|s| {
                let xs: Vec<String> = s.x.iter().map(|v| format!("{v:.6}")).collect();
                format!("{i}\t{}\t{:.6}", xs.join("\t"), s.dsse)
            })
            .collect::<Vec<_>>()
    });
    let mut text = format!("img\t{}\tdsse\n", refine::FEATURE_NAMES.join("\t"));
    let mut count = 0;
    for r in rows.iter().flatten() {
        text += r;
        text.push('\n');
        count += 1;
    }
    std::fs::write(out, text).unwrap();
    println!("{n} 枚から {count} 件 -> {} ({:.0}s)", out.display(), t0.elapsed().as_secs_f64());
}

fn train(data: &std::path::Path, out: &std::path::Path, epochs: usize, lr: f64, hidden: &[usize]) {
    let text = std::fs::read_to_string(data).unwrap();
    let nf = refine::FEATURE_NAMES.len();
    let (mut tr, mut va): (Vec<(Vec<f64>, f64)>, Vec<(Vec<f64>, f64)>) = (vec![], vec![]);
    for line in text.lines().skip(1) {
        let v: Vec<f64> = line.split('\t').map(|t| t.parse().unwrap()).collect();
        let row = (v[1..1 + nf].to_vec(), v[1 + nf]);
        // 画像単位で分ける (同じ画像の候補が両方に入ると検証が甘くなる)
        if v[0] as usize % 5 == 0 { va.push(row) } else { tr.push(row) }
    }
    println!("学習 {} 件 / 検証 {} 件", tr.len(), va.len());
    let (xs, ys): (Vec<Vec<f64>>, Vec<f64>) = tr.iter().map(|(x, d)| (x.clone(), mlp::y_fwd(*d))).unzip();
    let (vx, vy): (Vec<Vec<f64>>, Vec<f64>) = va.iter().map(|(x, d)| (x.clone(), mlp::y_fwd(*d))).unzip();
    let net = mlp::train(&xs, &ys, (&vx, &vy), hidden, epochs, lr, 7);
    std::fs::write(out, net.save()).unwrap();

    // 評価: 目的変数の決定係数と、λ ごとの採否判定の正しさ
    let var = {
        let m = vy.iter().sum::<f64>() / vy.len() as f64;
        vy.iter().map(|y| (y - m).powi(2)).sum::<f64>() / vy.len() as f64
    };
    let base = mlp::mse(&net, &vx, &vy);
    println!("\n検証: MSE {:.4}, R² {:.3} (asinh(ΔSSE) に対して)", base, 1.0 - base / var);
    let ib = refine::FEATURE_NAMES.iter().position(|&n| n == "dbytes").unwrap();
    println!("\n{:>6} {:>8} {:>8} {:>8} {:>8}  (採用 = ΔJ < 0)", "λ", "正解率", "適合率", "再現率", "採用率");
    for lambda in [0.01, 0.05, 0.2] {
        let (mut tp, mut fp, mut fneg, mut tn) = (0, 0, 0, 0);
        for (x, d) in &va {
            let truth = d + lambda * x[ib] < 0.0;
            let pred = mlp::y_inv(net.predict(x)) + lambda * x[ib] < 0.0;
            match (truth, pred) {
                (true, true) => tp += 1,
                (false, true) => fp += 1,
                (true, false) => fneg += 1,
                (false, false) => tn += 1,
            }
        }
        let n = (tp + fp + fneg + tn) as f64;
        println!(
            "{lambda:>6} {:>8.3} {:>8.3} {:>8.3} {:>8.3}",
            (tp + tn) as f64 / n,
            tp as f64 / (tp + fp).max(1) as f64,
            tp as f64 / (tp + fneg).max(1) as f64,
            (tp + fneg) as f64 / n
        );
    }
    // 特徴量の重要度 (並べ替え重要度): 1 列だけ検証データ内でずらしたとき MSE がどれだけ悪化するか
    println!("\n特徴量の重要度 (列をずらしたときの検証 MSE の増加)");
    let mut imp: Vec<(f64, &str)> = (0..nf)
        .map(|j| {
            let px: Vec<Vec<f64>> = (0..vx.len())
                .map(|i| {
                    let mut x = vx[i].clone();
                    x[j] = vx[(i * 7919 + 13) % vx.len()][j];
                    x
                })
                .collect();
            (mlp::mse(&net, &px, &vy) - base, refine::FEATURE_NAMES[j])
        })
        .collect();
    imp.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    for (d, name) in imp {
        println!("  {name:>14} {d:+.4}");
    }
    println!("-> {}", out.display());
}

#[allow(clippy::too_many_arguments)]
fn bench(model: &std::path::Path, n: usize, seed: u64, size: usize, lambda: f64, refine_iters: usize, threads: usize, extra: &[PathBuf]) {
    let net = mlp::Mlp::load(&std::fs::read_to_string(model).unwrap());
    let names = ["render", "filter δ=0", "filter δ=1", "trust"];
    // 各画像: 方式ごとに (J, SSE, bytes, 秒, 描画確認数, 予測数)
    let total = n + extra.len();
    let res = par_map(total, threads, |i| {
        let (orig, w, h) = if i < n { (synth_image(seed + i as u64, size), size, size) } else { read_image(&extra[i - n]) };
        let target = to_target(&orig);
        let m0 = prepare(&orig, w, h, refine_iters, &target);
        let ctx = refine::Ctx { w, h, target: &target, prec: 1, tol: 1.0 };
        let j0 = ctx.objective(&m0, lambda);
        let rows: Vec<(f64, f64, usize, f64, usize, usize)> = (0..names.len())
            .map(|mode| {
                let oracle = match mode {
                    0 => refine::Oracle::Render,
                    1 => refine::Oracle::Filter(&net, 0.0),
                    2 => refine::Oracle::Filter(&net, 1.0),
                    _ => refine::Oracle::Trust(&net),
                };
                let opts = refine::ReduceOpts { lambda, local_iters: 30, max_dev: 4.0, lr: 0.1, oracle };
                let mut m = m0.clone();
                let t0 = std::time::Instant::now();
                let st = refine::reduce(&ctx, &mut m, &opts, None);
                let secs = t0.elapsed().as_secs_f64();
                refine::snap_axis(&mut m);
                let (j, sse, bytes) = ctx.objective(&m, lambda);
                (j, sse, bytes, secs, st.tried, st.predicted)
            })
            .collect();
        (j0, (w * h) as f64, rows)
    });
    let psnr_of = |sse: f64, npx: f64| 10.0 * (npx * 3.0 / sse.max(1e-12)).log10();
    let report = |label: &str, idx: &[usize]| {
        println!("\n{label} ({} 枚, λ={lambda})", idx.len());
        println!("{:>11} {:>10} {:>9} {:>9} {:>8} {:>9} {:>7}", "方式", "J 平均", "bytes", "PSNR", "秒", "描画確認", "予測");
        let base = idx.iter().map(|&i| res[i].0.0).sum::<f64>() / idx.len() as f64;
        let bbytes = idx.iter().map(|&i| res[i].0.2 as f64).sum::<f64>() / idx.len() as f64;
        let bpsnr = idx.iter().map(|&i| psnr_of(res[i].0.1, res[i].1)).sum::<f64>() / idx.len() as f64;
        println!("{:>11} {:>10.2} {:>9.1} {:>9.2} {:>8} {:>9} {:>7}", "(簡約前)", base, bbytes, bpsnr, "-", "-", "-");
        for (mode, name) in names.iter().enumerate() {
            let k = idx.len() as f64;
            let avg = |f: &dyn Fn(&(f64, f64, usize, f64, usize, usize), f64) -> f64| idx.iter().map(|&i| f(&res[i].2[mode], res[i].1)).sum::<f64>() / k;
            println!(
                "{:>11} {:>10.2} {:>9.1} {:>9.2} {:>8.2} {:>9.1} {:>7.1}",
                name,
                avg(&|r, _| r.0),
                avg(&|r, _| r.2 as f64),
                avg(&|r, npx| psnr_of(r.1, npx)),
                avg(&|r, _| r.3),
                avg(&|r, _| r.4 as f64),
                avg(&|r, _| r.5 as f64)
            );
        }
    };
    if n > 0 {
        report("合成テスト画像", &(0..n).collect::<Vec<_>>());
    }
    for (k, p) in extra.iter().enumerate() {
        report(&p.display().to_string(), &[n + k]);
    }
}
