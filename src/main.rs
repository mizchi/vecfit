mod dataset;
mod eval;
mod fit;
mod goalml;
mod layers;
#[path = "../experiments/mixed/mod.rs"]
mod mixed;
mod mlp;
mod quantize;
mod raster;
mod refine;
mod report;
mod stroke;
mod svgout;
mod synth;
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
        /// 細長い領域 (線画) を、中心線と太さ (SVG の stroke) で表す
        #[arg(long)]
        strokes: bool,
        /// --strokes で、線で覆えない画素が離れている成分も、線と覆えない所の塗りに分ける (--goal では常に分ける)。
        /// 写真から取り出した線画のように、刈り込んだ短いひげが多い線で効く
        #[arg(long)]
        partial: bool,
        /// --strokes の採否の判定を緩め、先の細い線や、太さがそろわない線も線にする。
        /// 元の形をなぞるのではなく、中心線だけを使いたいとき (絵の輪郭線をドット絵に描き直すなど) に使う
        #[arg(long, requires = "strokes")]
        loose: bool,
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
        /// 採否の決め方。--model が無ければ常に render
        #[arg(long, value_enum, default_value_t = OracleKind::Filter)]
        oracle: OracleKind,
        /// filter の余裕幅 (asinh(ΔSSE) の空間)
        #[arg(long, default_value_t = 1.0)]
        ml_margin: f64,
        /// 統合・曲線化の Δbytes に何を使うか (filter / trust のみ)
        #[arg(long, value_enum, default_value_t = BytesKind::Rnd)]
        ml_bytes: BytesKind,
        /// tol を振ってレート歪み表を出す (SVG は最後の値で出力)
        #[arg(long, value_delimiter = ',')]
        sweep: Vec<f64>,
        /// 目標モードで簡約する: λ の代わりに、目標 (--min-repro など) を満たしたままバイト数を減らす。描画で確かめる
        #[arg(long)]
        goal: bool,
        #[command(flatten)]
        goal_args: GoalArgs,
        /// 目標モードで、候補を目標のモデル (train-goal で作る) で絞ってから描画で確かめる
        #[arg(long)]
        goal_model: Option<PathBuf>,
        /// 目標のモデルの余裕幅: 予測したはみ出しと asinh(Δbytes) がこれ以下の候補を残す
        #[arg(long, default_value_t = GOAL_MARGIN, value_parser = not_nan)]
        goal_margin: f64,
        /// 簡約の候補の試行を並列に走らせるスレッド数 (0 で CPU の数)。出力はスレッド数によらず同じ
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },
    /// 合成画像で簡約を実行し、候補ごとの (特徴量, 実際の ΔSSE と Δbytes) を TSV に書き出す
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
        #[arg(long, default_value_t = 4, value_parser = positive)]
        threads: usize,
        /// λ の簡約の代わりに、目標モードの簡約の試行 (目標の指標の変化) を書き出す (train-goal 用)
        #[arg(long)]
        goal: bool,
        #[command(flatten)]
        goal_args: GoalArgs,
    },
    /// gen-data の TSV から ΔSSE と Δbytes (局所最適化の直後と丸めた後) を予測する MLP を学習する
    Train {
        data: PathBuf,
        /// モデルの書き出し先。既にあるファイルは --force が無ければ上書きしない
        #[arg(short, long)]
        out: PathBuf,
        /// 既にあるモデルを置き換える (古い実行ファイルが使っているモデルを壊さないよう、ふつうは別のパスに書く)
        #[arg(long)]
        force: bool,
        #[arg(long, default_value_t = 300, value_parser = positive)]
        epochs: usize,
        #[arg(long, default_value_t = 1e-3, value_parser = positive_f64)]
        lr: f64,
        /// 隠れ層の幅 (カンマ区切り、各 1 以上)
        #[arg(long, value_delimiter = ',', default_value = "32,32", value_parser = positive)]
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
        #[arg(long, default_value_t = 4, value_parser = positive)]
        threads: usize,
        /// 合成画像に加えて評価する画像 (カンマ区切り)
        #[arg(long, value_delimiter = ',')]
        extra: Vec<PathBuf>,
    },
    /// gen-data --goal の TSV から、目標の指標の変化と Δbytes を予測する MLP を学習する
    TrainGoal {
        data: PathBuf,
        /// モデルの書き出し先。既にあるファイルは --force が無ければ上書きしない
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long)]
        force: bool,
        #[arg(long, default_value_t = 300, value_parser = positive)]
        epochs: usize,
        #[arg(long, default_value_t = 1e-3, value_parser = positive_f64)]
        lr: f64,
        /// 隠れ層の幅 (カンマ区切り、各 1 以上)
        #[arg(long, value_delimiter = ',', default_value = "32,32", value_parser = positive)]
        hidden: Vec<usize>,
    },
    /// 学習に使っていない画像で、目標モードの簡約を描画だけと目標のモデルで絞る方式とで比べる
    BenchGoal {
        model: PathBuf,
        #[arg(long, default_value_t = 24)]
        n: usize,
        #[arg(long, default_value_t = 100000)]
        seed: u64,
        #[arg(long, default_value_t = 160)]
        size: usize,
        #[arg(long, default_value_t = 100)]
        refine: usize,
        #[arg(long, default_value_t = 4, value_parser = positive)]
        threads: usize,
        /// 合成画像に加えて評価する画像 (カンマ区切り)
        #[arg(long, value_delimiter = ',')]
        extra: Vec<PathBuf>,
        #[command(flatten)]
        goal: GoalArgs,
    },
    /// 元画像と出力 SVG を比べ、再現度・色差・輪郭の一致・サイズを測る (指標は docs/eval.md)
    Eval {
        /// 元画像 (PNG など)
        image: PathBuf,
        /// 出力 SVG
        svg: PathBuf,
        /// 元の SVG。あれば、両方を拡大して描画したもの同士でも比べる (ベクタとしての正確さ)
        #[arg(long)]
        reference: Option<PathBuf>,
        /// --reference と比べるときの拡大率
        #[arg(long, default_value_t = 4, value_parser = positive)]
        scale: usize,
        /// 誤差の分布図 (PNG) の出力先。ΔE00 が大きい画素ほど赤い
        #[arg(long)]
        heatmap: Option<PathBuf>,
        #[command(flatten)]
        goal: GoalArgs,
    },
    /// 合成画像 (と実画像) をベクタ化し、段階 (fit / refine / reduce) ごとの出来を測って集計する
    EvalSet {
        #[arg(long, default_value_t = 24)]
        n: usize,
        #[arg(long, default_value_t = 100000)]
        seed: u64,
        #[arg(long, default_value_t = 160)]
        size: usize,
        #[arg(long, default_value_t = 100)]
        refine: usize,
        /// reduce の λ (カンマ区切りで複数)
        #[arg(long, value_delimiter = ',', default_value = "0.01,0.05")]
        lambda: Vec<f64>,
        /// 元の SVG と比べるときの拡大率
        #[arg(long, default_value_t = 4, value_parser = positive)]
        scale: usize,
        #[arg(long, default_value_t = 4, value_parser = positive)]
        threads: usize,
        /// 合成画像に加えて評価する画像 (カンマ区切り)。`画像=元のSVG` と書くと元の SVG とも比べる
        #[arg(long, value_delimiter = ',')]
        extra: Vec<String>,
        /// 合成画像に加えて評価する画像のディレクトリ (カンマ区切り)。中の *.png を名前順に読み、
        /// 同じ名前の *.svg があれば元の SVG として比べる (scripts/fetch-data.sh で作る data/lucide など)
        #[arg(long, value_delimiter = ',')]
        extra_dir: Vec<PathBuf>,
        /// 画像・段階ごとの結果を TSV に書く
        #[arg(long)]
        tsv: Option<PathBuf>,
        /// 入力画像・元の SVG・段階ごとの出力 SVG・誤差の分布図と、score 用の manifest.tsv、目視用の index.html を書き出すディレクトリ
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// 目標のモデル (train-goal で作る)。あれば、目標モードの簡約を予測で絞った段階 (reduce 目標 予測) も並べる
        #[arg(long)]
        goal_model: Option<PathBuf>,
        /// 細長い領域 (線画) を中心線と太さ (SVG の stroke) で表した段階 (fit 線, refine 線, reduce 目標 線) も並べる
        #[arg(long)]
        strokes: bool,
        #[command(flatten)]
        goal: GoalArgs,
    },
    /// 実装によらず、出力 SVG を目標で採点する。manifest は method, image, svg 列の TSV (docs/eval.md の「目標」)
    Score {
        manifest: PathBuf,
        #[command(flatten)]
        goal: GoalArgs,
        #[arg(long, default_value_t = 4, value_parser = positive)]
        threads: usize,
        /// 行ごとの結果を TSV に書く
        #[arg(long)]
        tsv: Option<PathBuf>,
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
    Render {
        svg: PathBuf,
        png: PathBuf,
        /// 長い辺をこの画素数にして描く (縦横比は保つ)。省くと SVG の width・height のまま
        #[arg(long, value_parser = positive)]
        size: Option<usize>,
    },
    /// 実験: 写真と図形・文字が混ざった画像を分けて、種類ごとに量る (experiments/mixed)
    #[command(subcommand)]
    Mixed(mixed::Cmd),
}

struct Layer {
    color: [u8; 3],
    shapes: Vec<Shape>,
    /// 線画 (中心線 + 太さ)。塗りと同じ色で、塗りの上に描く
    strokes: Vec<stroke::Stroke>,
    /// 線と塗りの残りに分けた成分 (目標モードで、成分ごと塗りに戻すのと比べる)
    groups: Vec<refine::Group>,
}

/// レイヤを作るときの設定
struct LayerOpts {
    /// これより小さい領域 (px^2) は捨てる
    min_area: f64,
    /// 上の色との境界で 1px 膨張させる
    dilate: bool,
    /// 細長い連結成分を線画 (stroke) にする
    strokes: Option<stroke::StrokeOpts>,
}

/// 面積の大きい色から順に塗り重ねる。マスクの作り方は layers::layer_mask を参照。
fn build_layers(q: &quantize::Quantized, w: usize, h: usize, prm: &Params, o: &LayerOpts, st: &mut Stats) -> Vec<Layer> {
    let mut layers = Vec::new();
    for (rank, &color) in q.palette.iter().enumerate() {
        let mask = layers::layer_mask(&q.labels, rank as u8, w, h, o.dilate);
        let (lines, mask, parts) = match &o.strokes {
            Some(o) => stroke::extract_parts(&mask, w, h, prm, o, st),
            None => (Vec::new(), mask, Vec::new()),
        };
        let mut shapes = fill_shapes(&mask, w, h, o.min_area, prm, st);
        // 線と塗りの残りに分けた成分: 残りを塗りにし、成分ごと塗りにしたものも作っておく
        let mut groups = Vec::new();
        for pt in parts {
            let px_mask = |px: &[usize]| {
                let mut m = vec![false; w * h];
                for &i in px {
                    m[i] = true;
                }
                m
            };
            let patch = fill_shapes(&px_mask(&pt.patch), w, h, o.min_area, prm, st);
            let n0 = shapes.len();
            shapes.extend(patch);
            let fill = fill_shapes(&px_mask(&pt.comp), w, h, o.min_area, prm, &mut Stats::default());
            groups.push(refine::Group { strokes: pt.strokes.collect(), patches: (n0..shapes.len()).collect(), fill });
        }
        if !shapes.is_empty() || !lines.is_empty() {
            layers.push(Layer { color, shapes, strokes: lines, groups });
        }
    }
    layers
}

/// マスクの境界を追跡して、塗りの図形に当てはめる (面積が min_area より小さい輪郭は捨てる)
fn fill_shapes(mask: &[bool], w: usize, h: usize, min_area: f64, prm: &Params, st: &mut Stats) -> Vec<Shape> {
    let mut shapes = Vec::new();
    for lp in trace::trace_loops(mask, w, h) {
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
    shapes
}

fn to_svg(layers: &[Layer], w: usize, h: usize, prec: u32, tol: f64) -> String {
    svg_of(&layers.iter().map(|l| layer_paths(l, prec, tol)).collect::<Vec<_>>(), w, h)
}

/// レイヤ 1 つ分の書き出し: 塗りの path の d と、太さごとの線の (太さ, d)。
/// SVG の文字列 (svg_of) と、それを読まずに同じ画素を描くもの (raster::draw) の両方がこれを使う
#[derive(Clone)]
pub struct LayerPaths {
    pub color: [u8; 3],
    pub fill: Option<String>,
    pub strokes: Vec<(String, String)>,
}

fn layer_paths(l: &Layer, prec: u32, tol: f64) -> LayerPaths {
    let fill = (!l.shapes.is_empty()).then(|| {
        let mut pw = svgout::PathWriter::new(prec, tol);
        for sh in &l.shapes {
            pw.shape_cached(sh);
        }
        pw.d
    });
    LayerPaths { color: l.color, fill, strokes: stroke_groups(&l.strokes, prec, tol).into_iter().map(|(wd, pw)| (wd, pw.d)).collect() }
}

fn svg_of(lps: &[LayerPaths], w: usize, h: usize) -> String {
    let mut s = format!(r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">"#);
    for l in lps {
        let color = svgout::hex(l.color);
        if let Some(d) = &l.fill {
            s += &format!(r#"<path fill="{color}" d="{d}"/>"#);
        }
        s += &stroke_svg(&l.strokes, &color);
    }
    s + "</svg>"
}

/// 線画を、書き出す太さ (0.1px 刻み、prec ≥ 2 なら 0.01px) ごとに 1 つの <path> にまとめる。
/// 太さが 2 種類以上なら、共通の属性を <g> にくくる
fn stroke_paths(strokes: &[stroke::Stroke], color: &str, prec: u32, tol: f64) -> String {
    let groups: Vec<(String, String)> = stroke_groups(strokes, prec, tol).into_iter().map(|(wd, pw)| (wd, pw.d)).collect();
    stroke_svg(&groups, color)
}

fn stroke_svg(groups: &[(String, String)], color: &str) -> String {
    let common = format!(r#"fill="none" stroke="{color}" stroke-linecap="round" stroke-linejoin="round""#);
    match groups {
        [] => String::new(),
        [(wd, d)] => format!(r#"<path {common} stroke-width="{wd}" d="{d}"/>"#),
        _ => {
            let paths: String = groups.iter().map(|(wd, d)| format!(r#"<path stroke-width="{wd}" d="{d}"/>"#)).collect();
            format!("<g {common}>{paths}</g>")
        }
    }
}

/// 線の太さの文字列 (0.1px 刻み、prec ≥ 2 なら 0.01px。末尾の 0 は書かない)。
/// 同じ太さを何度も書くので、(太さ, 桁数) ごとに覚えておく
fn width_str(width: f64, prec: u32) -> String {
    thread_local! {
        static WIDTHS: std::cell::RefCell<std::collections::HashMap<(u64, u32), String>> = Default::default();
    }
    let digits = prec.clamp(1, 2);
    WIDTHS.with_borrow_mut(|m| {
        if m.len() > 4096 {
            m.clear();
        }
        m.entry((width.to_bits(), digits))
            .or_insert_with(|| {
                let wd = format!("{:.*}", digits as usize, width);
                wd.trim_end_matches('0').trim_end_matches('.').to_string()
            })
            .clone()
    })
}

/// 線を書き出す太さの文字列ごとにまとめる (出てきた順)
fn stroke_groups<'a>(strokes: impl IntoIterator<Item = &'a stroke::Stroke>, prec: u32, tol: f64) -> Vec<(String, svgout::PathWriter)> {
    let mut by_width: Vec<(String, svgout::PathWriter)> = Vec::new();
    for st in strokes {
        let wd = width_str(st.width, prec);
        let k = match by_width.iter().position(|(w, _)| *w == wd) {
            Some(k) => k,
            None => {
                by_width.push((wd, svgout::PathWriter::new(prec, tol)));
                by_width.len() - 1
            }
        };
        by_width[k].1.open_cached(st.start, &st.segs);
    }
    by_width
}

fn to_debug_svg(layers: &[Layer], w: usize, h: usize, base: &str) -> String {
    let mut s = base.trim_end_matches("</svg>").to_string();
    s += r##"<g fill="none" stroke="#f0f" stroke-width=".3">"##;
    let mut dots = String::new();
    for l in layers {
        let mut pw = svgout::PathWriter::new(2, 0.0);
        for sh in &l.shapes {
            pw.shape(sh);
            let mut dot = |q: fit::P, c: &str| dots += &format!(r##"<circle cx="{:.2}" cy="{:.2}" r=".6" fill="{c}"/>"##, q.x, q.y);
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
        for st in &l.strokes {
            pw.open(st.start, &st.segs);
            dots += &format!(r##"<circle cx="{:.2}" cy="{:.2}" r=".6" fill="#f80"/>"##, st.start.x, st.start.y);
        }
        s += &format!(r#"<path d="{}"/>"#, pw.d);
    }
    let _ = (w, h);
    s + "</g>" + &dots + "</svg>"
}

/// 出力の要素数。線画の区間も、塗りの区間と同じ欄に数える
fn count(layers: &[Layer]) -> Stats {
    let mut st = Stats::default();
    let mut segs = |segs: &[fit::Seg]| {
        for sg in segs {
            match sg {
                fit::Seg::Line(_) => st.lines += 1,
                fit::Seg::Cubic(..) => st.cubics += 1,
                fit::Seg::Quad(..) => st.quads += 1,
            }
        }
    };
    let mut ellipses = 0;
    for l in layers {
        for s in &l.shapes {
            match s {
                Shape::Ellipse { .. } => ellipses += 1,
                Shape::Path { segs: sg, .. } => segs(sg),
            }
        }
        for s in &l.strokes {
            segs(&s.segs);
        }
    }
    st.ellipses = ellipses;
    st
}

fn render(svg: &str, w: u32, h: u32) -> Vec<[u8; 3]> {
    try_render(svg, w, h).expect("svg parse")
}

/// SVG を白背景に w×h で描く (SVG の大きさは w×h に合わせて拡大縮小する)。読めなければ None
fn try_render(svg: &str, w: u32, h: u32) -> Option<Vec<[u8; 3]>> {
    try_render_rect(svg, w, h, (0, 0, w, h))
}

/// w×h で描いたときの、矩形 (x0, y0, 幅, 高さ) の画素だけを描く。
/// tiny-skia は描く範囲によって縁のアンチエイリアスが 1/16 段ほど変わる画素があるので、全体を描いて切り出したものとは少し違うことがある
fn try_render_rect(svg: &str, w: u32, h: u32, (x0, y0, rw, rh): (u32, u32, u32, u32)) -> Option<Vec<[u8; 3]>> {
    let mut pm = resvg::tiny_skia::Pixmap::new(rw, rh).unwrap();
    pm.fill(resvg::tiny_skia::Color::WHITE);
    render_on(svg, w, h, (x0, y0), &mut pm)
}

/// SVG を、同じ大きさの絵 under の上に描く
fn render_over(svg: &str, under: &[[u8; 3]], w: u32, h: u32) -> Vec<[u8; 3]> {
    let mut pm = resvg::tiny_skia::Pixmap::new(w, h).unwrap();
    pm.data_mut().chunks_exact_mut(4).zip(under).for_each(|(d, c)| d.copy_from_slice(&[c[0], c[1], c[2], 255]));
    render_on(svg, w, h, (0, 0), &mut pm).expect("svg parse")
}

fn render_on(svg: &str, w: u32, h: u32, (x0, y0): (u32, u32), pm: &mut resvg::tiny_skia::Pixmap) -> Option<Vec<[u8; 3]>> {
    let tree = resvg::usvg::Tree::from_str(svg, &resvg::usvg::Options::default(), &resvg::usvg::Resolvers::default()).ok()?;
    let sz = tree.size();
    let tf =
        resvg::tiny_skia::Transform::from_scale(w as f32 / sz.width(), h as f32 / sz.height()).post_translate(-(x0 as f32), -(y0 as f32));
    resvg::render(&tree, tf, &mut pm.as_mut());
    Some(pm.data().chunks(4).map(|c| [c[0], c[1], c[2]]).collect())
}

fn psnr(a: &[[u8; 3]], b: &[[u8; 3]]) -> f64 {
    let mse: f64 =
        a.iter().zip(b).map(|(x, y)| (0..3).map(|c| (x[c] as f64 - y[c] as f64).powi(2)).sum::<f64>()).sum::<f64>() / (a.len() * 3) as f64;
    if mse == 0.0 { f64::INFINITY } else { 10.0 * (255.0 * 255.0 / mse).log10() }
}

fn gzip_len(s: &str) -> usize {
    let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    e.write_all(s.as_bytes()).unwrap();
    e.finish().unwrap().len()
}

/// 画像 1 枚を、量子化 → 当てはめまで進める (既定値で)
fn fit_default(orig: &[[u8; 3]], w: usize, h: usize, strokes: Option<stroke::StrokeOpts>) -> Vec<Layer> {
    let mut q = quantize::kmeans(orig, 8, 30, 1);
    layers::background_first(&mut q, w, h);
    layers::cleanup(&mut q.labels, orig, &q.palette, w, h, 4.0, 0.6);
    let prm = Params { tol: 1.0, corner_deg: 50.0 };
    let o = LayerOpts { min_area: 4.0, dilate: true, strokes };
    build_layers(&q, w, h, &prm, &o, &mut Stats::default())
}

/// 画像 1 枚を、量子化 → 当てはめ → 微分可能レンダリングまで進める (gen-data と bench 用、既定値で)
fn prepare(orig: &[[u8; 3]], w: usize, h: usize, refine_iters: usize, target: &[refine::Px]) -> refine::Model {
    let layers = fit_default(orig, w, h, None);
    let ctx = refine::Ctx { w, h, target, prec: 1, tol: 1.0 };
    let mut m = refine::Model::from_layers(&layers);
    refine::optimize(&ctx, &mut m, refine_iters, 0.1, true, false, None);
    refine::snap_axis(&mut m);
    m
}

fn synth_image(seed: u64, size: usize) -> Vec<[u8; 3]> {
    render(&synth::scene(seed, size), size as u32, size as u32)
}

/// 元の画像を、局所最適化が読む画素 (0〜1、4 つ目は 0 の詰め物) にする
fn to_target(orig: &[[u8; 3]]) -> Vec<refine::Px> {
    orig.iter().map(|c| [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 0.0]).collect()
}

/// 目標: 出力が満たすべきズレの上限 (既定値は eval::Goal::default と同じ)
#[derive(clap::Args, Clone, Copy, Debug)]
struct GoalArgs {
    /// 目標: 再現度 (ΔE00 ≤ 2 の画素の割合) の下限
    #[arg(long, default_value_t = 0.98, value_parser = not_nan)]
    min_repro: f64,
    /// 目標: はっきり違う画素 (ΔE00 > 10) の割合の上限
    #[arg(long, default_value_t = 0.005, value_parser = not_nan)]
    max_bad: f64,
    /// 目標: 輪郭のずれの平均の上限 [px]
    #[arg(long, default_value_t = 0.10, value_parser = not_nan)]
    max_dist: f64,
    /// 目標: 輪郭のずれの最大の上限 [px]
    #[arg(long, default_value_t = 2.0, value_parser = not_nan)]
    max_edge: f64,
}

impl GoalArgs {
    fn goal(self) -> eval::Goal {
        eval::Goal { min_repro: self.min_repro, max_bad: self.max_bad, max_dist: self.max_dist, max_edge: self.max_edge }
    }
}

fn goal_text(g: &eval::Goal) -> String {
    format!(
        "再現度 ≥ {:.2}%、はっきり違う ≤ {:.2}%、輪郭のずれ 平均 ≤ {:.3}px・最大 ≤ {:.2}px (元画像と 1× で比べる)",
        g.min_repro * 100.0,
        g.max_bad * 100.0,
        g.max_dist,
        g.max_edge
    )
}

#[derive(Clone, Copy, PartialEq, clap::ValueEnum)]
enum OracleKind {
    /// 全候補を描画で確かめる
    Render,
    /// 予測で絞ってから描画で確かめる
    Filter,
    /// 予測を信じ、描画で確かめずに採用する
    Trust,
}

#[derive(Clone, Copy, PartialEq, clap::ValueEnum)]
enum BytesKind {
    /// ΔSSE は予測、Δbytes は最適化前の見積もり
    Est,
    /// 局所最適化の直後 (1 手先) の ΔSSE と Δbytes の予測
    Pred,
    /// 局所最適化して丸めた後の ΔSSE と Δbytes の予測
    Rnd,
}

impl BytesKind {
    fn source(self) -> refine::ByteSource {
        match self {
            BytesKind::Est => refine::ByteSource::Est,
            BytesKind::Pred => refine::ByteSource::Pred,
            BytesKind::Rnd => refine::ByteSource::Rnd,
        }
    }
}

fn positive(s: &str) -> Result<usize, String> {
    match s.parse::<usize>() {
        Ok(n) if n > 0 => Ok(n),
        _ => Err(format!("1 以上の整数が必要: {s}")),
    }
}

/// 目標の上限・下限: NaN は条件を黙って無効にするので受け付けない (±∞ は条件を外す意味で受け付ける)
fn not_nan(s: &str) -> Result<f64, String> {
    match s.parse::<f64>() {
        Ok(v) if !v.is_nan() => Ok(v),
        _ => Err(format!("数値が必要: {s}")),
    }
}

fn positive_f64(s: &str) -> Result<f64, String> {
    match s.parse::<f64>() {
        Ok(v) if v.is_finite() && v > 0.0 => Ok(v),
        _ => Err(format!("正の有限値が必要: {s}")),
    }
}

/// 0..n を threads 本のスレッドで実行し、結果を番号順に返す。
/// 空いたスレッドが次の番号を取るので、重い項目が 1 本のスレッドに偏らない
fn par_map<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<(usize, T)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                let (f, next) = (&f, &next);
                sc.spawn(move || {
                    let out = std::iter::from_fn(|| Some(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)).filter(|&i| i < n))
                        .map(|i| (i, f(i)))
                        .collect::<Vec<_>>();
                    // 項目が尽きたら、まだ動いているスレッドの簡約にこのスレッドを貸す (結果は変わらない)
                    refine::lend_threads(1);
                    out
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    // 全部終わったので、貸したスレッドを引き上げる
    refine::lend_threads(-(threads as isize));
    out.sort_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

/// ディレクトリの *.png を名前順に、同じ名前の *.svg があれば `画像=元のSVG` の形で並べる (eval-set --extra-dir)
fn dir_items(dir: &std::path::Path) -> Vec<String> {
    let rd = std::fs::read_dir(dir).unwrap_or_else(|e| {
        eprintln!("{}: {e} (data/ 以下は scripts/fetch-data.sh で取ってくる)", dir.display());
        std::process::exit(2);
    });
    let mut pngs: Vec<PathBuf> =
        rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "png")).collect();
    pngs.sort();
    if pngs.is_empty() {
        eprintln!("{}: *.png が無い", dir.display());
        std::process::exit(2);
    }
    pngs.into_iter()
        .map(|p| {
            let svg = p.with_extension("svg");
            if svg.exists() { format!("{}={}", p.display(), svg.display()) } else { p.display().to_string() }
        })
        .collect()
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
        Cmd::Mixed(cmd) => mixed::run(cmd),
        Cmd::Synth { out, seed, size } => std::fs::write(out, synth::scene(seed, size)).unwrap(),
        Cmd::GenData { out, n, seed, size, refine, threads, goal, goal_args } => {
            if goal {
                goalml::gen_goal_data(&out, &goalml::GenGoalOpts { n, seed, size, refine_iters: refine, threads, goal: goal_args.goal() })
            } else {
                gen_data(&out, n, seed, size, refine, threads)
            }
        }
        Cmd::TrainGoal { data, out, force, epochs, lr, hidden } => {
            if let Err(e) = check_new_output(&out, force) {
                eprintln!("{e}");
                std::process::exit(2);
            }
            goalml::train_goal(&data, &out, epochs, lr, &hidden)
        }
        Cmd::BenchGoal { model, n, seed, size, refine, threads, extra, goal } => {
            goalml::bench_goal(&model, &goalml::BenchGoalOpts { n, seed, size, refine_iters: refine, threads, extra, goal: goal.goal() })
        }
        Cmd::Train { data, out, epochs, lr, hidden, force } => {
            // 学習 (数十秒) の前に確かめる
            if let Err(e) = check_new_output(&out, force) {
                eprintln!("{e}");
                std::process::exit(2);
            }
            train(&data, &out, epochs, lr, &hidden)
        }
        Cmd::Bench { model, n, seed, size, lambda, refine, threads, extra } => {
            bench(&model, n, seed, size, lambda, refine, threads, &extra)
        }
        Cmd::Eval { image, svg, reference, scale, heatmap, goal } => {
            eval_one(&image, &svg, reference.as_deref(), scale, heatmap.as_deref(), &goal.goal())
        }
        Cmd::EvalSet { n, seed, size, refine, lambda, scale, threads, mut extra, extra_dir, tsv, out_dir, goal_model, strokes, goal } => {
            for d in &extra_dir {
                extra.extend(dir_items(d));
            }
            eval_set(&EvalSetOpts {
                n,
                seed,
                size,
                refine_iters: refine,
                lambdas: lambda,
                scale,
                threads,
                extra,
                tsv,
                out_dir,
                goal_net: goal_model.as_deref().map(goalml::load_goal_model),
                strokes,
                goal: goal.goal(),
            })
        }
        Cmd::Score { manifest, goal, threads, tsv } => {
            score(&manifest, &goal.goal(), threads, tsv.as_deref());
        }
        Cmd::Render { svg, png, size } => {
            let s = std::fs::read_to_string(&svg).unwrap_or_else(|e| panic!("{}: {e}", svg.display()));
            let tree = resvg::usvg::Tree::from_str(&s, &resvg::usvg::Options::default(), &resvg::usvg::Resolvers::default()).unwrap();
            let (sw, sh) = (tree.size().width(), tree.size().height());
            let k = size.map_or(1.0, |n| n as f32 / sw.max(sh));
            let (w, h) = (((sw * k).round() as u32).max(1), ((sh * k).round() as u32).max(1));
            let px = render(&s, w, h);
            let img = image::RgbImage::from_raw(w, h, px.concat()).unwrap();
            img.save(&png).unwrap();
            println!("{} -> {} ({w}x{h}, svg {} B)", svg.display(), png.display(), s.len());
        }
        Cmd::Vectorize {
            input,
            output,
            k,
            tol,
            corner,
            prec,
            min_area,
            thin,
            no_dilate,
            strokes,
            partial,
            loose,
            refine,
            lr,
            lambda,
            local_iters,
            model,
            oracle,
            ml_margin,
            ml_bytes,
            debug,
            sweep,
            goal,
            goal_args,
            goal_model,
            goal_margin,
            threads,
        } => {
            // 簡約の試行に、自分のほかに CPU の数 − 1 本のスレッドを貸す
            let threads = if threads == 0 { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { threads };
            refine::lend_threads(threads as isize - 1);
            if goal_model.is_some() && !goal {
                eprintln!("--goal-model は --goal と一緒に使う");
                std::process::exit(2);
            }
            if goal && refine == 0 {
                eprintln!("--goal は --refine N (N > 0) の後で簡約する。--refine を付けて");
                std::process::exit(2);
            }
            // 透過は白背景に合成
            let (orig, w, h) = read_image(&input);
            let goal_args = goal_args.goal();
            let goal_pal = if goal { eval_palette(&orig) } else { Vec::new() };
            let goal_net = goal_model.as_deref().map(goalml::load_goal_model);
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
                // 線と塗りの残りに分けるのは、成分ごと塗りに戻すのと比べる目標モードと、--partial のとき
                let so = if loose { stroke::StrokeOpts::loose() } else { Default::default() };
                let so = stroke::StrokeOpts { partial: goal || partial, ..so };
                let lo = LayerOpts { min_area, dilate: !no_dilate, strokes: strokes.then_some(so) };
                let mut layers = build_layers(&q, w, h, &prm, &lo, &mut st);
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
                    let target = to_target(&orig);
                    let ctx = refine::Ctx { w, h, target: &target, prec, tol: t };
                    let mut m = refine::Model::from_layers(&layers);
                    let t0 = std::time::Instant::now();
                    refine::optimize(&ctx, &mut m, refine, lr, true, true, None);
                    refine::snap_axis(&mut m);
                    layers = m.to_layers();
                    svg = row(&format!("refine ({:.1}s)", t0.elapsed().as_secs_f64()), &layers);
                    let stats = |what: &str, rs: &refine::ReduceStats, t0: std::time::Instant| {
                        format!(
                            "{what} (予測 {} / 描画で確認 {} / 統合 {} / 曲線化 {} / 丸め {} / 削除 {} / 線 {}, {:.1}s)",
                            rs.predicted,
                            rs.tried,
                            rs.merged,
                            rs.curved,
                            rs.rounded,
                            rs.removed,
                            rs.strokes,
                            t0.elapsed().as_secs_f64()
                        )
                    };
                    let pre = goal.then(|| eval::TruthPre::new(&orig, w, h, &goal_pal));
                    let check = pre.as_ref().map(|pre| refine::GoalCheck { truth: &orig, palette: &goal_pal, goal: goal_args, pre });
                    // 候補の試行の結果は、λ の簡約と目標モードの簡約で共有する (refine::TrialMemo)
                    let memo = refine::TrialMemo::default();
                    // 目標モードの出発点 (λ の結果と refine の結果。簡約は貪欲で、どちらから始めるかで結果が変わる)
                    let mut starts = Vec::new();
                    if lambda > 0.0 {
                        let t0 = std::time::Instant::now();
                        // render ではモデルを使わないので読まない
                        let net = model.as_ref().filter(|_| oracle != OracleKind::Render).map(|p| load_model(p));
                        let oracle = match (&net, oracle) {
                            (None, _) | (_, OracleKind::Render) => refine::Oracle::Render,
                            (Some(n), OracleKind::Trust) => refine::Oracle::Trust(n),
                            (Some(n), OracleKind::Filter) => refine::Oracle::Filter(n, ml_margin),
                        };
                        let opts = refine::ReduceOpts {
                            lambda,
                            local_iters,
                            max_dev: 4.0,
                            lr,
                            oracle,
                            bytes: ml_bytes.source(),
                            goal: None,
                            memo: Some(&memo),
                        };
                        let before = m.clone();
                        let rs = refine::reduce(&ctx, &mut m, &opts, None);
                        refine::snap_axis(&mut m);
                        layers = m.to_layers();
                        svg = row(&stats(&format!("reduce λ={lambda}"), &rs, t0), &layers);
                        starts.push(before);
                    }
                    if let Some(c) = check {
                        // 目標モード: λ の代わりに、目標を満たしたままバイト数を減らす。
                        // 目標のモデルがあれば候補を絞るが、残した候補は描画で確かめる
                        let t0 = std::time::Instant::now();
                        let opts = refine::ReduceOpts {
                            lambda: 0.0,
                            local_iters,
                            max_dev: 4.0,
                            lr,
                            oracle: match &goal_net {
                                Some(n) => refine::Oracle::Goal(n, goal_margin),
                                None => refine::Oracle::Render,
                            },
                            bytes: refine::ByteSource::Est,
                            goal: Some(c),
                            memo: Some(&memo),
                        };
                        starts.push(m);
                        let mut rs = refine::ReduceStats::default();
                        let mut best: Option<((f64, usize), refine::Model)> = None;
                        // 同じモデルの出発点 (λ で何も減らなかったとき) は、簡約しても同じ結果になるので、前の結果を使う
                        let mut done: Vec<(String, refine::Model, refine::ReduceStats)> = Vec::new();
                        for mut s in starts {
                            let fp = s.fingerprint();
                            match done.iter().find(|d| d.0 == fp) {
                                Some((_, r, st)) => {
                                    s = r.clone();
                                    rs.add(st);
                                }
                                None => {
                                    let st = refine::reduce(&ctx, &mut s, &opts, None);
                                    rs.add(&st);
                                    c.snap_axis(&ctx, &mut s);
                                    done.push((fp, s.clone(), st));
                                }
                            }
                            let k = (c.excess(&ctx, &s), ctx.svg(&s, prec).len());
                            if best.as_ref().is_none_or(|b| k < b.0) {
                                best = Some((k, s));
                            }
                        }
                        m = best.unwrap().1;
                        layers = m.to_layers();
                        svg = row(&stats(GOAL_STAGE, &rs, t0), &layers);
                    }
                }
                last = Some((layers, svg));
            }
            let (layers, svg) = last.unwrap();
            if goal {
                let m1 = eval::compare(&orig, &render(&svg, w as u32, h as u32), w, h, &goal_pal, 1);
                println!("{}", verdict(&goal_args, &m1));
            }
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
const SPLIT: &str = "val = seed % 5 == 0";
/// 目標のモデルの余裕幅の既定値 (bench-goal で選ぶ)
const GOAL_MARGIN: f64 = 2.0;

fn load_model(path: &std::path::Path) -> mlp::Mlp {
    let net = std::fs::read_to_string(path).map_err(|e| e.to_string()).and_then(|t| mlp::Mlp::load(&t)).and_then(|n| {
        n.check_features(&refine::FEATURE_NAMES)?;
        n.check_targets(&mlp::TARGETS)?;
        Ok(n)
    });
    net.unwrap_or_else(|e| {
        eprintln!("{}: {e}", path.display());
        std::process::exit(1)
    })
}

/// 合成画像 seed..seed+n で簡約を実行し、試した候補を TSV の行にする。
/// 画像 i には λ = LAMBDAS[i % 4] を使う。スレッド数によらず同じ行が同じ順で出る
fn gen_rows(seed: u64, n: usize, size: usize, refine_iters: usize, threads: usize) -> Vec<String> {
    let t0 = std::time::Instant::now();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let rows = par_map(n, threads, |i| {
        let s = seed + i as u64;
        let orig = synth_image(s, size);
        let target = to_target(&orig);
        let mut m = prepare(&orig, size, size, refine_iters, &target);
        let ctx = refine::Ctx { w: size, h: size, target: &target, prec: 1, tol: 1.0 };
        // 画像ごとに λ を変えて、いろいろな状態の候補を集める
        let lambda = LAMBDAS[i % LAMBDAS.len()];
        let opts = refine::ReduceOpts {
            lambda,
            local_iters: 30,
            max_dev: 4.0,
            lr: 0.1,
            oracle: refine::Oracle::Render,
            bytes: refine::ByteSource::Est,
            goal: None,
            memo: None,
        };
        let mut log = Vec::new();
        refine::reduce(&ctx, &mut m, &opts, Some(&mut log));
        let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if k.is_multiple_of(20) {
            eprintln!("  {k}/{n} 枚 ({:.0}s)", t0.elapsed().as_secs_f64());
        }
        log.iter().map(|r| dataset::format_row(s, lambda, r)).collect::<Vec<_>>()
    });
    rows.into_iter().flatten().collect()
}

fn gen_data(out: &std::path::Path, n: usize, seed: u64, size: usize, refine_iters: usize, threads: usize) {
    let t0 = std::time::Instant::now();
    let rows = gen_rows(seed, n, size, refine_iters, threads);
    let mut text = dataset::header() + "\n";
    for r in &rows {
        text += r;
        text.push('\n');
    }
    // 書いたものを契約どおりに読めるか確かめ、照合用の集計を .meta に残す
    let parsed = dataset::parse(&text).expect("書き出したデータが契約を満たさない");
    let sm = dataset::summarize(&parsed);
    std::fs::write(out, &text).unwrap();
    let lambdas: Vec<String> = LAMBDAS.iter().map(|l| l.to_string()).collect();
    let meta = [
        ("schema", dataset::SCHEMA.to_string()),
        ("grain", "描画で確かめた簡約候補 1 件の試行".into()),
        ("key", "seed,lambda,round,cand".into()),
        (
            "source",
            format!(
                "synth::scene(seed, {size}) → fit → refine {refine_iters} 反復 → reduce (oracle=render, local_iters=30。統合・曲線化は丸めた後も測る)"
            ),
        ),
        ("seeds", format!("{seed}..{}", seed + n as u64)),
        ("size", size.to_string()),
        ("refine_iters", refine_iters.to_string()),
        ("lambdas", format!("{} (画像 i に lambdas[i % {}])", lambdas.join(","), LAMBDAS.len())),
        ("features", refine::FEATURE_NAMES.join(",")),
        ("rows", sm.rows.to_string()),
        ("images_with_rows", sm.images.to_string()),
        ("accepted", sm.accepted.to_string()),
        ("sum_dsse", format!("{:.6}", sm.sum_dsse)),
        ("fnv1a64", dataset::fnv1a(text.as_bytes())),
        ("generator", format!("vecfit {}", env!("CARGO_PKG_VERSION"))),
    ];
    let meta_path = meta_path(out);
    std::fs::write(&meta_path, meta.iter().map(|(k, v)| format!("{k}\t{v}\n")).collect::<String>()).unwrap();
    println!(
        "seeds {seed}..{} の {n} 枚 ({} 枚に候補あり) から {} 件 (採用 {}, ΣΔSSE {:.3}) -> {} ({:.0}s)",
        seed + n as u64,
        sm.images,
        sm.rows,
        sm.accepted,
        sm.sum_dsse,
        out.display(),
        t0.elapsed().as_secs_f64()
    );
    println!("-> {}", meta_path.display());
}

fn meta_path(data: &std::path::Path) -> PathBuf {
    PathBuf::from(format!("{}.meta", data.display()))
}

/// seed の集合を、半開区間をカンマで並べた形 "1..5,6..10" にする
fn seed_ranges(seeds: impl Iterator<Item = u64>) -> String {
    let set: std::collections::BTreeSet<u64> = seeds.collect();
    let mut out: Vec<String> = Vec::new();
    let mut it = set.into_iter().peekable();
    while let Some(a) = it.next() {
        let mut b = a + 1;
        while it.peek() == Some(&b) {
            it.next();
            b += 1;
        }
        out.push(format!("{a}..{b}"));
    }
    out.join(",")
}

/// seed_ranges の逆。形式が違えば None
fn parse_seed_ranges(s: &str) -> Option<Vec<(u64, u64)>> {
    s.split(',')
        .map(|r| {
            let (a, b) = r.split_once("..")?;
            Some((a.parse().ok()?, b.parse().ok()?))
        })
        .collect()
}

/// 書き出し先が既にあれば、force が無い限り断る
fn check_new_output(out: &std::path::Path, force: bool) -> Result<(), String> {
    if out.exists() && !force {
        return Err(format!(
            "{} は既にある。別のパスに書いて bench で確かめてから置き換えるか、置き換えてよければ --force を付ける",
            out.display()
        ));
    }
    Ok(())
}

/// 別名で書いてから置き換える。途中で止まっても、書きかけのファイルが元の名前で残らない
fn write_atomic(path: &std::path::Path, bytes: impl AsRef<[u8]>) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

fn train(data: &std::path::Path, out: &std::path::Path, epochs: usize, lr: f64, hidden: &[usize]) {
    let text = std::fs::read_to_string(data).unwrap();
    let rows = dataset::parse(&text).unwrap_or_else(|e| {
        eprintln!("{}: {e}", data.display());
        std::process::exit(1)
    });
    let sm = dataset::summarize(&rows);
    let hash = dataset::fnv1a(text.as_bytes());
    // .meta があれば出どころを表示し、件数と合計を照合する
    let dmeta = std::fs::read_to_string(meta_path(data)).map(|t| dataset::parse_meta(&t)).unwrap_or_default();
    let get = |k: &str| dataset::meta_get(&dmeta, k).unwrap_or("?").to_string();
    println!("データ {} ({}, seeds {}, size {}, refine {})", data.display(), get("schema"), get("seeds"), get("size"), get("refine_iters"));
    println!("  {} 件 / {} 枚 / 採用 {} / ΣΔSSE {:.3} / fnv1a64 {hash}", sm.rows, sm.images, sm.accepted, sm.sum_dsse);
    if !dmeta.is_empty() && (get("rows") != sm.rows.to_string() || get("fnv1a64") != hash) {
        eprintln!("警告: .meta の件数またはハッシュがデータと一致しない (meta: {} 件, {})", get("rows"), get("fnv1a64"));
    }

    // 画像単位で分ける (同じ画像の候補が両方に入ると検証が甘くなる)
    let (va, tr): (Vec<&dataset::Row>, Vec<&dataset::Row>) = rows.iter().partition(|r| r.seed % 5 == 0);
    let imgs = |v: &[&dataset::Row]| v.iter().map(|r| r.seed).collect::<std::collections::HashSet<_>>().len();
    println!("学習 {} 件 ({} 枚) / 検証 {} 件 ({} 枚)  [{SPLIT}]", tr.len(), imgs(&tr), va.len(), imgs(&va));
    if tr.is_empty() || va.is_empty() {
        eprintln!("学習と検証の両方に 1 枚以上の画像が要る ({SPLIT})。seeds の範囲を広げて gen-data し直す");
        std::process::exit(1);
    }
    // 目的変数は mlp::TARGETS の順: 1 手先の (ΔSSE, Δbytes) と、丸めた後の (ΔSSE, Δbytes)
    let target = |r: &dataset::Row| [r.dsse, r.dbytes as f64, r.dsse_rnd, r.dbytes_rnd as f64].map(mlp::y_fwd).to_vec();
    let (xs, ys): (Vec<Vec<f64>>, Vec<Vec<f64>>) = tr.iter().map(|r| (r.x.clone(), target(r))).unzip();
    let (vx, vy): (Vec<Vec<f64>>, Vec<Vec<f64>>) = va.iter().map(|r| (r.x.clone(), target(r))).unzip();
    let train_seed = 7;
    let mut net = mlp::train(&mlp::TARGETS, (&xs, &ys), (&vx, &vy), hidden, epochs, lr, train_seed).unwrap_or_else(|e| {
        eprintln!("学習に失敗したのでモデルを書かない: {e}");
        std::process::exit(1)
    });

    // 評価 1: 目的変数ごとの決定係数
    let each = mlp::mse_each(&net, &vx, &vy);
    let r2: Vec<f64> = (0..each.len())
        .map(|j| {
            let m = vy.iter().map(|y| y[j]).sum::<f64>() / vy.len() as f64;
            1.0 - each[j] / (vy.iter().map(|y| (y[j] - m).powi(2)).sum::<f64>() / vy.len() as f64)
        })
        .collect();
    let base: f64 = each.iter().sum();
    println!();
    for (j, name) in mlp::TARGETS.iter().enumerate() {
        println!("検証: {name:>18}  MSE {:.4}  R² {:.3}", each[j], r2[j]);
    }

    // 評価 2: 局所最適化する候補 (統合・曲線化) の Δbytes の誤差。
    // 最適化前の見積もりと 2 つの予測を、1 手先の実測と丸めた後の実測それぞれと比べる
    let ib = refine::FEATURE_NAMES.iter().position(|&n| n == "dbytes").unwrap();
    let optimized = |r: &dataset::Row| r.kind == "merge" || r.kind == "curve";
    let opt_rows: Vec<&&dataset::Row> = va.iter().filter(|r| optimized(r)).collect();
    let k = opt_rows.len().max(1) as f64;
    println!("\n統合・曲線化 {} 件の Δbytes の誤差 (平均絶対誤差 / 偏り)", opt_rows.len());
    println!("{:>16} {:>18} {:>18}", "", "1 手先の実測と", "丸めた後と");
    type RowFn<'a> = &'a dyn Fn(&dataset::Row) -> f64;
    let estimates: [(&str, RowFn); 3] = [
        ("最適化前の見積もり", &|r| r.x[ib]),
        ("予測 (1 手先)", &|r| mlp::y_inv(net.predict(&r.x)[mlp::OUT_DBYTES])),
        ("予測 (丸めた後)", &|r| mlp::y_inv(net.predict(&r.x)[mlp::OUT_DBYTES_RND])),
    ];
    for (name, f) in estimates {
        let err = |truth: &dyn Fn(&dataset::Row) -> f64| {
            let d: Vec<f64> = opt_rows.iter().map(|r| f(r) - truth(r)).collect();
            format!("{:6.2} / {:+6.2}", d.iter().map(|v| v.abs()).sum::<f64>() / k, d.iter().sum::<f64>() / k)
        };
        println!("{name:>16} {:>18} {:>18}", err(&|r| r.dbytes as f64), err(&|r| r.dbytes_rnd as f64));
    }

    // 評価 3: λ ごとの採否判定。正解は 2 通り: 1 手先の実測 (dsse, dbytes_obs) と、丸めた後の実測 (dsse_rnd, dbytes_rnd)。
    // 判定は ByteSource の 3 通り (見積もり / 1 手先の予測 / 丸めた後の予測)
    println!("\n採否の判定 (採用 = ΔJ < 0)。正解率 / 適合率 / 再現率");
    println!("{:>8} {:>8} {:>22} {:>22}", "λ", "判定", "正解 = 1 手先", "正解 = 丸めた後");
    let score = |truth_pred: &dyn Fn(&dataset::Row) -> (bool, bool)| {
        let (mut tp, mut fp, mut fneg, mut tn) = (0, 0, 0, 0);
        for r in &va {
            match truth_pred(r) {
                (true, true) => tp += 1,
                (false, true) => fp += 1,
                (true, false) => fneg += 1,
                (false, false) => tn += 1,
            }
        }
        let n = (tp + fp + fneg + tn) as f64;
        format!("{:.3} / {:.3} / {:.3}", (tp + tn) as f64 / n, tp as f64 / (tp + fp).max(1) as f64, tp as f64 / (tp + fneg).max(1) as f64)
    };
    use refine::ByteSource;
    let sources = [("見積もり", ByteSource::Est), ("1 手先", ByteSource::Pred), ("丸め後", ByteSource::Rnd)];
    let gap = |r: &dataset::Row, src: ByteSource, lambda: f64| {
        refine::predicted_gap(&net, &r.x, r.x[ib], if optimized(r) { src } else { ByteSource::Est }, lambda)
    };
    for lambda in [0.01, 0.05, 0.2] {
        let obs = |r: &dataset::Row| r.dsse + lambda * (r.dbytes as f64) < 0.0;
        let rnd = |r: &dataset::Row| r.dsse_rnd + lambda * (r.dbytes_rnd as f64) < 0.0;
        for (i, &(name, src)) in sources.iter().enumerate() {
            let pred = |r: &dataset::Row| gap(r, src, lambda) < 0.0;
            let label = if i == 0 { lambda.to_string() } else { String::new() };
            println!("{label:>8} {name:>8} {:>22} {:>22}", score(&|r| (obs(r), pred(r))), score(&|r| (rnd(r), pred(r))));
        }
    }
    // 統合・曲線化で、1 手先と丸めた後とで正解が入れ替わる割合 (記録時の λ)
    let flips = opt_rows
        .iter()
        .filter(|r| (r.dsse + r.lambda * (r.dbytes as f64) < 0.0) != (r.dsse_rnd + r.lambda * (r.dbytes_rnd as f64) < 0.0))
        .count();
    println!("統合・曲線化で 1 手先と丸めた後の正解が入れ替わる行: {flips} / {} (記録時の λ)", opt_rows.len());

    // 特徴量の重要度 (並べ替え重要度): 1 列だけ検証データ内でずらしたとき MSE がどれだけ悪化するか
    println!("\n特徴量の重要度 (列をずらしたときの検証 MSE の増加)");
    let nf = refine::FEATURE_NAMES.len();
    // 検証データの行の置換 (乱数で固定)。全列に同じ置換を使う
    let perm = {
        let mut rng = quantize::Rng(13);
        let mut p: Vec<usize> = (0..vx.len()).collect();
        for i in (1..p.len()).rev() {
            p.swap(i, (rng.next() % (i as u64 + 1)) as usize);
        }
        p
    };
    let mut imp: Vec<(f64, &str)> = (0..nf)
        .map(|j| {
            let px: Vec<Vec<f64>> = (0..vx.len())
                .map(|i| {
                    let mut x = vx[i].clone();
                    x[j] = vx[perm[i]][j];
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

    let hidden_s: Vec<String> = hidden.iter().map(|h| h.to_string()).collect();
    net.features = refine::FEATURE_NAMES.iter().map(|s| s.to_string()).collect();
    net.meta = vec![
        ("data".into(), data.file_name().unwrap().to_string_lossy().into_owned()),
        ("data_schema".into(), get("schema")),
        ("data_seeds".into(), get("seeds")),
        // bench の重なり検査に使う。.meta ではなく、実際に学習に使った行から求める
        ("train_seeds".into(), seed_ranges(tr.iter().map(|r| r.seed))),
        ("data_size".into(), get("size")),
        ("data_rows".into(), sm.rows.to_string()),
        ("data_fnv1a64".into(), hash),
        ("split".into(), SPLIT.into()),
        ("hidden".into(), hidden_s.join(",")),
        ("epochs".into(), epochs.to_string()),
        ("lr".into(), lr.to_string()),
        ("train_seed".into(), train_seed.to_string()),
        ("val_rows".into(), va.len().to_string()),
        ("val_mse".into(), format!("{base:.4}")),
        ("val_r2".into(), r2.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(",")),
    ];
    write_atomic(out, net.save()).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    println!("-> {}", out.display());
}

/// bench の 1 方式・1 画像の結果
struct Run {
    j: f64,
    sse: f64,
    bytes: usize,
    secs: f64,
    /// 描画で確かめた候補の数
    tried: usize,
    /// 予測した候補の数
    predicted: usize,
}

#[allow(clippy::too_many_arguments)]
fn bench(model: &std::path::Path, n: usize, seed: u64, size: usize, lambda: f64, refine_iters: usize, threads: usize, extra: &[PathBuf]) {
    let net = load_model(model);
    // 学習に使った画像と重なっていないか (重なると汎化を測れない)
    let meta = |k: &str| dataset::meta_get(&net.meta, k).unwrap_or("?").to_string();
    println!("モデル {} (学習データ: {} 件, fnv1a64 {})", model.display(), meta("data_rows"), meta("data_fnv1a64"));
    println!("評価: 合成画像 seeds {seed}..{} (size {size}, refine {refine_iters}) と実画像 {} 枚", seed + n as u64, extra.len());
    match parse_seed_ranges(&meta("train_seeds")) {
        Some(rs) if rs.iter().any(|&(a, b)| seed < b && a < seed + n as u64) => {
            println!("警告: 評価用の seeds が学習に使った seeds と重なっている")
        }
        Some(_) => {}
        None => println!("注意: モデルに train_seeds が無いので、学習データとの重なりを確かめられない"),
    }
    // 方式と、統合・曲線化の予測 ΔJ の作り方 (見積もり / 1 手先の予測 / 丸めた後の予測)
    use refine::ByteSource::{Est, Pred, Rnd};
    let modes = [
        ("render", None, Est),
        ("filter δ=0", Some(0.0), Est),
        ("filter δ=1", Some(1.0), Est),
        ("trust", None, Est),
        ("filter δ=1 1手先", Some(1.0), Pred),
        ("trust 1手先", None, Pred),
        ("filter δ=1 丸め後", Some(1.0), Rnd),
        ("trust 丸め後", None, Rnd),
    ];
    let names: Vec<&str> = modes.iter().map(|m| m.0).collect();
    // 各画像: 方式ごとに (J, SSE, bytes, 秒, 描画確認数, 予測数)
    let total = n + extra.len();
    let res = par_map(total, threads, |i| {
        let (orig, w, h) = if i < n { (synth_image(seed + i as u64, size), size, size) } else { read_image(&extra[i - n]) };
        let target = to_target(&orig);
        let m0 = prepare(&orig, w, h, refine_iters, &target);
        let ctx = refine::Ctx { w, h, target: &target, prec: 1, tol: 1.0 };
        let j0 = ctx.objective(&m0, lambda);
        let rows: Vec<Run> = (0..names.len())
            .map(|mode| {
                let (name, margin, bytes) = modes[mode];
                let oracle = match margin {
                    _ if name == "render" => refine::Oracle::Render,
                    Some(d) => refine::Oracle::Filter(&net, d),
                    None => refine::Oracle::Trust(&net),
                };
                let opts = refine::ReduceOpts { lambda, local_iters: 30, max_dev: 4.0, lr: 0.1, oracle, bytes, goal: None, memo: None };
                let mut m = m0.clone();
                let t0 = std::time::Instant::now();
                let st = refine::reduce(&ctx, &mut m, &opts, None);
                let secs = t0.elapsed().as_secs_f64();
                refine::snap_axis(&mut m);
                let (j, sse, bytes) = ctx.objective(&m, lambda);
                Run { j, sse, bytes, secs, tried: st.tried, predicted: st.predicted }
            })
            .collect();
        (j0, (w * h) as f64, rows)
    });
    let psnr_of = |sse: f64, npx: f64| 10.0 * (npx * 3.0 / sse.max(1e-12)).log10();
    let report = |label: &str, idx: &[usize]| {
        println!("\n{label} ({} 枚, λ={lambda})", idx.len());
        println!("{:>16} {:>10} {:>9} {:>9} {:>8} {:>9} {:>7}", "方式", "J 平均", "bytes", "PSNR", "秒", "描画確認", "予測");
        let base = idx.iter().map(|&i| res[i].0.0).sum::<f64>() / idx.len() as f64;
        let bbytes = idx.iter().map(|&i| res[i].0.2 as f64).sum::<f64>() / idx.len() as f64;
        let bpsnr = idx.iter().map(|&i| psnr_of(res[i].0.1, res[i].1)).sum::<f64>() / idx.len() as f64;
        println!("{:>16} {:>10.2} {:>9.1} {:>9.2} {:>8} {:>9} {:>7}", "(簡約前)", base, bbytes, bpsnr, "-", "-", "-");
        for (mode, name) in names.iter().enumerate() {
            let k = idx.len() as f64;
            let avg = |f: &dyn Fn(&Run, f64) -> f64| idx.iter().map(|&i| f(&res[i].2[mode], res[i].1)).sum::<f64>() / k;
            println!(
                "{:>16} {:>10.2} {:>9.1} {:>9.2} {:>8.2} {:>9.1} {:>7.1}",
                name,
                avg(&|r, _| r.j),
                avg(&|r, _| r.bytes as f64),
                avg(&|r, npx| psnr_of(r.sse, npx)),
                avg(&|r, _| r.secs),
                avg(&|r, _| r.tried as f64),
                avg(&|r, _| r.predicted as f64)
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

/// 指標の表示用の行: (見出し, 値の書き方)
const METRIC_ROWS: [(&str, &str); 13] = [
    ("再現度 (ΔE00 ≤ 2 の画素)", "pct"),
    ("はっきり違う (ΔE00 > 10)", "pct"),
    ("ΔE00 平均", "f2"),
    ("  差の見える画素の ΔE00 平均", "f2"),
    ("PSNR [dB]", "f2"),
    ("SSIM", "f4"),
    ("輪郭の F 値", "f3"),
    ("  適合率", "f3"),
    ("  再現率", "f3"),
    ("輪郭のずれ 平均 [px]", "f3"),
    ("輪郭のずれ 最大 [px]", "f2"),
    ("色ラベルの一致", "pct"),
    ("色ごとの面積のずれ", "pct"),
];

fn fmt_metric(v: f64, how: &str) -> String {
    match how {
        "pct" => format!("{:.2}%", v * 100.0),
        "f2" => format!("{v:.2}"),
        "f3" => format!("{v:.3}"),
        _ => format!("{v:.4}"),
    }
}

/// 正解の画像から、色ラベル用の代表色を作る (ベクタ化と同じ k = 8)
fn eval_palette(truth: &[[u8; 3]]) -> Vec<[u8; 3]> {
    quantize::kmeans(truth, 8, 30, 1).palette
}

/// 元の SVG と出力 SVG を scale 倍で描画して比べる (輪郭の許容は元の 1 画素、ずれは元の画素単位)
fn compare_scaled(reference: &str, svg: &str, w: usize, h: usize, scale: usize, palette: Option<&[[u8; 3]]>) -> eval::Metrics {
    let (sw, sh) = (w * scale, h * scale);
    let truth = render(reference, sw as u32, sh as u32);
    let out = render(svg, sw as u32, sh as u32);
    let pal = palette.map(|p| p.to_vec()).unwrap_or_else(|| eval_palette(&truth));
    eval::compare(&truth, &out, sw, sh, &pal, scale)
}

fn eval_one(
    image: &std::path::Path,
    svg_path: &std::path::Path,
    reference: Option<&std::path::Path>,
    scale: usize,
    heatmap: Option<&std::path::Path>,
    goal: &eval::Goal,
) {
    let (orig, w, h) = read_image(image);
    let svg = std::fs::read_to_string(svg_path).expect("read svg");
    let out = render(&svg, w as u32, h as u32);
    let m1 = eval::compare(&orig, &out, w, h, &eval_palette(&orig), 1);
    let reference = reference.map(|p| (p, std::fs::read_to_string(p).expect("read reference svg")));
    let ms = reference.as_ref().map(|(_, r)| compare_scaled(r, &svg, w, h, scale, None));

    println!("{} ({w}x{h}) と {} を比べる", image.display(), svg_path.display());
    let img_bytes = std::fs::metadata(image).map(|m| m.len() as usize).unwrap_or(0);
    println!(
        "  サイズ: SVG {} B (gzip {} B)。入力画像のファイル {} B の {:.1}%",
        svg.len(),
        gzip_len(&svg),
        img_bytes,
        100.0 * svg.len() as f64 / img_bytes.max(1) as f64
    );
    if let Some((p, r)) = &reference {
        println!(
            "  元の SVG {}: {} B (gzip {} B)。出力はその {:.1}%",
            p.display(),
            r.len(),
            gzip_len(r),
            100.0 * svg.len() as f64 / r.len().max(1) as f64
        );
    }
    print!("\n{:<28} {:>14}", "指標", "元画像と (1×)");
    if ms.is_some() {
        print!(" {:>18}", format!("元の SVG と ({scale}×)"));
    }
    println!();
    for (i, (name, how)) in METRIC_ROWS.iter().enumerate() {
        print!("{name:<28} {:>14}", fmt_metric(m1.fields()[i].1, how));
        if let Some(ms) = &ms {
            print!(" {:>18}", fmt_metric(ms.fields()[i].1, how));
        }
        println!();
    }
    if let Some(hp) = heatmap {
        let hm = eval::heatmap(&orig, &eval::de_map(&orig, &out));
        image::RgbImage::from_raw(w as u32, h as u32, hm.concat()).unwrap().save(hp).unwrap();
        println!("-> {} (誤差の分布図。ΔE00 が 2 を超える画素ほど赤い)", hp.display());
    }
    println!("\n目標: {}\n{}", goal_text(goal), verdict(goal, &m1));
}

fn verdict(g: &eval::Goal, m: &eval::Metrics) -> String {
    let v = g.violations(m);
    if v.is_empty() { "目標: 達成".into() } else { format!("目標: 未達 ({})", v.join("、")) }
}

struct EvalSetOpts {
    n: usize,
    seed: u64,
    size: usize,
    refine_iters: usize,
    lambdas: Vec<f64>,
    scale: usize,
    threads: usize,
    extra: Vec<String>,
    tsv: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    goal_net: Option<mlp::Mlp>,
    /// 線画を stroke で表した段階 (名前の末尾が STROKE_SUFFIX) も並べる
    strokes: bool,
    goal: eval::Goal,
}

/// eval-set の 1 画像・1 段階の結果
#[derive(Clone)]
struct StageEval {
    stage: String,
    svg: String,
    bytes: usize,
    gzip: usize,
    /// 元画像 (入力の画素) との比較
    m1: eval::Metrics,
    /// 元の SVG との、拡大しての比較 (元の SVG があるときだけ)
    ms: Option<eval::Metrics>,
}

/// 1 枚を fit → refine → reduce (λ ごと) まで進め、各段階の SVG を評価する
fn eval_image(orig: &[[u8; 3]], w: usize, h: usize, reference: Option<&str>, o: &EvalSetOpts) -> Vec<StageEval> {
    let target = to_target(orig);
    let palette = eval_palette(orig);
    // 拡大した元の SVG の代表色は、段階によらず同じなので 1 回だけ作る
    let pal_s = reference.map(|r| eval_palette(&render(r, (w * o.scale) as u32, (h * o.scale) as u32)));
    let judge = |stage: String, svg: String| {
        let out = render(&svg, w as u32, h as u32);
        StageEval {
            stage,
            bytes: svg.len(),
            gzip: gzip_len(&svg),
            m1: eval::compare(orig, &out, w, h, &palette, 1),
            ms: reference.map(|r| compare_scaled(r, &svg, w, h, o.scale, pal_s.as_deref())),
            svg,
        }
    };
    let ctx = refine::Ctx { w, h, target: &target, prec: 1, tol: 1.0 };
    let pre = eval::TruthPre::new(orig, w, h, &palette);
    let goal = refine::GoalCheck { truth: orig, palette: &palette, goal: o.goal, pre: &pre };
    let fills = fit_default(orig, w, h, None);
    let mut res = eval_stages(&ctx, (&fills, None), &goal, &o.lambdas, o, "", &judge);
    // --strokes: 線画を stroke で表した段階を、塗りの段階の後ろに並べる (λ ごとの結果は目標モードの出発点にだけ使う)。
    // 目標モードは、線と塗りの残りに分けた成分も含めたレイヤから始める (成分ごと塗りに戻すのと比べるため)。
    // 線画が見つからなければ塗りと同じ結果になるので、計算し直さずに名前だけ変える
    if o.strokes {
        let lines = fit_default(orig, w, h, Some(stroke::StrokeOpts::default()));
        let parts = fit_default(orig, w, h, Some(stroke::StrokeOpts { partial: true, ..Default::default() }));
        let parts = parts.iter().any(|l| !l.groups.is_empty()).then_some(parts.as_slice());
        let stages = if parts.is_none() && lines.iter().all(|l| l.strokes.is_empty()) {
            res.iter()
                .filter(|s| !s.stage.starts_with("reduce λ="))
                .map(|s| StageEval { stage: format!("{} {STROKE_SUFFIX}", s.stage), ..s.clone() })
                .collect()
        } else {
            eval_stages(&ctx, (&lines, parts), &goal, &o.lambdas, o, STROKE_SUFFIX, &judge)
        };
        res.extend(stages);
    }
    res
}

/// 線画を stroke で表した段階 (eval-set --strokes) の名前の末尾
const STROKE_SUFFIX: &str = "線";

/// fit → refine → λ ごとの簡約 → 目標モードの簡約を進めて、段階ごとに採点する。suffix は段階の名前の末尾。
/// layers の 2 つ目があれば、それを refine したものも目標モードの出発点にする
fn eval_stages(
    ctx: &refine::Ctx,
    (layers, goal_layers): (&[Layer], Option<&[Layer]>),
    goal: &refine::GoalCheck,
    lambdas: &[f64],
    o: &EvalSetOpts,
    suffix: &str,
    judge: &dyn Fn(String, String) -> StageEval,
) -> Vec<StageEval> {
    let name = |s: &str| if suffix.is_empty() { s.to_string() } else { format!("{s} {suffix}") };
    // 候補の試行の結果は、この画像のすべての簡約 (λ ごと、目標モード、予測で絞るもの) で共有する (refine::TrialMemo)
    let memo = refine::TrialMemo::default();
    let (w, h) = (ctx.w, ctx.h);
    let mut res = vec![judge(name("fit"), to_svg(layers, w, h, 1, 1.0))];
    let mut m = refine::Model::from_layers(layers);
    refine::optimize(ctx, &mut m, o.refine_iters, 0.1, true, false, None);
    refine::snap_axis(&mut m);
    res.push(judge(name("refine"), ctx.svg(&m, 1)));
    // 目標モードの出発点: refine の結果、線と塗りの残りに分けて refine したもの、λ ごとの結果。
    // 簡約は貪欲で、どこから始めるかで結果が変わる ((はみ出し, bytes) が小さい出発点ほど良いとは限らない) ので、
    // すべてから簡約して (はみ出し, bytes) が最も小さいものを採る
    let mut starts = vec![m.clone()];
    if let Some(gl) = goal_layers {
        let mut mg = refine::Model::from_layers(gl);
        refine::optimize(ctx, &mut mg, o.refine_iters, 0.1, true, false, None);
        refine::snap_axis(&mut mg);
        starts.push(mg);
    }
    for &lambda in lambdas {
        let mut mr = m.clone();
        let opts = refine::ReduceOpts {
            lambda,
            local_iters: 30,
            max_dev: 4.0,
            lr: 0.1,
            oracle: refine::Oracle::Render,
            bytes: refine::ByteSource::Est,
            goal: None,
            memo: Some(&memo),
        };
        refine::reduce(ctx, &mut mr, &opts, None);
        refine::snap_axis(&mut mr);
        // 線の段階の λ ごとの結果は出発点にだけ使う (λ 探索は塗りの手法なので、段階としては並べない)
        if suffix.is_empty() {
            res.push(judge(name(&format!("reduce λ={lambda}")), ctx.svg(&mr, 1)));
        }
        starts.push(mr);
    }
    // 同じモデルの出発点は、簡約しても同じ結果になるので 1 つにする (λ で何も減らなかったときなど)。
    // 最も良いものを選ぶときは同じ値なら先のものを採るので、後の重なりを除いても選ぶモデルは変わらない
    let mut seen = std::collections::HashSet::new();
    starts.retain(|m| seen.insert(m.fingerprint()));
    // 目標モード: λ の代わりに、目標を満たしたままバイト数を減らす。
    // 目標のモデルがあれば、同じ出発点から予測で候補を絞ったものも並べる
    let key = |m: &refine::Model| (goal.excess(ctx, m), ctx.svg(m, 1).len());
    let oracles = std::iter::once((GOAL_STAGE, refine::Oracle::Render))
        .chain(o.goal_net.as_ref().map(|n| (GOAL_PRED_STAGE, refine::Oracle::Goal(n, GOAL_MARGIN))));
    for (stage, oracle) in oracles {
        let opts = refine::ReduceOpts {
            lambda: 0.0,
            local_iters: 30,
            max_dev: 4.0,
            lr: 0.1,
            oracle,
            bytes: refine::ByteSource::Est,
            goal: Some(*goal),
            memo: Some(&memo),
        };
        let best = starts
            .iter()
            .map(|s| {
                let mut m = s.clone();
                refine::reduce(ctx, &mut m, &opts, None);
                goal.snap_axis(ctx, &mut m);
                (key(&m), m)
            })
            .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap())
            .unwrap();
        res.push(judge(name(stage), ctx.svg(&best.1, 1)));
    }
    res
}

const GOAL_STAGE: &str = "reduce 目標";
/// 目標モードの簡約を、目標のモデルの予測で絞ったもの (eval-set --goal-model)
const GOAL_PRED_STAGE: &str = "reduce 目標 予測";
/// λ ごとの出力から、画像ごとに目標を満たす最小のものを選ぶ手法 (λ を画像ごとに探したことに当たる)
const LAMBDA_SEARCH: &str = "reduce λ 探索";

/// 評価する画像: (名前, 画素, 幅, 高さ, 元の SVG)
type EvalItem = (String, Vec<[u8; 3]>, usize, usize, Option<String>);

fn eval_set(o: &EvalSetOpts) {
    let mut items: Vec<EvalItem> = (0..o.n)
        .map(|i| {
            let seed = o.seed + i as u64;
            (format!("synth:{seed}"), synth_image(seed, o.size), o.size, o.size, Some(synth::scene(seed, o.size)))
        })
        .collect();
    for e in &o.extra {
        let (img, reference) = match e.split_once('=') {
            Some((a, b)) => (a, Some(std::fs::read_to_string(b).unwrap_or_else(|err| panic!("{b}: {err}")))),
            None => (e.as_str(), None),
        };
        let (px, w, h) = read_image(std::path::Path::new(img));
        items.push((img.to_string(), px, w, h, reference));
    }
    if items.is_empty() {
        eprintln!("評価する画像が無い。--n を 1 以上にするか、--extra で画像を渡して");
        std::process::exit(2);
    }
    println!(
        "評価: 合成画像 seeds {}..{} (size {}, refine {}) と実画像 {} 枚。λ = {:?}、拡大 {}×",
        o.seed,
        o.seed + o.n as u64,
        o.size,
        o.refine_iters,
        o.extra.len(),
        o.lambdas,
        o.scale
    );
    let t0 = std::time::Instant::now();
    let res = par_map(items.len(), o.threads, |i| {
        let (_, px, w, h, r) = &items[i];
        eval_image(px, *w, *h, r.as_deref(), o)
    });
    println!("({:.0}s)", t0.elapsed().as_secs_f64());

    let header = format!(
        "{:<14} {:>7} {:>6} {:>8} {:>8} {:>7} {:>7} {:>7} {:>7} {:>8} {:>8} {:>6}",
        "段階", "bytes", "gzip", "元SVG比", "再現度", "ΔE平均", "SSIM", "輪郭ずれ", "ラベル", "拡大再現", "拡大ずれ", "目標"
    );
    let row = |label: &str, rs: &[(&StageEval, Option<usize>)]| {
        let k = rs.len() as f64;
        let avg = |f: &dyn Fn(&StageEval) -> f64| rs.iter().map(|(s, _)| f(s)).sum::<f64>() / k;
        let ratio: Vec<f64> = rs.iter().filter_map(|(s, rb)| rb.map(|b| s.bytes as f64 / b as f64)).collect();
        let scaled: Vec<&eval::Metrics> = rs.iter().filter_map(|(s, _)| s.ms.as_ref()).collect();
        let savg = |f: &dyn Fn(&eval::Metrics) -> f64| {
            if scaled.is_empty() { None } else { Some(scaled.iter().map(|m| f(m)).sum::<f64>() / scaled.len() as f64) }
        };
        let pass = rs.iter().filter(|(s, _)| o.goal.passes(&s.m1)).count();
        println!(
            "{label:<14} {:>7.0} {:>6.0} {:>8} {:>7.2}% {:>7.2} {:>7.4} {:>8} {:>6.2}% {:>8} {:>8} {:>6}",
            avg(&|s| s.bytes as f64),
            avg(&|s| s.gzip as f64),
            if ratio.is_empty() { "-".to_string() } else { format!("{:.0}%", 100.0 * ratio.iter().sum::<f64>() / ratio.len() as f64) },
            100.0 * avg(&|s| s.m1.repro),
            avg(&|s| s.m1.de_mean),
            avg(&|s| s.m1.ssim),
            format!("{:.3}px", avg(&|s| s.m1.edge_dist)),
            100.0 * avg(&|s| s.m1.label_agree),
            savg(&|m| m.repro).map_or("-".into(), |v| format!("{:.2}%", 100.0 * v)),
            savg(&|m| m.edge_dist).map_or("-".into(), |v| format!("{v:.3}px")),
            format!("{pass}/{}", rs.len()),
        );
    };
    let ref_bytes: Vec<Option<usize>> = items.iter().map(|it| it.4.as_ref().map(|r| r.len())).collect();
    let nstage = res.first().map_or(0, |r| r.len());
    if o.n > 0 {
        println!("\n合成画像 {} 枚の平均 (拡大は元の SVG を {}× で描画して比べたもの)", o.n, o.scale);
        println!("{header}");
        for (st, first) in res[0].iter().enumerate() {
            let rs: Vec<(&StageEval, Option<usize>)> = (0..o.n).map(|i| (&res[i][st], ref_bytes[i])).collect();
            row(&first.stage, &rs);
        }
        // 塗りの最後の段階で、再現度が低い画像 (どこで崩れるかを見るため)
        let last = res[0].iter().rposition(|s| !s.stage.ends_with(STROKE_SUFFIX)).unwrap_or(nstage - 1);
        let mut worst: Vec<usize> = (0..o.n).collect();
        worst.sort_by(|&a, &b| res[a][last].m1.repro.partial_cmp(&res[b][last].m1.repro).unwrap());
        let names: Vec<String> = worst.iter().take(3).map(|&i| format!("{} ({:.2}%)", items[i].0, 100.0 * res[i][last].m1.repro)).collect();
        println!("{} で再現度が低い画像: {}", res[0][last].stage, names.join(", "));
    }
    for i in o.n..items.len() {
        println!("\n{}{}", items[i].0, if items[i].4.is_some() { " (元の SVG あり)" } else { "" });
        println!("{header}");
        for s in &res[i] {
            row(&s.stage, &[(s, ref_bytes[i])]);
        }
    }

    // 目標による採点 (score コマンドと同じ集計)。元の SVG も 1 つの手法として並べる
    let mut entries = Vec::new();
    for (i, rs) in res.iter().enumerate() {
        let name = &items[i].0;
        if let Some(r) = &items[i].4 {
            let (px, w, h) = (&items[i].1, items[i].2, items[i].3);
            let m = eval::compare(px, &render(r, w as u32, h as u32), w, h, &eval_palette(px), 1);
            entries.push(ScoreEntry { method: REFERENCE.into(), image: name.clone(), bytes: r.len(), gzip: gzip_len(r), m: Some(m) });
        }
        for s in rs {
            let e = ScoreEntry { method: s.stage.clone(), image: name.clone(), bytes: s.bytes, gzip: s.gzip, m: Some(s.m1.clone()) };
            if s.stage.starts_with("reduce λ=") {
                entries.push(ScoreEntry { method: LAMBDA_SEARCH.into(), ..e.clone() });
            }
            entries.push(e);
        }
    }
    println!();
    report_score(&entries, &o.goal);

    if let Some(dir) = &o.out_dir {
        let config = format!(
            "合成画像 seeds {}..{} (size {}, refine {}) と実画像 {} 枚。λ = {:?}{}",
            o.seed,
            o.seed + o.n as u64,
            o.size,
            o.refine_iters,
            o.extra.len(),
            o.lambdas,
            if o.goal_net.is_some() { format!("、目標のモデルの余裕幅 {GOAL_MARGIN}") } else { String::new() }
        ) + if o.strokes {
            "。「線」の付いた段階は、線画を stroke で表したもの (λ ごとの段階は省く)"
        } else {
            ""
        };
        write_eval_dir(dir, &items, &res, &o.goal, &config);
    }
    if let Some(path) = &o.tsv {
        let names: Vec<&str> = eval::Metrics::fields(&res[0][0].m1).iter().map(|f| f.0).collect();
        let mut text = format!(
            "image\tstage\tbytes\tgzip\tref_bytes\t{}\t{}\n",
            names.join("\t"),
            names.iter().map(|n| format!("scaled_{n}")).collect::<Vec<_>>().join("\t")
        );
        for (i, rs) in res.iter().enumerate() {
            for s in rs {
                let v1: Vec<String> = s.m1.fields().iter().map(|f| format!("{:.6}", f.1)).collect();
                let vs: Vec<String> = match &s.ms {
                    Some(m) => m.fields().iter().map(|f| format!("{:.6}", f.1)).collect(),
                    None => vec![String::new(); names.len()],
                };
                text += &format!(
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                    items[i].0,
                    s.stage,
                    s.bytes,
                    s.gzip,
                    ref_bytes[i].map_or(String::new(), |b| b.to_string()),
                    v1.join("\t"),
                    vs.join("\t")
                );
            }
        }
        std::fs::write(path, text).unwrap();
        println!("-> {}", path.display());
    }
}

/// 元の SVG (合成画像の正解) を手法として採点するときの名前
const REFERENCE: &str = "元の SVG";

/// 入力画像・元の SVG・段階ごとの出力 SVG・誤差の分布図と、score 用の manifest.tsv、目視用の index.html を書き出す
fn write_eval_dir(dir: &std::path::Path, items: &[EvalItem], res: &[Vec<StageEval>], goal: &eval::Goal, config: &str) {
    let slug = |s: &str| -> String {
        let t: String = s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' }).collect();
        t.trim_matches('_').to_string()
    };
    let write = |rel: &str, bytes: &[u8]| {
        let p = dir.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, bytes).unwrap();
    };
    // 使い回したディレクトリで途中で止まっても、古い manifest が新旧の混ざったファイルを指さないよう、先に消す
    let path = dir.join("manifest.tsv");
    match std::fs::remove_file(&path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => panic!("{}: {e}", path.display()),
        _ => {}
    }
    let mut manifest = String::from("method\timage\tsvg\n");
    let mut used = std::collections::HashSet::new();
    let mut shown = Vec::new();
    // 誤差の分布図 (元画像と 1× で比べた ΔE00) を書き、目視用の 1 枚分にまとめる
    let panel = |stage: &str, rel: String, svg: &str, px: &[[u8; 3]], w: usize, h: usize, m: &eval::Metrics| {
        let out = render(svg, w as u32, h as u32);
        let heat = format!("heat/{}", rel.replace(".svg", ".png"));
        let hm = eval::heatmap(px, &eval::de_map(px, &out));
        std::fs::create_dir_all(dir.join(&heat).parent().unwrap()).unwrap();
        image::RgbImage::from_raw(w as u32, h as u32, hm.concat()).unwrap().save(dir.join(&heat)).unwrap();
        report::Panel {
            stage: stage.to_string(),
            svg: rel,
            heat,
            bytes: svg.len(),
            gzip: gzip_len(svg),
            m: m.clone(),
            pass: goal.passes(m),
            violations: goal.violations(m),
        }
    };
    for (i, (name, px, w, h, reference)) in items.iter().enumerate() {
        let base = slug(std::path::Path::new(name).file_stem().and_then(|s| s.to_str()).unwrap_or(name));
        let base = if base.is_empty() { format!("img{i}") } else { base };
        // 別のディレクトリの同じ名前の画像が上書きし合わないよう、重なったら番号を付ける
        let base = if used.insert(base.clone()) { base } else { format!("{base}-{i}") };
        used.insert(base.clone());
        let img = format!("images/{base}.png");
        std::fs::create_dir_all(dir.join("images")).unwrap();
        image::RgbImage::from_raw(*w as u32, *h as u32, px.concat()).unwrap().save(dir.join(&img)).unwrap();
        let mut entry = report::ImageEntry { name: name.clone(), input: img.clone(), w: *w, h: *h, reference: None, outputs: Vec::new() };
        if let Some(r) = reference {
            let rel = format!("reference/{base}.svg");
            write(&rel, r.as_bytes());
            manifest += &format!("{REFERENCE}\t{img}\t{rel}\n");
            let m = eval::compare(px, &render(r, *w as u32, *h as u32), *w, *h, &eval_palette(px), 1);
            entry.reference = Some(panel(REFERENCE, rel, r, px, *w, *h, &m));
        }
        for s in &res[i] {
            let rel = format!(
                "{}/{base}.svg",
                slug(&s.stage.replace("λ=", "l").replace("目標", "goal").replace("予測", "pred").replace(STROKE_SUFFIX, "line"))
            );
            write(&rel, s.svg.as_bytes());
            entry.outputs.push(panel(&s.stage, rel.clone(), &s.svg, px, *w, *h, &s.m1));
            manifest += &format!("{}\t{img}\t{rel}\n", s.stage);
            // λ 探索は、λ ごとの出力を 1 つの手法の候補としてまとめたもの
            if s.stage.starts_with("reduce λ=") {
                manifest += &format!("{LAMBDA_SEARCH}\t{img}\t{rel}\n");
            }
        }
        shown.push(entry);
    }
    let html = report::index_html(&report::Report { goal: goal_text(goal), config: config.to_string(), images: shown });
    write_atomic(&dir.join("index.html"), html).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    // 書きかけの manifest を読まれないよう、別名で書いてから置き換える
    write_atomic(&path, manifest).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    println!("-> {} (vecfit score {} で採点し直せる。目視は {})", dir.display(), path.display(), dir.join("index.html").display());
}

/// 採点する出力 1 つ。m は元画像と 1× で比べた結果 (SVG が読めなければ None)
#[derive(Clone)]
struct ScoreEntry {
    method: String,
    image: String,
    bytes: usize,
    gzip: usize,
    m: Option<eval::Metrics>,
}

/// 手法 1 つの採点結果
struct MethodScore {
    method: String,
    /// 画像ごと: 目標を満たした出力のうち最小のもの (bytes, gzip)、満たさなければ None
    best: Vec<Option<(usize, usize)>>,
    /// 満たさなかった画像の理由
    fails: Vec<(String, String)>,
}

/// 手法ごとに、画像ごとの「目標を満たす最小の出力」を選ぶ。画像は全手法の和集合で、出力の無い画像は未達
fn score_methods(entries: &[ScoreEntry], goal: &eval::Goal) -> (Vec<String>, Vec<MethodScore>) {
    let mut images: Vec<String> = Vec::new();
    let mut methods: Vec<String> = Vec::new();
    for e in entries {
        if !images.contains(&e.image) {
            images.push(e.image.clone());
        }
        if !methods.contains(&e.method) {
            methods.push(e.method.clone());
        }
    }
    let scores = methods
        .into_iter()
        .map(|method| {
            let mut best = Vec::new();
            let mut fails = Vec::new();
            for img in &images {
                let rows: Vec<&ScoreEntry> = entries.iter().filter(|e| e.method == method && &e.image == img).collect();
                let ok = rows.iter().filter(|e| e.m.as_ref().is_some_and(|m| goal.passes(m))).min_by_key(|e| (e.bytes, e.gzip));
                best.push(ok.map(|e| (e.bytes, e.gzip)));
                if ok.is_none() {
                    // 理由は、満たさない条件が最も少ない出力のもの
                    let why = rows
                        .iter()
                        .map(|e| match &e.m {
                            Some(m) => goal.violations(m),
                            None => vec!["SVG を描画できない".to_string()],
                        })
                        .min_by_key(|v| v.len())
                        .map_or("出力なし".to_string(), |v| v.join("、"));
                    fails.push((img.clone(), why));
                }
            }
            MethodScore { method, best, fails }
        })
        .collect();
    (images, scores)
}

fn report_score(entries: &[ScoreEntry], goal: &eval::Goal) -> Vec<MethodScore> {
    let (images, scores) = score_methods(entries, goal);
    let n = images.len();
    // すべての手法が目標を満たした画像 (ここでのバイト数だけが手法どうしで公平に比べられる)
    let common: Vec<usize> = (0..n).filter(|&i| scores.iter().all(|s| s.best[i].is_some())).collect();
    let mean = |v: &[usize]| if v.is_empty() { None } else { Some(v.iter().sum::<usize>() as f64 / v.len() as f64) };
    let passed = |s: &MethodScore| -> Vec<(usize, usize)> { s.best.iter().flatten().copied().collect() };
    // 基準: 達成が最も多い手法 (同数ならバイト数の平均が小さい方)。各手法と、両方が達成した画像だけで比べる
    let leader = scores.iter().min_by(|a, b| {
        let (pa, pb) = (passed(a), passed(b));
        let (ma, mb) = (mean(&pa.iter().map(|x| x.0).collect::<Vec<_>>()), mean(&pb.iter().map(|x| x.0).collect::<Vec<_>>()));
        pb.len().cmp(&pa.len()).then(ma.unwrap_or(f64::INFINITY).total_cmp(&mb.unwrap_or(f64::INFINITY)))
    });
    println!("目標: {}", goal_text(goal));
    println!("画像 {n} 枚。手法ごとに、画像ごとの「目標を満たす出力のうち最小のもの」を選ぶ");
    if let Some(l) = leader {
        println!("対基準 = 基準 ({}) と両方が達成した画像での bytes の合計の比 (括弧内は画像数)", l.method);
    }
    println!(
        "{:<16} {:>8} {:>12} {:>10} {:>16} {:>12}",
        "手法",
        "達成",
        "bytes(達成)",
        "gzip(達成)",
        format!("bytes(共通 {} 枚)", common.len()),
        "対基準"
    );
    let fmt = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{v:.0}"));
    for s in &scores {
        let ok = passed(s);
        let cb: Vec<usize> = common.iter().map(|&i| s.best[i].unwrap().0).collect();
        let vs = leader.and_then(|l| {
            let both: Vec<(usize, usize)> = (0..n).filter_map(|i| Some((s.best[i]?.0, l.best[i]?.0))).collect();
            let (a, b) = both.iter().fold((0, 0), |acc, x| (acc.0 + x.0, acc.1 + x.1));
            (b > 0).then(|| format!("{:.2}× ({})", a as f64 / b as f64, both.len()))
        });
        println!(
            "{:<16} {:>8} {:>12} {:>10} {:>16} {:>12}",
            s.method,
            format!("{}/{n}", ok.len()),
            fmt(mean(&ok.iter().map(|x| x.0).collect::<Vec<_>>())),
            fmt(mean(&ok.iter().map(|x| x.1).collect::<Vec<_>>())),
            fmt(mean(&cb)),
            vs.unwrap_or("-".into())
        );
    }
    for s in &scores {
        if s.fails.is_empty() || s.fails.len() == n {
            continue;
        }
        let shown: Vec<String> = s.fails.iter().take(3).map(|(img, why)| format!("{img} ({why})")).collect();
        let more = if s.fails.len() > 3 { format!(" ほか {} 枚", s.fails.len() - 3) } else { String::new() };
        println!("  {} の未達: {}{more}", s.method, shown.join(" / "));
    }
    for s in &scores {
        if s.fails.len() == n {
            let why = &s.fails[0].1;
            println!("  {} はすべて未達 (例: {} {why})", s.method, s.fails[0].0);
        }
    }
    scores
}

/// manifest (method, image, svg 列の TSV) に並んだ出力を、実装によらず採点する
fn score(manifest: &std::path::Path, goal: &eval::Goal, threads: usize, tsv: Option<&std::path::Path>) -> Vec<MethodScore> {
    let text = std::fs::read_to_string(manifest).unwrap_or_else(|e| panic!("{}: {e}", manifest.display()));
    let base = manifest.parent().unwrap_or(std::path::Path::new("."));
    let resolve = |p: &str| {
        let p = std::path::Path::new(p);
        if p.is_absolute() { p.to_path_buf() } else { base.join(p) }
    };
    let mut rows: Vec<(String, String, String)> = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with('#') || (ln == 0 && line.starts_with("method\t")) {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() != 3 {
            eprintln!("{}:{}: method, image, svg の 3 列が要る", manifest.display(), ln + 1);
            std::process::exit(2);
        }
        rows.push((f[0].to_string(), f[1].to_string(), f[2].to_string()));
    }
    let mut images: Vec<String> = rows.iter().map(|r| r.1.clone()).collect();
    images.sort();
    images.dedup();
    // 正解の画像と、ラベル用の代表色は画像ごとに 1 回だけ作る
    let truth = par_map(images.len(), threads, |i| {
        let (px, w, h) = read_image(&resolve(&images[i]));
        let pal = eval_palette(&px);
        (px, w, h, pal)
    });
    let entries = par_map(rows.len(), threads, |i| {
        let (method, image, svg_path) = &rows[i];
        let (px, w, h, pal) = &truth[images.binary_search(image).unwrap()];
        let svg = std::fs::read_to_string(resolve(svg_path)).unwrap_or_default();
        let m = try_render(&svg, *w as u32, *h as u32).map(|out| eval::compare(px, &out, *w, *h, pal, 1));
        ScoreEntry { method: method.clone(), image: image.clone(), bytes: svg.len(), gzip: gzip_len(&svg), m }
    });
    let scores = report_score(&entries, goal);
    if let Some(path) = tsv {
        let names: Vec<&str> = eval::Metrics::default().fields().iter().map(|f| f.0).collect();
        let mut out = format!("method\timage\tsvg\tbytes\tgzip\tpass\tviolations\t{}\n", names.join("\t"));
        for (e, r) in entries.iter().zip(&rows) {
            let (pass, why, vals) = match &e.m {
                Some(m) => {
                    (goal.passes(m), goal.violations(m).join("; "), m.fields().iter().map(|f| format!("{:.6}", f.1)).collect::<Vec<_>>())
                }
                None => (false, "SVG を描画できない".to_string(), vec![String::new(); names.len()]),
            };
            out += &format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", e.method, e.image, r.2, e.bytes, e.gzip, pass as u8, why, vals.join("\t"));
        }
        std::fs::write(path, out).unwrap();
        println!("-> {}", path.display());
    }
    scores
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 同じ入力からは、スレッド数によらず同じ行が同じ順で出る (再実行で件数と合計が変わらない)
    #[test]
    fn gen_rows_is_reproducible() {
        // 2 スレッドでは画像 0,2 と 1,3 に分かれるので、番号順に並べ直さないと順序が変わる
        let a = gen_rows(11, 4, 64, 10, 1);
        let b = gen_rows(11, 4, 64, 10, 2);
        assert!(!a.is_empty());
        assert_eq!(a, b);
        let text = dataset::header() + "\n" + &a.join("\n") + "\n";
        let rows = dataset::parse(&text).unwrap();
        assert!(rows.iter().all(|r| (11..15).contains(&r.seed) && r.lambda == LAMBDAS[(r.seed - 11) as usize % 4]));
    }

    /// 目標の学習データも、スレッド数によらず同じ行が同じ順で出て、契約どおりに読める
    #[test]
    fn gen_goal_rows_is_reproducible() {
        let goal = eval::Goal::default();
        let (a, _) = goalml::gen_goal_rows(11, 2, 64, 10, goal, 1);
        let (b, _) = goalml::gen_goal_rows(11, 2, 64, 10, goal, 2);
        assert!(!a.is_empty());
        assert_eq!(a, b);
        let text = dataset::goal_header() + "\n" + &a.join("\n") + "\n";
        let rows = dataset::parse_goal(&text).unwrap();
        assert!(rows.iter().all(|r| (11..13).contains(&r.seed) && r.trial.npx == 64.0 * 64.0));
        // 採用されたのは、目標を満たしたままバイト数が減る (か、はみ出しが減る) 候補だけ
        assert!(rows.iter().filter(|r| r.accepted && goal.passes(&r.trial.cur_metrics())).all(|r| r.trial.pass && r.dbytes < 0));
    }

    /// .meta の目標は読み戻せる。欠けや不明なキーは None
    #[test]
    fn goal_text_roundtrip() {
        let g = eval::Goal { min_repro: 0.95, max_bad: 0.02, max_dist: 0.3, max_edge: 4.0 };
        assert_eq!(goalml::parse_goal_text("min_repro=0.95,max_bad=0.02,max_dist=0.3,max_edge=4"), Some(g));
        assert_eq!(goalml::parse_goal_text("min_repro=0.95,max_bad=0.02,max_dist=0.3"), None);
        assert_eq!(goalml::parse_goal_text("min_repro=0.95,max_bad=0.02,max_dist=0.3,max_edge=4,x=1"), None);
        assert_eq!(goalml::parse_goal_text("min_repro=NaN,max_bad=0.02,max_dist=0.3,max_edge=4"), None);
        assert_eq!(goalml::parse_goal_text("?"), None);
    }

    #[test]
    fn seed_ranges_roundtrip() {
        let s = seed_ranges([7, 1, 2, 3, 9, 8, 20].into_iter());
        assert_eq!(s, "1..4,7..10,20..21");
        assert_eq!(parse_seed_ranges(&s), Some(vec![(1, 4), (7, 10), (20, 21)]));
        assert_eq!(parse_seed_ranges("?"), None);
    }

    #[test]
    fn cli_rejects_invalid_values() {
        let parse = |args: &[&str]| Cli::try_parse_from(std::iter::once("vecfit").chain(args.iter().copied()));
        assert!(parse(&["vectorize", "a.png", "--oracle", "truts"]).is_err());
        assert!(parse(&["vectorize", "a.png", "--oracle", "trust"]).is_ok());
        assert!(parse(&["vectorize", "a.png", "--ml-bytes", "pred"]).is_ok());
        assert!(parse(&["vectorize", "a.png", "--ml-bytes", "rnd"]).is_ok());
        assert!(parse(&["vectorize", "a.png", "--ml-bytes", "obs"]).is_err());
        assert!(parse(&["gen-data", "o.tsv", "--threads", "0"]).is_err());
        assert!(parse(&["bench", "m", "--threads", "0"]).is_err());
        assert!(parse(&["train", "d.tsv", "-o", "m", "--epochs", "0"]).is_err());
        assert!(parse(&["train", "d.tsv", "-o", "m", "--hidden", "32,0"]).is_err());
        assert!(parse(&["train", "d.tsv", "-o", "m", "--lr", "NaN"]).is_err());
        assert!(parse(&["train", "d.tsv", "-o", "m"]).is_ok());
        assert!(parse(&["train", "d.tsv", "-o", "m", "--force"]).is_ok());
        assert!(parse(&["eval", "a.png", "a.svg", "--scale", "0"]).is_err());
        assert!(parse(&["eval", "a.png", "a.svg", "--reference", "r.svg", "--heatmap", "h.png"]).is_ok());
        assert!(parse(&["eval-set", "--lambda", "0.01,0.05", "--extra", "a.png=a.svg,b.png"]).is_ok());
        assert!(parse(&["eval-set", "--threads", "0"]).is_err());
        assert!(parse(&["eval-set", "--out-dir", "d", "--max-dist", "0.2"]).is_ok());
        assert!(parse(&["eval-set", "--out-dir", "d", "--goal-model", "models/goal.model"]).is_ok());
        assert!(parse(&["vectorize", "a.png", "--refine", "100", "--goal", "--min-repro", "0.99"]).is_ok());
        assert!(parse(&["score", "m.tsv", "--max-edge", "3", "--tsv", "o.tsv"]).is_ok());
        assert!(parse(&["score", "m.tsv", "--threads", "0"]).is_err());
        assert!(parse(&["score", "m.tsv", "--max-dist", "NaN"]).is_err());
        assert!(parse(&["score", "m.tsv", "--max-edge", "inf", "--min-repro=-inf"]).is_ok());
        assert!(parse(&["gen-data", "o.tsv", "--goal", "--max-bad", "0.01"]).is_ok());
        assert!(parse(&["train-goal", "d.tsv", "-o", "m", "--force", "--hidden", "16"]).is_ok());
        assert!(parse(&["train-goal", "d.tsv"]).is_err());
        assert!(parse(&["train-goal", "d.tsv", "-o", "m", "--epochs", "0"]).is_err());
        assert!(parse(&["bench-goal", "m", "--extra", "a.png,b.png", "--max-edge", "3"]).is_ok());
        assert!(parse(&["bench-goal", "m", "--threads", "0"]).is_err());
        assert!(parse(&["vectorize", "a.png", "--refine", "100", "--goal", "--goal-model", "g.model", "--goal-margin", "0.5"]).is_ok());
        assert!(parse(&["vectorize", "a.png", "--goal-margin", "NaN"]).is_err());
        assert!(parse(&["vectorize", "a.png", "--strokes", "--refine", "100", "--goal"]).is_ok());
        assert!(parse(&["eval-set", "--strokes", "--out-dir", "d"]).is_ok());
        assert!(parse(&["eval-set", "--extra-dir", "data/lucide,data/kanjivg", "--extra", "a.png"]).is_ok());
        assert!(parse(&["render", "a.svg", "a.png", "--size", "96"]).is_ok());
        assert!(parse(&["render", "a.svg", "a.png", "--size", "0"]).is_err());
    }

    #[test]
    fn dir_items_pairs_png_with_same_stem_svg_in_name_order() {
        let d = std::env::temp_dir().join(format!("vecfit-dir-items-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for f in ["b.png", "b.svg", "a.png", "c.svg", "note.txt"] {
            std::fs::write(d.join(f), "").unwrap();
        }
        let got = dir_items(&d);
        let p = |f: &str| d.join(f).display().to_string();
        assert_eq!(got, vec![p("a.png"), format!("{}={}", p("b.png"), p("b.svg"))]);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// 同じ太さ (書き出しの桁で) の線は 1 つの <path> にまとまり、太さが 2 種類以上なら共通の属性を <g> にくくる
    #[test]
    fn stroke_paths_group_by_width() {
        let line =
            |x: f64, width: f64| stroke::Stroke { start: fit::p(x, 0.0), segs: vec![fit::Seg::Line(fit::p(x, 9.0))], width, closed: false };
        assert_eq!(stroke_paths(&[], "#000", 1, 0.0), "");
        let one = stroke_paths(&[line(1.0, 2.04), line(3.0, 1.96)], "#000", 1, 0.0);
        assert_eq!(one.matches("<path").count(), 1, "{one}");
        assert!(one.contains(r#"stroke-width="2""#) && !one.contains("<g"), "{one}");
        let two = stroke_paths(&[line(1.0, 2.0), line(3.0, 3.5), line(5.0, 2.0)], "#000", 1, 0.0);
        assert!(two.starts_with("<g ") && two.ends_with("</g>"), "{two}");
        assert_eq!(two.matches("<path").count(), 2, "{two}");
        assert!(two.contains(r#"stroke-width="3.5""#), "{two}");
    }

    /// 線画は stroke になり、仕上げ (形と色の最適化) と簡約を通っても線のまま残る
    #[test]
    fn line_art_becomes_strokes() {
        let (w, h) = (96, 64);
        let src = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"><rect width="{w}" height="{h}" fill="#fff"/><path d="M10 50 C30 5 60 5 86 40" fill="none" stroke="#235" stroke-width="5" stroke-linecap="round"/></svg>"##
        );
        let orig = render(&src, w as u32, h as u32);
        let n_strokes = |ls: &[Layer]| ls.iter().map(|l| l.strokes.len()).sum::<usize>();
        let layers = fit_default(&orig, w, h, Some(stroke::StrokeOpts::default()));
        assert_eq!(n_strokes(&layers), 1);
        // 線の区間も要素数に入る
        let total = |c: Stats| c.lines + c.cubics + c.quads;
        let fills: Vec<Layer> =
            layers.iter().map(|l| Layer { color: l.color, shapes: l.shapes.clone(), strokes: vec![], groups: vec![] }).collect();
        let stroke_segs: usize = layers.iter().flat_map(|l| &l.strokes).map(|s| s.segs.len()).sum();
        assert_eq!(total(count(&layers)), total(count(&fills)) + stroke_segs);
        assert!(to_svg(&layers, w, h, 1, 1.0).contains("stroke-width"));
        assert!(!to_svg(&fit_default(&orig, w, h, None), w, h, 1, 1.0).contains("stroke-width"));
        // 線だけのレイヤも色の推定に入り、仕上げ・簡約の後も残る
        let target = to_target(&orig);
        let ctx = refine::Ctx { w, h, target: &target, prec: 1, tol: 1.0 };
        let mut m = refine::Model::from_layers(&layers);
        refine::optimize(&ctx, &mut m, 20, 0.1, true, false, None);
        let opts = refine::ReduceOpts {
            lambda: 0.05,
            local_iters: 10,
            max_dev: 4.0,
            lr: 0.1,
            oracle: refine::Oracle::Render,
            bytes: refine::ByteSource::Est,
            goal: None,
            memo: None,
        };
        refine::reduce(&ctx, &mut m, &opts, None);
        let out = m.to_layers();
        assert_eq!(n_strokes(&out), 1);
        let line = out.iter().find(|l| !l.strokes.is_empty()).unwrap();
        let d = line.color.iter().zip([0x22, 0x33, 0x55]).map(|(&a, b)| (a as i32 - b).abs()).max().unwrap();
        assert!(d <= 24, "{:?}", line.color);
        let palette = eval_palette(&orig);
        let got = eval::compare(&orig, &render(&ctx.svg(&m, 1), w as u32, h as u32), w, h, &palette, 1);
        // 線の輪郭も仕上げで合わせるので、輪郭のずれは画素の 1/10 未満になる
        assert!(got.repro > 0.96 && got.edge_dist < 0.08, "{} {}", got.repro, got.edge_dist);
    }

    /// 目標モードの簡約は線も扱う: 目標から離れていれば線の局所最適化で近づけ、はみ出しを増やさない
    /// eval-set --strokes は、塗りの段階の後ろに線の段階 (λ ごとの段階を除く) を並べる。
    /// 線が無い画像では、塗りの段階と同じ結果を名前だけ変えて並べる
    #[test]
    fn eval_set_adds_stroke_stages() {
        let o = EvalSetOpts {
            n: 0,
            seed: 0,
            size: 0,
            refine_iters: 5,
            lambdas: vec![0.05],
            scale: 2,
            threads: 1,
            extra: vec![],
            tsv: None,
            out_dir: None,
            goal_net: None,
            strokes: true,
            goal: eval::Goal::default(),
        };
        let line = r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="48"><rect width="64" height="48" fill="#fff"/><path d="M8 36C20 4 44 4 56 36" fill="none" stroke="#000" stroke-width="5" stroke-linecap="round"/></svg>"##;
        let blob = r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="48"><rect width="64" height="48" fill="#fff"/><circle cx="32" cy="24" r="14" fill="#c33"/></svg>"##;
        let names = |rs: &[StageEval]| rs.iter().map(|s| s.stage.clone()).collect::<Vec<_>>();
        let want = ["fit", "refine", "reduce λ=0.05", GOAL_STAGE, "fit 線", "refine 線", "reduce 目標 線"];
        for svg in [line, blob] {
            let px = render(svg, 64, 48);
            let rs = eval_image(&px, 64, 48, Some(svg), &o);
            assert_eq!(names(&rs), want);
            let (fill, stroke) = (&rs[3].svg, &rs[6].svg);
            if svg == line {
                assert!(stroke.contains("stroke-width") && !fill.contains("stroke-width"), "{stroke}");
            } else {
                assert_eq!(fill, stroke);
            }
        }
    }

    #[test]
    fn goal_reduce_handles_strokes() {
        let (w, h) = (96, 64);
        let src = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"><rect width="{w}" height="{h}" fill="#fff"/><path d="M10 50 C25 10 40 10 48 32 S70 55 86 15" fill="none" stroke="#235" stroke-width="5" stroke-linecap="round"/></svg>"##
        );
        let orig = render(&src, w as u32, h as u32);
        let layers = fit_default(&orig, w, h, Some(stroke::StrokeOpts::default()));
        let target = to_target(&orig);
        let ctx = refine::Ctx { w, h, target: &target, prec: 1, tol: 1.0 };
        let mut m = refine::Model::from_layers(&layers);
        // 仕上げを短くして、目標から離れた状態から始める
        refine::optimize(&ctx, &mut m, 3, 0.1, true, false, None);
        let palette = eval_palette(&orig);
        let pre = eval::TruthPre::new(&orig, w, h, &palette);
        let check = refine::GoalCheck { truth: &orig, palette: &palette, goal: eval::Goal::default(), pre: &pre };
        let before = check.excess(&ctx, &m);
        assert!(before > 0.0);
        let opts = refine::ReduceOpts {
            lambda: 0.0,
            local_iters: 10,
            max_dev: 4.0,
            lr: 0.1,
            oracle: refine::Oracle::Render,
            bytes: refine::ByteSource::Est,
            goal: Some(check),
            memo: None,
        };
        let start = m.clone();
        let rs = refine::reduce(&ctx, &mut m, &opts, None);
        assert!(rs.strokes > 0);
        assert!(check.excess(&ctx, &m) < before, "{} → {}", before, check.excess(&ctx, &m));
        assert_eq!(m.strokes.iter().map(|ss| ss.len()).sum::<usize>(), 1);
        // 候補の試行を並列に走らせても、結果は同じ (ほかのテストの簡約も、結果はスレッド数によらない)
        let mut par = start.clone();
        refine::lend_threads(2);
        let rp = refine::reduce(&ctx, &mut par, &opts, None);
        refine::lend_threads(-2);
        assert_eq!(ctx.svg(&par, 1), ctx.svg(&m, 1));
        assert_eq!((rp.tried, rp.strokes), (rs.tried, rs.strokes));
        // 試行の結果を覚えて共有しても、結果は同じ: λ の簡約、目標モード (λ で覚えた結果を使う)、もう一度目標モード
        // (すべて覚えた結果)。覚えた結果を使うときも並列にする
        let memo = refine::TrialMemo::default();
        let with = |lambda, goal, memo| refine::ReduceOpts {
            lambda,
            local_iters: 10,
            max_dev: 4.0,
            lr: 0.1,
            oracle: refine::Oracle::Render,
            bytes: refine::ByteSource::Est,
            goal,
            memo,
        };
        let lam = |memo| with(0.01, None, memo);
        let (mut a, mut b) = (start.clone(), start.clone());
        let ra = refine::reduce(&ctx, &mut a, &lam(None), None);
        let rb = refine::reduce(&ctx, &mut b, &lam(Some(&memo)), None);
        assert_eq!(ctx.svg(&a, 1), ctx.svg(&b, 1));
        assert_eq!((ra.tried, ra.merged, ra.curved), (rb.tried, rb.merged, rb.curved));
        assert_eq!(memo.counts().0, 0);
        for threads in [0, 2] {
            let mut g = start.clone();
            refine::lend_threads(threads);
            let rg = refine::reduce(&ctx, &mut g, &with(0.0, Some(check), Some(&memo)), None);
            refine::lend_threads(-threads);
            assert_eq!(ctx.svg(&g, 1), ctx.svg(&m, 1));
            assert_eq!((rg.tried, rg.strokes), (rs.tried, rs.strokes));
        }
        // 2 回目の目標モードは、すべて覚えた結果を使う
        let (hits, n) = memo.counts();
        assert!(hits >= rs.tried as usize && n > 0, "{hits} {n}");
    }

    /// 既にあるモデルは --force が無ければ上書きしない。書き出しは置き換えで、一時ファイルを残さない
    #[test]
    fn model_output_is_not_overwritten_by_default() {
        let dir = std::env::temp_dir().join(format!("vecfit-out-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("m.model");
        assert!(check_new_output(&p, false).is_ok());
        write_atomic(&p, "a").unwrap();
        assert!(check_new_output(&p, false).is_err());
        assert!(check_new_output(&p, true).is_ok());
        write_atomic(&p, "b").unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "b");
        assert!(!dir.join("m.model.tmp").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// CLI の目標の既定値は eval::Goal の既定値と同じ
    #[test]
    fn goal_args_default_to_eval_goal() {
        let Cli { cmd: Cmd::Score { goal, .. } } = Cli::try_parse_from(["vecfit", "score", "m.tsv"]).unwrap() else { panic!() };
        assert_eq!(goal.goal(), eval::Goal::default());
    }

    /// 画像ごとに目標を満たす最小の出力を選び、出力の無い画像は未達にする
    #[test]
    fn score_picks_smallest_passing_output() {
        let good = eval::Metrics { repro: 1.0, label_agree: 1.0, ..Default::default() };
        let bad = eval::Metrics { repro: 0.9, ..good.clone() };
        let e = |method: &str, image: &str, bytes: usize, m: Option<&eval::Metrics>| ScoreEntry {
            method: method.into(),
            image: image.into(),
            bytes,
            gzip: bytes / 2,
            m: m.cloned(),
        };
        let entries = [
            e("a", "x", 300, Some(&good)),
            e("a", "x", 100, Some(&bad)),
            e("a", "x", 200, Some(&good)),
            e("a", "y", 50, Some(&bad)),
            e("b", "x", 90, None),
        ];
        let (images, scores) = score_methods(&entries, &eval::Goal::default());
        assert_eq!(images, ["x", "y"]);
        assert_eq!(scores[0].method, "a");
        assert_eq!(scores[0].best, [Some((200, 100)), None]);
        assert_eq!(scores[0].fails.len(), 1);
        assert!(scores[0].fails[0].1.starts_with("再現度"), "{:?}", scores[0].fails);
        assert_eq!(scores[1].best, [None, None]);
        assert_eq!(scores[1].fails, [("x".to_string(), "SVG を描画できない".to_string()), ("y".to_string(), "出力なし".to_string())]);
    }

    /// manifest の相対パスは manifest の場所から読み、元の SVG は目標を満たし、白紙の SVG は満たさない
    #[test]
    fn score_reads_manifest() {
        let dir = std::env::temp_dir().join(format!("vecfit-score-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("svg")).unwrap();
        let (seed, size) = (5, 64);
        image::RgbImage::from_raw(size as u32, size as u32, synth_image(seed, size).concat()).unwrap().save(dir.join("img.png")).unwrap();
        std::fs::write(dir.join("svg/ref.svg"), synth::scene(seed, size)).unwrap();
        std::fs::write(dir.join("svg/blank.svg"), format!("<svg xmlns='http://www.w3.org/2000/svg' width='{size}' height='{size}'/>"))
            .unwrap();
        std::fs::write(dir.join("svg/broken.svg"), "not svg").unwrap();
        let manifest = "method\timage\tsvg\nref\timg.png\tsvg/ref.svg\nblank\timg.png\tsvg/blank.svg\nblank\timg.png\tsvg/broken.svg\n";
        std::fs::write(dir.join("m.tsv"), manifest).unwrap();
        let tsv = dir.join("out.tsv");
        let scores = score(&dir.join("m.tsv"), &eval::Goal::default(), 2, Some(&tsv));
        assert_eq!(scores.len(), 2);
        assert!(scores[0].best[0].is_some(), "{:?}", scores[0].fails);
        assert!(scores[1].best[0].is_none());
        let out = std::fs::read_to_string(&tsv).unwrap();
        assert_eq!(out.lines().count(), 4);
        assert!(out.lines().nth(1).unwrap().starts_with("ref\timg.png\tsvg/ref.svg\t"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
