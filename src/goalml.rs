//! 目標のモデル: 目標モードの簡約で、候補を当てたときの目標の指標とバイト数の変化を予測する。
//! データ (gen-data --goal)、学習 (train-goal)、比較 (bench-goal) をまとめる。
//! データの契約は docs/dataset.md の「目標の学習データ」、使い方は README の「12. 目標のモデル」。

use crate::{
    PathBuf, SPLIT, dataset, eval, eval_palette, meta_path, mlp, par_map, parse_seed_ranges, prepare, read_image, refine, seed_ranges,
    synth_image, to_target, write_atomic,
};

/// 目標のモデルを読み、特徴量と目的変数が今のコードと合うか確かめる
pub fn load_goal_model(path: &std::path::Path) -> mlp::Mlp {
    let net = std::fs::read_to_string(path).map_err(|e| e.to_string()).and_then(|t| mlp::Mlp::load(&t)).and_then(|n| {
        n.check_features(&refine::FEATURE_NAMES)?;
        n.check_targets(&mlp::GOAL_TARGETS)?;
        Ok(n)
    });
    net.unwrap_or_else(|e| {
        eprintln!("{}: {e}", path.display());
        std::process::exit(1)
    })
}

/// 目標モードの簡約の設定 (局所最適化などは λ の簡約と同じ)
fn goal_opts<'a>(oracle: refine::Oracle<'a>, check: refine::GoalCheck<'a>) -> refine::ReduceOpts<'a> {
    refine::ReduceOpts {
        lambda: 0.0,
        local_iters: 30,
        max_dev: 4.0,
        lr: 0.1,
        oracle,
        bytes: refine::ByteSource::Est,
        goal: Some(check),
        memo: None,
    }
}

/// 合成画像 seed..seed+n を refine まで進め、目標モードで簡約して、描画で確かめた候補を行にする。
/// スレッド数によらず同じ行が同じ順で出る。2 つ目の値は、指標が有限でないので除いた試行の数
pub fn gen_goal_rows(seed: u64, n: usize, size: usize, refine_iters: usize, goal: eval::Goal, threads: usize) -> (Vec<String>, usize) {
    let t0 = std::time::Instant::now();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let rows = par_map(n, threads, |i| {
        let s = seed + i as u64;
        let orig = synth_image(s, size);
        let target = to_target(&orig);
        let mut m = prepare(&orig, size, size, refine_iters, &target);
        let ctx = refine::Ctx { w: size, h: size, target: &target, prec: 1, tol: 1.0 };
        let palette = eval_palette(&orig);
        let pre = crate::eval::TruthPre::new(&orig, size, size, &palette);
        let check = refine::GoalCheck { truth: &orig, palette: &palette, goal, pre: &pre };
        let mut log = Vec::new();
        refine::reduce(&ctx, &mut m, &goal_opts(refine::Oracle::Render, check), Some(&mut log));
        let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if k.is_multiple_of(20) {
            eprintln!("  {k}/{n} 枚 ({:.0}s)", t0.elapsed().as_secs_f64());
        }
        let rows: Vec<String> = log.iter().filter_map(|r| dataset::format_goal_row(s, r)).collect();
        let excluded = log.iter().filter(|r| r.goal.is_some()).count() - rows.len();
        (rows, excluded)
    });
    let excluded = rows.iter().map(|r| r.1).sum();
    (rows.into_iter().flat_map(|r| r.0).collect(), excluded)
}

/// .meta の goal の書式 (parse_goal_text で読み戻せる)
fn goal_text_short(g: &eval::Goal) -> String {
    format!("min_repro={},max_bad={},max_dist={},max_edge={}", g.min_repro, g.max_bad, g.max_dist, g.max_edge)
}

/// goal_text_short の逆。4 つの上限がそろっていなければ None
pub fn parse_goal_text(s: &str) -> Option<eval::Goal> {
    let mut v = [None; 4];
    for kv in s.split(',') {
        let (k, x) = kv.split_once('=')?;
        let i = ["min_repro", "max_bad", "max_dist", "max_edge"].iter().position(|n| *n == k)?;
        v[i] = Some(x.parse::<f64>().ok().filter(|x| !x.is_nan())?);
    }
    let [min_repro, max_bad, max_dist, max_edge] = v;
    Some(eval::Goal { min_repro: min_repro?, max_bad: max_bad?, max_dist: max_dist?, max_edge: max_edge? })
}

pub struct GenGoalOpts {
    pub n: usize,
    pub seed: u64,
    pub size: usize,
    pub refine_iters: usize,
    pub threads: usize,
    pub goal: eval::Goal,
}

pub fn gen_goal_data(out: &std::path::Path, o: &GenGoalOpts) {
    let t0 = std::time::Instant::now();
    let (rows, excluded) = gen_goal_rows(o.seed, o.n, o.size, o.refine_iters, o.goal, o.threads);
    let mut text = dataset::goal_header() + "\n";
    for r in &rows {
        text += r;
        text.push('\n');
    }
    // 書いたものを契約どおりに読めるか確かめ、照合用の集計を .meta に残す
    let parsed = dataset::parse_goal(&text).expect("書き出したデータが契約を満たさない");
    let images = parsed.iter().map(|r| r.seed).collect::<std::collections::HashSet<_>>().len();
    let accepted = parsed.iter().filter(|r| r.accepted).count();
    let pass = parsed.iter().filter(|r| r.trial.pass).count();
    write_atomic(out, &text).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    let meta = [
        ("schema", dataset::GOAL_SCHEMA.to_string()),
        ("grain", "目標モードの簡約で、描画で確かめた候補 1 件の試行".into()),
        ("key", "seed,round,cand".into()),
        (
            "source",
            format!(
                "synth::scene(seed, {}) → fit → refine {} 反復 → 目標モードの reduce (oracle=render, local_iters=30)",
                o.size, o.refine_iters
            ),
        ),
        ("seeds", format!("{}..{}", o.seed, o.seed + o.n as u64)),
        ("size", o.size.to_string()),
        ("refine_iters", o.refine_iters.to_string()),
        ("goal", goal_text_short(&o.goal)),
        ("features", refine::FEATURE_NAMES.join(",")),
        ("rows", parsed.len().to_string()),
        ("excluded_nonfinite", excluded.to_string()),
        ("images_with_rows", images.to_string()),
        ("accepted", accepted.to_string()),
        ("pass", pass.to_string()),
        ("fnv1a64", dataset::fnv1a(text.as_bytes())),
        ("generator", format!("vecfit {}", env!("CARGO_PKG_VERSION"))),
    ];
    let mp = meta_path(out);
    write_atomic(&mp, meta.iter().map(|(k, v)| format!("{k}\t{v}\n")).collect::<String>())
        .unwrap_or_else(|e| panic!("{}: {e}", mp.display()));
    println!(
        "seeds {}..{} の {} 枚 ({images} 枚に候補あり) から {} 件 (目標を満たす {pass}, 採用 {accepted}) -> {} ({:.0}s)",
        o.seed,
        o.seed + o.n as u64,
        o.n,
        parsed.len(),
        out.display(),
        t0.elapsed().as_secs_f64()
    );
}

/// 目的変数 (GOAL_TARGETS の順、y_fwd で変換)
fn goal_target(r: &dataset::GoalRow) -> Vec<f64> {
    let d = r.trial.delta;
    [d.nonrepro_px, d.bad_px, d.dist_mpx, d.edge_max, r.dbytes as f64].map(mlp::y_fwd).to_vec()
}

/// 予測で残す候補か (refine::Oracle::Goal と同じ判定)
fn keeps(net: &mlp::Mlp, r: &dataset::GoalRow, goal: &eval::Goal, margin: f64) -> bool {
    let ib = refine::FEATURE_NAMES.iter().position(|n| *n == "dbytes").unwrap();
    let optimized = matches!(r.kind.as_str(), "merge" | "curve");
    let cur = r.trial.cur_metrics();
    let (ex, db) = refine::predicted_goal(net, &r.x, r.x[ib], optimized, (&cur, goal, r.trial.npx));
    ex <= margin && mlp::y_fwd(db) < margin
}

/// 予測の余裕幅の候補 (bench-goal と train-goal の表に並べる)
const MARGINS: [f64; 4] = [0.0, 0.5, 1.0, 2.0];

pub fn train_goal(data: &std::path::Path, out: &std::path::Path, epochs: usize, lr: f64, hidden: &[usize]) {
    let text = std::fs::read_to_string(data).unwrap_or_else(|e| panic!("{}: {e}", data.display()));
    let rows = dataset::parse_goal(&text).unwrap_or_else(|e| {
        eprintln!("{}: {e}", data.display());
        std::process::exit(1)
    });
    let hash = dataset::fnv1a(text.as_bytes());
    let dmeta = std::fs::read_to_string(meta_path(data)).map(|t| dataset::parse_meta(&t)).unwrap_or_default();
    let get = |k: &str| dataset::meta_get(&dmeta, k).unwrap_or("?").to_string();
    println!("データ {} ({}, seeds {}, size {}, 目標 {})", data.display(), get("schema"), get("seeds"), get("size"), get("goal"));
    println!("  {} 件 / fnv1a64 {hash}", rows.len());
    // 食い違う .meta の出どころ (seeds, 目標) をモデルに書き写さない
    if !dmeta.is_empty() && (get("rows") != rows.len().to_string() || get("fnv1a64") != hash) {
        eprintln!(
            ".meta の件数またはハッシュがデータと一致しない (meta: {} 件, {})。gen-data --goal で作り直す",
            get("rows"),
            get("fnv1a64")
        );
        std::process::exit(1);
    }
    // 採否 (accepted) はデータを作ったときの目標での記録なので、絞り込みの判定も同じ目標で測る
    let goal = dataset::meta_get(&dmeta, "goal").and_then(parse_goal_text).unwrap_or_else(|| {
        println!("注意: .meta に目標が無いので、絞り込みの判定は既定の目標で測る");
        eval::Goal::default()
    });
    // 画像単位で分ける (同じ画像の候補が両方に入ると検証が甘くなる)
    let (va, tr): (Vec<&dataset::GoalRow>, Vec<&dataset::GoalRow>) = rows.iter().partition(|r| r.seed % 5 == 0);
    let imgs = |v: &[&dataset::GoalRow]| v.iter().map(|r| r.seed).collect::<std::collections::HashSet<_>>().len();
    println!("学習 {} 件 ({} 枚) / 検証 {} 件 ({} 枚)  [{SPLIT}]", tr.len(), imgs(&tr), va.len(), imgs(&va));
    if tr.is_empty() || va.is_empty() {
        eprintln!("学習と検証の両方に 1 件以上の行が要る ({SPLIT})。seeds の範囲を広げて gen-data --goal し直す");
        std::process::exit(1);
    }
    let (xs, ys): (Vec<Vec<f64>>, Vec<Vec<f64>>) = tr.iter().map(|r| (r.x.clone(), goal_target(r))).unzip();
    let (vx, vy): (Vec<Vec<f64>>, Vec<Vec<f64>>) = va.iter().map(|r| (r.x.clone(), goal_target(r))).unzip();
    let train_seed = 7;
    let mut net = mlp::train(&mlp::GOAL_TARGETS, (&xs, &ys), (&vx, &vy), hidden, epochs, lr, train_seed).unwrap_or_else(|e| {
        eprintln!("学習に失敗したのでモデルを書かない: {e}");
        std::process::exit(1)
    });

    // 評価 1: 目的変数ごとの決定係数
    let each = mlp::mse_each(&net, &vx, &vy);
    let r2: Vec<f64> = (0..each.len())
        .map(|j| {
            let m = vy.iter().map(|y| y[j]).sum::<f64>() / vy.len() as f64;
            1.0 - each[j] / (vy.iter().map(|y| (y[j] - m).powi(2)).sum::<f64>() / vy.len() as f64).max(1e-12)
        })
        .collect();
    println!();
    for (j, name) in mlp::GOAL_TARGETS.iter().enumerate() {
        println!("検証: {name:>22}  MSE {:.4}  R² {:.3}", each[j], r2[j]);
    }

    // 評価 2: 絞り込みの判定。目標を満たしている状態の候補で、残す割合 (描画の手間) と、
    // 実際に採用された候補 (目標を満たしたままバイト数が減る) のうち残る割合 (取りこぼしの少なさ)
    let live: Vec<&&dataset::GoalRow> = va.iter().filter(|r| goal.passes(&r.trial.cur_metrics())).collect();
    let good = live.iter().filter(|r| r.accepted).count();
    println!(
        "\n絞り込みの判定 (検証のうち、目標を満たしている状態の候補 {} 件、採用 {good} 件。目標はデータを作ったときのもの)",
        live.len()
    );
    println!("{:>8} {:>12} {:>16} {:>12}", "余裕幅", "残す割合", "採用のうち残す", "残す中の採用");
    let mut keep_stats = Vec::new();
    for margin in MARGINS {
        let kept: Vec<&&&dataset::GoalRow> = live.iter().filter(|r| keeps(&net, r, &goal, margin)).collect();
        let kept_good = kept.iter().filter(|r| r.accepted).count();
        let line = format!(
            "{:.1}: 残す {:.1}% / 採用のうち {:.1}%",
            margin,
            100.0 * kept.len() as f64 / live.len().max(1) as f64,
            100.0 * kept_good as f64 / good.max(1) as f64
        );
        println!(
            "{margin:>8.1} {:>11.1}% {:>15.1}% {:>11.1}%",
            100.0 * kept.len() as f64 / live.len().max(1) as f64,
            100.0 * kept_good as f64 / good.max(1) as f64,
            100.0 * kept_good as f64 / kept.len().max(1) as f64
        );
        keep_stats.push(line);
    }

    net.features = refine::FEATURE_NAMES.iter().map(|s| s.to_string()).collect();
    let hidden_s: Vec<String> = hidden.iter().map(|h| h.to_string()).collect();
    net.meta = vec![
        ("data".into(), data.display().to_string()),
        ("data_schema".into(), get("schema")),
        ("data_seeds".into(), get("seeds")),
        ("data_goal".into(), get("goal")),
        ("train_seeds".into(), seed_ranges(tr.iter().map(|r| r.seed))),
        ("data_size".into(), get("size")),
        ("data_rows".into(), rows.len().to_string()),
        ("data_fnv1a64".into(), hash),
        ("split".into(), SPLIT.into()),
        ("hidden".into(), hidden_s.join(",")),
        ("epochs".into(), epochs.to_string()),
        ("lr".into(), lr.to_string()),
        ("train_seed".into(), train_seed.to_string()),
        ("val_rows".into(), va.len().to_string()),
        ("val_mse".into(), format!("{:.4}", each.iter().sum::<f64>())),
        ("val_r2".into(), r2.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(",")),
        ("val_keep".into(), keep_stats.join("; ")),
    ];
    write_atomic(out, net.save()).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    println!("-> {}", out.display());
}

pub struct BenchGoalOpts {
    pub n: usize,
    pub seed: u64,
    pub size: usize,
    pub refine_iters: usize,
    pub threads: usize,
    pub extra: Vec<PathBuf>,
    pub goal: eval::Goal,
}

/// bench-goal の 1 方式・1 画像の結果
struct GoalRun {
    bytes: usize,
    pass: bool,
    secs: f64,
    tried: usize,
    predicted: usize,
}

/// 学習に使っていない画像で、目標モードの簡約を描画だけ (render) と、目標のモデルで絞り込む方式とで比べる
pub fn bench_goal(model: &std::path::Path, o: &BenchGoalOpts) {
    let net = load_goal_model(model);
    let meta = |k: &str| dataset::meta_get(&net.meta, k).unwrap_or("?").to_string();
    let (seed, n) = (o.seed, o.n);
    println!("モデル {} (学習データ: {} 件, fnv1a64 {})", model.display(), meta("data_rows"), meta("data_fnv1a64"));
    println!("評価: 合成画像 seeds {seed}..{} (size {}, refine {}) と実画像 {} 枚", seed + n as u64, o.size, o.refine_iters, o.extra.len());
    println!("目標: {}", crate::goal_text(&o.goal));
    match parse_seed_ranges(&meta("train_seeds")) {
        Some(rs) if rs.iter().any(|&(a, b)| seed < b && a < seed + n as u64) => {
            println!("警告: 評価用の seeds が学習に使った seeds と重なっている")
        }
        Some(_) => {}
        None => println!("注意: モデルに train_seeds が無いので、学習データとの重なりを確かめられない"),
    }
    let modes: Vec<(String, Option<f64>)> =
        std::iter::once(("render".to_string(), None)).chain(MARGINS.iter().map(|&d| (format!("予測 δ={d}"), Some(d)))).collect();
    let total = n + o.extra.len();
    let res: Vec<Vec<GoalRun>> = par_map(total, o.threads, |i| {
        let (orig, w, h) = if i < n { (synth_image(seed + i as u64, o.size), o.size, o.size) } else { read_image(&o.extra[i - n]) };
        let target = to_target(&orig);
        let m0 = prepare(&orig, w, h, o.refine_iters, &target);
        let ctx = refine::Ctx { w, h, target: &target, prec: 1, tol: 1.0 };
        let palette = eval_palette(&orig);
        let pre = crate::eval::TruthPre::new(&orig, w, h, &palette);
        let check = refine::GoalCheck { truth: &orig, palette: &palette, goal: o.goal, pre: &pre };
        modes
            .iter()
            .map(|(_, margin)| {
                let oracle = match margin {
                    None => refine::Oracle::Render,
                    Some(d) => refine::Oracle::Goal(&net, *d),
                };
                let mut m = m0.clone();
                let t0 = std::time::Instant::now();
                let st = refine::reduce(&ctx, &mut m, &goal_opts(oracle, check), None);
                check.snap_axis(&ctx, &mut m);
                let secs = t0.elapsed().as_secs_f64();
                GoalRun {
                    bytes: ctx.svg(&m, 1).len(),
                    pass: o.goal.passes(&check.measure(&ctx, &m)),
                    secs,
                    tried: st.tried,
                    predicted: st.predicted,
                }
            })
            .collect()
    });
    let report = |label: &str, idx: &[usize]| {
        println!("\n{label} ({} 枚)", idx.len());
        println!("{:>12} {:>9} {:>9} {:>8} {:>8} {:>9} {:>7}", "方式", "bytes", "render比", "目標", "秒", "描画確認", "予測");
        let k = idx.len() as f64;
        for (mi, (name, _)) in modes.iter().enumerate() {
            let avg = |f: &dyn Fn(&GoalRun) -> f64| idx.iter().map(|&i| f(&res[i][mi])).sum::<f64>() / k;
            let ratio = idx.iter().map(|&i| res[i][mi].bytes as f64 / res[i][0].bytes as f64).sum::<f64>() / k;
            println!(
                "{name:>12} {:>9.1} {:>8.1}% {:>8} {:>8.2} {:>9.1} {:>7.1}",
                avg(&|r| r.bytes as f64),
                100.0 * ratio,
                format!("{}/{}", idx.iter().filter(|&&i| res[i][mi].pass).count(), idx.len()),
                avg(&|r| r.secs),
                avg(&|r| r.tried as f64),
                avg(&|r| r.predicted as f64)
            );
        }
    };
    if n > 0 {
        report("合成テスト画像", &(0..n).collect::<Vec<_>>());
    }
    for (k, p) in o.extra.iter().enumerate() {
        report(&p.display().to_string(), &[n + k]);
    }
}
