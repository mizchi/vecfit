//! 依存なしの小さな多層パーセプトロン (全結合 + ReLU) と、Adam による学習。
//! 簡約候補の特徴量から ΔSSE (誤差の増減) と Δbytes (バイト数の増減) を、
//! 局所最適化の直後と、さらに丸めた後の 2 通りで同時に回帰するのに使う。

use crate::quantize::Rng;

#[derive(Clone)]
struct Dense {
    nin: usize,
    nout: usize,
    w: Vec<f64>, // nout × nin
    b: Vec<f64>,
}

#[derive(Clone)]
pub struct Mlp {
    mu: Vec<f64>,
    sd: Vec<f64>,
    layers: Vec<Dense>,
    /// 入力の特徴量名。読み込み時に、使う側の特徴量と一致するか確かめる
    pub features: Vec<String>,
    /// 出どころ (学習データ、ハイパーパラメータ、検証の値) を `key<TAB>value` で持つ
    pub meta: Vec<(String, String)>,
}

pub const FORMAT: &str = "vecfit-mlp/4";
/// 出力の並び。どれも y_fwd で変換した値を予測する
pub const TARGETS: [&str; 4] = ["asinh(dsse)", "asinh(dbytes_obs)", "asinh(dsse_rnd)", "asinh(dbytes_rnd)"];
pub const OUT_DSSE: usize = 0;
pub const OUT_DBYTES: usize = 1;
pub const OUT_DSSE_RND: usize = 2;
pub const OUT_DBYTES_RND: usize = 3;

/// 目的変数の変換: 符号を保った対数的な圧縮 (ΔSSE も Δbytes も裾が重い)
pub fn y_fwd(v: f64) -> f64 {
    v.asinh()
}
pub fn y_inv(y: f64) -> f64 {
    y.sinh()
}

impl Mlp {
    fn new(sizes: &[usize], rng: &mut Rng) -> Self {
        let layers = sizes
            .windows(2)
            .map(|s| {
                let (nin, nout) = (s[0], s[1]);
                let scale = (2.0 / nin as f64).sqrt(); // He 初期化
                let w = (0..nin * nout).map(|_| (rng.f64() * 2.0 - 1.0) * scale * 1.7).collect();
                Dense { nin, nout, w, b: vec![0.0; nout] }
            })
            .collect();
        Mlp { mu: vec![0.0; sizes[0]], sd: vec![1.0; sizes[0]], layers, features: Vec::new(), meta: Vec::new() }
    }

    /// 各層の出力 (活性化後) を返す。最後の層は線形
    fn forward_all(&self, x: &[f64]) -> Vec<Vec<f64>> {
        let mut acts = vec![x.iter().zip(&self.mu).zip(&self.sd).map(|((v, m), s)| (v - m) / s).collect::<Vec<_>>()];
        for (li, l) in self.layers.iter().enumerate() {
            let inp = acts.last().unwrap();
            let last = li + 1 == self.layers.len();
            let out: Vec<f64> = (0..l.nout)
                .map(|o| {
                    let z = l.b[o] + (0..l.nin).map(|i| l.w[o * l.nin + i] * inp[i]).sum::<f64>();
                    if last { z } else { z.max(0.0) }
                })
                .collect();
            acts.push(out);
        }
        acts
    }

    /// 出力 (TARGETS の順、y_fwd で変換した空間)
    pub fn predict(&self, x: &[f64]) -> Vec<f64> {
        self.forward_all(x).pop().unwrap()
    }

    fn nparam(&self) -> usize {
        self.layers.iter().map(|l| l.w.len() + l.b.len()).sum()
    }

    /// 1 サンプルの二乗誤差の和 Σ(pred − y)² の勾配を scale 倍して grad に足す。並びは層ごとに w, b
    fn backprop(&self, x: &[f64], y: &[f64], scale: f64, grad: &mut [f64]) {
        let acts = self.forward_all(x);
        let mut delta: Vec<f64> = acts.last().unwrap().iter().zip(y).map(|(p, t)| 2.0 * (p - t) * scale).collect();
        let mut off = grad.len();
        for li in (0..self.layers.len()).rev() {
            let l = &self.layers[li];
            let inp = &acts[li];
            off -= l.w.len() + l.b.len();
            for o in 0..l.nout {
                for k in 0..l.nin {
                    grad[off + o * l.nin + k] += delta[o] * inp[k];
                }
                grad[off + l.w.len() + o] += delta[o];
            }
            if li > 0 {
                // ReLU: 前の層で活性化していた素子にだけ誤差を戻す
                delta =
                    (0..l.nin).map(|k| if inp[k] > 0.0 { (0..l.nout).map(|o| delta[o] * l.w[o * l.nin + k]).sum() } else { 0.0 }).collect();
            }
        }
    }

    /// 特徴量名が一致しなければ理由を返す (古いモデルを新しい特徴量で使うのを防ぐ)
    pub fn check_features(&self, names: &[&str]) -> Result<(), String> {
        if self.features.iter().map(String::as_str).eq(names.iter().copied()) {
            Ok(())
        } else {
            Err(format!("特徴量が一致しない。モデル: [{}] / 現在: [{}]。train で作り直す", self.features.join(","), names.join(",")))
        }
    }

    pub fn save(&self) -> String {
        let mut s = format!("{FORMAT}\nfeatures\t{}\ntarget\t{}\n", self.features.join(","), TARGETS.join(","));
        for (k, v) in &self.meta {
            s += &format!("{k}\t{v}\n");
        }
        s += "---\n";
        let line = |v: &[f64]| v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(" ") + "\n";
        let sizes: Vec<String> =
            std::iter::once(self.layers[0].nin).chain(self.layers.iter().map(|l| l.nout)).map(|n| n.to_string()).collect();
        s += &(sizes.join(" ") + "\n");
        s += &line(&self.mu);
        s += &line(&self.sd);
        for l in &self.layers {
            s += &line(&l.w);
            s += &line(&l.b);
        }
        s
    }

    pub fn load(text: &str) -> Result<Self, String> {
        // 見出しと数値の区切りは、ちょうど "---" だけの行 (値の中の "---" では切らない)
        let mut all = text.lines();
        let head: Vec<&str> = all.by_ref().take_while(|l| *l != "---").collect();
        let mut lines = all;
        let mut hl = head.into_iter();
        if hl.next() != Some(FORMAT) {
            return Err(format!("形式が違う ({FORMAT} が必要。古い形式なら train で作り直す)"));
        }
        let mut meta = crate::dataset::parse_meta(&hl.collect::<Vec<_>>().join("\n"));
        let take = |meta: &mut Vec<(String, String)>, key: &str| -> Result<String, String> {
            let i = meta.iter().position(|(k, _)| k == key).ok_or(format!("見出しに {key} が無い"))?;
            Ok(meta.remove(i).1)
        };
        let features: Vec<String> = take(&mut meta, "features")?.split(',').map(String::from).collect();
        let target = take(&mut meta, "target")?;
        if target != TARGETS.join(",") {
            return Err(format!("目的変数が違う: {target} ({} が必要)", TARGETS.join(",")));
        }
        let sizes: Vec<usize> = lines
            .next()
            .ok_or("層の大きさの行が無い")?
            .split(' ')
            .map(|t| t.parse::<usize>().ok().filter(|&n| n > 0).ok_or(format!("層の大きさが正の整数でない: {t}")))
            .collect::<Result<_, _>>()?;
        if sizes.len() < 2 || *sizes.last().unwrap() != TARGETS.len() {
            return Err(format!("層の大きさ {sizes:?}: 2 層以上で、出力は {} 次元である必要がある", TARGETS.len()));
        }
        let mut nums = |what: &str| -> Result<Vec<f64>, String> {
            let l = lines.next().ok_or(format!("{what} の行が足りない"))?;
            let v: Vec<f64> = l.split(' ').map(|t| t.parse::<f64>().map_err(|e| format!("{what}: {e}"))).collect::<Result<_, _>>()?;
            if v.iter().any(|x| !x.is_finite()) {
                return Err(format!("{what} に有限でない値がある"));
            }
            Ok(v)
        };
        let mu = nums("平均")?;
        let sd = nums("標準偏差")?;
        if features.len() != sizes[0] || mu.len() != sizes[0] || sd.len() != sizes[0] {
            return Err("特徴量の数が入力層の大きさと合わない".into());
        }
        if sd.iter().any(|&v| v <= 0.0) {
            return Err("標準偏差は正である必要がある".into());
        }
        let mut layers = Vec::new();
        for s in sizes.windows(2) {
            let n = s[0].checked_mul(s[1]).ok_or("層が大きすぎる")?;
            let (w, b) = (nums("重み")?, nums("バイアス")?);
            if w.len() != n || b.len() != s[1] {
                return Err("重みの数が層の大きさと合わない".into());
            }
            layers.push(Dense { nin: s[0], nout: s[1], w, b });
        }
        Ok(Mlp { mu, sd, layers, features, meta })
    }
}

/// 回帰の学習。xs: 特徴量、ys: 変換済みの目的変数 (行ごとに同じ次元)。損失は全出力の二乗誤差の和。
/// 戻り値は学習済みモデル (検証誤差が最小だったエポックのもの)。
/// 学習・検証のどちらかが空のときや、有限の検証誤差が一度も出なかったときはエラー
pub fn train(
    xs: &[Vec<f64>],
    ys: &[Vec<f64>],
    val: (&[Vec<f64>], &[Vec<f64>]),
    hidden: &[usize],
    epochs: usize,
    lr: f64,
    seed: u64,
) -> Result<Mlp, String> {
    if xs.is_empty() || val.0.is_empty() {
        return Err(format!("学習 {} 件 / 検証 {} 件: どちらも 1 件以上必要", xs.len(), val.0.len()));
    }
    if epochs == 0 || hidden.contains(&0) || !(lr.is_finite() && lr > 0.0) {
        return Err(format!("epochs ({epochs}) と隠れ層の幅 ({hidden:?}) は正、lr ({lr}) は正の有限値である必要がある"));
    }
    let d = xs[0].len();
    let k = ys.first().map_or(0, Vec::len);
    if k == 0 || ys.len() != xs.len() || ys.iter().chain(val.1).any(|y| y.len() != k) || val.1.len() != val.0.len() {
        return Err("目的変数の行数か次元が揃っていない".into());
    }
    let mut rng = Rng(seed);
    let mut sizes = vec![d];
    sizes.extend(hidden);
    sizes.push(k);
    let mut net = Mlp::new(&sizes, &mut rng);
    // 標準化
    for j in 0..d {
        let m = xs.iter().map(|x| x[j]).sum::<f64>() / xs.len() as f64;
        let v = xs.iter().map(|x| (x[j] - m).powi(2)).sum::<f64>() / xs.len() as f64;
        net.mu[j] = m;
        net.sd[j] = v.sqrt().max(1e-6);
    }
    let nparam = net.nparam();
    let (mut m1, mut m2) = (vec![0.0; nparam], vec![0.0; nparam]);
    let (b1, b2) = (0.9f64, 0.999f64);
    let mut step = 0;
    let mut order: Vec<usize> = (0..xs.len()).collect();
    let mut best: Option<(f64, Mlp)> = None;
    let batch = 64;
    for ep in 0..epochs {
        // シャッフル
        for i in (1..order.len()).rev() {
            order.swap(i, (rng.next() % (i as u64 + 1)) as usize);
        }
        for chunk in order.chunks(batch) {
            let mut grad = vec![0.0; nparam];
            for &i in chunk {
                net.backprop(&xs[i], &ys[i], 1.0 / chunk.len() as f64, &mut grad);
            }
            // Adam
            step += 1;
            let mut off = 0;
            for l in net.layers.iter_mut() {
                for p in l.w.iter_mut().chain(l.b.iter_mut()) {
                    let g = grad[off];
                    m1[off] = b1 * m1[off] + (1.0 - b1) * g;
                    m2[off] = b2 * m2[off] + (1.0 - b2) * g * g;
                    let mh = m1[off] / (1.0 - b1.powi(step));
                    let vh = m2[off] / (1.0 - b2.powi(step));
                    *p -= lr * mh / (vh.sqrt() + 1e-8);
                    off += 1;
                }
            }
        }
        let vloss = mse(&net, val.0, val.1);
        if vloss.is_finite() && best.as_ref().is_none_or(|b| vloss < b.0) {
            best = Some((vloss, net.clone()));
        }
        if ep % 50 == 0 || ep + 1 == epochs {
            println!("  epoch {ep:4}  train MSE {:.4}  val MSE {:.4}", mse(&net, xs, ys), vloss);
        }
    }
    best.map(|b| b.1).ok_or_else(|| "有限の検証誤差が一度も出なかった (学習が発散した)".into())
}

/// 出力ごとの平均二乗誤差
pub fn mse_each(net: &Mlp, xs: &[Vec<f64>], ys: &[Vec<f64>]) -> Vec<f64> {
    let k = ys.first().map_or(0, Vec::len);
    let mut s = vec![0.0; k];
    for (x, y) in xs.iter().zip(ys) {
        for (si, (p, t)) in s.iter_mut().zip(net.predict(x).iter().zip(y)) {
            *si += (p - t).powi(2);
        }
    }
    s.iter().map(|v| v / xs.len().max(1) as f64).collect()
}

/// 全出力の平均二乗誤差の和 (学習の損失と同じ尺度)
pub fn mse(net: &Mlp, xs: &[Vec<f64>], ys: &[Vec<f64>]) -> f64 {
    mse_each(net, xs, ys).iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy(n: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let mut rng = Rng(seed);
        let xs: Vec<Vec<f64>> = (0..n).map(|_| vec![rng.f64() * 4.0 - 2.0, rng.f64() * 10.0, rng.f64()]).collect();
        // 非線形 (|x0|, max) を含む 2 つの関数。ReLU 2 層なら表せる
        let ys = xs.iter().map(|x| vec![x[0].abs() - 0.1 * x[1] + 0.5, (x[2] - 0.5).max(0.0) * 3.0 - 0.2 * x[0]]).collect();
        (xs, ys)
    }

    #[test]
    fn backprop_matches_finite_difference() {
        let net = Mlp::new(&[3, 5, 4, 2], &mut Rng(3));
        let (x, y) = (vec![0.3, -1.2, 0.8], vec![0.7, -0.4]);
        let mut g = vec![0.0; net.nparam()];
        net.backprop(&x, &y, 1.0, &mut g);
        let loss = |n: &Mlp| n.predict(&x).iter().zip(&y).map(|(p, t)| (p - t).powi(2)).sum::<f64>();
        let eps = 1e-6;
        let mut idx = 0;
        for li in 0..net.layers.len() {
            let nw = net.layers[li].w.len();
            for k in 0..nw + net.layers[li].b.len() {
                let mut p = net.clone();
                let mut m = net.clone();
                if k < nw {
                    p.layers[li].w[k] += eps;
                    m.layers[li].w[k] -= eps;
                } else {
                    p.layers[li].b[k - nw] += eps;
                    m.layers[li].b[k - nw] -= eps;
                }
                let fd = (loss(&p) - loss(&m)) / (2.0 * eps);
                assert!((fd - g[idx]).abs() < 1e-5 * (1.0 + fd.abs()), "param {idx}: backprop {} vs 差分 {fd}", g[idx]);
                idx += 1;
            }
        }
        assert_eq!(idx, g.len());
    }

    #[test]
    fn learns_nonlinear_function() {
        let (xs, ys) = toy(2000, 1);
        let (vx, vy) = toy(300, 2);
        let net = train(&xs, &ys, (&vx, &vy), &[16, 16], 60, 3e-3, 7).unwrap();
        // 出力ごとに R² を見る (片方だけ学べていない、を見逃さない)
        for (j, e) in mse_each(&net, &vx, &vy).into_iter().enumerate() {
            let m = vy.iter().map(|y| y[j]).sum::<f64>() / vy.len() as f64;
            let var = vy.iter().map(|y| (y[j] - m).powi(2)).sum::<f64>() / vy.len() as f64;
            let r2 = 1.0 - e / var;
            assert!(r2 > 0.97, "出力 {j}: R² = {r2}");
        }
    }

    #[test]
    fn save_load_roundtrip() {
        let mut net = Mlp::new(&[3, 4, TARGETS.len()], &mut Rng(5));
        net.mu = vec![0.1, -0.2, 0.3];
        net.sd = vec![1.5, 2.0, 0.5];
        net.features = vec!["a".into(), "b".into(), "c".into()];
        net.meta = vec![("data_rows".into(), "123".into())];
        let back = Mlp::load(&net.save()).unwrap();
        let x = [0.4, -0.9, 2.0];
        assert_eq!(back.predict(&x), net.predict(&x));
        assert_eq!(back.features, net.features);
        assert_eq!(back.meta, net.meta);
        assert!(back.check_features(&["a", "b", "c"]).is_ok());
        assert!(back.check_features(&["a", "c", "b"]).is_err());
    }

    #[test]
    fn load_rejects_old_format() {
        assert!(Mlp::load("13 32 32 1\n0 0\n").is_err());
    }

    fn saved(sizes: &str, mu: &str, sd: &str, rest: &str) -> String {
        format!("{FORMAT}\nfeatures\ta,b\ntarget\t{}\ndata\ttrials---\n---\n{sizes}\n{mu}\n{sd}\n{rest}", TARGETS.join(","))
    }

    #[test]
    fn load_validates_shape_and_values() {
        // 見出しの値に "---" を含んでも読める
        let w = "0.5 -0.5 1 0 0 0 0 1";
        let ok = saved("2 4", "0 0", "1 1", &format!("{w}\n0.1 -1 0 0\n"));
        let net = Mlp::load(&ok).unwrap();
        assert_eq!(net.predict(&[2.0, 1.0]), vec![0.1 + 0.5, -1.0 + 2.0, 0.0, 1.0]);
        // 出力層が無い / 出力の次元が TARGETS と合わない
        assert!(Mlp::load(&saved("2", "0 0", "1 1", "")).is_err());
        assert!(Mlp::load(&saved("2 2", "0 0", "1 1", "0 0 0 0\n0 0\n")).is_err());
        assert!(Mlp::load(&saved("2 5", "0 0", "1 1", "0 0 0 0 0 0 0 0 0 0\n0 0 0 0 0\n")).is_err());
        // 層の大きさが 0、スケールが 0、非有限の重み
        assert!(Mlp::load(&saved("2 0 4", "0 0", "1 1", "\n\n\n0 0 0 0\n")).is_err());
        assert!(Mlp::load(&saved("2 4", "0 0", "1 0", &format!("{w}\n0.1 -1 0 0\n"))).is_err());
        assert!(Mlp::load(&saved("2 4", "0 0", "1 1", &format!("NaN {}\n0.1 -1 0 0\n", &w[4..]))).is_err());
        // 目的変数が 2 つの古い見出し
        assert!(Mlp::load(&ok.replace(&TARGETS.join(","), "asinh(dsse),asinh(dbytes_obs)")).is_err());
    }

    #[test]
    fn train_rejects_empty_or_invalid_settings() {
        let (xs, ys) = toy(10, 1);
        let empty: (&[Vec<f64>], &[Vec<f64>]) = (&[], &[]);
        assert!(train(&xs, &ys, empty, &[4], 1, 1e-3, 1).is_err());
        assert!(train(&[], &[], (&xs, &ys), &[4], 1, 1e-3, 1).is_err());
        assert!(train(&xs, &ys, (&xs, &ys), &[4], 0, 1e-3, 1).is_err());
        assert!(train(&xs, &ys, (&xs, &ys), &[0], 1, 1e-3, 1).is_err());
        assert!(train(&xs, &ys, (&xs, &ys), &[4], 1, f64::NAN, 1).is_err());
        assert!(train(&xs, &ys, (&xs, &ys[..5]), &[4], 1, 1e-3, 1).is_err());
        assert!(train(&xs, &ys, (&xs, &ys), &[4], 1, 1e-3, 1).is_ok());
    }
}
