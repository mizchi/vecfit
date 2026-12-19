//! 依存なしの小さな多層パーセプトロン (全結合 + ReLU) と、Adam による学習。
//! 簡約候補の特徴量から ΔSSE (誤差の増減) を回帰するのに使う。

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
}

/// 目的変数の変換: 符号を保った対数的な圧縮 (ΔSSE は裾が重い)
pub fn y_fwd(dsse: f64) -> f64 {
    dsse.asinh()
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
        Mlp { mu: vec![0.0; sizes[0]], sd: vec![1.0; sizes[0]], layers }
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

    pub fn predict(&self, x: &[f64]) -> f64 {
        self.forward_all(x).last().unwrap()[0]
    }

    pub fn save(&self) -> String {
        let mut s = String::new();
        let line = |v: &[f64]| v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(" ") + "\n";
        let sizes: Vec<String> = std::iter::once(self.layers[0].nin).chain(self.layers.iter().map(|l| l.nout)).map(|n| n.to_string()).collect();
        s += &(sizes.join(" ") + "\n");
        s += &line(&self.mu);
        s += &line(&self.sd);
        for l in &self.layers {
            s += &line(&l.w);
            s += &line(&l.b);
        }
        s
    }

    pub fn load(text: &str) -> Self {
        let mut lines = text.lines();
        let sizes: Vec<usize> = lines.next().unwrap().split(' ').map(|t| t.parse().unwrap()).collect();
        let mut nums = || -> Vec<f64> { lines.next().unwrap().split(' ').map(|t| t.parse().unwrap()).collect() };
        let mu = nums();
        let sd = nums();
        let layers = sizes.windows(2).map(|s| Dense { nin: s[0], nout: s[1], w: nums(), b: nums() }).collect();
        Mlp { mu, sd, layers }
    }
}

/// 回帰の学習。xs: 特徴量、ys: 変換済みの目的変数。
/// 戻り値は学習済みモデル (検証誤差が最小だったエポックのもの)
pub fn train(xs: &[Vec<f64>], ys: &[f64], val: (&[Vec<f64>], &[f64]), hidden: &[usize], epochs: usize, lr: f64, seed: u64) -> Mlp {
    let d = xs[0].len();
    let mut rng = Rng(seed);
    let mut sizes = vec![d];
    sizes.extend(hidden);
    sizes.push(1);
    let mut net = Mlp::new(&sizes, &mut rng);
    // 標準化
    for j in 0..d {
        let m = xs.iter().map(|x| x[j]).sum::<f64>() / xs.len() as f64;
        let v = xs.iter().map(|x| (x[j] - m).powi(2)).sum::<f64>() / xs.len() as f64;
        net.mu[j] = m;
        net.sd[j] = v.sqrt().max(1e-6);
    }
    let nparam: usize = net.layers.iter().map(|l| l.w.len() + l.b.len()).sum();
    let (mut m1, mut m2) = (vec![0.0; nparam], vec![0.0; nparam]);
    let (b1, b2) = (0.9f64, 0.999f64);
    let mut step = 0;
    let mut order: Vec<usize> = (0..xs.len()).collect();
    let mut best = (f64::INFINITY, net.clone());
    let batch = 64;
    for ep in 0..epochs {
        // シャッフル
        for i in (1..order.len()).rev() {
            order.swap(i, (rng.next() % (i as u64 + 1)) as usize);
        }
        for chunk in order.chunks(batch) {
            let mut grad = vec![0.0; nparam];
            for &i in chunk {
                let acts = net.forward_all(&xs[i]);
                // 出力の誤差 (MSE の微分)
                let mut delta = vec![2.0 * (acts.last().unwrap()[0] - ys[i]) / chunk.len() as f64];
                // 逆伝播
                let mut off = nparam;
                for li in (0..net.layers.len()).rev() {
                    let l = &net.layers[li];
                    let inp = &acts[li];
                    off -= l.w.len() + l.b.len();
                    for o in 0..l.nout {
                        for k in 0..l.nin {
                            grad[off + o * l.nin + k] += delta[o] * inp[k];
                        }
                        grad[off + l.w.len() + o] += delta[o];
                    }
                    if li > 0 {
                        let mut nd = vec![0.0; l.nin];
                        for (k, nd_k) in nd.iter_mut().enumerate() {
                            if inp[k] > 0.0 {
                                *nd_k = (0..l.nout).map(|o| delta[o] * l.w[o * l.nin + k]).sum();
                            }
                        }
                        delta = nd;
                    }
                }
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
        if vloss < best.0 {
            best = (vloss, net.clone());
        }
        if ep % 50 == 0 || ep + 1 == epochs {
            println!("  epoch {ep:4}  train MSE {:.4}  val MSE {:.4}", mse(&net, xs, ys), vloss);
        }
    }
    best.1
}

pub fn mse(net: &Mlp, xs: &[Vec<f64>], ys: &[f64]) -> f64 {
    xs.iter().zip(ys).map(|(x, y)| (net.predict(x) - y).powi(2)).sum::<f64>() / xs.len().max(1) as f64
}
