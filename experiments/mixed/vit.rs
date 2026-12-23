//! 学習済みの画像認識モデル (Vision Transformer) の計算。DINOv2 の重みのファイル (safetensors) をそのまま読み、
//! 画像を 14px 角の区画に分けて、区画ごとの特徴を出す。行列の積だけ matrixmultiply に任せる。

use std::ops::Range;

/// 重みのファイル。先頭 8 バイトがヘッダーの長さ、続いて
/// {"名前":{"dtype":"F32","shape":[…],"data_offsets":[始め,終わり]},…} の JSON、そのあとに値が並ぶ
struct Tensors<'a> {
    header: String,
    data: &'a [u8],
}

impl<'a> Tensors<'a> {
    fn parse(file: &'a [u8]) -> Result<Self, String> {
        let bad = || "safetensors のファイルではない".to_string();
        let (len, rest) = file.split_first_chunk::<8>().ok_or_else(bad)?;
        let len = usize::try_from(u64::from_le_bytes(*len)).map_err(|_| bad())?;
        let (header, data) = rest.split_at_checked(len).ok_or_else(bad)?;
        let mut header = String::from_utf8(header.to_vec()).map_err(|_| bad())?;
        header.retain(|c| !c.is_whitespace());
        if header.starts_with('{') { Ok(Tensors { header, data }) } else { Err(bad()) }
    }

    /// 形 shape の値。形は、読む側が知っている大きさと合っているかを確かめる (0 は、どの大きさでもよい)
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let key = format!("\"{name}\":{{");
        let at = self.header.find(&key).ok_or_else(|| format!("{name} が無い"))? + key.len();
        let body = self.header[at..].split('}').next().unwrap();
        let list = |key: &str| -> Option<Vec<usize>> {
            let s = &body[body.find(key)? + key.len()..];
            s[..s.find(']')?].split(',').map(|v| v.parse().ok()).collect()
        };
        let have = list("\"shape\":[").ok_or_else(|| format!("{name} の形が読めない"))?;
        if have.len() != shape.len() || have.iter().zip(shape).any(|(a, b)| *b != 0 && a != b) {
            return Err(format!("{name} の形が {have:?} で、{shape:?} と合わない"));
        }
        if !body.contains("\"dtype\":\"F32\"") {
            return Err(format!("{name} の型が F32 ではない"));
        }
        let bytes = match list("\"data_offsets\":[").as_deref() {
            Some(&[a, b]) => self.data.get(a..b),
            _ => None,
        };
        let size = have.iter().try_fold(4usize, |a, b| a.checked_mul(*b));
        let bytes = bytes.filter(|b| Some(b.len()) == size).ok_or_else(|| format!("{name} の値が足りない"))?;
        Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    }
}

/// 行列の一部: data の at から始まる rows×cols で、次の行・列までの間隔が step
#[derive(Clone, Copy)]
struct View {
    at: usize,
    rows: usize,
    cols: usize,
    step: [usize; 2],
}

impl View {
    /// 行を隙間なく並べた行列
    fn new(rows: usize, cols: usize) -> Self {
        View { at: 0, rows, cols, step: [cols, 1] }
    }
    fn t(self) -> Self {
        View { rows: self.cols, cols: self.rows, step: [self.step[1], self.step[0]], ..self }
    }
    fn columns(self, r: Range<usize>) -> Self {
        assert!(r.end <= self.cols);
        View { at: self.at + r.start * self.step[1], cols: r.len(), ..self }
    }
    /// 触る範囲が len に収まるか
    fn fits(&self, len: usize) -> bool {
        self.rows > 0 && self.cols > 0 && self.at + (self.rows - 1) * self.step[0] + (self.cols - 1) * self.step[1] < len
    }
}

/// c = scale · a b
fn mul(scale: f32, (a, va): (&[f32], View), (b, vb): (&[f32], View), (c, vc): (&mut [f32], View)) {
    assert!(va.cols == vb.rows && vc.rows == va.rows && vc.cols == vb.cols);
    assert!(va.fits(a.len()) && vb.fits(b.len()) && vc.fits(c.len()));
    // 書き込む先は、行どうしが重ならないものだけ
    assert!(vc.step[1] == 1 && vc.step[0] >= vc.cols);
    let s = |v: View| (v.step[0] as isize, v.step[1] as isize);
    let ((ra, ca), (rb, cb), (rc, cc)) = (s(va), s(vb), s(vc));
    // SAFETY: 触る範囲がどれもスライスに収まることと、c の要素が重ならないことは、上で確かめた。c は &mut なので a・b とも重ならない
    unsafe {
        let (a, b, c) = (a.as_ptr().add(va.at), b.as_ptr().add(vb.at), c.as_mut_ptr().add(vc.at));
        matrixmultiply::sgemm(va.rows, va.cols, vb.cols, scale, a, ra, ca, b, rb, cb, 0.0, c, rc, cc);
    }
}

/// e^x (−87 ≤ x ≤ 0 で使う)。誤差は 1e-6 以下。標準の exp と違って、コンパイラが何個もまとめて計算できる形にしてある
fn exp(x: f32) -> f32 {
    // 1.5 × 2^23 を足すと小数部が丸められ、下位のビットに整数 n が入る
    const ROUND: f32 = 12582912.0;
    let x = x.max(-87.0);
    let z = x * std::f32::consts::LOG2_E + ROUND;
    let r = x - (z - ROUND) * std::f32::consts::LN_2;
    // |r| ≤ ln2 / 2 での多項式と、2^n
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r / 720.0)))));
    p * f32::from_bits(z.to_bits().wrapping_add(127) << 23)
}

/// GELU: x Φ(x)。Φ は誤差関数の近似 (Abramowitz & Stegun 7.1.26、誤差 1.5e-7) で出す
fn gelu(x: f32) -> f32 {
    let a = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let p = t * (0.2548296 + t * (-0.28449674 + t * (1.4214138 + t * (-1.4531521 + t * 1.0614054))));
    let tail = 0.5 * p * exp(-a * a);
    x * if x > 0.0 { 1.0 - tail } else { tail }
}

/// 8 個おきに畳み込んでから 1 つにする (順に足すと、まとめて計算できない)
fn fold(row: &[f32], init: f32, f: impl Fn(f32, f32) -> f32) -> f32 {
    let mut acc = [init; 8];
    for c in row.chunks(8) {
        acc.iter_mut().zip(c).for_each(|(a, v)| *a = f(*a, *v));
    }
    acc.into_iter().fold(init, &f)
}

/// 和が 1 になる重みにする
fn softmax(row: &mut [f32]) {
    let max = fold(row, f32::MIN, |a, b| if a > b { a } else { b });
    row.iter_mut().for_each(|v| *v = exp(*v - max));
    let scale = 1.0 / fold(row, 0.0, |a, b| a + b);
    row.iter_mut().for_each(|v| *v *= scale);
}

struct Linear {
    /// 出力×入力
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Linear {
    fn read(t: &Tensors, name: &str, input: usize, output: usize) -> Result<Self, String> {
        Ok(Linear { w: t.get(&format!("{name}.weight"), &[output, input])?, b: t.get(&format!("{name}.bias"), &[output])? })
    }
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let output = self.b.len();
        let input = self.w.len() / output;
        let n = x.len() / input;
        let mut y = vec![0.0; n * output];
        mul(1.0, (x, View::new(n, input)), (&self.w, View::new(output, input).t()), (&mut y, View::new(n, output)));
        for row in y.chunks_exact_mut(output) {
            row.iter_mut().zip(&self.b).for_each(|(v, b)| *v += b);
        }
        y
    }
}

/// 行ごとに平均 0・分散 1 にそろえてから、列ごとに伸ばして足す
struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    fn read(t: &Tensors, name: &str, dim: usize) -> Result<Self, String> {
        Ok(Norm { w: t.get(&format!("{name}.weight"), &[dim])?, b: t.get(&format!("{name}.bias"), &[dim])? })
    }
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut y = x.to_vec();
        for row in y.chunks_exact_mut(self.w.len()) {
            let n = row.len() as f32;
            let mean = row.iter().sum::<f32>() / n;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
            let s = 1.0 / (var + 1e-6).sqrt();
            for (v, (w, b)) in row.iter_mut().zip(self.w.iter().zip(&self.b)) {
                *v = (*v - mean) * s * w + b;
            }
        }
        y
    }
}

struct Block {
    norm: [Norm; 2],
    /// 問い合わせ・鍵・値
    qkv: [Linear; 3],
    out: Linear,
    mlp: [Linear; 2],
    /// 足し戻すときの、列ごとの倍率
    scale: [Vec<f32>; 2],
}

impl Block {
    fn read(t: &Tensors, i: usize, dim: usize) -> Result<Self, String> {
        let p = |s: &str| format!("encoder.layer.{i}.{s}");
        let qkv = |s: &str| Linear::read(t, &p(&format!("attention.attention.{s}")), dim, dim);
        Ok(Block {
            norm: [Norm::read(t, &p("norm1"), dim)?, Norm::read(t, &p("norm2"), dim)?],
            qkv: [qkv("query")?, qkv("key")?, qkv("value")?],
            out: Linear::read(t, &p("attention.output.dense"), dim, dim)?,
            mlp: [Linear::read(t, &p("mlp.fc1"), dim, 4 * dim)?, Linear::read(t, &p("mlp.fc2"), 4 * dim, dim)?],
            scale: [t.get(&p("layer_scale1.lambda1"), &[dim])?, t.get(&p("layer_scale2.lambda1"), &[dim])?],
        })
    }

    /// 区画どうしで特徴を混ぜる (multi-head attention)
    fn attend(&self, x: &[f32], dim: usize, heads: usize) -> Vec<f32> {
        let n = x.len() / dim;
        let [q, k, v] = [0, 1, 2].map(|i| self.qkv[i].apply(x));
        let (all, square) = (View::new(n, dim), View::new(n, n));
        let (mut y, mut near) = (vec![0.0; n * dim], vec![0.0; n * n]);
        let size = dim / heads;
        for h in 0..heads {
            let part = all.columns(h * size..(h + 1) * size);
            mul(1.0 / (size as f32).sqrt(), (&q, part), (&k, part.t()), (&mut near, square));
            near.chunks_exact_mut(n).for_each(softmax);
            mul(1.0, (&near, square), (&v, part), (&mut y, part));
        }
        self.out.apply(&y)
    }

    fn apply(&self, x: &mut [f32], dim: usize, heads: usize) {
        let add = |y: &[f32], scale: &[f32], x: &mut [f32]| {
            for (x, y) in x.chunks_exact_mut(dim).zip(y.chunks_exact(dim)) {
                x.iter_mut().zip(y.iter().zip(scale)).for_each(|(x, (y, s))| *x += y * s);
            }
        };
        let y = self.attend(&self.norm[0].apply(x), dim, heads);
        add(&y, &self.scale[0], x);
        let mut y = self.mlp[0].apply(&self.norm[1].apply(x));
        y.iter_mut().for_each(|v| *v = gelu(*v));
        add(&self.mlp[1].apply(&y), &self.scale[1], x);
    }
}

pub struct Vit {
    pub dim: usize,
    heads: usize,
    /// 区画の 1 辺 [px]
    pub patch: usize,
    /// 画像全体を表す、区画と並べて入れる 1 行
    cls: Vec<f32>,
    /// 位置の特徴: cls の 1 行と、side×side の区画の分
    pos: Vec<f32>,
    side: usize,
    embed: Linear,
    blocks: Vec<Block>,
    norm: Norm,
}

impl Vit {
    /// dim は特徴の数、heads は attention を分ける数、depth は層の数、side は学習したときの 1 辺の区画の数
    pub fn read(file: &[u8], dim: usize, heads: usize, depth: usize, patch: usize, side: usize) -> Result<Self, String> {
        let t = Tensors::parse(file)?;
        let embed = "embeddings.patch_embeddings.projection";
        Ok(Vit {
            dim,
            heads,
            patch,
            cls: t.get("embeddings.cls_token", &[1, 1, dim])?,
            pos: t.get("embeddings.position_embeddings", &[1, side * side + 1, dim])?,
            side,
            embed: Linear { w: t.get(&format!("{embed}.weight"), &[dim, 3, patch, patch])?, b: t.get(&format!("{embed}.bias"), &[dim])? },
            blocks: (0..depth).map(|i| Block::read(&t, i, dim)).collect::<Result<_, _>>()?,
            norm: Norm::read(&t, "layernorm", dim)?,
        })
    }

    /// 区画ごとの特徴 (gh×gw 行、dim 列)。input は 3 チャンネルの面を順に並べた (3, gh·patch, gw·patch)
    pub fn features(&self, input: &[f32], gw: usize, gh: usize) -> Vec<f32> {
        let (p, w, h) = (self.patch, gw * self.patch, gh * self.patch);
        assert_eq!(input.len(), 3 * w * h);
        let mut cells = Vec::with_capacity(input.len());
        for k in 0..gw * gh {
            let (x, y) = (k % gw * p, k / gw * p);
            for plane in input.chunks_exact(w * h) {
                for row in y..y + p {
                    cells.extend_from_slice(&plane[row * w + x..row * w + x + p]);
                }
            }
        }
        let mut x = self.cls.clone();
        x.extend(self.embed.apply(&cells));
        x.iter_mut().zip(self.positions(gw, gh)).for_each(|(v, p)| *v += p);
        for b in &self.blocks {
            b.apply(&mut x, self.dim, self.heads);
        }
        self.norm.apply(&x).split_off(self.dim)
    }

    /// 位置の特徴を、gw×gh の区画に合わせて伸び縮みさせる (双 3 次補間、a = −0.75。縁の外は縁の値)
    fn positions(&self, gw: usize, gh: usize) -> Vec<f32> {
        let (dim, side) = (self.dim, self.side);
        if (gw, gh) == (side, side) {
            return self.pos.clone();
        }
        let taps = |i: usize, n: usize| {
            let at = (i as f64 + 0.5) * side as f64 / n as f64 - 0.5;
            let f = at - at.floor();
            let near = |t: f64| 1.0 + t * t * (1.25 * t - 2.25);
            let far = |t: f64| -0.75 * (t * (t * (t - 5.0) + 8.0) - 4.0);
            let w = [far(1.0 + f), near(f), near(1.0 - f), far(2.0 - f)];
            std::array::from_fn::<_, 4, _>(|k| {
                let j = (at.floor() as i64 + k as i64 - 1).clamp(0, side as i64 - 1) as usize;
                (j, w[k] as f32)
            })
        };
        let mut out = self.pos[..dim].to_vec();
        for y in 0..gh {
            for x in 0..gw {
                let from = out.len();
                out.resize(from + dim, 0.0);
                for (j, wy) in taps(y, gh) {
                    for (i, wx) in taps(x, gw) {
                        let src = &self.pos[(1 + j * side + i) * dim..][..dim];
                        out[from..].iter_mut().zip(src).for_each(|(o, s)| *o += wy * wx * s);
                    }
                }
            }
        }
        out
    }
}
