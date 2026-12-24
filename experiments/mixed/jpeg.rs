//! JPEG で荒れた塗りを、平らに戻す。
//!
//! JPEG は、8×8 のブロックごとの DCT の係数を、量子化の幅 q の倍数に丸めて保存する。丸める前の係数は、読んだ値の ±q/2 の中にある。
//! その範囲に収まる絵のうち、全変動 (隣との色の差の合計) が一番小さいものを求める。
//! 描いた塗りや線は、荒れ (リンギングとブロックの段差) が丸めの幅の中に収まるので、平らに戻る。
//! 写真の模様は、丸めの幅を超えて残っているものなので、消えない。
//!
//! 解き方は主双対法 (Chambolle–Pock)。係数の範囲に収める計算は、DCT が直交変換なので、係数を範囲の端で切るだけでよい。
//! 最後に、ほとんど同じ色の所を 1 色にそろえ、整数に丸めるので、できた絵の係数は、その分だけ範囲から出ることがある

/// 反復の回数と歩幅。平らな所のうち、隣と同じ色に戻る割合は、60 回で 86%、200 回で 89%
const STEPS: usize = 60;
const TAU: f32 = 1.0;
/// 主双対法が収束する条件は TAU * SIGMA * 8 ≤ 1
const SIGMA: f32 = 1.0 / (8.0 * TAU);
/// 色をそろえる所の、隣との差の上限・ばらつきの上限・広さの下限 [px²] (settle)
const SETTLE_STEP: f32 = 0.25;
const SETTLE_SPREAD: f64 = 0.5;
const SETTLE_MIN: usize = 16;
/// ブロックの 1 辺
const N: usize = 8;

type Block = [f32; N * N];

/// 量子化の幅と、色差の間引き
pub struct Tables {
    /// Y・Cb・Cr の、係数ごとの幅
    pub q: [Block; 3],
    /// 色差の 1 画素が、横と縦に何画素分か
    pub sub: [usize; 2],
}

/// ジグザグの順で i 番目の係数の位置
fn zigzag() -> [usize; N * N] {
    let mut at: [usize; N * N] = std::array::from_fn(|i| i);
    at.sort_by_key(|i| {
        let (x, y) = (i % N, i / N);
        (x + y, if (x + y) % 2 == 0 { x } else { y })
    });
    at
}

/// JPEG のファイルから、量子化の表と色差の間引きを読む。JPEG でないものと、扱わない形 (YCbCr でないものなど) は None
pub fn tables(file: &[u8]) -> Option<Tables> {
    let order = zigzag();
    let mut tables: [Option<Block>; 4] = [None; 4];
    let mut rest = file.strip_prefix(&[0xFF, 0xD8])?;
    let mut frame = None;
    loop {
        let skip = rest.iter().position(|b| *b != 0xFF)?;
        let kind = *rest.get(skip)?;
        rest = &rest[skip + 1..];
        let size = u16::from_be_bytes([*rest.first()?, *rest.get(1)?]) as usize;
        let mut body = rest.get(2..size)?;
        rest = &rest[size..];
        match kind {
            0xDB => {
                while let Some((&head, tail)) = body.split_first() {
                    let wide = head >> 4 != 0;
                    let len = N * N * (1 + wide as usize);
                    let raw = tail.get(..len)?;
                    let value = |i: usize| if wide { u16::from_be_bytes([raw[2 * i], raw[2 * i + 1]]) } else { raw[i] as u16 };
                    let mut t = [0.0; N * N];
                    order.iter().enumerate().for_each(|(i, &at)| t[at] = value(i) as f32);
                    *tables.get_mut((head & 15) as usize)? = Some(t);
                    body = &tail[len..];
                }
            }
            // 色空間が RGB か CMYK のもの (Adobe の印)
            0xEE if body.starts_with(b"Adobe") && body.get(11) != Some(&1) => return None,
            0xC0..=0xC2 => frame = Some(body),
            // 画素の始まり
            0xDA => break,
            _ => {}
        }
    }
    let frame = frame?;
    // 白黒は、色差の無い絵として、Y の表だけを使う
    let part = |c: usize| {
        let p = frame.get(6 + 3 * c..9 + 3 * c)?;
        Some((tables[(p[2] & 3) as usize]?, [(p[1] >> 4) as usize, (p[1] & 15) as usize]))
    };
    let (y, most) = part(0)?;
    match *frame.get(5)? {
        1 => Some(Tables { q: [y; 3], sub: [1, 1] }),
        // 成分の名前が R・G・B のものは、Adobe の印が無くても RGB として読まれる
        3 if [6, 9, 12].map(|i| frame.get(i)) == [Some(&b'R'), Some(&b'G'), Some(&b'B')] => None,
        3 => {
            let ((cb, a), (cr, b)) = (part(1)?, part(2)?);
            (a == [1, 1] && b == [1, 1] && most.iter().all(|m| (1..=2).contains(m))).then_some(Tables { q: [y, cb, cr], sub: most })
        }
        _ => None,
    }
}

/// 8×8 の DCT。1 次元の変換を、入力の左右対称な分と反対称な分に分け、4×4 の積 2 つで計算する。
/// 縦の変換を 2 回、間に転置を挟んで行うので、係数は転置した並び (横の周波数が先) になる
struct Dct {
    /// [偶数番目の周波数, 奇数番目の周波数] の基底
    half: [[[f32; N / 2]; N / 2]; 2],
}

type Rows = [[f32; N]; N];

fn turn(b: &Rows) -> Rows {
    std::array::from_fn(|y| std::array::from_fn(|x| b[x][y]))
}

impl Dct {
    fn new() -> Dct {
        let basis = |k: usize, x: usize| {
            let scale = if k == 0 { (1.0 / N as f64).sqrt() } else { (2.0 / N as f64).sqrt() };
            (scale * ((2 * x + 1) as f64 * k as f64 * std::f64::consts::PI / (2 * N) as f64).cos()) as f32
        };
        Dct { half: std::array::from_fn(|odd| std::array::from_fn(|k| std::array::from_fn(|x| basis(2 * k + odd, x)))) }
    }
    fn down(&self, b: &Rows) -> Rows {
        let mut out = [[0.0; N]; N];
        for x in 0..N / 2 {
            let (a, z) = (&b[x], &b[N - 1 - x]);
            let part: [[f32; N]; 2] = [std::array::from_fn(|i| a[i] + z[i]), std::array::from_fn(|i| a[i] - z[i])];
            for (k, o) in out.iter_mut().enumerate() {
                let c = self.half[k % 2][k / 2][x];
                o.iter_mut().zip(&part[k % 2]).for_each(|(o, v)| *o += c * v);
            }
        }
        out
    }
    fn up(&self, b: &Rows) -> Rows {
        let mut out = [[0.0; N]; N];
        for x in 0..N / 2 {
            let mut part = [[0.0f32; N]; 2];
            for (k, r) in b.iter().enumerate() {
                let c = self.half[k % 2][k / 2][x];
                part[k % 2].iter_mut().zip(r).for_each(|(o, v)| *o += c * v);
            }
            out[x] = std::array::from_fn(|i| part[0][i] + part[1][i]);
            out[N - 1 - x] = std::array::from_fn(|i| part[0][i] - part[1][i]);
        }
        out
    }
    fn forward(&self, b: &Rows) -> Rows {
        self.down(&turn(&self.down(b)))
    }
    fn inverse(&self, c: &Rows) -> Rows {
        self.up(&turn(&self.up(c)))
    }
}

/// 1 つの成分の、係数の範囲
struct Bounds {
    /// ブロックごとの範囲の両端 (係数の並びは Dct と同じ)
    range: Vec<[Rows; 2]>,
}

/// 縦横が 8 の倍数の平面を、ブロックごとに見る
fn blocks(w: usize, h: usize) -> impl Iterator<Item = usize> {
    (0..h / N).flat_map(move |y| (0..w / N).map(move |x| (y * w + x) * N))
}

fn take(p: &[f32], at: usize, w: usize) -> Rows {
    std::array::from_fn(|y| p[at + y * w..][..N].try_into().unwrap())
}

impl Bounds {
    fn new(p: &[f32], w: usize, h: usize, q: &Block, dct: &Dct) -> Bounds {
        let range = |at: usize| {
            let c = dct.forward(&take(p, at, w));
            let end = |sign: f32| -> Rows {
                std::array::from_fn(|x| {
                    std::array::from_fn(|y| {
                        let q = q[y * N + x].max(1.0);
                        ((c[x][y] / q).round() + sign * 0.5) * q
                    })
                })
            };
            [end(-1.0), end(1.0)]
        };
        Bounds { range: blocks(w, h).map(range).collect() }
    }
    /// 係数が範囲に収まる、一番近い絵にする
    fn fit(&self, p: &mut [f32], w: usize, h: usize, dct: &Dct) {
        for (at, [lo, hi]) in blocks(w, h).zip(&self.range) {
            let c = dct.forward(&take(p, at, w));
            let new: Rows = std::array::from_fn(|x| std::array::from_fn(|y| c[x][y].max(lo[x][y]).min(hi[x][y])));
            if new != c {
                dct.inverse(&new).iter().enumerate().for_each(|(y, r)| p[at + y * w..][..N].copy_from_slice(r));
            }
        }
    }
}

/// 荒れを戻した絵を返す
pub fn restore(px: &[[u8; 3]], w: usize, h: usize, t: &Tables) -> Vec<[u8; 3]> {
    let dct = Dct::new();
    let [sx, sy] = t.sub;
    // ブロックの倍数まで、端の色で広げる
    let (pw, ph) = (w.next_multiple_of(N * sx), h.next_multiple_of(N * sy));
    let mut u: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::with_capacity(pw * ph));
    for i in 0..pw * ph {
        let [r, g, b] = px[(i / pw).min(h - 1) * w + (i % pw).min(w - 1)].map(|v| v as f32);
        u[0].push(0.299 * r + 0.587 * g + 0.114 * b - 128.0);
        u[1].push(-0.168_736 * r - 0.331_264 * g + 0.5 * b);
        u[2].push(0.5 * r - 0.418_688 * g - 0.081_312 * b);
    }
    // 間引いた色差の平面
    let (cw, ch) = (pw / sx, ph / sy);
    let shrink = |p: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0; cw * ch];
        for (y, row) in p.chunks_exact(pw).enumerate() {
            for (o, v) in out[y / sy * cw..][..cw].iter_mut().zip(row.chunks_exact(sx)) {
                *o += v.iter().sum::<f32>() / (sx * sy) as f32;
            }
        }
        out
    };
    let bounds: [Bounds; 3] = std::array::from_fn(|c| match c {
        0 => Bounds::new(&u[0], pw, ph, &t.q[0], &dct),
        _ => Bounds::new(&unblur(shrink(&u[c]), cw, ch, t.sub), cw, ch, &t.q[c], &dct),
    });
    let fit = |u: &mut [Vec<f32>; 3]| {
        bounds[0].fit(&mut u[0], pw, ph, &dct);
        for c in 1..3 {
            let old = shrink(&u[c]);
            let mut new = old.clone();
            bounds[c].fit(&mut new, cw, ch, &dct);
            for (y, row) in u[c].chunks_exact_mut(pw).enumerate() {
                let at = y / sy * cw;
                for ((v, a), b) in row.chunks_exact_mut(sx).zip(&new[at..]).zip(&old[at..]) {
                    v.iter_mut().for_each(|v| *v += a - b);
                }
            }
        }
    };
    // 双対変数 (右隣・下隣との差に掛かる重み)
    let mut dual: [[Vec<f32>; 2]; 3] = std::array::from_fn(|_| [vec![0.0; pw * ph], vec![0.0; pw * ph]]);
    let mut ahead = u.clone();
    let mut norm = vec![0.0f32; pw];
    for _ in 0..STEPS {
        for y in 0..ph {
            let row = y * pw..(y + 1) * pw;
            norm.fill(0.0);
            for (d, a) in dual.iter_mut().zip(&ahead) {
                let [dx, dy] = d;
                let (dx, dy, a0) = (&mut dx[row.clone()], &mut dy[row.clone()], &a[row.clone()]);
                for (d, v) in dx.iter_mut().zip(a0.windows(2)) {
                    *d += SIGMA * (v[1] - v[0]);
                }
                if y + 1 < ph {
                    for ((d, v), below) in dy.iter_mut().zip(a0).zip(&a[row.end..]) {
                        *d += SIGMA * (below - v);
                    }
                }
                for ((n, x), y) in norm.iter_mut().zip(&*dx).zip(&*dy) {
                    *n += x * x + y * y;
                }
            }
            norm.iter_mut().for_each(|n| *n = 1.0 / n.sqrt().max(1.0));
            for d in dual.iter_mut().flatten() {
                d[row.clone()].iter_mut().zip(&norm).for_each(|(d, n)| *d *= n);
            }
        }
        // ahead には前の u を残し、後で 2 u − (前の u) にする
        for ((u, a), [dx, dy]) in u.iter_mut().zip(&mut ahead).zip(&dual) {
            a.copy_from_slice(u);
            for y in 0..ph {
                let row = y * pw..(y + 1) * pw;
                let (u, dx, down) = (&mut u[row.clone()], &dx[row.clone()], &dy[row.clone()]);
                u.iter_mut().zip(dx).zip(down).for_each(|((u, x), y)| *u += TAU * (x + y));
                u[1..].iter_mut().zip(dx).for_each(|(u, x)| *u -= TAU * x);
                if y > 0 {
                    u.iter_mut().zip(&dy[row.start - pw..]).for_each(|(u, y)| *u -= TAU * y);
                }
            }
        }
        fit(&mut u);
        for (u, a) in u.iter().zip(&mut ahead) {
            a.iter_mut().zip(u).for_each(|(a, u)| *a = 2.0 * u - *a);
        }
    }
    settle(&mut u, pw, ph);
    (0..w * h)
        .map(|i| {
            let at = i / w * pw + i % w;
            // 整数に丸めてから RGB に直す。同じ塗りの中の、丸めの幅に満たない色のずれがそろう
            let [y, cb, cr] = [u[0][at].round() + 128.0, u[1][at].round(), u[2][at].round()];
            [y + 1.402 * cr, y - 0.344_136 * cb - 0.714_136 * cr, y + 1.772 * cb].map(|v| v.round().clamp(0.0, 255.0) as u8)
        })
        .collect()
}

/// 隣との差が SETTLE_STEP 以下の画素をつないだ所のうち、全体でも色のばらつき (標準偏差) が SETTLE_SPREAD 以下のものを、平均の色にそろえる。
/// 1 つの塗りが、線や文字のそばでわずかに違う色になっているのを直す。勾配や写真のなめらかな所は、つないだ全体ではばらつくので変わらない
pub fn settle(u: &mut [Vec<f32>; 3], w: usize, h: usize) {
    let mut seen = vec![false; w * h];
    let mut m = Vec::new();
    for s in 0..w * h {
        if std::mem::replace(&mut seen[s], true) {
            continue;
        }
        m.clear();
        m.push(s);
        let mut at = 0;
        while at < m.len() {
            let i = m[at];
            at += 1;
            for j in super::flat::neighbors(i, w, h) {
                if !seen[j] && u.iter().all(|u| (u[i] - u[j]).abs() <= SETTLE_STEP) {
                    seen[j] = true;
                    m.push(j);
                }
            }
        }
        let n = m.len() as f64;
        let mean = u.each_ref().map(|u| m.iter().map(|&i| u[i] as f64).sum::<f64>() / n);
        let spread = |c: usize| (m.iter().map(|&i| (u[c][i] as f64 - mean[c]).powi(2)).sum::<f64>() / n).sqrt();
        if m.len() >= SETTLE_MIN && (0..3).all(|c| spread(c) <= SETTLE_SPREAD) {
            for (u, mean) in u.iter_mut().zip(mean) {
                m.iter().for_each(|&i| u[i] = mean as f32);
            }
        }
    }
}

/// 読み込むときに、間引いた色差は隣と 3:1 で混ぜて広げられている。広げた後の平均は、間引いた値を (1, 6, 1) / 8 でぼかしたものなので、
/// ぼかす前に戻す
pub fn unblur(p: Vec<f32>, w: usize, h: usize, sub: [usize; 2]) -> Vec<f32> {
    let mut u = p.clone();
    // 係数の和が 1 で、中心の 6/8 が大きいので、差を足し戻すだけで収束する
    for _ in 0..12 {
        let mut b = u.clone();
        if sub[0] == 2 {
            for (o, r) in b.chunks_exact_mut(w).zip(u.chunks_exact(w)) {
                for x in 0..w {
                    o[x] = (6.0 * r[x] + r[x.saturating_sub(1)] + r[(x + 1).min(w - 1)]) / 8.0;
                }
            }
        }
        if sub[1] == 2 {
            let a = b.clone();
            for y in 0..h {
                let (up, down) = (y.saturating_sub(1) * w, (y + 1).min(h - 1) * w);
                for x in 0..w {
                    b[y * w + x] = (6.0 * a[y * w + x] + a[up + x] + a[down + x]) / 8.0;
                }
            }
        }
        u.iter_mut().zip(&b).zip(&p).for_each(|((u, b), p)| *u += p - b);
    }
    u
}
