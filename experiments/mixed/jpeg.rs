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

/// まとめて計算する数。ふつうの x86-64 と ARM の、1 つのレジスタに入る数
const M: usize = 4;
type Quad = [f32; M];
/// 8×8 のブロックを、左右の半分に分けたもの。半分ずつなら、計算の途中がレジスタに収まる
type Halves = [[Quad; N]; 2];

fn both(f: impl Fn(usize, usize, usize) -> f32) -> Halves {
    std::array::from_fn(|j| std::array::from_fn(|k| std::array::from_fn(|i| f(j, k, i))))
}

fn turn(b: &Halves) -> Halves {
    // 4×4 の転置は、隣どうしを 2 回組み合わせる形で書くと、まとめて計算される
    let quarter = |b: &[Quad]| -> [Quad; M] {
        let (a, b, c, d) = (b[0], b[1], b[2], b[3]);
        let (p, q) = ([a[0], b[0], a[1], b[1]], [a[2], b[2], a[3], b[3]]);
        let (r, s) = ([c[0], d[0], c[1], d[1]], [c[2], d[2], c[3], d[3]]);
        [[p[0], p[1], r[0], r[1]], [p[2], p[3], r[2], r[3]], [q[0], q[1], s[0], s[1]], [q[2], q[3], s[2], s[3]]]
    };
    [0, M].map(|y| {
        let (a, b) = (quarter(&b[0][y..][..M]), quarter(&b[1][y..][..M]));
        [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
    })
}

fn sum(a: &Quad, b: &Quad) -> Quad {
    std::array::from_fn(|i| a[i] + b[i])
}

fn sub(a: &Quad, b: &Quad) -> Quad {
    std::array::from_fn(|i| a[i] - b[i])
}

fn mix(c: [f32; 2], a: &Quad, b: &Quad) -> Quad {
    std::array::from_fn(|i| c[0] * a[i] + c[1] * b[i])
}

/// 8×8 の DCT。1 次元の変換を、入力の左右対称な分と反対称な分に分けて計算する。
/// 縦の変換を 2 回、間に転置を挟んで行うので、係数は転置した並び (横の周波数が先) になる
struct Dct {
    /// 0・4 番目の周波数の係数
    flat: f32,
    /// 2・6 番目の周波数の係数
    even: [f32; 2],
    /// 奇数番目の周波数の基底。対称な行列なので、逆変換にもそのまま使える
    odd: [Quad; M],
}

impl Dct {
    fn new() -> Dct {
        let basis = |k: usize, x: usize| (0.5 * (((2 * x + 1) * k) as f64 * std::f64::consts::PI / (2 * N) as f64).cos()) as f32;
        Dct {
            flat: basis(4, 0),
            even: [basis(2, 0), basis(2, 1)],
            odd: std::array::from_fn(|k| std::array::from_fn(|x| basis(2 * k + 1, x))),
        }
    }
    /// 奇数番目の周波数の分
    fn odd(&self, [a, b, c, d]: &[Quad; M]) -> [Quad; M] {
        self.odd.map(|m| std::array::from_fn(|i| m[0] * a[i] + m[1] * b[i] + m[2] * c[i] + m[3] * d[i]))
    }
    fn down(&self, b: &[Quad; N]) -> [Quad; N] {
        let s: [Quad; M] = std::array::from_fn(|x| sum(&b[x], &b[N - 1 - x]));
        let [k1, k3, k5, k7] = self.odd(&std::array::from_fn(|x| sub(&b[x], &b[N - 1 - x])));
        let (near, far) = (sum(&s[0], &s[3]), sum(&s[1], &s[2]));
        let (outer, inner) = (sub(&s[0], &s[3]), sub(&s[1], &s[2]));
        let [p, q] = self.even;
        let c = self.flat;
        [mix([c, c], &near, &far), k1, mix([p, q], &outer, &inner), k3, mix([c, -c], &near, &far), k5, mix([q, -p], &outer, &inner), k7]
    }
    fn up(&self, b: &[Quad; N]) -> [Quad; N] {
        let c = self.flat;
        let [p, q] = self.even;
        let (near, far) = (mix([c, c], &b[0], &b[4]), mix([c, -c], &b[0], &b[4]));
        let (outer, inner) = (mix([p, q], &b[2], &b[6]), mix([q, -p], &b[2], &b[6]));
        let s = [sum(&near, &outer), sum(&far, &inner), sub(&far, &inner), sub(&near, &outer)];
        let d = self.odd(&[b[1], b[3], b[5], b[7]]);
        std::array::from_fn(|x| if x < M { sum(&s[x], &d[x]) } else { sub(&s[N - 1 - x], &d[N - 1 - x]) })
    }
    fn forward(&self, [l, r]: &Halves) -> Halves {
        let [l, r] = turn(&[self.down(l), self.down(r)]);
        [self.down(&l), self.down(&r)]
    }
    fn inverse(&self, [l, r]: &Halves) -> Halves {
        let [l, r] = turn(&[self.up(l), self.up(r)]);
        [self.up(&l), self.up(&r)]
    }
}

/// 1 つの成分
struct Plane {
    /// いまの絵と、少し先に進めた絵 (2 u − 前の u)
    u: Vec<f32>,
    ahead: Vec<f32>,
    /// 双対変数 (右隣・下隣との差に掛かる重み)
    right: Vec<f32>,
    down: Vec<f32>,
    /// 間引きの幅
    sub: [usize; 2],
    /// ブロックごとの、係数の範囲の中心と、範囲の幅の半分 (並びは Dct と同じ)
    middle: Vec<Halves>,
    half: Halves,
}

fn quad(p: &[f32], at: usize) -> Quad {
    p[at..][..M].try_into().unwrap()
}

fn take(p: &[f32], at: usize, w: usize) -> Halves {
    [0, M].map(|x| std::array::from_fn(|y| quad(p, at + y * w + x)))
}

/// 幅 w の絵を、横 SX・縦 SY 画素ごとの平均に縮める
fn average<const SX: usize, const SY: usize>(p: &[f32], w: usize) -> Vec<f32> {
    let mut out = vec![0.0; p.len() / (SX * SY)];
    for (o, rows) in out.chunks_exact_mut(w / SX).zip(p.chunks_exact(SY * w)) {
        for row in rows.chunks_exact(w) {
            o.iter_mut().zip(row.as_chunks::<SX>().0).for_each(|(o, v)| *o += v.iter().sum::<f32>());
        }
        o.iter_mut().for_each(|o| *o *= 1.0 / (SX * SY) as f32);
    }
    out
}

/// 縮めた絵 d を、横 SX・縦 SY 倍に広げて p に足す
fn spread<const SX: usize, const SY: usize>(p: &mut [f32], w: usize, d: &[f32]) {
    for (rows, d) in p.chunks_exact_mut(SY * w).zip(d.chunks_exact(w / SX)) {
        for row in rows.chunks_exact_mut(w) {
            row.as_chunks_mut::<SX>().0.iter_mut().zip(d).for_each(|(v, d)| v.iter_mut().for_each(|v| *v += d));
        }
    }
}

/// 縦横が 8 の倍数の絵を、係数が範囲に収まる、一番近い絵にする
fn fit(p: &mut [f32], w: usize, middle: &[Halves], half: &Halves, dct: &Dct) {
    for (band, middle) in p.chunks_exact_mut(N * w).zip(middle.chunks_exact(w / N)) {
        for (x, m) in middle.iter().enumerate() {
            let c = dct.forward(&take(band, x * N, w));
            let new = both(|j, k, i| {
                let (c, lo, hi) = (c[j][k][i], m[j][k][i] - half[j][k][i], m[j][k][i] + half[j][k][i]);
                let v = if c > lo { c } else { lo };
                if v < hi { v } else { hi }
            });
            // 比べるのは、まとめて計算できるように、途中で抜けずに最後まで
            let bits = |h: &Halves| h.map(|h| h.map(|q| q.map(f32::to_bits)));
            let (a, b) = (bits(&new), bits(&c));
            let differ = a.as_flattened().as_flattened().iter().zip(b.as_flattened().as_flattened()).fold(0, |n, (a, b)| n | (a ^ b));
            if differ != 0 {
                for (j, half) in dct.inverse(&new).iter().enumerate() {
                    half.iter().enumerate().for_each(|(y, q)| band[x * N + j * M + y * w..][..M].copy_from_slice(q));
                }
            }
        }
    }
}

/// 1 行を、双対変数の向きに動かす。前の値は old に残す
fn climb(u: &mut [f32], old: &mut [f32], right: &[f32], down: &[f32]) {
    old.copy_from_slice(u);
    u[0] += TAU * (right[0] + down[0]);
    for (((u, x), left), y) in u[1..].iter_mut().zip(&right[1..]).zip(right).zip(&down[1..]) {
        *u += TAU * (x - left + y);
    }
}

impl Plane {
    fn new(u: Vec<f32>, w: usize, q: &Block, sub: [usize; 2], dct: &Dct) -> Plane {
        let small = match sub {
            [1, 1] => u.clone(),
            [2, 1] => average::<2, 1>(&u, w),
            [1, 2] => average::<1, 2>(&u, w),
            _ => average::<2, 2>(&u, w),
        };
        let (cw, ch) = (w / sub[0], u.len() / w / sub[1]);
        let small = unblur(small, cw, ch, sub);
        let q = both(|j, k, i| q[(j * M + i) * N + k].max(1.0));
        let middle = |at: usize| {
            let c = dct.forward(&take(&small, at, cw));
            both(|j, k, i| (c[j][k][i] / q[j][k][i]).round() * q[j][k][i])
        };
        let middle = (0..ch / N).flat_map(|y| (0..cw / N).map(move |x| (y * cw + x) * N)).map(middle).collect();
        let zero = vec![0.0; u.len()];
        Plane { ahead: u.clone(), right: zero.clone(), down: zero, u, sub, middle, half: both(|j, k, i| 0.5 * q[j][k][i]) }
    }
    /// 高さ high の帯のうち b 番目の絵を、1 回分進める
    fn advance(&mut self, b: usize, w: usize, high: usize, dct: &Dct) {
        let band = b * high * w..(b + 1) * high * w;
        let (u, ahead) = (&mut self.u[band.clone()], &mut self.ahead[band.clone()]);
        for (y, (u, ahead)) in u.chunks_exact_mut(w).zip(ahead.chunks_exact_mut(w)).enumerate() {
            let row = band.start + y * w;
            climb(u, ahead, &self.right[row..], &self.down[row..]);
            if row > 0 {
                u.iter_mut().zip(&self.down[row - w..]).for_each(|(u, up)| *u -= TAU * up);
            }
        }
        match self.sub {
            [1, 1] => self.project::<1, 1>(b, w, high, dct),
            [2, 1] => self.project::<2, 1>(b, w, high, dct),
            [1, 2] => self.project::<1, 2>(b, w, high, dct),
            _ => self.project::<2, 2>(b, w, high, dct),
        }
        self.u[band.clone()].iter().zip(&mut self.ahead[band]).for_each(|(u, a)| *a = 2.0 * u - *a);
    }
    /// 帯の係数を範囲に収める
    fn project<const SX: usize, const SY: usize>(&mut self, b: usize, w: usize, high: usize, dct: &Dct) {
        let u = &mut self.u[b * high * w..][..high * w];
        let count = u.len() / (SX * SY * N * N);
        let middle = &self.middle[b * count..][..count];
        if SX * SY == 1 {
            return fit(u, w, middle, &self.half, dct);
        }
        let old = average::<SX, SY>(u, w);
        let mut new = old.clone();
        fit(&mut new, w / SX, middle, &self.half, dct);
        new.iter_mut().zip(&old).for_each(|(n, o)| *n -= o);
        spread::<SX, SY>(u, w, &new);
    }
}

/// b 番目の帯の双対変数を、1 回分進める
fn pull(planes: &mut [Plane; 3], b: usize, w: usize, h: usize, high: usize, norm: &mut [f32]) {
    for y in b * high..(b + 1) * high {
        let row = y * w..(y + 1) * w;
        norm.fill(0.0);
        for p in planes.iter_mut() {
            let (right, down) = (&mut p.right[row.clone()], &mut p.down[row.clone()]);
            let a = &p.ahead[row.clone()];
            // 一番下の行には下隣が無い。同じ行を下隣とすれば、差は 0 になる
            let below = &p.ahead[if y + 1 < h { row.end } else { row.start }..][..w];
            for (((d, a), next), n) in right.iter_mut().zip(a).zip(&a[1..]).zip(&mut *norm) {
                *d += SIGMA * (next - a);
                *n += *d * *d;
            }
            for (((d, a), below), n) in down.iter_mut().zip(a).zip(below).zip(&mut *norm) {
                *d += SIGMA * (below - a);
                *n += *d * *d;
            }
        }
        norm.iter_mut().for_each(|n| *n = 1.0 / n.sqrt().max(1.0));
        for p in planes.iter_mut() {
            let (right, down) = (&mut p.right[row.clone()], &mut p.down[row.clone()]);
            right.iter_mut().zip(down).zip(&*norm).for_each(|((x, y), n)| (*x, *y) = (*x * n, *y * n));
        }
    }
}

/// 荒れを戻した絵を返す
pub fn restore(px: &[[u8; 3]], w: usize, h: usize, t: &Tables) -> Vec<[u8; 3]> {
    let dct = Dct::new();
    // ブロックの倍数まで、端の色で広げる
    let high = N * t.sub[1];
    let (pw, ph) = (w.next_multiple_of(N * t.sub[0]), h.next_multiple_of(high));
    let mut u: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::with_capacity(pw * ph));
    for i in 0..pw * ph {
        let [r, g, b] = px[(i / pw).min(h - 1) * w + (i % pw).min(w - 1)].map(|v| v as f32);
        u[0].push(0.299 * r + 0.587 * g + 0.114 * b - 128.0);
        u[1].push(-0.168_736 * r - 0.331_264 * g + 0.5 * b);
        u[2].push(0.5 * r - 0.418_688 * g - 0.081_312 * b);
    }
    let mut c = 0;
    let mut planes = u.map(|u| {
        c += 1;
        Plane::new(u, pw, &t.q[c - 1], if c == 1 { [1, 1] } else { t.sub }, &dct)
    });
    // ブロックの高さの帯ごとに、双対変数と絵を続けて進める。双対変数に要るのは下の帯の進める前の絵、絵に要るのは上の帯の
    // 進めた後の双対変数だけなので、上から順に進めれば、全体を 1 つずつ進めるのと同じ結果になる。同じ所を続けて触る分だけ速い
    let bands = ph / high;
    let mut norm = vec![0.0; pw];
    for _ in 0..STEPS {
        for b in 0..bands {
            pull(&mut planes, b, pw, ph, high, &mut norm);
            planes.iter_mut().for_each(|p| p.advance(b, pw, high, &dct));
        }
    }
    let mut u = planes.map(|p| p.u);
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
