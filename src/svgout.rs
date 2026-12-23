//! 最小バイトを狙うパスデータの書き出し。
//!
//! - 座標は 10^-prec の格子上の整数で扱い、相対座標の丸め誤差が累積しないようにする
//! - 相対/絶対の短い方、h/v、s (滑らか 3 次)、q、同じコマンド文字の省略
//! - 数値の区切りは必要なときだけ ("-" や 2 つ目の "." の前は不要)
//! - 色ごとに 1 つの <path> にまとめる (要素を増やすより subpath の方が短い)

use crate::fit::{P, Seg, Shape};

pub struct PathWriter {
    pub d: String,
    scale: f64,
    prec: u32,
    /// 10^prec
    unit: i64,
    last_cmd: Option<char>,
    last_num_dot: bool,
    after_cmd: bool,
    cur: (i64, i64),
    sub_start: (i64, i64),
    prev_c2: Option<(i64, i64)>,
    first: bool,
    smooth_thr: i64,
}

impl PathWriter {
    pub fn new(prec: u32, tol: f64) -> Self {
        let scale = 10f64.powi(prec as i32);
        PathWriter {
            // 伸ばすたびに確保し直さないよう、はじめに少し取っておく
            d: String::with_capacity(256),
            scale,
            prec,
            unit: 10i64.pow(prec),
            last_cmd: None,
            last_num_dot: false,
            after_cmd: false,
            cur: (0, 0),
            sub_start: (0, 0),
            prev_c2: None,
            first: true,
            smooth_thr: (tol * 0.3 * scale).round() as i64,
        }
    }

    fn g(&self, q: P) -> (i64, i64) {
        ((q.x * self.scale).round() as i64, (q.y * self.scale).round() as i64)
    }

    #[cfg(test)]
    fn fmt(&self, v: i64) -> String {
        let mut buf = [0u8; NUM_BUF];
        let n = self.fmt_bytes(v, &mut buf);
        String::from_utf8(buf[..n].to_vec()).unwrap()
    }

    /// 10^-prec の格子の整数 v を、最短の 10 進表記 ("0.5" は ".5"、末尾の 0 は書かない) で buf に書いて、長さを返す
    /// (文字列を伸ばさずに、手元の配列で作る)
    fn fmt_bytes(&self, v: i64, buf: &mut [u8; NUM_BUF]) -> usize {
        let (neg, a) = (v < 0, v.unsigned_abs());
        let s = self.unit as u64;
        let (ip, mut fp) = (a / s, a % s);
        let mut n = 0;
        if neg {
            buf[0] = b'-';
            n = 1;
        }
        if ip != 0 || fp == 0 {
            n += put_uint(&mut buf[n..], ip);
        }
        if fp != 0 {
            buf[n] = b'.';
            n += 1;
            // 先頭の 0 を残し、末尾の 0 を落とす
            let mut w = self.prec as usize;
            while fp % 10 == 0 {
                fp /= 10;
                w -= 1;
            }
            let digits = fp.ilog10() as usize + 1;
            for _ in digits..w {
                buf[n] = b'0';
                n += 1;
            }
            n += put_uint(&mut buf[n..], fp);
        }
        n
    }

    /// fmt(v) の長さ (文字列を作らずに)
    fn fmt_len(&self, v: i64) -> usize {
        let s = self.unit;
        let a = v.unsigned_abs() as i64;
        let (ip, mut fp) = (a / s, a % s);
        let mut n = (v < 0) as usize;
        if ip != 0 || fp == 0 {
            n += ip.max(1).ilog10() as usize + 1;
        }
        if fp != 0 {
            let mut w = self.prec as usize;
            while fp % 10 == 0 {
                fp /= 10;
                w -= 1;
            }
            n += 1 + w;
        }
        n
    }

    fn num(&mut self, v: i64) {
        let mut buf = [0u8; NUM_BUF];
        let n = self.fmt_bytes(v, &mut buf);
        let s = &buf[..n];
        // 区切りは、"-" の前と、小数点を含む数の後の "." の前には要らない
        if !self.after_cmd && !(s[0] == b'-' || (s[0] == b'.' && self.last_num_dot)) {
            self.d.push(' ');
        }
        // 書いたのは ASCII だけなので、まとめて足す (1 文字ずつ足すより速い)
        self.d.push_str(std::str::from_utf8(s).unwrap());
        self.last_num_dot = s.contains(&b'.');
        self.after_cmd = false;
    }

    fn cmd(&mut self, c: char) {
        let implicit = match self.last_cmd {
            Some('m') => c == 'l',
            Some(l) => l == c && !matches!(c, 'm' | 'M' | 'z'),
            None => false,
        };
        if !implicit {
            self.d.push(c);
            self.after_cmd = true;
        }
        self.last_cmd = Some(c);
        if c != 'c' && c != 's' {
            self.prev_c2 = None;
        }
    }

    fn rel_len(&self, d: (i64, i64)) -> usize {
        self.fmt_len(d.0) + self.fmt_len(d.1)
    }

    fn move_to(&mut self, q: P) {
        let a = self.g(q);
        let rel = (a.0 - self.cur.0, a.1 - self.cur.1);
        if self.first || self.rel_len(a) <= self.rel_len(rel) {
            self.cmd('M');
            self.num(a.0);
            self.num(a.1);
        } else {
            self.cmd('m');
            self.num(rel.0);
            self.num(rel.1);
        }
        self.first = false;
        self.cur = a;
        self.sub_start = a;
    }

    fn line_to(&mut self, q: P) {
        let a = self.g(q);
        let (dx, dy) = (a.0 - self.cur.0, a.1 - self.cur.1);
        if dx == 0 && dy == 0 {
            return;
        }
        if dy == 0 {
            self.cmd('h');
            self.num(dx);
        } else if dx == 0 {
            self.cmd('v');
            self.num(dy);
        } else {
            // "M" の直後の暗黙コマンドは絶対 L なので明示する
            if self.last_cmd == Some('M') {
                self.d.push('l');
                self.after_cmd = true;
                self.last_cmd = Some('l');
            } else {
                self.cmd('l');
            }
            self.num(dx);
            self.num(dy);
        }
        self.cur = a;
    }

    fn cubic_to(&mut self, c1: P, c2: P, e: P) {
        let (c1, c2, e) = (self.g(c1), self.g(c2), self.g(e));
        let r = |q: (i64, i64), cur: (i64, i64)| (q.0 - cur.0, q.1 - cur.1);
        let smooth = self.prev_c2.is_some_and(|pc| {
            let refl = (2 * self.cur.0 - pc.0, 2 * self.cur.1 - pc.1);
            (refl.0 - c1.0).abs() <= self.smooth_thr && (refl.1 - c1.1).abs() <= self.smooth_thr
        });
        let cur = self.cur;
        if smooth {
            self.cmd('s');
        } else {
            self.cmd('c');
            let a = r(c1, cur);
            self.num(a.0);
            self.num(a.1);
        }
        let b = r(c2, cur);
        let c = r(e, cur);
        self.num(b.0);
        self.num(b.1);
        self.num(c.0);
        self.num(c.1);
        self.prev_c2 = Some(c2);
        self.cur = e;
    }

    fn quad_to(&mut self, c: P, e: P) {
        let (c, e) = (self.g(c), self.g(e));
        self.cmd('q');
        self.num(c.0 - self.cur.0);
        self.num(c.1 - self.cur.1);
        self.num(e.0 - self.cur.0);
        self.num(e.1 - self.cur.1);
        self.cur = e;
    }

    fn close(&mut self) {
        self.cmd('z');
        self.cur = self.sub_start;
    }

    pub fn shape(&mut self, s: &Shape) {
        match s {
            Shape::Ellipse { c, rx, ry, rot, sweep } => {
                let th = rot.to_radians();
                let u = crate::fit::p(th.cos(), th.sin()) * *rx;
                self.move_to(*c + u);
                let a = self.cur;
                let b = self.g(*c - u);
                let delta = (b.0 - a.0, b.1 - a.1);
                // ちょうど 180° の弧は丸めに弱い: 弦が 2rx より短いと、仕様上、中心が横にずれた円弧になる。
                // 半径を丸め後の弦の半分以下にしておけば、renderer が半径を弦に合わせて拡大するだけで済む。
                let chord = ((delta.0 * delta.0 + delta.1 * delta.1) as f64).sqrt();
                let rx_raw = (rx * self.scale).round() as i64;
                let ry_raw = (ry * self.scale).round() as i64;
                let rxg = rx_raw.min((chord / 2.0).floor() as i64);
                // ほぼ円なら半径を揃え、回転角は意味がないので 0 にする (短くなる)
                let circle = (rx_raw - ry_raw).abs() <= 1;
                let ryg = if circle { rxg } else { ry_raw };
                let rotg = if circle { 0 } else { (rot.round() as i64) * 10i64.pow(self.prec) };
                for sign in [1, -1] {
                    self.cmd('a');
                    self.num(rxg);
                    self.num(ryg);
                    self.num(rotg);
                    self.num(10i64.pow(self.prec)); // large-arc = 1
                    self.num(if *sweep { 10i64.pow(self.prec) } else { 0 });
                    self.num(sign * delta.0);
                    self.num(sign * delta.1);
                }
                self.cur = a;
                self.close();
            }
            Shape::Path { start, segs } => {
                self.move_to(*start);
                let n = segs.len();
                for (i, s) in segs.iter().enumerate() {
                    match s {
                        // 最後の直線は z で代用
                        Seg::Line(_) if i == n - 1 => {}
                        Seg::Line(e) => self.line_to(*e),
                        Seg::Cubic(c1, c2, e) => self.cubic_to(*c1, *c2, *e),
                        Seg::Quad(c, e) => self.quad_to(*c, *e),
                    }
                }
                self.close();
            }
        }
    }
}

/// 書き出しの状態のうち、この先の出力を左右するもの (d と、書き出しの設定を除く)
#[derive(Clone, Copy, PartialEq)]
struct State {
    last_cmd: Option<char>,
    last_num_dot: bool,
    after_cmd: bool,
    cur: (i64, i64),
    sub_start: (i64, i64),
    prev_c2: Option<(i64, i64)>,
    first: bool,
}

/// 覚えておく図形・線の数の上限 (超えたら捨てる)
const PIECES_MAX: usize = 1 << 14;

/// (書き出しの設定, 書く前の状態, 図形の座標) → (書き足す文字列, 書いた後の状態)。
/// 書き出しは、書く前の状態と図形だけで決まるので、同じなら覚えた文字列を足せばよい
type Pieces = std::collections::HashMap<Vec<u64>, (String, State), KeyHash>;

thread_local! {
    /// 鍵を作る作業用の配列と、覚えた文字列
    static PIECES: std::cell::RefCell<(Vec<u64>, Pieces)> = Default::default();
}

/// u64 の並びの鍵を混ぜるだけのハッシュ (既定の SipHash より速い)
#[derive(Default, Clone, Copy)]
struct KeyHash;

impl std::hash::BuildHasher for KeyHash {
    type Hasher = KeyHasher;
    fn build_hasher(&self) -> KeyHasher {
        KeyHasher(0)
    }
}

struct KeyHasher(u64);

impl std::hash::Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        let mut it = bytes.chunks_exact(8);
        for c in &mut it {
            self.write_u64(u64::from_le_bytes(c.try_into().unwrap()));
        }
        for &b in it.remainder() {
            self.write_u64(b as u64);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
}

fn push_p(k: &mut Vec<u64>, q: P) {
    k.extend([q.x.to_bits(), q.y.to_bits()]);
}

fn push_segs(k: &mut Vec<u64>, segs: &[Seg]) {
    for s in segs {
        match s {
            Seg::Line(e) => {
                k.push(1);
                push_p(k, *e);
            }
            Seg::Cubic(c1, c2, e) => {
                k.push(2);
                for q in [c1, c2, e] {
                    push_p(k, *q);
                }
            }
            Seg::Quad(c, e) => {
                k.push(3);
                for q in [c, e] {
                    push_p(k, *q);
                }
            }
        }
    }
}

impl PathWriter {
    fn state(&self) -> State {
        State {
            last_cmd: self.last_cmd,
            last_num_dot: self.last_num_dot,
            after_cmd: self.after_cmd,
            cur: self.cur,
            sub_start: self.sub_start,
            prev_c2: self.prev_c2,
            first: self.first,
        }
    }

    fn set_state(&mut self, st: State) {
        self.last_cmd = st.last_cmd;
        self.last_num_dot = st.last_num_dot;
        self.after_cmd = st.after_cmd;
        self.cur = st.cur;
        self.sub_start = st.sub_start;
        self.prev_c2 = st.prev_c2;
        self.first = st.first;
    }

    /// write で書くのと同じ文字列を足す。書く前の状態と geom (図形の座標) が前と同じなら、覚えた文字列を使う
    /// 同じ状態から、geom が同じ鍵を書く図形を書くなら、覚えた文字列を使う (なければ write で書いて覚える)。
    /// 鍵は図形を決めるものでなければならない (同じ鍵なら write が同じ文字列を書く)
    pub fn cached(&mut self, geom: impl FnOnce(&mut Vec<u64>), write: impl FnOnce(&mut Self)) {
        let st = self.state();
        let hit = PIECES.with_borrow_mut(|(key, map)| {
            key.clear();
            key.extend([self.prec as u64, self.scale.to_bits(), self.smooth_thr as u64]);
            key.extend([st.last_cmd.map_or(u64::MAX, |c| c as u64), st.last_num_dot as u64, st.after_cmd as u64, st.first as u64]);
            key.extend([st.cur.0, st.cur.1, st.sub_start.0, st.sub_start.1].map(|v| v as u64));
            match st.prev_c2 {
                Some(c) => key.extend([1, c.0 as u64, c.1 as u64]),
                None => key.push(0),
            }
            geom(key);
            map.get(key.as_slice()).map(|(piece, after)| {
                self.d.push_str(piece);
                *after
            })
        });
        match hit {
            Some(after) => self.set_state(after),
            None => {
                let start = self.d.len();
                write(self);
                let piece = self.d[start..].to_string();
                let after = self.state();
                PIECES.with_borrow_mut(|(key, map)| {
                    if map.len() >= PIECES_MAX {
                        map.clear();
                    }
                    map.insert(key.clone(), (piece, after));
                });
            }
        }
    }

    /// shape と同じ。同じ状態から同じ図形を書くなら、覚えた文字列を使う
    pub fn shape_cached(&mut self, s: &Shape) {
        let geom = |k: &mut Vec<u64>| match s {
            Shape::Ellipse { c, rx, ry, rot, sweep } => {
                k.push(10);
                push_p(k, *c);
                k.extend([rx.to_bits(), ry.to_bits(), rot.to_bits(), *sweep as u64]);
            }
            Shape::Path { start, segs } => {
                k.push(11);
                push_p(k, *start);
                push_segs(k, segs);
            }
        };
        self.cached(geom, |w| w.shape(s));
    }

    /// open と同じ。同じ状態から同じ線を書くなら、覚えた文字列を使う
    pub fn open_cached(&mut self, start: P, segs: &[Seg]) {
        let geom = |k: &mut Vec<u64>| {
            k.push(12);
            push_p(k, start);
            push_segs(k, segs);
        };
        self.cached(geom, |w| w.open(start, segs));
    }

    /// 書き出しの状態だけを写したもの (d は空)。途中から別の図形を書いて、バイト数の差を測るため
    pub fn snapshot(&self) -> PathWriter {
        PathWriter { d: String::new(), ..*self }
    }

    /// d 以外の状態が同じか。同じなら、この先に同じ図形を書いたときの出力も同じになる
    pub fn same_state(&self, o: &PathWriter) -> bool {
        self.state() == o.state()
    }

    /// 開いたパス (線画の中心線)。z で閉じず、最後の直線も書く
    pub fn open(&mut self, start: P, segs: &[Seg]) {
        self.move_to(start);
        for s in segs {
            match s {
                Seg::Line(e) => self.line_to(*e),
                Seg::Cubic(c1, c2, e) => self.cubic_to(*c1, *c2, *e),
                Seg::Quad(c, e) => self.quad_to(*c, *e),
            }
        }
    }
}

/// 数 1 つを書く配列の大きさ (符号、19 桁の整数、小数点と、小数部の先頭の 0 が入る)
const NUM_BUF: usize = 48;

/// v の 10 進の数字を out の先頭に書いて、桁数を返す
fn put_uint(out: &mut [u8], mut v: u64) -> usize {
    let n = v.max(1).ilog10() as usize + 1;
    for k in (0..n).rev() {
        out[k] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    n
}

pub fn hex(c: [u8; 3]) -> String {
    if c.iter().all(|v| v >> 4 == v & 15) {
        format!("#{:x}{:x}{:x}", c[0] & 15, c[1] & 15, c[2] & 15)
    } else {
        format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 覚えた文字列を使って書いても、毎回書くのと同じ文字列になる。同じ図形を違う状態 (前の図形の終わり、
    /// 直前のコマンド) から書く場合や、ずれた座標・別の精度でも
    #[test]
    fn cached_pieces_match_plain_writer() {
        use crate::fit::p;
        let tri = |dx: f64| Shape::Path {
            start: p(1.0 + dx, 2.0),
            segs: vec![Seg::Line(p(9.25 + dx, 2.0)), Seg::Cubic(p(9.0, 5.0), p(5.0, 8.5), p(3.0, 7.0)), Seg::Line(p(1.0 + dx, 2.0))],
        };
        let ell = Shape::Ellipse { c: p(20.0, 10.0), rx: 4.0, ry: 2.5, rot: 30.0, sweep: true };
        let line: (P, Vec<Seg>) =
            (p(0.5, 0.5), vec![Seg::Quad(p(3.0, -1.0), p(6.0, 0.5)), Seg::Cubic(p(7.0, 2.0), p(8.0, 2.0), p(9.0, 0.5))]);
        for prec in [1, 2] {
            for order in [[0, 1, 2, 0, 3, 0], [2, 0, 0, 1, 3, 2], [3, 3, 1, 0, 2, 1]] {
                let (mut plain, mut cached) = (PathWriter::new(prec, 1.0), PathWriter::new(prec, 1.0));
                for round in 0..2 {
                    for &k in &order {
                        match k {
                            0 => {
                                plain.shape(&tri(0.0));
                                cached.shape_cached(&tri(0.0));
                            }
                            1 => {
                                plain.shape(&tri(0.05 * round as f64));
                                cached.shape_cached(&tri(0.05 * round as f64));
                            }
                            2 => {
                                plain.shape(&ell);
                                cached.shape_cached(&ell);
                            }
                            _ => {
                                plain.open(line.0, &line.1);
                                cached.open_cached(line.0, &line.1);
                            }
                        }
                        assert_eq!(cached.d, plain.d, "prec {prec} order {order:?}");
                        assert!(cached.same_state(&plain));
                    }
                }
            }
        }
    }

    /// 以前の書き方 (format! で 0 埋めしてから末尾の 0 を落とす) と同じ文字列・長さになる
    #[test]
    fn number_format_matches_reference() {
        for prec in 0..=3 {
            let pw = PathWriter::new(prec, 1.0);
            let s = 10i64.pow(prec);
            for v in (-2100..=2100).chain([123456789, -987654321, 10i64.pow(prec + 3), -(10i64.pow(prec + 3)) - 7]) {
                let (neg, a) = (v < 0, v.abs());
                let (ip, fp) = (a / s, a % s);
                let mut want = String::new();
                if neg {
                    want.push('-');
                }
                if fp == 0 {
                    want += &ip.to_string();
                } else {
                    let f = format!("{:0w$}", fp, w = prec as usize);
                    if ip != 0 {
                        want += &ip.to_string();
                    }
                    want.push('.');
                    want += f.trim_end_matches('0');
                }
                assert_eq!(pw.fmt(v), want, "prec {prec} v {v}");
                assert_eq!(pw.fmt_len(v), want.len(), "prec {prec} v {v}");
            }
        }
    }
}
