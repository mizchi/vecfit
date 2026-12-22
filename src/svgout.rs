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
            d: String::new(),
            scale,
            prec,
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
        let mut out = String::new();
        self.fmt_into(v, &mut out);
        out
    }

    /// 10^-prec の格子の整数 v を、最短の 10 進表記で out に足す ("0.5" は ".5"、末尾の 0 は書かない)
    fn fmt_into(&self, v: i64, out: &mut String) {
        let s = 10i64.pow(self.prec);
        let (neg, a) = (v < 0, v.unsigned_abs() as i64);
        let (ip, mut fp) = (a / s, a % s);
        if neg {
            out.push('-');
        }
        if ip != 0 || fp == 0 {
            push_uint(out, ip as u64);
        }
        if fp != 0 {
            out.push('.');
            // 先頭の 0 を残し、末尾の 0 を落とす
            let mut w = self.prec as usize;
            while fp % 10 == 0 {
                fp /= 10;
                w -= 1;
            }
            let digits = fp.ilog10() as usize + 1;
            for _ in digits..w {
                out.push('0');
            }
            push_uint(out, fp as u64);
        }
    }

    /// fmt(v) の長さ (文字列を作らずに)
    fn fmt_len(&self, v: i64) -> usize {
        let s = 10i64.pow(self.prec);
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
        let start = self.d.len();
        // 区切りが要るかは書いた文字列で決まるので、先に仮の空白を置いて、要らなければ外す
        let sep = !self.after_cmd;
        if sep {
            self.d.push(' ');
        }
        let body = start + sep as usize;
        let mut d = std::mem::take(&mut self.d);
        self.fmt_into(v, &mut d);
        self.d = d;
        let s = &self.d[body..];
        let has_dot = s.contains('.');
        if sep {
            let no_sep = s.starts_with('-') || (s.starts_with('.') && self.last_num_dot);
            if no_sep {
                self.d.remove(start);
            }
        }
        self.last_num_dot = has_dot;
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

impl PathWriter {
    /// 書き出しの状態だけを写したもの (d は空)。途中から別の図形を書いて、バイト数の差を測るため
    pub fn snapshot(&self) -> PathWriter {
        PathWriter { d: String::new(), ..*self }
    }

    /// d 以外の状態が同じか。同じなら、この先に同じ図形を書いたときの出力も同じになる
    pub fn same_state(&self, o: &PathWriter) -> bool {
        (self.last_cmd, self.last_num_dot, self.after_cmd, self.cur, self.sub_start, self.prev_c2, self.first)
            == (o.last_cmd, o.last_num_dot, o.after_cmd, o.cur, o.sub_start, o.prev_c2, o.first)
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

fn push_uint(out: &mut String, mut v: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    out.push_str(std::str::from_utf8(&buf[i..]).unwrap());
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
