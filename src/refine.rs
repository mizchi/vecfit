//! 微分可能レンダリングによる仕上げ (DiffVG の境界積分を手で書いたもの) と、
//! Optimize & Reduce 風の「誤差 + λ·バイト数」による簡約。
//!
//! ## 勾配の考え方
//! 塗りつぶし図形の画像は、境界をまたぐと色が不連続に変わる。そのため、画素値を
//! 制御点で素朴に微分すると、ほとんどの場所で 0 になる。DiffVG (Li et al. 2020) は、
//! 誤差の微分が「境界に沿った線積分」になることを使う:
//!
//!   dL/dθ = ∮ ( |c_in − T(x)|² − |c_out − T(x)|² ) · (∂x/∂θ · n) ds
//!
//! 境界を外向き法線 n の方向に δ 動かすと、幅 δ の帯が外側の色 c_out から
//! 内側の色 c_in に塗り替わる。T(x) は目標画像。
//! ∂x/∂θ はベジェの基底 (バーンスタイン多項式) の重みそのものなので、
//! 自動微分なしで書ける。描画は resvg に任せる。
//! 上のレイヤに隠れた境界は c_in と c_out が同じ色になり、勾配が自然に 0 になる。

use crate::Layer;
use crate::fit::{self, P, Seg, Shape, p};
use crate::stroke::Stroke;

#[derive(Clone, Debug)]
pub enum MSeg {
    Line([usize; 2]),
    Quad([usize; 3]),
    Cubic([usize; 4]),
}
impl MSeg {
    fn idx(&self) -> &[usize] {
        match self {
            MSeg::Line(a) => a,
            MSeg::Quad(a) => a,
            MSeg::Cubic(a) => a,
        }
    }
}

#[derive(Clone, Debug)]
pub enum MShape {
    /// pts[0] が始点 (= 終点)。セグメントは pts のインデックスで制御点を指す
    Path { pts: Vec<P>, segs: Vec<MSeg> },
    /// [cx, cy, rx, ry, rot(rad)]
    Ellipse { v: [f64; 5], sweep: bool },
}

#[derive(Clone, Debug)]
pub struct Model {
    pub colors: Vec<[u8; 3]>,
    pub shapes: Vec<Vec<MShape>>,
    /// 線画 (レイヤごと)。仕上げでは中心線と太さを動かし、簡約では動かさない
    pub strokes: Vec<Vec<Stroke>>,
    /// 線と塗りの残りに分けた成分 (レイヤごと)
    pub groups: Vec<Vec<Group>>,
}

/// 線と塗りの残りに分けた成分 (stroke::Partial)。目標モードの簡約で、目標を満たせないまま止まったら、
/// 成分ごと塗り (fill) に戻すのと比べる
#[derive(Clone, Debug)]
pub struct Group {
    /// レイヤの線のうち、この成分のもの
    pub strokes: Vec<usize>,
    /// レイヤの塗りの図形のうち、この成分の残り
    pub patches: Vec<usize>,
    /// 成分ごと塗りにしたときの図形
    pub fill: Vec<Shape>,
}

/// 局所最適化で動かす部分
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Part {
    /// 塗りの図形 (レイヤ, 図形)
    Shape(usize, usize),
    /// 線 (レイヤ, 線)
    Stroke(usize, usize),
}

// ------------------------------------------------------------ 変換

fn to_mshape(s: &Shape) -> MShape {
    match s {
        Shape::Ellipse { c, rx, ry, rot, sweep } => MShape::Ellipse { v: [c.x, c.y, *rx, *ry, rot.to_radians()], sweep: *sweep },
        Shape::Path { start, segs } => {
            let mut pts = vec![*start];
            let mut out = Vec::new();
            let n = segs.len();
            let mut a = 0; // 現在の区間の始点インデックス
            for (i, sg) in segs.iter().enumerate() {
                let mut push = |q: P| {
                    pts.push(q);
                    pts.len() - 1
                };
                let last = i == n - 1;
                match sg {
                    Seg::Line(e) => {
                        let b = if last { 0 } else { push(*e) };
                        out.push(MSeg::Line([a, b]));
                        a = b;
                    }
                    Seg::Quad(c, e) => {
                        let ci = push(*c);
                        let b = if last { 0 } else { push(*e) };
                        out.push(MSeg::Quad([a, ci, b]));
                        a = b;
                    }
                    Seg::Cubic(c1, c2, e) => {
                        let i1 = push(*c1);
                        let i2 = push(*c2);
                        let b = if last { 0 } else { push(*e) };
                        out.push(MSeg::Cubic([a, i1, i2, b]));
                        a = b;
                    }
                }
            }
            MShape::Path { pts, segs: out }
        }
    }
}

/// モデルの図形を決める値を鍵に書く (書き出しの文字列を覚えるため)。Shape の鍵 (svgout) とは頭の数で分ける
fn mshape_key(k: &mut Vec<u64>, m: &MShape) {
    match m {
        MShape::Ellipse { v, sweep } => {
            k.push(20);
            k.extend(v.map(f64::to_bits));
            k.push(*sweep as u64);
        }
        MShape::Path { pts, segs } => {
            k.extend([21, pts.len() as u64]);
            k.extend(pts.iter().flat_map(|q| [q.x.to_bits(), q.y.to_bits()]));
            for s in segs {
                let idx = s.idx();
                k.push(idx.len() as u64);
                k.extend(idx.iter().map(|&i| i as u64));
            }
        }
    }
}

fn to_shape(m: &MShape) -> Shape {
    match m {
        MShape::Ellipse { v, sweep } => Shape::Ellipse { c: p(v[0], v[1]), rx: v[2], ry: v[3], rot: v[4].to_degrees(), sweep: *sweep },
        MShape::Path { pts, segs } => Shape::Path {
            start: pts[0],
            segs: segs
                .iter()
                .map(|s| match s {
                    MSeg::Line([_, b]) => Seg::Line(pts[*b]),
                    MSeg::Quad([_, c, b]) => Seg::Quad(pts[*c], pts[*b]),
                    MSeg::Cubic([_, c1, c2, b]) => Seg::Cubic(pts[*c1], pts[*c2], pts[*b]),
                })
                .collect(),
        },
    }
}

impl Model {
    pub fn from_layers(layers: &[Layer]) -> Self {
        Model {
            colors: layers.iter().map(|l| l.color).collect(),
            shapes: layers.iter().map(|l| l.shapes.iter().map(to_mshape).collect()).collect(),
            strokes: layers.iter().map(|l| l.strokes.clone()).collect(),
            groups: layers.iter().map(|l| l.groups.clone()).collect(),
        }
    }
    /// モデルを決める値をすべて書いた文字列。同じなら、f64 もビットまで同じ
    /// (Debug の f64 は値を戻せる最短の表記で、0.0 と -0.0 も区別する)
    pub fn fingerprint(&self) -> String {
        format!("{self:?}")
    }
    pub fn to_layers(&self) -> Vec<Layer> {
        (0..self.colors.len())
            .filter(|&i| self.live(i))
            .map(|i| Layer {
                color: self.colors[i],
                shapes: self.shapes[i].iter().map(to_shape).collect(),
                strokes: self.strokes[i].clone(),
                groups: self.groups[i].clone(),
            })
            .collect()
    }
    /// 描くものが残っているレイヤか (to_layers に出るもの)
    fn live(&self, i: usize) -> bool {
        !self.shapes[i].is_empty() || !self.strokes[i].is_empty()
    }
    /// 平坦化したパラメータと、パラメータごとの学習率の倍率
    fn params(&self) -> (Vec<f64>, Vec<f64>) {
        let (mut v, mut sc) = (Vec::new(), Vec::new());
        for sh in self.shapes.iter().flatten() {
            match sh {
                MShape::Path { pts, .. } => {
                    for q in pts {
                        v.extend([q.x, q.y]);
                        sc.extend([1.0, 1.0]);
                    }
                }
                MShape::Ellipse { v: e, .. } => {
                    v.extend(e);
                    sc.extend([1.0, 1.0, 1.0, 1.0, 1.0 / e[2].max(1.0)]);
                }
            }
        }
        // 線画: 線ごとに制御点、続けて太さ
        for s in self.strokes.iter().flatten() {
            for q in stroke_cps(s) {
                v.extend([q.x, q.y]);
                sc.extend([1.0, 1.0]);
            }
            v.push(s.width);
            sc.push(0.5);
        }
        (v, sc)
    }
    /// パラメータごとの持ち主。params() と同じ並び
    fn param_owners(&self) -> Vec<Part> {
        let mut o = Vec::new();
        for (li, shapes) in self.shapes.iter().enumerate() {
            for (si, sh) in shapes.iter().enumerate() {
                let n = match sh {
                    MShape::Path { pts, .. } => 2 * pts.len(),
                    MShape::Ellipse { .. } => 5,
                };
                o.extend(std::iter::repeat_n(Part::Shape(li, si), n));
            }
        }
        for (li, ss) in self.strokes.iter().enumerate() {
            for (k, s) in ss.iter().enumerate() {
                o.extend(std::iter::repeat_n(Part::Stroke(li, k), 2 * stroke_cps(s).len() + 1));
            }
        }
        o
    }
    /// 部分たちの制御点を含む矩形 (最小, 最大)。線は太さの半分、楕円は長いほうの半径まで広げる
    fn parts_bbox(&self, parts: &[Part]) -> Option<(P, P)> {
        // 点を並べた配列を作らずに、同じ順で最小・最大を取る (値は同じ)
        let mut b: Option<(P, P)> = None;
        let mut add = |x: P, r: f64| {
            let (l, h) = (p(x.x - r, x.y - r), p(x.x + r, x.y + r));
            b = Some(match b {
                None => (l, h),
                Some((lo, hi)) => (p(lo.x.min(l.x), lo.y.min(l.y)), p(hi.x.max(h.x), hi.y.max(h.y))),
            });
        };
        for &part in parts {
            match part {
                Part::Shape(li, si) => match self.shapes.get(li).and_then(|ss| ss.get(si)) {
                    Some(MShape::Path { pts, .. }) => pts.iter().for_each(|&x| add(x, 0.0)),
                    Some(MShape::Ellipse { v, .. }) => add(p(v[0], v[1]), v[2].abs().max(v[3].abs())),
                    None => {}
                },
                Part::Stroke(li, k) => {
                    if let Some(s) = self.strokes.get(li).and_then(|ss| ss.get(k)) {
                        for_stroke_cps(s, |x| add(x, s.width / 2.0));
                    }
                }
            }
        }
        b
    }
    /// 図形と線を params() と同じ順に並べたもの
    fn parts(&self) -> Vec<Part> {
        let shapes = self.shapes.iter().enumerate().flat_map(|(li, ss)| (0..ss.len()).map(move |si| Part::Shape(li, si)));
        let strokes = self.strokes.iter().enumerate().flat_map(|(li, ss)| (0..ss.len()).map(move |k| Part::Stroke(li, k)));
        shapes.chain(strokes).collect()
    }
    fn set_params(&mut self, v: &[f64]) {
        let mut o = 0;
        for part in self.parts() {
            let n = self.part_len(part);
            self.set_part(part, &v[o..o + n]);
            o += n;
        }
    }
    /// 部分 1 つのパラメータの数 (params() の中で占める長さ)
    fn part_len(&self, part: Part) -> usize {
        match part {
            Part::Shape(li, si) => match &self.shapes[li][si] {
                MShape::Path { pts, .. } => 2 * pts.len(),
                MShape::Ellipse { .. } => 5,
            },
            Part::Stroke(li, k) => 2 * stroke_cps(&self.strokes[li][k]).len() + 1,
        }
    }
    /// 部分 1 つにパラメータ (params() のその部分) を書き戻す。楕円の半径と線の太さは 0.5 以上にする
    fn set_part(&mut self, part: Part, v: &[f64]) {
        match part {
            Part::Shape(li, si) => match &mut self.shapes[li][si] {
                MShape::Path { pts, .. } => {
                    for (k, q) in pts.iter_mut().enumerate() {
                        *q = p(v[2 * k], v[2 * k + 1]);
                    }
                }
                MShape::Ellipse { v: e, .. } => {
                    e.copy_from_slice(&v[..5]);
                    e[2] = e[2].max(0.5);
                    e[3] = e[3].max(0.5);
                }
            },
            Part::Stroke(li, k) => {
                let s = &mut self.strokes[li][k];
                let n = stroke_cps(s).len();
                let q: Vec<P> = (0..n).map(|k| p(v[2 * k], v[2 * k + 1])).collect();
                set_stroke_cps(s, &q);
                s.width = v[2 * n].max(0.5);
            }
        }
    }
    /// レイヤごとに、太さの差が WIDTH_SNAP 以内の線を同じ太さ (平均) にそろえる。
    /// 書き出しでは同じ太さの線が 1 つの <path> にまとまるので、要素の数とバイト数を抑えられる
    fn snap_widths(&mut self) {
        for ss in &mut self.strokes {
            let mut ord: Vec<usize> = (0..ss.len()).collect();
            ord.sort_by(|&a, &b| ss[a].width.total_cmp(&ss[b].width));
            let mut i = 0;
            while i < ord.len() {
                let lo = ss[ord[i]].width;
                let j = i + ord[i..].iter().take_while(|&&k| ss[k].width - lo <= WIDTH_SNAP).count();
                let mean = ord[i..j].iter().map(|&k| ss[k].width).sum::<f64>() / (j - i) as f64;
                for &k in &ord[i..j] {
                    ss[k].width = mean;
                }
                i = j;
            }
        }
    }
}

impl Model {
    /// 線 k の太さを、同じレイヤのほかの線の太さのうち、差が WIDTH_SNAP 以内で最も近いものにそろえる。
    /// 線 1 本の局所最適化のあとに使う (書き出しの <path> を増やさない)
    fn snap_width_of(&mut self, li: usize, k: usize) {
        let w = self.strokes[li][k].width;
        let near = (self.strokes[li].iter().enumerate())
            .filter(|&(i, s)| i != k && (s.width - w).abs() <= WIDTH_SNAP)
            .map(|(_, s)| s.width)
            .min_by(|a, b| (a - w).abs().total_cmp(&(b - w).abs()));
        if let Some(t) = near {
            self.strokes[li][k].width = t;
        }
    }
}

/// 仕上げのあとに同じ太さにそろえる線の、太さの差の上限 [px]。輪郭は片側 0.15px 以内しか動かない
const WIDTH_SNAP: f64 = 0.3;

/// 線の制御点 (始点、続けて各セグメントの制御点と終点)
/// stroke_cps と同じ順に、制御点ごとに f を呼ぶ (配列を作らない)
fn for_stroke_cps(s: &Stroke, mut f: impl FnMut(P)) {
    f(s.start);
    for sg in &s.segs {
        match sg {
            Seg::Line(e) => f(*e),
            Seg::Quad(c, e) => [*c, *e].into_iter().for_each(&mut f),
            Seg::Cubic(c1, c2, e) => [*c1, *c2, *e].into_iter().for_each(&mut f),
        }
    }
}

fn stroke_cps(s: &Stroke) -> Vec<P> {
    let mut q = vec![s.start];
    for sg in &s.segs {
        match sg {
            Seg::Line(e) => q.push(*e),
            Seg::Quad(c, e) => q.extend([*c, *e]),
            Seg::Cubic(c1, c2, e) => q.extend([*c1, *c2, *e]),
        }
    }
    q
}

/// 制御点を置き直す。閉じた線では、始点と終点を 2 つの平均の 1 点にそろえる
fn set_stroke_cps(s: &mut Stroke, q: &[P]) {
    let q: Vec<P> = if s.closed && q.len() > 1 {
        let m = (q[0] + q[q.len() - 1]) * 0.5;
        let mut q = q.to_vec();
        let last = q.len() - 1;
        (q[0], q[last]) = (m, m);
        q
    } else {
        q.to_vec()
    };
    s.start = q[0];
    let mut k = 1;
    for sg in &mut s.segs {
        match sg {
            Seg::Line(e) => *e = q[k],
            Seg::Quad(c, e) => (*c, *e) = (q[k], q[k + 1]),
            Seg::Cubic(c1, c2, e) => (*c1, *c2, *e) = (q[k], q[k + 1], q[k + 2]),
        }
        k += match sg {
            Seg::Line(_) => 1,
            Seg::Quad(..) => 2,
            Seg::Cubic(..) => 3,
        };
    }
}

// ------------------------------------------------------------ 描画と誤差

pub struct Ctx<'a> {
    pub w: usize,
    pub h: usize,
    pub target: &'a [Px],
    pub prec: u32,
    pub tol: f64,
}

/// v as f32 / 255.0 の表 (描いた画素を浮動小数にするたびに割り算しないため。値は同じ)
static UNIT: std::sync::LazyLock<[f32; 256]> = std::sync::LazyLock::new(|| std::array::from_fn(|v| v as f32 / 255.0));

/// 描いた画素 (RGB を 0〜1 に。4 つ目は 0 の詰め物)。
/// 4 つにそろえると、境界の色を読む双線形補間 (sample) を 3 色まとめて SIMD で計算できる (各色の値は 3 つのときと同じ)
pub type Px = [f32; 4];

/// RGBA の 1 画素 (tiny-skia の画素) の RGB を 0〜1 に。u は UNIT (呼ぶ側で一度だけ取る)
#[inline]
fn unit_rgb(u: &[f32; 256], c: &[u8]) -> Px {
    [u[c[0] as usize], u[c[1] as usize], u[c[2] as usize], 0.0]
}

impl Ctx<'_> {
    pub fn svg(&self, m: &Model, prec: u32) -> String {
        crate::to_svg(&m.to_layers(), self.w, self.h, prec, self.tol)
    }
    /// モデルの全体を書き出す path (to_layers してから layer_paths するのと同じ文字列)
    fn paths(&self, m: &Model, prec: u32) -> Vec<crate::LayerPaths> {
        self.paths_where(m, prec, |_| true)
    }
    /// keep が真の図形・線だけを書き出す path。Layer を作らずに、モデルから直に書く
    /// (図形ごとの文字列は、モデルの図形を鍵に覚える。同じモデルの図形は同じ Shape になるので、文字列も同じ)
    fn paths_where(&self, m: &Model, prec: u32, keep: impl Fn(Part) -> bool) -> Vec<crate::LayerPaths> {
        (0..m.colors.len())
            .filter(|&li| m.live(li))
            .map(|li| {
                let mut shapes = (0..m.shapes[li].len()).filter(|&si| keep(Part::Shape(li, si))).peekable();
                let fill = shapes.peek().is_some().then(|| {
                    let mut pw = crate::svgout::PathWriter::new(prec, self.tol);
                    for si in shapes {
                        let sh = &m.shapes[li][si];
                        pw.cached(|k| mshape_key(k, sh), |w| w.shape(&to_shape(sh)));
                    }
                    pw.d
                });
                let strokes = (0..m.strokes[li].len()).filter(|&k| keep(Part::Stroke(li, k))).map(|k| &m.strokes[li][k]);
                let strokes = crate::stroke_groups(strokes, prec, self.tol).into_iter().map(|(wd, pw)| (wd, pw.d)).collect();
                crate::LayerPaths { color: m.colors[li], fill, strokes }
            })
            .collect()
    }
    /// 書き出す SVG を resvg で描いたのと同じ画素 (raster::draw: SVG の文字列を読まずに描く)
    fn render(&self, m: &Model, prec: u32) -> Vec<Px> {
        let pm = crate::raster::draw(&self.paths(m, prec), (0, 0, self.w as u32, self.h as u32));
        let u = &*UNIT;
        pm.data().chunks_exact(4).map(|c| unit_rgb(u, c)).collect()
    }
    /// render と同じく全体を描いて、矩形 [x0, x1) × [y0, y1) の画素だけを浮動小数にして img (w×h) に書く。
    /// 矩形の外は、前に入っていた値のまま (読まないので、0 で埋め直さない)
    fn render_within(&self, m: &Model, prec: u32, (x0, y0, x1, y1): (usize, usize, usize, usize), img: &mut Vec<Px>) {
        let pm = crate::raster::draw(&self.paths(m, prec), (0, 0, self.w as u32, self.h as u32));
        img.resize(self.w * self.h, [0.0; 4]);
        let u = &*UNIT;
        for y in y0..y1 {
            let row = &pm.data()[(y * self.w + x0) * 4..(y * self.w + x1) * 4];
            for (d, c) in img[y * self.w + x0..y * self.w + x1].iter_mut().zip(row.chunks_exact(4)) {
                *d = unit_rgb(u, c);
            }
        }
    }
    /// 矩形 [x0, x1) × [y0, y1) に触れうる図形と線だけのレイヤ。矩形の中の描画は全体と同じになる
    /// (矩形に触れない閉じた輪郭は、矩形の中の巻き数に寄与しない)。図形が多いと、全体を描くより速い
    fn paths_near(&self, m: &Model, (x0, y0, x1, y1): (usize, usize, usize, usize), prec: u32) -> Vec<crate::LayerPaths> {
        // AA で輪郭から 1px ほど外まで色が付くので、余裕を持って広げる
        const PAD: f64 = 2.0;
        let hit = |part: Part| {
            m.parts_bbox(&[part]).is_some_and(|(lo, hi)| {
                hi.x + PAD >= x0 as f64 && lo.x - PAD <= x1 as f64 && hi.y + PAD >= y0 as f64 && lo.y - PAD <= y1 as f64
            })
        };
        self.paths_where(m, prec, hit)
    }
    /// 矩形 [x0, x1) × [y0, y1) の画素だけを描き直して img (w×h) に書き込む。ほかの画素は変えない
    fn render_rect(&self, m: &Model, prec: u32, (x0, y0, x1, y1): (usize, usize, usize, usize), img: &mut [Px]) {
        let rw = x1 - x0;
        let pm = crate::raster::draw(&self.paths_near(m, (x0, y0, x1, y1), prec), (x0 as u32, y0 as u32, rw as u32, (y1 - y0) as u32));
        let u = &*UNIT;
        for (y, row) in (y0..y1).zip(pm.data().chunks(rw * 4)) {
            for (d, c) in img[y * self.w + x0..y * self.w + x1].iter_mut().zip(row.chunks_exact(4)) {
                *d = unit_rgb(u, c);
            }
        }
    }
    fn sse(&self, img: &[Px]) -> f64 {
        img.iter().zip(self.target).map(|(a, b)| (0..3).map(|c| ((a[c] - b[c]) as f64).powi(2)).sum::<f64>()).sum()
    }
    pub fn psnr_of_sse(&self, sse: f64) -> f64 {
        let mse = sse / (self.w * self.h * 3) as f64;
        10.0 * (1.0 / mse.max(1e-12)).log10()
    }
    /// 最終出力 (指定の小数桁) での 誤差 + λ·バイト数
    pub fn objective(&self, m: &Model, lambda: f64) -> (f64, f64, usize) {
        let (j, sse, bytes, _) = self.objective_out(m, lambda);
        (j, sse, bytes)
    }
    /// objective と、そのとき描いた画素 (目標の指標を同じ描画で測るため)
    fn objective_out(&self, m: &Model, lambda: f64) -> (f64, f64, usize, Vec<[u8; 3]>) {
        let lps = self.paths(m, self.prec);
        let svg = crate::svg_of(&lps, self.w, self.h);
        let pm = crate::raster::draw(&lps, (0, 0, self.w as u32, self.h as u32));
        let out: Vec<[u8; 3]> = pm.data().chunks_exact(4).map(|c| [c[0], c[1], c[2]]).collect();
        // 画素を f32 にしてから sse で測るのと同じ値 (f32 の配列を作らずに)
        let u = &*UNIT;
        let sse: f64 =
            out.iter().zip(self.target).map(|(o, t)| (0..3).map(|c| ((u[o[c] as usize] - t[c]) as f64).powi(2)).sum::<f64>()).sum();
        (sse + lambda * svg.len() as f64, sse, svg.len(), out)
    }
}

/// 画素 (N 色。描いた画素は 4 つ目が詰め物) を双線形補間で読む (使うのは最初の 3 色)。
/// 呼ぶ側に埋め込むと、4 つ目の結果を使わないので色ごとの計算に戻され、かえって遅い (命令数で確かめた)
#[inline(never)]
fn sample<const N: usize>(img: &[[f32; N]], w: usize, h: usize, q: P) -> [f32; N] {
    // 画素中心は (x+0.5, y+0.5)
    // 大きさは u32 を経て f64 にする (usize からの変換より命令が少ない。値は同じ)
    let x = (q.x - 0.5).clamp(0.0, (w - 1) as u32 as f64);
    let y = (q.y - 0.5).clamp(0.0, (h - 1) as u32 as f64);
    // x, y ≥ 0 なので切り捨ては floor と同じ (floor は libm を呼ぶので遅い)。
    // i32 を経るのは、usize との変換 (符号なし 64 bit) より命令が少ないため。値は同じ (0 ≤ x, y < 画像の大きさ)
    let (xi, yi) = (x as i32, y as i32);
    let (x0, y0) = (xi as usize, yi as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = ((x - xi as f64) as f32, (y - yi as f64) as f32);
    let g = |xx: usize, yy: usize| img[yy * w + xx];
    let (a, b, c, d) = (g(x0, y0), g(x1, y0), g(x0, y1), g(x1, y1));
    // 各色の式と計算の順は色ごとに同じ (4 色なら 1 回の SIMD 演算になる)
    std::array::from_fn(|k| a[k] * (1.0 - fx) * (1.0 - fy) + b[k] * fx * (1.0 - fy) + c[k] * (1.0 - fx) * fy + d[k] * fx * fy)
}

/// 最初の 3 色の差の 2 乗和
fn d2<const A: usize, const B: usize>(a: [f32; A], b: [f32; B]) -> f64 {
    (0..3).map(|c| ((a[c] - b[c]) as f64).powi(2)).sum()
}

/// バーンスタイン基底 (次数 = cp.len() - 1) で点と微分を計算
fn bezier(cp: &[P], t: f64, w: &mut [f64; 4]) -> (P, P) {
    let n = cp.len() - 1;
    let mt = 1.0 - t;
    match n {
        1 => {
            w[0] = mt;
            w[1] = t;
        }
        2 => {
            w[0] = mt * mt;
            w[1] = 2.0 * mt * t;
            w[2] = t * t;
        }
        _ => {
            w[0] = mt * mt * mt;
            w[1] = 3.0 * mt * mt * t;
            w[2] = 3.0 * mt * t * t;
            w[3] = t * t * t;
        }
    }
    let x = (0..=n).fold(p(0.0, 0.0), |s, k| s + cp[k] * w[k]);
    let d = match n {
        1 => cp[1] - cp[0],
        2 => (cp[1] - cp[0]) * (2.0 * mt) + (cp[2] - cp[1]) * (2.0 * t),
        _ => (cp[1] - cp[0]) * (3.0 * mt * mt) + (cp[2] - cp[1]) * (6.0 * mt * t) + (cp[3] - cp[2]) * (3.0 * t * t),
    };
    (x, d)
}

const EPS: f64 = 1.5; // 境界の内外の色を読む距離 (px)
const STEP: f64 = 0.5; // 境界のサンプル間隔 (px)
/// 局所最適化で描き直す矩形の、動かす部分の外への余白 (px)。境界から EPS 離れた点を双線形で読むので、その外の 1px まで要る
const RECT_MARGIN: f64 = EPS + 2.0;

/// 境界上の点 x での dL/d(外向き変位)。隠れている境界は None
fn edge_term(ctx: &Ctx, rend: &[Px], col: [f32; 3], x: P, n: P) -> Option<f64> {
    edge_term_in(ctx, rend, col, x, n, EPS)
}

/// edge_term の、内側の色を読む距離 ein を指定する版 (細い線では線の中心より奥を読まない)
fn edge_term_in(ctx: &Ctx, rend: &[Px], col: [f32; 3], x: P, n: P, ein: f64) -> Option<f64> {
    let rin = sample(rend, ctx.w, ctx.h, x - n * ein);
    if d2(rin, col) > 0.02 {
        return None; // 内側に自分の色が見えない = 上のレイヤに隠れている
    }
    let rout = sample(rend, ctx.w, ctx.h, x + n * EPS);
    let t = sample(ctx.target, ctx.w, ctx.h, x);
    Some(d2(col, t) - d2(rout, t))
}

/// パラメータごとの勾配 (params() と同じ並び)
fn gradient(ctx: &Ctx, m: &Model, rend: &[Px]) -> Vec<f64> {
    m.parts().into_iter().flat_map(|part| part_gradient(ctx, m, rend, part)).collect()
}

/// 部分 1 つ (図形か線) の勾配 (params() のその部分と同じ並び)
fn part_gradient(ctx: &Ctx, m: &Model, rend: &[Px], part: Part) -> Vec<f64> {
    let mut g = Vec::new();
    match part {
        Part::Shape(li, si) => {
            let col = m.colors[li].map(|v| v as f32 / 255.0);
            let sh = &m.shapes[li][si];
            match sh {
                MShape::Path { pts, segs } => {
                    let mut gp = vec![p(0.0, 0.0); pts.len()];
                    let mut w = [0.0; 4];
                    for s in segs {
                        let idx = s.idx();
                        let cp: Vec<P> = idx.iter().map(|&i| pts[i]).collect();
                        let len: f64 = cp.windows(2).map(|a| (a[1] - a[0]).len()).sum();
                        let ns = ((len / STEP).ceil() as usize).max(2);
                        let dt = 1.0 / ns as f64;
                        for k in 0..ns {
                            let t = (k as f64 + 0.5) * dt;
                            let (x, d) = bezier(&cp, t, &mut w);
                            let sp = d.len();
                            if sp < 1e-9 {
                                continue;
                            }
                            let tau = d * (1.0 / sp);
                            // 領域は進行方向の右側 (trace.rs の向き) → 外向き法線は左側
                            let n = p(tau.y, -tau.x);
                            if let Some(e) = edge_term(ctx, rend, col, x, n) {
                                let ds = sp * dt;
                                for (j, &pi) in idx.iter().enumerate() {
                                    gp[pi] = gp[pi] + n * (e * w[j] * ds);
                                }
                            }
                        }
                    }
                    for q in gp {
                        g.extend([q.x, q.y]);
                    }
                }
                MShape::Ellipse { v, sweep } => {
                    let [cx, cy, rx, ry, th] = *v;
                    let (cs, sn) = (th.cos(), th.sin());
                    let rot = |q: P| p(q.x * cs - q.y * sn, q.x * sn + q.y * cs);
                    let per = std::f64::consts::PI * (3.0 * (rx + ry) - ((3.0 * rx + ry) * (rx + 3.0 * ry)).sqrt());
                    let ns = ((per / STEP).ceil() as usize).max(8);
                    let dphi = std::f64::consts::TAU / ns as f64;
                    let mut ge = [0.0; 5];
                    for k in 0..ns {
                        let phi = (k as f64 + 0.5) * dphi;
                        let (c, s) = (phi.cos(), phi.sin());
                        let x = p(cx, cy) + rot(p(rx * c, ry * s));
                        let d = rot(p(-rx * s, ry * c));
                        let sp = d.len();
                        let tau = d * (if *sweep { 1.0 } else { -1.0 } / sp);
                        let n = p(tau.y, -tau.x);
                        if let Some(e) = edge_term(ctx, rend, col, x, n) {
                            let f = e * sp * dphi;
                            let drot = p(-(rx * c) * sn - (ry * s) * cs, (rx * c) * cs - (ry * s) * sn);
                            ge[0] += f * n.x;
                            ge[1] += f * n.y;
                            ge[2] += f * n.dot(rot(p(c, 0.0)));
                            ge[3] += f * n.dot(rot(p(0.0, s)));
                            ge[4] += f * n.dot(drot);
                        }
                    }
                    g.extend(ge);
                }
            }
        }
        Part::Stroke(li, k) => {
            let col = m.colors[li].map(|v| v as f32 / 255.0);
            let mut gw = 0.0;
            let gp = stroke_gradient(ctx, rend, col, &m.strokes[li][k], &mut gw);
            g.extend(gp.iter().flat_map(|q| [q.x, q.y]));
            g.push(gw);
        }
    }
    g
}

/// 線 1 本の、制御点ごとの勾配。太さの勾配は gw に足す。
/// 線の輪郭は中心線を左右に太さの半分ずらした 2 本と、両端の半円 (round cap)、区間の継ぎ目で向きが変わる所の円弧 (round join)。
/// 中心線の点を δ 動かすと輪郭も δ 動き、太さを δ 増やすと輪郭は外向きに δ/2 動く
fn stroke_gradient(ctx: &Ctx, rend: &[Px], col: [f32; 3], s: &Stroke, gw: &mut f64) -> Vec<P> {
    let cps = stroke_cps(s);
    let mut gp = vec![p(0.0, 0.0); cps.len()];
    let hw = s.width / 2.0;
    let ein = EPS.min(hw);
    let mut w = [0.0; 4];
    let mut a = 0; // 区間の始点の番号
    let (mut t0, mut t1) = (None, None); // 始点・終点での進行方向
    let mut joints: Vec<(usize, P, P)> = Vec::new(); // 継ぎ目 (制御点の番号, 入る向き, 出る向き)
    for sg in &s.segs {
        let k = match sg {
            Seg::Line(_) => 1,
            Seg::Quad(..) => 2,
            Seg::Cubic(..) => 3,
        };
        let idx: Vec<usize> = (a..=a + k).collect();
        a += k;
        let cp: Vec<P> = idx.iter().map(|&i| cps[i]).collect();
        let tan = |t: f64| {
            let d = bezier(&cp, t, &mut [0.0; 4]).1;
            if d.len() > 1e-9 { d.norm() } else { (cp[k] - cp[0]).norm() }
        };
        if let Some(prev) = t1 {
            joints.push((idx[0], prev, tan(0.0)));
        }
        t0.get_or_insert_with(|| tan(0.0));
        t1 = Some(tan(1.0));
        let len: f64 = cp.windows(2).map(|a| (a[1] - a[0]).len()).sum();
        let ns = ((len / STEP).ceil() as usize).max(2);
        let dt = 1.0 / ns as f64;
        for j in 0..ns {
            let (x, d) = bezier(&cp, (j as f64 + 0.5) * dt, &mut w);
            let sp = d.len();
            if sp < 1e-9 {
                continue;
            }
            let nl = p(d.y, -d.x) * (1.0 / sp);
            let ds = sp * dt;
            let mut f = p(0.0, 0.0);
            for n in [nl, nl * -1.0] {
                if let Some(e) = edge_term_in(ctx, rend, col, x + n * hw, n, ein) {
                    f = f + n * (e * ds);
                    *gw += 0.5 * e * ds;
                }
            }
            for (j, &pi) in idx.iter().enumerate() {
                gp[pi] = gp[pi] + f * w[j];
            }
        }
    }
    // 継ぎ目の円弧: 向きが θ 変わる所では、外側の輪郭は継ぎ目を中心とする半径 hw、角 θ の円弧。
    // 継ぎ目の点を δ 動かすと円弧も δ 動く。内側の円弧は線の中に隠れて勾配 0 なので、両側とも足してよい
    for &(pi, ta, tb) in &joints {
        let (na, nb) = (p(ta.y, -ta.x), p(tb.y, -tb.x));
        let th = na.cross(nb).atan2(na.dot(nb));
        if th.abs() < 0.05 {
            continue;
        }
        let ns = ((th.abs() * hw / STEP).ceil() as usize).max(2);
        let dphi = th / ns as f64;
        for side in [1.0, -1.0] {
            for j in 0..ns {
                let (c, sn) = (((j as f64 + 0.5) * dphi).cos(), ((j as f64 + 0.5) * dphi).sin());
                let n = p(na.x * c - na.y * sn, na.x * sn + na.y * c) * side;
                if let Some(e) = edge_term_in(ctx, rend, col, cps[pi] + n * hw, n, ein) {
                    gp[pi] = gp[pi] + n * (e * hw * dphi.abs());
                    *gw += 0.5 * e * hw * dphi.abs();
                }
            }
        }
    }
    // 両端の半円。端点を δ 動かすと半円も δ 動く (閉じた線では内側に隠れて勾配 0)
    if let (Some(t0), Some(t1)) = (t0, t1) {
        let ns = ((std::f64::consts::PI * hw / STEP).ceil() as usize).max(4);
        let dphi = std::f64::consts::PI / ns as f64;
        for (pi, u) in [(0, t0 * -1.0), (cps.len() - 1, t1)] {
            let v = p(u.y, -u.x);
            for j in 0..ns {
                let phi = -std::f64::consts::FRAC_PI_2 + (j as f64 + 0.5) * dphi;
                let n = u * phi.cos() + v * phi.sin();
                if let Some(e) = edge_term_in(ctx, rend, col, cps[pi] + n * hw, n, ein) {
                    gp[pi] = gp[pi] + n * (e * hw * dphi);
                    *gw += 0.5 * e * hw * dphi;
                }
            }
        }
    }
    gp
}

// ------------------------------------------------------------ 色の閉形式更新

/// 各レイヤが一番上に見えている内部画素の目標色の平均 (= 二乗誤差を最小にする色)
fn update_colors(ctx: &Ctx, m: &mut Model) {
    let layers = m.to_layers();
    let mut svg = format!(r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {} {}" shape-rendering="crispEdges">"#, ctx.w, ctx.h);
    let live: Vec<usize> = (0..m.colors.len()).filter(|&i| m.live(i)).collect();
    for (k, l) in layers.iter().enumerate() {
        let mut pw = crate::svgout::PathWriter::new(3, 0.0);
        for s in &l.shapes {
            pw.shape(s);
        }
        svg += &format!(r##"<path fill="#{:06x}" d="{}"/>"##, k + 1, pw.d);
        // 線画も同じ番号で描く (線が覆う画素は下の塗りの色の推定に入れず、線の色の推定に使う)
        svg += &crate::stroke_paths(&l.strokes, &format!("#{:06x}", k + 1), 3, 0.0);
    }
    svg += "</svg>";
    let ids: Vec<usize> = crate::render(&svg, ctx.w as u32, ctx.h as u32)
        .iter()
        .map(|c| ((c[0] as usize) << 16 | (c[1] as usize) << 8 | c[2] as usize).wrapping_sub(1))
        .collect();
    let mut sum = vec![[0f64; 4]; layers.len()];
    for y in 1..ctx.h - 1 {
        for x in 1..ctx.w - 1 {
            let i = y * ctx.w + x;
            let id = ids[i];
            if id >= layers.len() || [i - 1, i + 1, i - ctx.w, i + ctx.w].iter().any(|&j| ids[j] != id) {
                continue;
            }
            for (s, &t) in sum[id].iter_mut().zip(&ctx.target[i][..3]) {
                *s += t as f64;
            }
            sum[id][3] += 1.0;
        }
    }
    for (k, &li) in live.iter().enumerate() {
        if sum[k][3] > 0.0 {
            m.colors[li] = [0, 1, 2].map(|c| (sum[k][c] / sum[k][3] * 255.0).round().clamp(0.0, 255.0) as u8);
        }
    }
}

// ------------------------------------------------------------ 最適化

/// Adam で境界を動かす。戻り値は最終 SSE (高精度で描画したもの)
/// `only` を与えると、その部分 (塗りの図形 1 つか線 1 本) のパラメータだけを動かす (簡約候補の局所最適化用)。
/// そのときは 2 反復目から、動かす部分の周りだけを描き直す。SSE は測らず 0 を返す (log のときだけ、
/// その外を最初の描画のまま数えた SSE を測って返す)。
pub fn optimize(ctx: &Ctx, m: &mut Model, iters: usize, lr: f64, colors: bool, log: bool, only: Option<&[Part]>) -> f64 {
    let (mut v, sc) = m.params();
    // 一部だけ動かすときは、その部分のパラメータ (params() の中の範囲) だけを扱う。
    // 勾配・更新・書き戻しをモデル全体にわたって行わない (動かさない部分は値が変わらない)
    let spans: Option<Vec<(Part, usize, usize)>> = only.map(|o| {
        let owners = m.param_owners();
        let mut sp: Vec<(Part, usize, usize)> = Vec::new();
        for &part in o {
            if sp.iter().any(|s| s.0 == part) {
                continue;
            }
            if let Some(st) = owners.iter().position(|&w| w == part) {
                sp.push((part, st, owners[st..].iter().take_while(|&&w| w == part).count()));
            }
        }
        sp
    });
    let (mut mo, mut ve) = (vec![0.0; v.len()], vec![0.0; v.len()]);
    let (b1, b2) = (0.9f64, 0.999f64);
    let mut sse = 0.0;
    // 一部だけ動かすときの描画の置き場は、スレッドごとに使い回す (全面の大きさを毎回 0 で埋めて作らない)
    let mut rend = if spans.is_some() { REND.with_borrow_mut(std::mem::take) } else { Vec::new() };
    for it in 0..iters {
        if colors && it % 25 == 0 {
            update_colors(ctx, m);
        }
        // 一部だけ動かすときは、その周りだけ描き直す (勾配はその境界の近くの画素しか読まない)
        let rect = only.and_then(|o| m.parts_bbox(o)).map(|(lo, hi)| {
            let clip = |v: f64, n: usize| (v.max(0.0) as usize).min(n);
            (
                clip((lo.x - RECT_MARGIN).floor(), ctx.w),
                clip((lo.y - RECT_MARGIN).floor(), ctx.h),
                clip((hi.x + RECT_MARGIN).ceil(), ctx.w),
                clip((hi.y + RECT_MARGIN).ceil(), ctx.h),
            )
        });
        match rect {
            Some(r) if it > 0 => {
                if r.0 < r.2 && r.1 < r.3 {
                    ctx.render_rect(m, 3, r, &mut rend);
                }
            }
            // 1 回目も、画素は全体を描いたものを使う (矩形だけ描くと少し違う)。ただし SSE を測らないなら、
            // 浮動小数にするのは、勾配が読む矩形の中だけでよい (2 回目からも矩形の外は読まない)
            Some(r) if !log => ctx.render_within(m, 3, r, &mut rend),
            _ => rend = ctx.render(m, 3),
        }
        if only.is_none() || (log && it + 1 == iters) {
            sse = ctx.sse(&rend);
        }
        if log && (it % 50 == 0 || it + 1 == iters) {
            println!("    iter {it:4}  PSNR {:.2} dB", ctx.psnr_of_sse(sse));
        }
        // コサイン減衰
        let a = lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * it as f64 / iters as f64).cos()));
        let t = (it + 1) as i32;
        let mut step = |i: usize, g: f64| {
            mo[i] = b1 * mo[i] + (1.0 - b1) * g;
            ve[i] = b2 * ve[i] + (1.0 - b2) * g * g;
            let mh = mo[i] / (1.0 - b1.powi(t));
            let vh = ve[i] / (1.0 - b2.powi(t));
            v[i] -= a * sc[i] * mh / (vh.sqrt() + 1e-8);
        };
        match &spans {
            None => {
                for (i, g) in gradient(ctx, m, &rend).into_iter().enumerate() {
                    step(i, g);
                }
                m.set_params(&v);
            }
            Some(sp) => {
                // 勾配は、どの部分も更新前のモデルで測る (書き戻しは全部の更新の後)
                for &(part, st, len) in sp {
                    let g = part_gradient(ctx, m, &rend, part);
                    debug_assert_eq!(g.len(), len);
                    for (k, g) in g.into_iter().enumerate() {
                        step(st + k, g);
                    }
                }
                // 1 回目は全体を書き戻す (動かさない楕円の半径・線の太さを 0.5 以上にし、閉じた線の端をそろえるのも、
                // 全体を書き戻していたときと同じに 1 回目に行う)。その後、動かさない部分は書き戻しても変わらない
                if it == 0 {
                    m.set_params(&v);
                } else {
                    for &(part, st, len) in sp {
                        m.set_part(part, &v[st..st + len]);
                    }
                }
            }
        }
    }
    // 太さをそろえるのは全体の仕上げのときだけ。図形 1 つの局所最適化 (only) では、ほかのパラメータを変えない
    if iters > 0 && only.is_none() {
        m.snap_widths();
    }
    if spans.is_some() {
        REND.with_borrow_mut(|r| *r = rend);
    }
    sse
}

thread_local! {
    /// 局所最適化の描画の置き場 (optimize を参照)
    static REND: std::cell::RefCell<Vec<Px>> = const { std::cell::RefCell::new(Vec::new()) };
}

// ------------------------------------------------------------ 簡約 (Optimize & Reduce 風)

fn seg_points(pts: &[P], s: &MSeg) -> Vec<P> {
    cp_points(&s.idx().iter().map(|&i| pts[i]).collect::<Vec<P>>())
}

/// 制御点 cp (始点・終点を含む) の曲線を STEP 間隔ほどで刻んだ点列
fn cp_points(cp: &[P]) -> Vec<P> {
    let len: f64 = cp.windows(2).map(|a| (a[1] - a[0]).len()).sum();
    let ns = ((len / STEP).ceil() as usize).max(2);
    let mut w = [0.0; 4];
    (0..=ns).map(|k| bezier(cp, k as f64 / ns as f64, &mut w).0).collect()
}

fn seg_tangent(pts: &[P], s: &MSeg, at_end: bool) -> P {
    cp_tangent(&s.idx().iter().map(|&i| pts[i]).collect::<Vec<P>>(), at_end)
}

fn cp_tangent(cp: &[P], at_end: bool) -> P {
    let mut w = [0.0; 4];
    let d = bezier(cp, if at_end { 1.0 } else { 0.0 }, &mut w).1;
    if d.len() > 1e-9 {
        return d.norm();
    }
    // 退化 (制御点が端点に重なる) なら弦方向
    (cp[cp.len() - 1] - cp[0]).norm()
}

/// セグメント j-1 と j を 1 本にまとめた Shape を作る (j=0 は最後と最初の結合)
fn merge_at(sh: &MShape, j: usize) -> Option<(Shape, f64)> {
    let MShape::Path { pts, segs } = sh else { return None };
    let n = segs.len();
    if n < 3 {
        return None;
    }
    let (a, b) = (&segs[(j + n - 1) % n], &segs[j]);
    let mut d = seg_points(pts, a);
    d.extend(seg_points(pts, b).into_iter().skip(1));
    let (p0, p3) = (pts[a.idx()[0]], pts[*b.idx().last().unwrap()]);
    let merged = match (a, b) {
        (MSeg::Line(_), MSeg::Line(_)) => {
            let dev = d.iter().map(|&q| (q - p0).cross((p3 - p0).norm()).abs()).fold(0.0, f64::max);
            (Seg::Line(p3), dev)
        }
        _ => {
            let (c, err) = fit::fit_one_cubic(&d, p0, p3, seg_tangent(pts, a, false), seg_tangent(pts, b, true) * -1.0);
            (Seg::Cubic(c[1], c[2], c[3]), err)
        }
    };
    // Shape に戻して、結合した区間で置き換える (始点が変わる場合は回す)
    let Shape::Path { segs: old, .. } = to_shape(sh) else { unreachable!() };
    let mut new_segs = Vec::with_capacity(n - 1);
    let start;
    if j == 0 {
        // 最後と最初を結合: 新しい始点は最後の区間の始点
        start = pts[segs[n - 1].idx()[0]];
        new_segs.push(merged.0);
        new_segs.extend(old[1..n - 1].iter().cloned());
    } else {
        start = pts[0];
        new_segs.extend(old[..j - 1].iter().cloned());
        new_segs.push(merged.0);
        new_segs.extend(old[j + 1..].iter().cloned());
    }
    Some((Shape::Path { start, segs: new_segs }, merged.1))
}

/// 線の区間 j の制御点 (始点を含む)
fn stroke_seg_cp(s: &Stroke, j: usize) -> Vec<P> {
    let mut cp = vec![if j == 0 { s.start } else { seg_end(&s.segs[j - 1]) }];
    match &s.segs[j] {
        Seg::Line(e) => cp.push(*e),
        Seg::Quad(c, e) => cp.extend([*c, *e]),
        Seg::Cubic(c1, c2, e) => cp.extend([*c1, *c2, *e]),
    }
    cp
}

fn seg_end(s: &Seg) -> P {
    match s {
        Seg::Line(e) | Seg::Quad(_, e) | Seg::Cubic(_, _, e) => *e,
    }
}

/// 線の区間 j-1 と j を 1 本にまとめた線と、まとめた区間の元の点列からの最大のずれ (1 ≤ j < 区間の数)
fn merge_stroke_at(s: &Stroke, j: usize) -> Option<(Stroke, f64)> {
    if j == 0 || j >= s.segs.len() {
        return None;
    }
    let (a, b) = (stroke_seg_cp(s, j - 1), stroke_seg_cp(s, j));
    let (p0, p3) = (a[0], b[b.len() - 1]);
    if (p3 - p0).len() < 1e-9 {
        return None;
    }
    let mut d = cp_points(&a);
    d.extend(cp_points(&b).into_iter().skip(1));
    let (seg, dev) = if a.len() == 2 && b.len() == 2 {
        let dev = d.iter().map(|&q| (q - p0).cross((p3 - p0).norm()).abs()).fold(0.0, f64::max);
        (Seg::Line(p3), dev)
    } else {
        let (c, err) = fit::fit_one_cubic(&d, p0, p3, cp_tangent(&a, false), cp_tangent(&b, true) * -1.0);
        (Seg::Cubic(c[1], c[2], c[3]), err)
    };
    let mut segs = s.segs.clone();
    segs.splice(j - 1..=j, [seg]);
    Some((Stroke { segs, ..s.clone() }, dev))
}

/// 線の区間 j を、t = 1/2 で 2 つに分けた線 (de Casteljau。形は変わらない)
/// 区間 (制御点の列) を t で 2 つに分ける (de Casteljau)。前半の区間 (始点は元の始点) と、後半の制御点の列
fn cut_seg(cp: &[P], t: f64) -> (Seg, Vec<P>) {
    let lerp = |a: P, b: P| a + (b - a) * t;
    match *cp {
        [a, b] => {
            let m = lerp(a, b);
            (Seg::Line(m), vec![m, b])
        }
        [a, c, b] => {
            let (ac, cb) = (lerp(a, c), lerp(c, b));
            let m = lerp(ac, cb);
            (Seg::Quad(ac, m), vec![m, cb, b])
        }
        [a, c1, c2, b] => {
            let (p01, p12, p23) = (lerp(a, c1), lerp(c1, c2), lerp(c2, b));
            let (p012, p123) = (lerp(p01, p12), lerp(p12, p23));
            let m = lerp(p012, p123);
            (Seg::Cubic(p01, p012, m), vec![m, p123, p23, b])
        }
        _ => unreachable!(),
    }
}

/// 制御点の列 (始点を除く) を区間にする
fn seg_of(cp: &[P]) -> Seg {
    match *cp {
        [_, b] => Seg::Line(b),
        [_, c, b] => Seg::Quad(c, b),
        [_, c1, c2, b] => Seg::Cubic(c1, c2, b),
        _ => unreachable!(),
    }
}

fn split_stroke_at(s: &Stroke, j: usize, parts: usize) -> Stroke {
    let mut cp = stroke_seg_cp(s, j);
    let mut out = Vec::with_capacity(parts);
    for k in 0..parts - 1 {
        let (seg, rest) = cut_seg(&cp, 1.0 / (parts - k) as f64);
        out.push(seg);
        cp = rest;
    }
    out.push(seg_of(&cp));
    let mut segs = s.segs.clone();
    segs.splice(j..=j, out);
    Stroke { segs, ..s.clone() }
}

/// 区間の上で、点 v からの距離が d になる媒介変数 (v は区間の端。from_end なら終点)。端から単調に離れるとみなして二分法で探す
fn param_at_dist(cp: &[P], d: f64, from_end: bool) -> f64 {
    let v = if from_end { cp[cp.len() - 1] } else { cp[0] };
    let mut w = [0.0; 4];
    let (mut near, mut far) = if from_end { (1.0, 0.0) } else { (0.0, 1.0) };
    for _ in 0..30 {
        let mid = (near + far) / 2.0;
        if (bezier(cp, mid, &mut w).0 - v).len() < d {
            near = mid;
        } else {
            far = mid;
        }
    }
    (near + far) / 2.0
}

/// 線の区間 j-1 と j の継ぎ目 (向きが変わる角) を丸める: 両側を継ぎ目から d (太さの半分、短い区間ではその 0.4 倍まで) 手前で切り、
/// 両側の向きに接する 3 次ベジェ (90° なら半径 d の 4 分円に近い) でつなぐ。継ぎ目が無ければ None
fn fillet_stroke_at(s: &Stroke, j: usize) -> Option<Stroke> {
    if j == 0 || j >= s.segs.len() {
        return None;
    }
    let (ca, cb) = (stroke_seg_cp(s, j - 1), stroke_seg_cp(s, j));
    let chord = |cp: &[P]| (cp[cp.len() - 1] - cp[0]).len();
    let d = (s.width / 2.0).min(0.4 * chord(&ca)).min(0.4 * chord(&cb));
    if d < 0.5 {
        return None;
    }
    let (head, _) = cut_seg(&ca, param_at_dist(&ca, d, true));
    let (_, tail) = cut_seg(&cb, param_at_dist(&cb, d, false));
    let (a, b) = (seg_end(&head), tail[0]);
    let (ta, tb) = (cp_tangent(&ca, true), cp_tangent(&cb, false));
    let th = ta.dot(tb).clamp(-1.0, 1.0).acos();
    // 角 th の円弧を 3 次ベジェで近似する制御点の長さ (半径 r = d / tan(th/2))
    let k = 4.0 / 3.0 * (th / 4.0).tan() * d / (th / 2.0).tan().max(1e-6);
    let mut segs = s.segs[..j - 1].to_vec();
    segs.extend([head, Seg::Cubic(a + ta * k, b - tb * k, b), seg_of(&tail)]);
    segs.extend_from_slice(&s.segs[j + 1..]);
    Some(Stroke { segs, ..s.clone() })
}

fn stroke_is_integral(s: &Stroke) -> bool {
    stroke_cps(s).iter().all(|q| (q.x - q.x.round()).abs() < 1e-9 && (q.y - q.y.round()).abs() < 1e-9)
}

/// 線の座標を整数に丸める (太さはそのまま)
fn round_stroke(s: &mut Stroke) {
    let q: Vec<P> = stroke_cps(s).iter().map(|q| p(q.x.round(), q.y.round())).collect();
    set_stroke_cps(s, &q);
}

/// なめらかとみなす折れ角 (度)
const SMOOTH_DEG: f64 = 40.0;

fn turn_deg(a: P, b: P) -> f64 {
    a.dot(b).clamp(-1.0, 1.0).acos().to_degrees()
}

/// 直線の連なり segs[j..j+k] (添字は循環) を 1 本の 3 次ベジェに置き換える。
/// 緩い曲線は古典的な当てはめで直線の列になりやすい (12px 程度では直線と区別できない) ので、
/// それを曲線に戻すための候補。
/// - 連なりの内部の節点はすべてなめらか (折れ角 < SMOOTH_DEG)
/// - 両端の少なくとも一方がなめらかに隣とつながる (= 曲線の一部。矩形の辺は対象外)
///
/// 接線: なめらかな端では、隣が曲線ならその接線をそのまま使い (G1 を保つ)、
/// 隣が直線なら 2 本の向きの平均を使う。折れた端では直線自身の向きを使う。
fn curve_lines(sh: &MShape, j: usize, k: usize) -> Option<(Shape, f64)> {
    let MShape::Path { pts, segs } = sh else { return None };
    let n = segs.len();
    if k == 0 || k >= n {
        return None;
    }
    let chain: Vec<&MSeg> = (0..k).map(|t| &segs[(j + t) % n]).collect();
    if !chain.iter().all(|s| matches!(s, MSeg::Line(_))) {
        return None;
    }
    let dir = |s: &MSeg, end: bool| seg_tangent(pts, s, end);
    for t in 1..k {
        if turn_deg(dir(chain[t - 1], true), dir(chain[t], false)) > SMOOTH_DEG {
            return None;
        }
    }
    let (prev, next) = (&segs[(j + n - 1) % n], &segs[(j + k) % n]);
    let (first, last) = (chain[0], chain[k - 1]);
    let smooth_in = turn_deg(dir(prev, true), dir(first, false)) < SMOOTH_DEG;
    let smooth_out = turn_deg(dir(last, true), dir(next, false)) < SMOOTH_DEG;
    if !smooth_in && !smooth_out {
        return None;
    }
    let is_line = |s: &MSeg| matches!(s, MSeg::Line(_));
    let t1 = match (smooth_in, is_line(prev)) {
        (true, false) => dir(prev, true),
        (true, true) => (dir(prev, true) + dir(first, false)).norm(),
        _ => dir(first, false),
    };
    let t2 = match (smooth_out, is_line(next)) {
        (true, false) => dir(next, false),
        (true, true) => (dir(last, true) + dir(next, false)).norm(),
        _ => dir(last, true),
    } * -1.0;
    let (p0, p3) = (pts[first.idx()[0]], pts[last.idx()[1]]);
    let mut d = seg_points(pts, first);
    for s in &chain[1..] {
        d.extend(seg_points(pts, s).into_iter().skip(1));
    }
    let (c, err) = fit::fit_one_cubic(&d, p0, p3, t1, t2);
    // 置き換えた曲線が先頭に来るように回す (始点は p0 になる)
    let Shape::Path { segs: old, .. } = to_shape(sh) else { unreachable!() };
    let mut new_segs = vec![Seg::Cubic(c[1], c[2], c[3])];
    new_segs.extend((k..n).map(|t| old[(j + t) % n].clone()));
    Some((Shape::Path { start: p0, segs: new_segs }, err))
}

#[derive(Default)]
pub struct ReduceStats {
    pub tried: usize,
    pub predicted: usize,
    pub merged: usize,
    pub removed: usize,
    pub rounded: usize,
    pub curved: usize,
    /// 採用した線の候補 (統合・局所最適化・丸め)
    pub strokes: usize,
    /// 輪郭に戻した楕円
    pub unellipsed: usize,
    /// 成分ごと塗りに戻した、線と塗りの残りに分けた成分
    pub unstroked: usize,
}

impl ReduceStats {
    pub fn add(&mut self, o: &ReduceStats) {
        self.tried += o.tried;
        self.predicted += o.predicted;
        self.merged += o.merged;
        self.removed += o.removed;
        self.rounded += o.rounded;
        self.curved += o.curved;
        self.strokes += o.strokes;
        self.unellipsed += o.unellipsed;
        self.unstroked += o.unstroked;
    }
}

/// 候補の採否をどう決めるか
pub enum Oracle<'a> {
    /// すべての候補を局所最適化して描画し、J が下がるか確かめる (正確だが遅い)
    Render,
    /// 学習したモデルで ΔJ を予測し、下がりそうな候補だけを描画で確かめる。
    /// 2 つ目は余裕幅: asinh(ΔSSE) の空間で、損益分岐点からこれだけ悪い予測までは確かめる
    /// (予測誤差の標準偏差は 0.9 程度なので、1.0 前後で取りこぼしが減る)
    Filter(&'a crate::mlp::Mlp, f64),
    /// 予測を信じて、描画で確かめずに採用する (最も速い)
    Trust(&'a crate::mlp::Mlp),
    /// 目標モード用: 目標のモデル (mlp::GOAL_TARGETS) で目標の指標とバイト数の変化を予測し、
    /// 目標を満たしたままバイト数が減りそうな候補だけを描画で確かめる。2 つ目は余裕幅 (predicted_goal を参照)。
    /// 目標を満たしていない間は絞り込まない
    Goal(&'a crate::mlp::Mlp, f64),
}

pub struct ReduceOpts<'a> {
    pub lambda: f64,
    pub local_iters: usize,
    pub max_dev: f64,
    pub lr: f64,
    pub oracle: Oracle<'a>,
    /// 予測で採否を決めるとき、局所最適化する候補 (統合・曲線化) の ΔJ を何で見積もるか
    pub bytes: ByteSource,
    /// 目標モード。あれば J の代わりに「目標を満たしたままバイト数が減るか」で採否を決める (λ は使わない)。
    /// 描画で確かめるので、trust でも描画する
    pub goal: Option<GoalCheck<'a>>,
    /// 候補の試行の結果を覚える所 (TrialMemo)。同じ画像・同じ目標で簡約を何度も行うときに共有する
    pub memo: Option<&'a TrialMemo>,
}

/// 候補の試行 (候補を当てて局所最適化し、描画で誤差・バイト数・目標の指標を測る) の結果を、
/// (試す前のモデル, 候補, 局所最適化の反復数と学習率) ごとに覚えるもの。
/// 試行はこれらだけで決まる (J は λ によるので、SSE とバイト数から計算し直す) ので、同じ出発点からの別の簡約
/// (λ の違い、目標モード、予測で候補を絞るもの) が、モデルが食い違うまで同じ組を試すなら、覚えた結果を使える。
/// 1 つの Ctx と 1 つの目標 (GoalCheck) にだけ使うこと (目標の指標はそれで測ったもの)
#[derive(Default)]
pub struct TrialMemo {
    map: std::sync::Mutex<(usize, MemoMap)>,
    /// 覚えた結果を使った回数
    hits: std::sync::atomic::AtomicUsize,
}
/// 試す前のモデル (Model::fingerprint) → 試行の鍵 → 結果
type MemoMap = std::collections::HashMap<String, std::collections::HashMap<TrialKey, Tried>>;
/// (レイヤ, 図形, 種類, 局所最適化の反復数, 学習率のビット)
type TrialKey = (usize, usize, Cand, usize, u64);
/// 試行の後のモデル (試す前のモデルとの違い)、SSE、バイト数、目標の指標 (測っていれば)
#[derive(Clone)]
struct Tried {
    model: Stored,
    sse: f64,
    bytes: usize,
    metrics: Option<crate::eval::Metrics>,
}
/// 覚える試行の数の上限 (超えたら覚えない)
const MEMO_MAX: usize = 20000;

/// 試行の後のモデルを、試す前のモデルとの違い (変わった図形・線・成分) だけで覚えたもの。
/// 線の多い画像では、モデルを丸ごと覚えるとメモリを食う (試行は 1 つの部分を変えるだけ)
#[derive(Clone)]
enum Stored {
    /// レイヤの数が違うとき
    Full(Model),
    Diff {
        colors: Vec<[u8; 3]>,
        items: Vec<Item>,
    },
}
/// 変わった要素 (レイヤ, 番号, 値)、または要素の数が違うレイヤの丸ごと
#[derive(Clone)]
enum Item {
    Shape(usize, usize, MShape),
    Stroke(usize, usize, Stroke),
    Group(usize, usize, Group),
    Shapes(usize, Vec<MShape>),
    Strokes(usize, Vec<Stroke>),
    Groups(usize, Vec<Group>),
}

/// f64 をビットで比べる同値 (0.0 と -0.0 も区別する。PartialEq では同じになる)。覚えた試行の違いを取るため
trait SameBits {
    fn same_bits(&self, o: &Self) -> bool;
}
impl SameBits for f64 {
    fn same_bits(&self, o: &Self) -> bool {
        self.to_bits() == o.to_bits()
    }
}
impl SameBits for usize {
    fn same_bits(&self, o: &Self) -> bool {
        self == o
    }
}
impl SameBits for bool {
    fn same_bits(&self, o: &Self) -> bool {
        self == o
    }
}
impl SameBits for P {
    fn same_bits(&self, o: &Self) -> bool {
        let P { x, y } = self;
        x.same_bits(&o.x) && y.same_bits(&o.y)
    }
}
impl<T: SameBits> SameBits for [T] {
    fn same_bits(&self, o: &Self) -> bool {
        self.len() == o.len() && self.iter().zip(o).all(|(a, b)| a.same_bits(b))
    }
}
impl<T: SameBits> SameBits for Vec<T> {
    fn same_bits(&self, o: &Self) -> bool {
        self[..].same_bits(&o[..])
    }
}
impl<T: SameBits, const N: usize> SameBits for [T; N] {
    fn same_bits(&self, o: &Self) -> bool {
        self[..].same_bits(&o[..])
    }
}
impl SameBits for Seg {
    fn same_bits(&self, o: &Self) -> bool {
        match (self, o) {
            (Seg::Line(a), Seg::Line(b)) => a.same_bits(b),
            (Seg::Quad(a, b), Seg::Quad(c, d)) => a.same_bits(c) && b.same_bits(d),
            (Seg::Cubic(a, b, c), Seg::Cubic(d, e, f)) => a.same_bits(d) && b.same_bits(e) && c.same_bits(f),
            _ => false,
        }
    }
}
impl SameBits for Shape {
    fn same_bits(&self, o: &Self) -> bool {
        match (self, o) {
            (Shape::Ellipse { c, rx, ry, rot, sweep }, Shape::Ellipse { c: c2, rx: rx2, ry: ry2, rot: rot2, sweep: sw2 }) => {
                c.same_bits(c2) && rx.same_bits(rx2) && ry.same_bits(ry2) && rot.same_bits(rot2) && sweep == sw2
            }
            (Shape::Path { start, segs }, Shape::Path { start: s2, segs: g2 }) => start.same_bits(s2) && segs.same_bits(g2),
            _ => false,
        }
    }
}
impl SameBits for MSeg {
    fn same_bits(&self, o: &Self) -> bool {
        std::mem::discriminant(self) == std::mem::discriminant(o) && self.idx() == o.idx()
    }
}
impl SameBits for MShape {
    fn same_bits(&self, o: &Self) -> bool {
        match (self, o) {
            (MShape::Path { pts, segs }, MShape::Path { pts: p2, segs: s2 }) => pts.same_bits(p2) && segs.same_bits(s2),
            (MShape::Ellipse { v, sweep }, MShape::Ellipse { v: v2, sweep: sw2 }) => v.same_bits(v2) && sweep == sw2,
            _ => false,
        }
    }
}
impl SameBits for Stroke {
    fn same_bits(&self, o: &Self) -> bool {
        // 欄を並べて受けるのは、欄が増えたときに比べ忘れないため (増えると通らない)
        let Stroke { start, segs, width, closed } = self;
        start.same_bits(&o.start) && segs.same_bits(&o.segs) && width.same_bits(&o.width) && *closed == o.closed
    }
}
impl SameBits for Group {
    fn same_bits(&self, o: &Self) -> bool {
        let Group { strokes, patches, fill } = self;
        strokes.same_bits(&o.strokes) && patches.same_bits(&o.patches) && fill.same_bits(&o.fill)
    }
}

impl Stored {
    /// after を before との違いで表す。要素は f64 のビットまで比べる (SameBits)
    fn diff(before: &Model, after: &Model) -> Stored {
        // Model の欄が増えたら、ここと restore で扱う (増えると通らない)
        let Model { colors: _, shapes: _, strokes: _, groups: _ } = after;
        let n = before.colors.len();
        if [after.colors.len(), before.shapes.len(), after.shapes.len(), before.strokes.len(), after.strokes.len()]
            .iter()
            .chain([before.groups.len(), after.groups.len()].iter())
            .any(|&k| k != n)
        {
            return Stored::Full(after.clone());
        }
        fn vec<T: Clone + SameBits>(
            li: usize,
            a: &[T],
            b: &[T],
            one: fn(usize, usize, T) -> Item,
            all: fn(usize, Vec<T>) -> Item,
            out: &mut Vec<Item>,
        ) {
            if a.len() != b.len() {
                out.push(all(li, b.to_vec()));
                return;
            }
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                if !x.same_bits(y) {
                    out.push(one(li, i, y.clone()));
                }
            }
        }
        let mut items = Vec::new();
        for li in 0..n {
            vec(li, &before.shapes[li], &after.shapes[li], Item::Shape, Item::Shapes, &mut items);
            vec(li, &before.strokes[li], &after.strokes[li], Item::Stroke, Item::Strokes, &mut items);
            vec(li, &before.groups[li], &after.groups[li], Item::Group, Item::Groups, &mut items);
        }
        Stored::Diff { colors: after.colors.clone(), items }
    }
    /// before に違いを当てて、覚えたモデルに戻す
    fn restore(&self, before: &Model) -> Model {
        let (colors, items) = match self {
            Stored::Full(m) => return m.clone(),
            Stored::Diff { colors, items } => (colors, items),
        };
        let mut m = before.clone();
        m.colors.clone_from(colors);
        for it in items {
            match it {
                Item::Shape(li, i, v) => m.shapes[*li][*i] = v.clone(),
                Item::Stroke(li, i, v) => m.strokes[*li][*i] = v.clone(),
                Item::Group(li, i, v) => m.groups[*li][*i] = v.clone(),
                Item::Shapes(li, v) => m.shapes[*li].clone_from(v),
                Item::Strokes(li, v) => m.strokes[*li].clone_from(v),
                Item::Groups(li, v) => m.groups[*li].clone_from(v),
            }
        }
        m
    }
}

impl TrialMemo {
    fn get(&self, fp: &str, key: &TrialKey) -> Option<Tried> {
        let hit = self.map.lock().unwrap().1.get(fp).and_then(|m| m.get(key)).cloned();
        if hit.is_some() {
            self.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        hit
    }
    /// 覚えた結果を使った回数と、覚えている試行の数
    #[cfg(test)]
    pub fn counts(&self) -> (usize, usize) {
        (self.hits.load(std::sync::atomic::Ordering::Relaxed), self.map.lock().unwrap().0)
    }
    fn put(&self, fp: &str, key: TrialKey, t: Tried) {
        let mut g = self.map.lock().unwrap();
        let (n, map) = &mut *g;
        let e = map.entry(fp.to_string()).or_default();
        if !e.contains_key(&key) && *n >= MEMO_MAX {
            return;
        }
        if e.insert(key, t).is_none() {
            *n += 1;
        }
    }
}

/// 目標モードで使う、正解の画素・色ラベル用の代表色・目標
#[derive(Clone, Copy)]
pub struct GoalCheck<'a> {
    pub truth: &'a [[u8; 3]],
    pub palette: &'a [[u8; 3]],
    pub goal: crate::eval::Goal,
    /// 正解の側の前計算 (truth, palette と、Ctx の大きさから作ったもの)
    pub pre: &'a crate::eval::TruthPre,
}

impl GoalCheck<'_> {
    /// モデルを出力精度で描画し、目標の指標を測る
    pub fn measure(&self, ctx: &Ctx, m: &Model) -> crate::eval::Metrics {
        let out = crate::render(&ctx.svg(m, ctx.prec), ctx.w as u32, ctx.h as u32);
        self.measure_out(ctx, &out)
    }

    /// 出力精度で描いた画素 out から、目標の指標を測る
    fn measure_out(&self, ctx: &Ctx, out: &[[u8; 3]]) -> crate::eval::Metrics {
        crate::eval::compare_goal(self.pre, self.truth, out, ctx.w, ctx.h, self.palette)
    }

    /// 目標からのはみ出し (満たしていれば 0)
    pub fn excess(&self, ctx: &Ctx, m: &Model) -> f64 {
        self.goal.excess(&self.measure(ctx, m))
    }

    /// 軸に揃える (snap_axis)。目標の判定が悪くなるなら元に戻す
    pub fn snap_axis(&self, ctx: &Ctx, m: &mut Model) {
        let before = m.clone();
        let ex = self.excess(ctx, m);
        snap_axis(m);
        if self.excess(ctx, m) > ex {
            *m = before;
        }
    }
}

/// 局所最適化する候補 (統合・曲線化) の予測 ΔJ の作り方。最適化しない候補 (丸め・削除) は常に Est と同じ
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ByteSource {
    /// ΔSSE は予測、Δbytes は最適化前の見積もり
    Est,
    /// ΔSSE と、局所最適化後の実測 Δbytes (1 手先) を予測する。
    /// 最適化で座標が整数から外れて増えたバイト数は、後で丸めを採用すると取り戻せるので、貪欲法の結果には合わないことがある
    Pred,
    /// 最適化して丸めた後の ΔSSE と Δbytes を予測する (比べる相手は、今の図形を丸めたもの)。
    /// 「後で丸める」ことを織り込んだ、候補そのものの損得
    Rnd,
}

/// 目標の指標の変化。目標のモデルの目的変数と同じ単位 (画像の大きさによらないよう、割合は画素数にする)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GoalDelta {
    /// 再現できない画素 (ΔE00 > 2) の数の増減
    pub nonrepro_px: f64,
    /// はっきり違う画素 (ΔE00 > 10) の数の増減
    pub bad_px: f64,
    /// 輪郭のずれの平均の増減 [1/1000 画素]
    pub dist_mpx: f64,
    /// 輪郭のずれの最大の増減 [画素]
    pub edge_max: f64,
}

impl GoalDelta {
    /// a から b への変化。npx は画素数
    pub fn between(a: &crate::eval::Metrics, b: &crate::eval::Metrics, npx: f64) -> Self {
        GoalDelta {
            nonrepro_px: (a.repro - b.repro) * npx,
            bad_px: (b.bad - a.bad) * npx,
            dist_mpx: (b.edge_dist - a.edge_dist) * 1000.0,
            edge_max: b.edge_max - a.edge_max,
        }
    }

    /// a にこの変化を足した指標 (目標に使う 4 つだけ。ほかは a のまま)
    pub fn apply(&self, a: &crate::eval::Metrics, npx: f64) -> crate::eval::Metrics {
        crate::eval::Metrics {
            repro: a.repro - self.nonrepro_px / npx,
            bad: a.bad + self.bad_px / npx,
            edge_dist: a.edge_dist + self.dist_mpx / 1000.0,
            edge_max: a.edge_max + self.edge_max,
            ..a.clone()
        }
    }
}

/// 目標モードで記録する、試した候補の目標の指標
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GoalTrial {
    /// 今のモデルの目標の指標 (再現度, はっきり違う画素の割合, 輪郭のずれの平均, 最大)
    pub cur: [f64; 4],
    /// 画像の画素数 (GoalDelta の画素数を割合に戻すのに使う)
    pub npx: f64,
    /// 今のモデルから、候補を当てたモデルへの変化
    pub delta: GoalDelta,
    /// 候補を当てたモデルが目標を満たすか
    pub pass: bool,
}

impl GoalTrial {
    /// 今のモデルの指標 (目標に使う 4 つだけ。ほかは 0)
    pub fn cur_metrics(&self) -> crate::eval::Metrics {
        let [repro, bad, edge_dist, edge_max] = self.cur;
        crate::eval::Metrics { repro, bad, edge_dist, edge_max, ..Default::default() }
    }
}

/// 目標のモデルの予測: (候補を当てた後の目標からのはみ出し, Δbytes)。
/// 局所最適化しない候補 (丸め・削除) の Δbytes は見積もりが実測と一致するので、見積もりを使う
pub fn predicted_goal(
    net: &crate::mlp::Mlp,
    x: &[f64],
    dbytes_est: f64,
    optimized: bool,
    (cur, goal, npx): (&crate::eval::Metrics, &crate::eval::Goal, f64),
) -> (f64, f64) {
    use crate::mlp::{OUT_G_BAD, OUT_G_DBYTES, OUT_G_DIST, OUT_G_EDGE, OUT_G_NONREPRO, y_inv};
    let p = net.predict(x);
    let d = GoalDelta {
        nonrepro_px: y_inv(p[OUT_G_NONREPRO]),
        bad_px: y_inv(p[OUT_G_BAD]),
        dist_mpx: y_inv(p[OUT_G_DIST]),
        edge_max: y_inv(p[OUT_G_EDGE]),
    };
    let dbytes = if optimized { y_inv(p[OUT_G_DBYTES]) } else { dbytes_est };
    (goal.excess(&d.apply(cur, npx)), dbytes)
}

/// 学習データの 1 行 = 描画で確かめた候補 1 件の試行 (粒度と単位は docs/dataset.md)
pub struct Sample {
    /// 簡約の何巡目か (0 始まり)
    pub round: usize,
    /// 候補の識別子 `レイヤ/図形/種類`。(画像, λ, round, cand) で一意
    pub cand: String,
    /// 種類 (merge / curve / remove / round)
    pub kind: &'static str,
    /// 特徴量 (FEATURE_NAMES の順)。描画せずに計算できるものだけ
    pub x: Vec<f64>,
    /// 実際の ΔSSE (局所最適化後、出力精度で描画。画素値 0〜1、RGB 3 チャネルの和)
    pub dsse: f64,
    /// 実際の Δbytes (局所最適化後、列名 dbytes_obs)。特徴量の dbytes は最適化前の値
    pub dbytes: i64,
    /// 局所最適化した図形を丸めたときの ΔSSE と Δbytes。基準は今の図形を丸めたもの (列名 dsse_rnd, dbytes_rnd)。
    /// 局所最適化しない候補 (丸め・削除) では dsse, dbytes と同じ
    pub dsse_rnd: f64,
    pub dbytes_rnd: i64,
    /// 採用されたか (λ では ΔJ < 0、目標モードでは目標の規則)
    pub accepted: bool,
    /// 目標モードでの目標の指標 (λ では None)
    pub goal: Option<GoalTrial>,
}

pub const FEATURE_NAMES: [&str; 13] = [
    "is_merge",
    "is_curve",
    "is_remove",
    "is_round",
    "chain_len",
    "ln_len",
    "visible_frac",
    "contrast",
    "ln_disp_max",
    "ln_disp_mean",
    "ln_proxy",
    "dbytes",
    "ln_area",
];

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Cand {
    /// セグメント j-1 と j を 1 本に統合
    Merge(usize),
    /// 直線の連なり segs[j..j+k] を 1 本の 3 次ベジェに置き換え
    Curve(usize, usize),
    /// 小さい図形を削除
    Remove,
    /// 図形の座標をすべて整数に丸める (精度もモデル選択の対象にする)
    Round,
    /// 線の区間 j-1 と j を 1 本に統合 (以下、線の候補は目標モードだけで、予測を使わず描画で確かめる)
    StrokeMerge(usize),
    /// 線を局所最適化するだけ (目標を満たしていない間だけ。精度を上げて目標に近づける)
    StrokePolish,
    /// 線の区間 j を、媒介変数で等分して k 個 (2 か 3) に分けてから局所最適化する (目標を満たしていない間だけ。
    /// 分けた時点では形は変わらず、動かせる制御点が増える)。
    /// 3 つに分けるのは、角・直線・角を 1 本で表している区間 (角の丸い長方形の辺) を、角ごとに分けるため
    StrokeSplit(usize, usize),
    /// 線の区間 j-1 と j の継ぎ目の角を丸めてから局所最適化する (目標を満たしていない間だけ)。
    /// 継ぎ目の角は局所最適化では丸まらない (角の丸い線画の角を、尖った継ぎ目と round join で表してしまう)
    StrokeFillet(usize),
    /// 線の座標を整数に丸める
    StrokeRound,
    /// 楕円を 3 次ベジェ 8 本の輪郭に戻してから局所最適化する (目標モードで目標を満たしていない間だけ)。
    /// 当てはめでは、角の丸い長方形 (両端が半円の線など) も許容誤差内なら楕円になり、仕上げでは楕円のまま形を変えられない
    Unellipse,
}

/// 予測した ΔJ が損益分岐点からどれだけ離れているか (asinh(ΔSSE) の空間)。負なら J が下がる見込み。
/// 採用の条件 ΔSSE < −λ·Δbytes を、予測した ΔSSE と Δbytes で比べる。
/// src は ByteSource (Est では最適化前の見積もり dbytes_est を使う)。
/// 局所最適化をしない候補には Est を渡す (見積もりがそのまま実測になる)
pub fn predicted_gap(net: &crate::mlp::Mlp, x: &[f64], dbytes_est: f64, src: ByteSource, lambda: f64) -> f64 {
    use crate::mlp::{OUT_DBYTES, OUT_DBYTES_RND, OUT_DSSE, OUT_DSSE_RND, y_fwd, y_inv};
    let p = net.predict(x);
    let (dsse, dbytes) = match src {
        ByteSource::Est => (p[OUT_DSSE], dbytes_est),
        ByteSource::Pred => (p[OUT_DSSE], y_inv(p[OUT_DBYTES])),
        ByteSource::Rnd => (p[OUT_DSSE_RND], y_inv(p[OUT_DBYTES_RND])),
    };
    dsse - y_fwd(-lambda * dbytes)
}

/// 図形 (li, si) を丸めたときの (SSE, bytes)。もう整数なら描画せずに now を返す
fn rounded(ctx: &Ctx, m: &Model, (li, si): (usize, usize), lambda: f64, now: (f64, usize)) -> (f64, usize) {
    if is_integral(&m.shapes[li][si]) {
        return now;
    }
    let mut r = m.clone();
    round_shape(&mut r.shapes[li][si]);
    let (_, sse, bytes) = ctx.objective(&r, lambda);
    (sse, bytes)
}

impl Cand {
    /// 採否の前に局所最適化するか。丸めは最適化するとまた端数が出るので、削除は動かす図形が無いので、しない
    fn optimized(self, local_iters: usize) -> bool {
        local_iters > 0 && !matches!(self, Cand::Round | Cand::Remove | Cand::StrokeRound)
    }
    /// 線の候補か (特徴量を作らず、予測で絞らず、学習データに記録しない)
    fn is_stroke(self) -> bool {
        matches!(self, Cand::StrokeMerge(_) | Cand::StrokePolish | Cand::StrokeSplit(..) | Cand::StrokeFillet(_) | Cand::StrokeRound)
    }
    /// 描画だけで確かめる候補か (特徴量を作らず、予測で絞らず、学習データに記録しない)。線の候補と楕円の戻し
    fn render_only(self) -> bool {
        self.is_stroke() || matches!(self, Cand::Unellipse)
    }
    /// 候補が書き換える部分。i は図形または線の番号
    fn part(self, li: usize, i: usize) -> Part {
        if self.is_stroke() { Part::Stroke(li, i) } else { Part::Shape(li, i) }
    }

    /// 予測 ΔJ の作り方。最適化しない候補は常に見積もり
    fn source(self, o: &ReduceOpts) -> ByteSource {
        if self.optimized(o.local_iters) { o.bytes } else { ByteSource::Est }
    }
    fn kind(self) -> &'static str {
        match self {
            Cand::Merge(_) => "merge",
            Cand::Curve(..) => "curve",
            Cand::Remove => "remove",
            Cand::Round => "round",
            Cand::StrokeMerge(_) => "stroke_merge",
            Cand::StrokePolish => "stroke_polish",
            Cand::StrokeSplit(..) => "stroke_split",
            Cand::StrokeFillet(_) => "stroke_fillet",
            Cand::StrokeRound => "stroke_round",
            Cand::Unellipse => "unellipse",
        }
    }
    fn id(self, li: usize, si: usize) -> String {
        match self {
            Cand::Merge(j) => format!("{li}/{si}/merge:{j}"),
            Cand::Curve(j, k) => format!("{li}/{si}/curve:{j}+{k}"),
            Cand::Remove => format!("{li}/{si}/remove"),
            Cand::Round => format!("{li}/{si}/round"),
            Cand::StrokeMerge(j) => format!("{li}/s{si}/merge:{j}"),
            Cand::StrokePolish => format!("{li}/s{si}/polish"),
            Cand::StrokeSplit(j, k) => format!("{li}/s{si}/split:{j}/{k}"),
            Cand::StrokeFillet(j) => format!("{li}/s{si}/fillet:{j}"),
            Cand::StrokeRound => format!("{li}/s{si}/round"),
            Cand::Unellipse => format!("{li}/{si}/unellipse"),
        }
    }
}

fn is_integral(sh: &MShape) -> bool {
    let int = |v: f64| (v - v.round()).abs() < 1e-9;
    match sh {
        MShape::Path { pts, .. } => pts.iter().all(|q| int(q.x) && int(q.y)),
        MShape::Ellipse { v, .. } => v[..4].iter().all(|&x| int(x)),
    }
}

fn round_shape(sh: &mut MShape) {
    match sh {
        MShape::Path { pts, .. } => pts.iter_mut().for_each(|q| *q = p(q.x.round(), q.y.round())),
        MShape::Ellipse { v, .. } => v[..4].iter_mut().for_each(|x| *x = x.round()),
    }
}

/// 境界のサンプル (点, 外向き法線, 長さ)。sel で区間を選ぶ (None は全部)
fn boundary_samples(sh: &MShape, sel: Option<&[usize]>) -> Vec<(P, P, f64)> {
    let mut out = Vec::new();
    match sh {
        MShape::Path { pts, segs } => {
            let all: Vec<usize> = (0..segs.len()).collect();
            let mut w = [0.0; 4];
            for &si in sel.unwrap_or(&all) {
                let cp: Vec<P> = segs[si].idx().iter().map(|&i| pts[i]).collect();
                let len: f64 = cp.windows(2).map(|a| (a[1] - a[0]).len()).sum();
                let ns = ((len / STEP).ceil() as usize).max(2);
                let dt = 1.0 / ns as f64;
                for k in 0..ns {
                    let (x, d) = bezier(&cp, (k as f64 + 0.5) * dt, &mut w);
                    let sp = d.len();
                    if sp > 1e-9 {
                        let tau = d * (1.0 / sp);
                        out.push((x, p(tau.y, -tau.x), sp * dt));
                    }
                }
            }
        }
        MShape::Ellipse { v, sweep } => {
            let [cx, cy, rx, ry, th] = *v;
            let (cs, sn) = (th.cos(), th.sin());
            let rot = |q: P| p(q.x * cs - q.y * sn, q.x * sn + q.y * cs);
            let ns = ((std::f64::consts::TAU * rx.max(ry) / STEP).ceil() as usize).max(8);
            let dphi = std::f64::consts::TAU / ns as f64;
            for k in 0..ns {
                let phi = (k as f64 + 0.5) * dphi;
                let x = p(cx, cy) + rot(p(rx * phi.cos(), ry * phi.sin()));
                let d = rot(p(-rx * phi.sin(), ry * phi.cos()));
                let sp = d.len();
                let tau = d * (if *sweep { 1.0 } else { -1.0 } / sp);
                out.push((x, p(tau.y, -tau.x), sp * dphi));
            }
        }
    }
    out
}

/// 候補が書き換える区間
fn affected(sh: &MShape, kind: Cand) -> Option<Vec<usize>> {
    let MShape::Path { segs, .. } = sh else { return None };
    let n = segs.len();
    match kind {
        Cand::Merge(j) => Some(vec![(j + n - 1) % n, j]),
        Cand::Curve(j, k) => Some((0..k).map(|t| (j + t) % n).collect()),
        _ => None,
    }
}

/// 描画せずに計算できる特徴量 (FEATURE_NAMES の順)。rend は現在の描画結果
/// 候補 (レイヤ li, 図形 si, 種類 kind) の特徴量。trial は候補を当てた後のモデル
fn cand_features(ctx: &Ctx, rend: &[Px], m: &Model, (li, si, kind): (usize, usize, Cand), new: Option<&MShape>, dbytes: f64) -> Vec<f64> {
    let sh = &m.shapes[li][si];
    let col = m.colors[li].map(|v| v as f32 / 255.0);
    let old = boundary_samples(sh, affected(sh, kind).as_deref());
    let (mut len, mut vis, mut con) = (0.0, 0.0, 0.0);
    for &(x, n, ds) in &old {
        len += ds;
        let rin = sample(rend, ctx.w, ctx.h, x - n * EPS);
        if d2(rin, col) < 0.02 {
            vis += ds;
            con += d2(col, sample(rend, ctx.w, ctx.h, x + n * EPS)) * ds;
        }
    }
    let vis_frac = vis / len.max(1e-9);
    let contrast = con / vis.max(1e-9);
    let area = shape_area(sh);
    // 境界がどれだけ動くか: 書き換え前の各サンプルから、書き換え後の境界までの最短距離
    let (dmax, dmean) = match new {
        None => (area.sqrt(), area.sqrt()),
        Some(nsh) => {
            let new: Vec<P> = boundary_samples(nsh, None).into_iter().map(|s| s.0).collect();
            // 書き換え前のサンプルが多いとき (丸めなど、輪郭全体が動く候補) は、格子に分けて近い升から探す。
            // どちらも全部と比べるのと同じ値
            let ds: Vec<f64> = if old.len() <= 16 {
                old.iter().map(|&(x, _, _)| new.iter().map(|&q| (q - x).len()).fold(f64::INFINITY, f64::min)).collect()
            } else {
                let g = PointGrid::new(&new, 2.0);
                old.iter().map(|&(x, _, _)| g.nearest(x)).collect()
            };
            (ds.iter().copied().fold(0.0, f64::max), ds.iter().sum::<f64>() / ds.len().max(1) as f64)
        }
    };
    let (k, is) = match kind {
        Cand::Merge(_) => (2.0, [1.0, 0.0, 0.0, 0.0]),
        Cand::Curve(_, k) => (k as f64, [0.0, 1.0, 0.0, 0.0]),
        Cand::Remove => (0.0, [0.0, 0.0, 1.0, 0.0]),
        Cand::Round => (0.0, [0.0, 0.0, 0.0, 1.0]),
        Cand::StrokeMerge(_) | Cand::StrokePolish | Cand::StrokeSplit(..) | Cand::StrokeFillet(_) | Cand::StrokeRound | Cand::Unellipse => {
            unreachable!("描画だけで確かめる候補には特徴量を作らない")
        }
    };
    vec![
        is[0],
        is[1],
        is[2],
        is[3],
        k,
        len.ln_1p(),
        vis_frac,
        contrast,
        dmax.ln_1p(),
        dmean.ln_1p(),
        // 塗り替わる面積 × 色の差 ≈ ΔSSE の粗い見積もり
        (contrast * dmean * len * vis_frac * 3.0).ln_1p(),
        dbytes,
        area.ln_1p(),
    ]
}

/// 塗りの図形の候補を当てた後の図形 (削除なら None)。線の候補と、当てられない候補は外側の None
fn apply_shape(m: &Model, li: usize, si: usize, kind: Cand) -> Option<Option<MShape>> {
    let sh = &m.shapes[li][si];
    Some(match kind {
        Cand::Merge(j) => Some(to_mshape(&merge_at(sh, j)?.0)),
        Cand::Curve(j, k) => Some(to_mshape(&curve_lines(sh, j, k)?.0)),
        Cand::Remove => None,
        Cand::Round => {
            let mut t = sh.clone();
            round_shape(&mut t);
            Some(t)
        }
        Cand::Unellipse => Some(ellipse_path(sh)?),
        Cand::StrokeMerge(_) | Cand::StrokePolish | Cand::StrokeSplit(..) | Cand::StrokeFillet(_) | Cand::StrokeRound => return None,
    })
}

/// 図形 1 つを書き換えたときの、SVG 全体のバイト数の変化を、全体を書き出さずに求める。
/// レイヤごとに、各図形を書き出す直前の状態と、そこまでの d の長さを覚えておく。書き換えた図形から書き直し、
/// 書き出しの状態が元と同じになったところで止める (その先は元と同じ文字列になる)。値は全体を書き出した差と同じ
struct ByteDelta {
    /// レイヤごとに (各図形の直前の状態, 各図形の直前の d の長さと全体の長さ, d が空の <path> 要素の長さ)
    layers: Vec<(Vec<crate::svgout::PathWriter>, Vec<usize>, usize)>,
}

impl ByteDelta {
    fn new(ctx: &Ctx, m: &Model) -> Self {
        let layers = m
            .shapes
            .iter()
            .zip(&m.colors)
            .map(|(shapes, &c)| {
                let mut pw = crate::svgout::PathWriter::new(ctx.prec, ctx.tol);
                let (mut states, mut pre) = (Vec::with_capacity(shapes.len()), Vec::with_capacity(shapes.len() + 1));
                for sh in shapes {
                    states.push(pw.snapshot());
                    pre.push(pw.d.len());
                    pw.shape(&to_shape(sh));
                }
                pre.push(pw.d.len());
                (states, pre, format!(r#"<path fill="{}" d=""/>"#, crate::svgout::hex(c)).len())
            })
            .collect();
        ByteDelta { layers }
    }

    /// レイヤ li の図形 si を new に書き換えたとき (None なら削除) のバイト数の変化
    fn delta(&self, m: &Model, li: usize, si: usize, new: Option<&MShape>) -> f64 {
        let (states, pre, elem) = &self.layers[li];
        let n = states.len();
        if new.is_none() && n == 1 {
            // 塗りの図形が無くなると <path> 要素ごと消える
            return -((elem + pre[n]) as f64);
        }
        let mut w = states[si].snapshot();
        if let Some(sh) = new {
            w.shape(&to_shape(sh));
        }
        for k in si + 1..n {
            if w.same_state(&states[k]) {
                return w.d.len() as f64 - (pre[k] - pre[si]) as f64;
            }
            w.shape(&to_shape(&m.shapes[li][k]));
        }
        w.d.len() as f64 - (pre[n] - pre[si]) as f64
    }
}

/// 点を一辺 cell の升に分けたもの。最も近い点までの距離を、近い升から順に探して求める
struct PointGrid {
    lo: P,
    cell: f64,
    nx: usize,
    ny: usize,
    /// 升 k の点は pts[start[k]..start[k + 1]]
    start: Vec<usize>,
    pts: Vec<P>,
}

impl PointGrid {
    fn new(pts: &[P], cell: f64) -> Self {
        let lo = pts.iter().fold(p(f64::INFINITY, f64::INFINITY), |a, q| p(a.x.min(q.x), a.y.min(q.y)));
        let hi = pts.iter().fold(p(f64::NEG_INFINITY, f64::NEG_INFINITY), |a, q| p(a.x.max(q.x), a.y.max(q.y)));
        let (nx, ny) = if pts.is_empty() { (1, 1) } else { (((hi.x - lo.x) / cell) as usize + 1, ((hi.y - lo.y) / cell) as usize + 1) };
        let mut g = PointGrid { lo, cell, nx, ny, start: vec![0; nx * ny + 1], pts: vec![p(0.0, 0.0); pts.len()] };
        let ks: Vec<usize> = pts.iter().map(|&q| g.cell_of(q).1).collect();
        for &k in &ks {
            g.start[k + 1] += 1;
        }
        for k in 0..nx * ny {
            g.start[k + 1] += g.start[k];
        }
        let mut fill = g.start.clone();
        for (&q, &k) in pts.iter().zip(&ks) {
            g.pts[fill[k]] = q;
            fill[k] += 1;
        }
        g
    }

    /// q の升 (格子の外なら一番近い升) の (列, 行) と番号
    fn cell_of(&self, q: P) -> ((usize, usize), usize) {
        let c = |v: f64, n: usize| ((v / self.cell).max(0.0) as usize).min(n - 1);
        let (cx, cy) = (c(q.x - self.lo.x, self.nx), c(q.y - self.lo.y, self.ny));
        ((cx, cy), cy * self.nx + cx)
    }

    fn nearest(&self, x: P) -> f64 {
        let ((cx, cy), _) = self.cell_of(x);
        let mut best = f64::INFINITY;
        for r in 0..self.nx.max(self.ny) {
            // 輪 r 以遠の升の点は、x から少なくとも (r - 1) 升ぶん離れている (x は自分の升のどこにでもありうる)。
            // 丸めの誤差を見込んで比べる
            if r >= 1 && best + 1e-9 < (r - 1) as f64 * self.cell {
                break;
            }
            let (x0, x1) = (cx.saturating_sub(r), (cx + r).min(self.nx - 1));
            let (y0, y1) = (cy.saturating_sub(r), (cy + r).min(self.ny - 1));
            for gy in y0..=y1 {
                for gx in x0..=x1 {
                    // 輪 r の升だけ (内側は前の輪で見た)
                    if gx.abs_diff(cx) != r && gy.abs_diff(cy) != r {
                        continue;
                    }
                    let k = gy * self.nx + gx;
                    for &q in &self.pts[self.start[k]..self.start[k + 1]] {
                        best = best.min((q - x).len());
                    }
                }
            }
        }
        best
    }
}

fn apply(m: &Model, li: usize, si: usize, kind: Cand) -> Option<Model> {
    let mut t = m.clone();
    match kind {
        Cand::Merge(j) => t.shapes[li][si] = to_mshape(&merge_at(&m.shapes[li][si], j)?.0),
        Cand::Curve(j, k) => t.shapes[li][si] = to_mshape(&curve_lines(&m.shapes[li][si], j, k)?.0),
        Cand::Remove => {
            t.shapes[li].remove(si);
            for g in &mut t.groups[li] {
                g.patches.retain(|&k| k != si);
                for k in &mut g.patches {
                    *k -= (*k > si) as usize;
                }
            }
        }
        Cand::Round => round_shape(&mut t.shapes[li][si]),
        Cand::StrokeMerge(j) => t.strokes[li][si] = merge_stroke_at(&m.strokes[li][si], j)?.0,
        Cand::StrokePolish => {}
        Cand::StrokeSplit(j, k) => t.strokes[li][si] = split_stroke_at(&m.strokes[li][si], j, k),
        Cand::StrokeFillet(j) => t.strokes[li][si] = fillet_stroke_at(&m.strokes[li][si], j)?,
        Cand::StrokeRound => round_stroke(&mut t.strokes[li][si]),
        Cand::Unellipse => t.shapes[li][si] = ellipse_path(&m.shapes[li][si])?,
    }
    Some(t)
}

/// 楕円を、同じ向きに回る 3 次ベジェ 8 本の閉じた輪郭にする (楕円でなければ None)
fn ellipse_path(sh: &MShape) -> Option<MShape> {
    let MShape::Ellipse { v: [cx, cy, rx, ry, th], sweep } = *sh else { return None };
    const N: usize = 8;
    let (cs, sn) = (th.cos(), th.sin());
    let rot = |q: P| p(q.x * cs - q.y * sn, q.x * sn + q.y * cs);
    let dphi = if sweep { 1.0 } else { -1.0 } * std::f64::consts::TAU / N as f64;
    let at = |k: usize| p(cx, cy) + rot(p(rx * (k as f64 * dphi).cos(), ry * (k as f64 * dphi).sin()));
    let tangent = |k: usize| rot(p(-rx * (k as f64 * dphi).sin(), ry * (k as f64 * dphi).cos()));
    // 角 Δ の弧を 3 次ベジェで近似するときの、接線方向の制御点の長さ
    let kk = 4.0 / 3.0 * (dphi / 4.0).tan();
    let segs = (0..N).map(|k| Seg::Cubic(at(k) + tangent(k) * kk, at(k + 1) - tangent(k + 1) * kk, at((k + 1) % N))).collect();
    Some(to_mshape(&Shape::Path { start: at(0), segs }))
}

/// 簡約で、候補の試行 (局所最適化と描画) に貸せる空きスレッドの数。簡約は 1 本のほかに、ここから借りた分だけ並列に試す。
/// 結果は借りた数によらず同じ。vectorize は CPU の数 − 1 を貸し、eval-set などの par_map は、
/// 項目が尽きて手の空いたスレッドを貸す (最後の数枚の画像を、空いたスレッドで速く終える)
static SPARE_THREADS: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);

/// 一度の試行の並列数の上限 (貸せるスレッドが多くても、採用の後に捨てる試行が増えるだけなので)
const MAX_PAR: usize = 8;

/// 空きスレッドを n 本貸す (負なら引き上げる)。貸し借りは足し引きだけで、同時に呼んでもよい
pub fn lend_threads(n: isize) {
    SPARE_THREADS.fetch_add(n, std::sync::atomic::Ordering::SeqCst);
}

/// 空きスレッドを最大 max 本借りる
fn borrow_threads(max: usize) -> usize {
    use std::sync::atomic::Ordering::SeqCst;
    let mut a = SPARE_THREADS.load(SeqCst);
    loop {
        if a <= 0 || max == 0 {
            return 0;
        }
        let k = (a as usize).min(max);
        match SPARE_THREADS.compare_exchange(a, a - k as isize, SeqCst, SeqCst) {
            Ok(_) => return k,
            Err(now) => a = now,
        }
    }
}

pub fn reduce(ctx: &Ctx, m: &mut Model, o: &ReduceOpts, log: Option<&mut Vec<Sample>>) -> ReduceStats {
    reduce_inner(ctx, m, o, log, true)
}

/// unstroke: 目標を満たせないまま終わったとき、線と塗りの残りに分けた成分を、成分ごとの塗りに戻すのと比べるか
/// (戻したものを簡約し直すときは比べない)
fn reduce_inner(ctx: &Ctx, m: &mut Model, o: &ReduceOpts, mut log: Option<&mut Vec<Sample>>, unstroke: bool) -> ReduceStats {
    let mut st =
        ReduceStats { tried: 0, predicted: 0, merged: 0, removed: 0, rounded: 0, curved: 0, strokes: 0, unellipsed: 0, unstroked: 0 };
    let (mut j_cur, mut sse_cur, mut bytes_cur) = ctx.objective(m, o.lambda);
    // 目標モード: 今のモデルの目標の指標と、目標からのはみ出し。(はみ出し, bytes) の辞書式順で小さくなる変更を採用する
    let mut m_cur = o.goal.as_ref().map(|g| g.measure(ctx, m));
    let mut excess_cur = match (&o.goal, &m_cur) {
        (Some(g), Some(mc)) => g.goal.excess(mc),
        _ => 0.0,
    };
    let npx = (ctx.w * ctx.h) as f64;
    let need_feat = log.is_some() || !matches!(o.oracle, Oracle::Render);
    let debug = std::env::var("VECFIT_DEBUG_REDUCE").is_ok();
    // 学習データ用: 図形ごとの「今の形を丸めたとき」の (SSE, bytes)。採用でモデルが変わったら捨てる
    let mut rnd_base: std::collections::HashMap<(usize, usize), (f64, usize)> = std::collections::HashMap::new();
    // 試行の結果を覚える所。trust で目標もなければ、描画で測らずに採る候補があるので使わない
    let memo = o.memo.filter(|_| !(matches!(o.oracle, Oracle::Trust(_)) && o.goal.is_none()));
    // 試行の結果を覚えるときの、今のモデルの鍵 (モデルが変わったら作り直す)
    let mut fp = memo.map(|_| m.fingerprint());
    for round in 0..20 {
        // 候補: (優先度, レイヤ, 図形, 種類)。優先度が小さいものから試す
        let mut cand: Vec<(f64, usize, usize, Cand)> = Vec::new();
        for (li, shapes) in m.shapes.iter().enumerate() {
            for (si, sh) in shapes.iter().enumerate() {
                if let MShape::Path { segs, .. } = sh {
                    for j in 0..segs.len() {
                        if let Some((_, dev)) = merge_at(sh, j)
                            && dev < o.max_dev
                        {
                            cand.push((dev, li, si, Cand::Merge(j)));
                        }
                        // 長い連なりほど節約が大きいので先に試す
                        for k in 1..=6 {
                            if let Some((_, dev)) = curve_lines(sh, j, k)
                                && dev < o.max_dev
                            {
                                cand.push((dev - (k - 1) as f64, li, si, Cand::Curve(j, k)));
                            }
                        }
                    }
                }
                if li > 0 {
                    let area = shape_area(sh);
                    if area < 100.0 {
                        cand.push((area.sqrt(), li, si, Cand::Remove));
                    }
                }
                if !is_integral(sh) {
                    cand.push((0.5, li, si, Cand::Round));
                }
                if matches!(sh, MShape::Ellipse { .. }) && o.goal.is_some() && excess_cur > 0.0 && o.local_iters > 0 {
                    cand.push((-0.75, li, si, Cand::Unellipse));
                }
            }
        }
        // 線の候補 (目標モードだけ)。統合・丸めで小さくし、目標を満たしていない間は局所最適化で精度を上げる
        if o.goal.is_some() {
            for (li, ss) in m.strokes.iter().enumerate() {
                for (k, s) in ss.iter().enumerate() {
                    for j in 1..s.segs.len() {
                        if let Some((_, dev)) = merge_stroke_at(s, j)
                            && dev < o.max_dev
                        {
                            cand.push((dev, li, k, Cand::StrokeMerge(j)));
                        }
                    }
                    if excess_cur > 0.0 && o.local_iters > 0 {
                        cand.push((-1.0, li, k, Cand::StrokePolish));
                        // 局所最適化だけで足りなければ、区間を増やして動かす (長い区間から)
                        for j in 0..s.segs.len() {
                            let len: f64 = stroke_seg_cp(s, j).windows(2).map(|a| (a[1] - a[0]).len()).sum();
                            cand.push((-0.5 - 1e-3 * len.min(400.0), li, k, Cand::StrokeSplit(j, 2)));
                            cand.push((-0.4 - 1e-3 * len.min(400.0), li, k, Cand::StrokeSplit(j, 3)));
                        }
                        // 角 (向きが SMOOTH_DEG 以上変わる継ぎ目) を丸める
                        for j in 1..s.segs.len() {
                            let (ta, tb) = (cp_tangent(&stroke_seg_cp(s, j - 1), true), cp_tangent(&stroke_seg_cp(s, j), false));
                            if turn_deg(ta, tb) >= SMOOTH_DEG {
                                cand.push((-0.6, li, k, Cand::StrokeFillet(j)));
                            }
                        }
                    }
                    if !stroke_is_integral(s) {
                        cand.push((0.5, li, k, Cand::StrokeRound));
                    }
                }
            }
        }
        let mut rend = if need_feat { ctx.render(m, 3) } else { Vec::new() };
        // 候補ごとのバイト数の変化は、書き換える図形の周りだけ書き出して求める。モデルが変わったら作り直す
        let mut bd = if need_feat { Some(ByteDelta::new(ctx, m)) } else { None };

        // 学習モデルがあれば、予測 ΔJ = 予測 ΔSSE + λ·Δbytes で並べ替え、下がらない候補を捨てる
        if let Oracle::Filter(net, _) | Oracle::Trust(net) = o.oracle {
            let margin = if let Oracle::Filter(_, d) = o.oracle { d } else { 0.0 };
            let mut scored = Vec::new();
            for &(prio, li, si, kind) in &cand {
                if kind.render_only() {
                    scored.push((prio, li, si, kind));
                    continue;
                }
                let Some(new) = apply_shape(m, li, si, kind) else { continue };
                let dbytes = bd.as_ref().map_or(0.0, |bd| bd.delta(m, li, si, new.as_ref()));
                let x = cand_features(ctx, &rend, m, (li, si, kind), new.as_ref(), dbytes);
                let gap = predicted_gap(net, &x, dbytes, kind.source(o), o.lambda);
                st.predicted += 1;
                if gap < margin {
                    scored.push((gap, li, si, kind));
                }
            }
            cand = scored;
        }
        // 目標のモデルがあれば、目標を満たしたままバイト数が減りそうな候補だけ残す (目標を満たしている間だけ)
        if let (Oracle::Goal(net, margin), Some(g), Some(mc)) = (&o.oracle, &o.goal, &m_cur)
            && excess_cur == 0.0
        {
            cand.retain(|&(_, li, si, kind)| {
                if kind.render_only() {
                    return true;
                }
                let Some(new) = apply_shape(m, li, si, kind) else { return false };
                let dbytes = bd.as_ref().map_or(0.0, |bd| bd.delta(m, li, si, new.as_ref()));
                let x = cand_features(ctx, &rend, m, (li, si, kind), new.as_ref(), dbytes);
                st.predicted += 1;
                let (ex, db) = predicted_goal(net, &x, dbytes, kind.optimized(o.local_iters), (mc, &g.goal, npx));
                ex <= *margin && crate::mlp::y_fwd(db) < *margin
            });
        }
        cand.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        let mut touched = std::collections::HashSet::new();
        let mut accepted = 0;
        // 候補は先頭から順に試し、採用するまでモデルは変わらない。そこで、採否を決める前の重い処理 (局所最適化と描画) を
        // 次の何個かまとめて並列に走らせ、結果を順に見る。採用したら、その先の結果は捨てて (モデルが変わったので) 作り直す。
        // どの候補をどのモデルで試すかは 1 本で順に試すのと同じなので、結果も同じ
        let mut next = 0;
        'cands: while next < cand.len() {
            // 空きスレッドがあれば借りる。この組の試行が終わったら返す
            let extra = borrow_threads(MAX_PAR - 1);
            let threads = 1 + extra;
            // 次に試す候補を最大 threads 個。採否の前に捨てるもの (触った図形、予測で外すもの) は、ここで順に見る
            // (候補の番号, 部分, 試すモデル (予測で外したか当てられなければ None), 予測した数)
            let mut batch: Vec<(usize, Part, Option<Model>, usize)> = Vec::new();
            let mut k = next;
            while k < cand.len() && batch.len() < threads {
                let (_, li, si, kind) = cand[k];
                k += 1;
                let part = kind.part(li, si);
                if touched.contains(&part) {
                    continue;
                }
                let mut predicted = 0;
                if let Oracle::Trust(net) = o.oracle
                    && accepted > 0
                    && !kind.render_only()
                {
                    // 同じ巡で先に採用した変更が、重なりやバイト数を変えているかもしれない。今のモデルで予測し直す
                    let Some(new) = apply_shape(m, li, si, kind) else { continue };
                    let dbytes = bd.as_ref().map_or(0.0, |bd| bd.delta(m, li, si, new.as_ref()));
                    let x = cand_features(ctx, &rend, m, (li, si, kind), new.as_ref(), dbytes);
                    predicted = 1;
                    if predicted_gap(net, &x, dbytes, kind.source(o), o.lambda) >= 0.0 {
                        // 予測した数は、順に見たときだけ足す (下の、結果を見る所で)
                        batch.push((k - 1, part, None, predicted));
                        continue;
                    }
                }
                batch.push((k - 1, part, apply(m, li, si, kind), predicted));
            }
            // 覚えた試行の結果があれば使う (試した後のモデルに置き換える)。残りだけを試す
            let tkey = |ci: usize| {
                let (_, li, si, kind) = cand[ci];
                (li, si, kind, o.local_iters, o.lr.to_bits())
            };
            let hits: Vec<Option<Tried>> = batch
                .iter_mut()
                .map(|(ci, _, trial, _)| {
                    let (Some(memo), Some(fp), Some(t)) = (memo, &fp, trial.as_mut()) else { return None };
                    let hit = memo.get(fp, &tkey(*ci))?;
                    *t = hit.model.restore(m);
                    Some(hit)
                })
                .collect();
            // 使わない分はすぐ返す
            let used = batch.iter().zip(&hits).filter(|(b, h)| b.2.is_some() && h.is_none()).count().saturating_sub(1).min(extra);
            lend_threads((extra - used) as isize);
            if batch.is_empty() {
                break;
            }
            // 局所最適化と、採否に要る描画・目標の指標
            let want_log = log.is_some();
            let measure = |trial: &mut Model, kind: Cand, part: Part| {
                if kind.optimized(o.local_iters) {
                    optimize(ctx, trial, o.local_iters, o.lr * 0.5, false, false, Some(&[part]));
                    if let Part::Stroke(li, k) = part {
                        trial.snap_width_of(li, k);
                    }
                }
                // render / filter は描画で測った (J, SSE, bytes) を持つ。trust は測らない
                if matches!(o.oracle, Oracle::Trust(_)) && o.goal.is_none() && !kind.render_only() {
                    return None;
                }
                let (j_new, sse_new, bytes_new, out) = ctx.objective_out(trial, o.lambda);
                // 目標モード: 候補を当てたモデルの目標の指標。採否に要るとき (目標を満たしていないか、バイト数が減るとき) と、記録するときだけ測る
                let m_new = match &o.goal {
                    Some(g) if want_log || excess_cur > 0.0 || bytes_new < bytes_cur => Some(g.measure_out(ctx, &out)),
                    _ => None,
                };
                Some((j_new, sse_new, bytes_new, m_new))
            };
            // 覚えた結果から、measure と同じ値を作る。目標の指標が要るのに覚えていなければ、描き直して測る (覚え直す)
            let recall = |trial: &Model, ci: usize, hit: &Tried| {
                let (sse_new, bytes_new) = (hit.sse, hit.bytes);
                let j_new = sse_new + o.lambda * bytes_new as f64;
                let m_new = match &o.goal {
                    Some(g) if want_log || excess_cur > 0.0 || bytes_new < bytes_cur => Some(match &hit.metrics {
                        Some(mt) => mt.clone(),
                        None => {
                            let (_, _, _, out) = ctx.objective_out(trial, o.lambda);
                            let mt = g.measure_out(ctx, &out);
                            if let (Some(memo), Some(fp)) = (memo, &fp) {
                                memo.put(fp, tkey(ci), Tried { metrics: Some(mt.clone()), ..hit.clone() });
                            }
                            mt
                        }
                    }),
                    _ => None,
                };
                Some((j_new, sse_new, bytes_new, m_new))
            };
            let results: Vec<Option<_>> = if used > 0 {
                let (measure, cand) = (&measure, &cand);
                std::thread::scope(|sc| {
                    let hs: Vec<_> = batch
                        .iter_mut()
                        .zip(&hits)
                        .map(|((ci, part, trial, _), hit)| {
                            let (kind, part) = (cand[*ci].3, *part);
                            let run = hit.is_none();
                            sc.spawn(move || if run { trial.as_mut().and_then(|t| measure(t, kind, part)) } else { None })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                })
            } else {
                batch
                    .iter_mut()
                    .zip(&hits)
                    .map(|((ci, part, trial, _), hit)| match hit {
                        Some(_) => None,
                        None => trial.as_mut().and_then(|t| measure(t, cand[*ci].3, *part)),
                    })
                    .collect()
            };
            // 試したものは覚え、覚えていたものは覚えた値から作る
            let results: Vec<Option<_>> = batch
                .iter()
                .zip(hits)
                .zip(results)
                .map(|(((ci, _, trial, _), hit), res)| match (hit, trial) {
                    (Some(hit), Some(t)) => recall(t, *ci, &hit),
                    (None, Some(t)) => {
                        if let (Some(memo), Some(fp), Some((_, sse, bytes, mt))) = (memo, &fp, &res) {
                            let model = Stored::diff(m, t);
                            memo.put(fp, tkey(*ci), Tried { model, sse: *sse, bytes: *bytes, metrics: mt.clone() });
                        }
                        res
                    }
                    _ => res,
                })
                .collect();
            lend_threads(used as isize);
            next = k;
            for ((ci, part, trial, predicted), res) in batch.into_iter().zip(results) {
                let (_, li, si, kind) = cand[ci];
                st.predicted += predicted;
                let Some(trial) = trial else { continue };
                let feat = (log.is_some() && !kind.render_only()).then(|| {
                    let new = apply_shape(m, li, si, kind).flatten();
                    let dbytes = bd.as_ref().map_or(0.0, |bd| bd.delta(m, li, si, new.as_ref()));
                    cand_features(ctx, &rend, m, (li, si, kind), new.as_ref(), dbytes)
                });
                let measured = match res {
                    None => None,
                    Some((j_new, sse_new, bytes_new, m_new)) => {
                        st.tried += 1;
                        if debug {
                            eprintln!(
                                "  layer {li} shape {si} {kind:?}: ΔJ {:+.2} (ΔSSE {:+.2}, Δbytes {:+})",
                                j_new - j_cur,
                                sse_new - sse_cur,
                                bytes_new as i64 - bytes_cur as i64
                            );
                        }
                        let better = match (&o.goal, &m_new) {
                            // 目標を満たしていれば、満たしたままバイト数が減るなら採用。
                            // 満たしていなければ、はみ出しが減るなら採用 (先に目標を満たしにいく)。
                            // はみ出しが同じならバイト数が減るものを採る ((はみ出し, bytes) の辞書式順)
                            (Some(g), Some(mn)) => {
                                let ex = g.goal.excess(mn);
                                ex < excess_cur || (ex == excess_cur && bytes_new < bytes_cur)
                            }
                            (Some(_), None) => false,
                            (None, _) => j_new < j_cur,
                        };
                        if let (Some(log), Some(x)) = (log.as_deref_mut(), feat) {
                            let goal = match (&o.goal, &m_new, &m_cur) {
                                (Some(g), Some(mn), Some(mc)) => Some(GoalTrial {
                                    cur: [mc.repro, mc.bad, mc.edge_dist, mc.edge_max],
                                    npx,
                                    delta: GoalDelta::between(mc, mn, npx),
                                    pass: g.goal.passes(mn),
                                }),
                                _ => None,
                            };
                            // 丸めた後の損得: 最適化した図形を丸めたものと、今の図形を丸めたものを比べる (目標モードの記録では測らない)
                            let (dsse_rnd, dbytes_rnd) = if kind.optimized(o.local_iters) && o.goal.is_none() {
                                let base =
                                    *rnd_base.entry((li, si)).or_insert_with(|| rounded(ctx, m, (li, si), o.lambda, (sse_cur, bytes_cur)));
                                let after = rounded(ctx, &trial, (li, si), o.lambda, (sse_new, bytes_new));
                                (after.0 - base.0, after.1 as i64 - base.1 as i64)
                            } else {
                                (sse_new - sse_cur, bytes_new as i64 - bytes_cur as i64)
                            };
                            log.push(Sample {
                                round,
                                cand: kind.id(li, si),
                                kind: kind.kind(),
                                x,
                                dsse: sse_new - sse_cur,
                                dbytes: bytes_new as i64 - bytes_cur as i64,
                                dsse_rnd,
                                dbytes_rnd,
                                accepted: better,
                                goal,
                            });
                        }
                        if !better {
                            continue;
                        }
                        Some((j_new, sse_new, bytes_new, m_new))
                    }
                };
                *m = trial;
                fp = memo.map(|_| m.fingerprint());
                rnd_base.clear();
                match measured {
                    // 測った値をそのまま引き継ぐ (同じモデルを描き直さない)
                    Some((j, sse, bytes, mn)) => {
                        (j_cur, sse_cur, bytes_cur) = (j, sse, bytes);
                        if let (Some(g), Some(mn)) = (&o.goal, mn) {
                            excess_cur = g.goal.excess(&mn);
                            m_cur = Some(mn);
                        }
                    }
                    // trust は j_cur, sse_cur を使わないので、特徴量に要るバイト数だけ更新する
                    None => bytes_cur = ctx.svg(m, ctx.prec).len(),
                }
                if need_feat {
                    rend = ctx.render(m, 3);
                    bd = Some(ByteDelta::new(ctx, m));
                }

                accepted += 1;
                touched.insert(part);
                match kind {
                    Cand::Merge(_) => st.merged += 1,
                    Cand::Curve(..) => st.curved += 1,
                    Cand::Round => st.rounded += 1,
                    Cand::Remove => {
                        st.removed += 1;
                        break 'cands; // インデックスがずれるので候補を作り直す
                    }
                    Cand::StrokeMerge(_) | Cand::StrokePolish | Cand::StrokeSplit(..) | Cand::StrokeFillet(_) | Cand::StrokeRound => {
                        st.strokes += 1
                    }
                    Cand::Unellipse => st.unellipsed += 1,
                }
                // モデルが変わったので、この先の結果は捨てて、次の候補から作り直す
                next = ci + 1;
                continue 'cands;
            }
        }
        if accepted == 0 {
            break;
        }
    }

    // 目標を満たせないまま終わったら、線と塗りの残りに分けた成分を 1 つずつ成分ごとの塗りに戻し、
    // 最後まで簡約し直したものと比べて、(はみ出し, bytes) が小さいほうを採る (貪欲に、採れなくなるまで)。
    // 戻した塗りは当てはめのままで、簡約を経ないと目標に届かないので、戻した直後では比べない
    if let (true, Some(g)) = (unstroke, &o.goal) {
        let mut cur = (g.excess(ctx, m), ctx.svg(m, ctx.prec).len());
        'outer: while cur.0 > 0.0 {
            for li in 0..m.groups.len() {
                for gi in 0..m.groups[li].len() {
                    let mut trial = m.clone();
                    let parts = unstroke_group(&mut trial, li, gi);
                    optimize(ctx, &mut trial, UNSTROKE_ITERS, o.lr, false, false, Some(&parts));
                    let sub = reduce_inner(ctx, &mut trial, o, None, false);
                    let t = (g.excess(ctx, &trial), ctx.svg(&trial, ctx.prec).len());
                    if debug {
                        eprintln!("unstroke {li}/{gi}: (excess, bytes) {cur:?} -> {t:?}");
                    }
                    if t.0 < cur.0 || (t.0 == cur.0 && t.1 < cur.1) {
                        *m = trial;
                        cur = t;
                        st.add(&sub);
                        st.unstroked += 1;
                        continue 'outer;
                    }
                }
            }
            break;
        }
    }
    st
}

/// 成分ごとの塗りに戻した図形を馴染ませる反復回数 (仕上げと同じくらい)
const UNSTROKE_ITERS: usize = 100;

/// 成分 g (レイヤ li) を、線と塗りの残りから、成分ごとの塗りに戻す。戻り値は新しい図形
fn unstroke_group(m: &mut Model, li: usize, g: usize) -> Vec<Part> {
    let grp = m.groups[li].remove(g);
    let (mut ss, mut ps) = (grp.strokes.clone(), grp.patches.clone());
    ss.sort_unstable();
    ps.sort_unstable();
    for &k in ss.iter().rev() {
        m.strokes[li].remove(k);
    }
    for &k in ps.iter().rev() {
        m.shapes[li].remove(k);
    }
    for o in &mut m.groups[li] {
        for k in &mut o.strokes {
            *k -= ss.iter().filter(|&&r| r < *k).count();
        }
        for k in &mut o.patches {
            *k -= ps.iter().filter(|&&r| r < *k).count();
        }
    }
    let n0 = m.shapes[li].len();
    m.shapes[li].extend(grp.fill.iter().map(to_mshape));
    (n0..m.shapes[li].len()).map(|si| Part::Shape(li, si)).collect()
}

fn shape_area(sh: &MShape) -> f64 {
    match sh {
        MShape::Ellipse { v, .. } => std::f64::consts::PI * v[2] * v[3],
        MShape::Path { pts, segs } => {
            let poly: Vec<P> = segs.iter().flat_map(|s| seg_points(pts, s)).collect();
            let n = poly.len();
            ((0..n).map(|i| poly[i].cross(poly[(i + 1) % n])).sum::<f64>() / 2.0).abs()
        }
    }
}

/// ほぼ水平/垂直な直線を厳密に軸へ戻す (h/v で書けるように)
pub fn snap_axis(m: &mut Model) {
    for sh in m.shapes.iter_mut().flatten() {
        if let MShape::Path { pts, segs } = sh {
            for s in segs.iter() {
                if let MSeg::Line([a, b]) = s {
                    let d = pts[*b] - pts[*a];
                    if d.y.abs() < 0.03 * d.x.abs() {
                        let y = (pts[*a].y + pts[*b].y) / 2.0;
                        pts[*a].y = y;
                        pts[*b].y = y;
                    } else if d.x.abs() < 0.03 * d.y.abs() {
                        let x = (pts[*a].x + pts[*b].x) / 2.0;
                        pts[*a].x = x;
                        pts[*b].x = x;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 太さの差が WIDTH_SNAP 以内の線は平均にそろい、離れた太さは残る。線の制御点は params を往復しても変わらない
    #[test]
    fn stroke_widths_snap_and_params_roundtrip() {
        let line = |x: f64, width: f64| Stroke {
            start: p(x, 0.0),
            segs: vec![Seg::Cubic(p(x, 3.0), p(x + 1.0, 6.0), p(x, 9.0))],
            width,
            closed: false,
        };
        let mut m = Model {
            colors: vec![[0, 0, 0]],
            shapes: vec![vec![]],
            strokes: vec![vec![line(1.0, 14.1), line(3.0, 15.2), line(5.0, 14.3)]],
            groups: vec![vec![]],
        };
        let (v, _) = m.params();
        assert_eq!(v.len(), 3 * (2 * 4 + 1));
        assert!(m.param_owners().iter().all(|o| matches!(o, Part::Stroke(0, _))));
        let before = m.strokes.clone();
        m.set_params(&v);
        assert_eq!(format!("{:?}", m.strokes), format!("{before:?}"));
        m.snap_widths();
        let w: Vec<f64> = m.strokes[0].iter().map(|s| s.width).collect();
        assert!((w[0] - 14.2).abs() < 1e-9 && (w[2] - 14.2).abs() < 1e-9 && w[1] == 15.2, "{w:?}");
    }

    /// 線の区間の統合: 一直線の 2 区間は直線 1 本に、なめらかな 2 区間は 3 次ベジェ 1 本になる。端の区間 (j = 0) は統合しない
    #[test]
    fn stroke_segments_merge() {
        let st = |segs: Vec<Seg>| Stroke { start: p(0.0, 0.0), segs, width: 3.0, closed: false };
        let (m, dev) = merge_stroke_at(&st(vec![Seg::Line(p(5.0, 0.0)), Seg::Line(p(10.0, 0.0)), Seg::Line(p(10.0, 5.0))]), 1).unwrap();
        assert!(dev < 1e-9 && m.segs.len() == 2, "{m:?}");
        assert!(matches!(m.segs[0], Seg::Line(e) if (e - p(10.0, 0.0)).len() < 1e-9));
        assert!(merge_stroke_at(&st(vec![Seg::Line(p(5.0, 0.0)), Seg::Line(p(10.0, 0.0))]), 0).is_none());
        // 半円を 2 つの 4 分円に分けたものは、1 本にまとめてもずれが小さい
        let k = 0.5523 * 10.0;
        let arc =
            st(vec![Seg::Cubic(p(0.0, -k), p(10.0 - k, -10.0), p(10.0, -10.0)), Seg::Cubic(p(10.0 + k, -10.0), p(20.0, -k), p(20.0, 0.0))]);
        let (m, dev) = merge_stroke_at(&arc, 1).unwrap();
        assert!(matches!(m.segs.as_slice(), [Seg::Cubic(..)]) && dev < 1.0, "{dev}");
        // 中点で分けても形は変わらず、分けてから統合すると元に戻る
        let sp = split_stroke_at(&arc, 0, 2);
        assert_eq!(sp.segs.len(), 3);
        // 3 つに分けても形は変わらない (分けた点が元の曲線の上にある)
        let sp3 = split_stroke_at(&arc, 1, 3);
        assert_eq!(sp3.segs.len(), 4);
        let mut w = [0.0; 4];
        for (t, q) in [(1.0 / 3.0, &sp3.segs[1]), (2.0 / 3.0, &sp3.segs[2])] {
            let Seg::Cubic(_, _, e) = q else { panic!("{q:?}") };
            assert!((bezier(&stroke_seg_cp(&arc, 1), t, &mut w).0 - *e).len() < 1e-9, "{t}");
        }
        let pts = |s: &Stroke| (0..s.segs.len()).flat_map(|j| cp_points(&stroke_seg_cp(s, j))).collect::<Vec<P>>();
        let near = |q: P, s: &Stroke| pts(s).iter().map(|&r| (r - q).len()).fold(f64::INFINITY, f64::min);
        assert!(pts(&sp).iter().all(|&q| near(q, &arc) < 0.3));
        let (back, dev) = merge_stroke_at(&sp, 1).unwrap();
        assert!(dev < 0.05 && back.segs.len() == 2, "{dev}");
        let mut r = arc.clone();
        round_stroke(&mut r);
        assert!(stroke_is_integral(&r) && !stroke_is_integral(&arc) && r.width == 3.0);
    }

    /// 直角の継ぎ目を丸めると、継ぎ目から太さの半分手前で切った 2 点を、両側に接する 3 次ベジェ (4 分円に近い) でつなぐ
    #[test]
    fn stroke_fillet_rounds_corner() {
        let st = Stroke { start: p(0.0, 0.0), segs: vec![Seg::Line(p(20.0, 0.0)), Seg::Line(p(20.0, 20.0))], width: 8.0, closed: false };
        let f = fillet_stroke_at(&st, 1).unwrap();
        let [Seg::Line(a), Seg::Cubic(c1, c2, b), Seg::Line(e)] = f.segs.as_slice() else { panic!("{f:?}") };
        assert!((*a - p(16.0, 0.0)).len() < 1e-6 && (*b - p(20.0, 4.0)).len() < 1e-6 && (*e - p(20.0, 20.0)).len() < 1e-6, "{f:?}");
        // 接線は両側の直線と同じ向きで、中点は半径 4 の 4 分円の上
        assert!(c1.y.abs() < 1e-9 && c1.x > a.x && (c2.x - 20.0).abs() < 1e-9 && c2.y < b.y);
        let mut w = [0.0; 4];
        let mid = bezier(&[*a, *c1, *c2, *b], 0.5, &mut w).0;
        assert!(((mid - p(16.0, 4.0)).len() - 4.0).abs() < 0.01, "{mid:?}");
        assert!(fillet_stroke_at(&st, 0).is_none() && fillet_stroke_at(&st, 2).is_none());
    }

    /// 成分ごとの塗りに戻すと、その成分の線と塗りの残りが消えて塗りが加わり、ほかの成分の添字はずれた分だけ詰まる。
    /// 図形の削除でも、残りの添字が詰まる
    #[test]
    fn unstroke_group_keeps_other_groups_indices() {
        let line = |x: f64| Stroke { start: p(x, 0.0), segs: vec![Seg::Line(p(x, 9.0))], width: 2.0, closed: false };
        let ell = |c: f64| MShape::Ellipse { v: [c, c, 1.0, 1.0, 0.0], sweep: true };
        let fill = Shape::Ellipse { c: p(50.0, 50.0), rx: 3.0, ry: 3.0, rot: 0.0, sweep: true };
        let m = Model {
            colors: vec![[0, 0, 0]],
            shapes: vec![vec![ell(1.0), ell(2.0), ell(3.0)]],
            strokes: vec![vec![line(0.0), line(1.0), line(2.0)]],
            groups: vec![vec![
                Group { strokes: vec![0, 1], patches: vec![1], fill: vec![fill.clone()] },
                Group { strokes: vec![2], patches: vec![2], fill: vec![] },
            ]],
        };
        let mut t = m.clone();
        let parts = unstroke_group(&mut t, 0, 0);
        assert_eq!(parts, vec![Part::Shape(0, 2)]);
        assert_eq!(t.strokes[0].len(), 1);
        assert_eq!(t.strokes[0][0].start, p(2.0, 0.0));
        assert!(matches!(t.shapes[0][1], MShape::Ellipse { v, .. } if v[0] == 3.0));
        assert!(matches!(t.shapes[0][2], MShape::Ellipse { v, .. } if v[0] == 50.0));
        assert_eq!((t.groups[0].len(), &t.groups[0][0].strokes, &t.groups[0][0].patches), (1, &vec![0], &vec![1]));
        // 図形 1 (成分 0 の残り) を消すと、成分 0 の残りは無くなり、成分 1 の残りは 2 → 1
        let r = apply(&m, 0, 1, Cand::Remove).unwrap();
        assert!(r.groups[0][0].patches.is_empty());
        assert_eq!(r.groups[0][1].patches, vec![1]);
    }

    /// 試行の後のモデルを違いで覚えて戻すと、同じモデル (fingerprint) になる。
    /// 要素の値 (0.0 と -0.0 も)、要素の数、レイヤの数が変わるとき
    #[test]
    fn stored_diff_restores_model() {
        let line = |x: f64| Stroke { start: p(x, 0.0), segs: vec![Seg::Line(p(x, 9.0))], width: 2.0, closed: false };
        let ell = |c: f64| MShape::Ellipse { v: [c, c, 1.0, 1.0, 0.0], sweep: true };
        let m = Model {
            colors: vec![[0, 0, 0], [9, 9, 9]],
            shapes: vec![vec![ell(1.0), ell(2.0)], vec![ell(0.0)]],
            strokes: vec![vec![line(0.0), line(1.0)], vec![]],
            groups: vec![vec![Group { strokes: vec![0], patches: vec![1], fill: vec![] }], vec![]],
        };
        let mut a = m.clone();
        a.shapes[1][0] = ell(-0.0);
        a.strokes[0][1].width = 2.5;
        let mut b = m.clone();
        b.shapes[0].remove(0);
        b.groups[0].clear();
        let mut c = m.clone();
        c.colors.push([1, 2, 3]);
        c.shapes.push(vec![]);
        c.strokes.push(vec![line(4.0)]);
        c.groups.push(vec![]);
        for t in [&m, &a, &b, &c] {
            let st = Stored::diff(&m, t);
            assert_eq!(st.restore(&m).fingerprint(), t.fingerprint());
        }
        assert!(matches!(Stored::diff(&m, &a), Stored::Diff { ref items, .. } if items.len() == 2));
        assert!(matches!(Stored::diff(&m, &c), Stored::Full(_)));
    }

    /// 閉じた線は、制御点を置き直しても始点と終点が 1 点のまま (開いた線はそのまま置く)
    #[test]
    fn closed_stroke_keeps_start_and_end_together() {
        let segs = vec![Seg::Line(p(20.0, 0.0)), Seg::Line(p(20.0, 20.0)), Seg::Line(p(0.0, 0.0))];
        let q = [p(1.0, 0.0), p(20.0, 0.0), p(20.0, 20.0), p(-1.0, 2.0)];
        let mut st = Stroke { start: p(0.0, 0.0), segs: segs.clone(), width: 4.0, closed: true };
        set_stroke_cps(&mut st, &q);
        assert_eq!(st.start, p(0.0, 1.0));
        assert!(matches!(st.segs.last(), Some(Seg::Line(e)) if *e == st.start), "{st:?}");
        let mut open = Stroke { start: p(0.0, 0.0), segs, width: 4.0, closed: false };
        set_stroke_cps(&mut open, &q);
        assert_eq!(stroke_cps(&open), q);
    }

    /// 楕円を輪郭に戻しても、形 (境界) と回る向きは変わらない
    #[test]
    fn ellipse_path_keeps_shape_and_orientation() {
        for sweep in [true, false] {
            let e = MShape::Ellipse { v: [16.0, 12.0, 8.0, 4.0, 0.4], sweep };
            let path = ellipse_path(&e).unwrap();
            let MShape::Path { segs, .. } = &path else { panic!() };
            assert_eq!(segs.len(), 8);
            let on_ellipse = |q: P| {
                let d = q - p(16.0, 12.0);
                let (c, s) = (0.4f64.cos(), 0.4f64.sin());
                let u = p(d.x * c + d.y * s, -d.x * s + d.y * c);
                ((u.x / 8.0).powi(2) + (u.y / 4.0).powi(2)).sqrt()
            };
            for (q, _, _) in boundary_samples(&path, None) {
                assert!((on_ellipse(q) - 1.0).abs() < 2e-3, "{q:?}");
            }
            assert!((shape_area(&path) - shape_area(&e)).abs() < 0.05 * shape_area(&e));
            // 向き: 法線が楕円の外と内のどちらを向くかが、楕円のときと同じ (塗りの勾配の符号と、穴かどうかが変わらない)
            let outward = |sh: &MShape| boundary_samples(sh, None).iter().all(|&(q, n, _)| on_ellipse(q + n) > 1.0);
            let inward = |sh: &MShape| boundary_samples(sh, None).iter().all(|&(q, n, _)| on_ellipse(q + n) < 1.0);
            assert!((outward(&path) && outward(&e)) || (inward(&path) && inward(&e)), "{sweep}");
        }
    }

    /// 図形 1 つの局所最適化 (簡約で使う) は、線の制御点も太さも変えない (太さをそろえるのは全体の仕上げだけ)
    #[test]
    fn point_grid_nearest_matches_brute_force() {
        // 擬似乱数 (線形合同法) で点を作る
        let mut st = 12345u64;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        for n in [1, 2, 7, 50, 400] {
            let pts: Vec<P> = (0..n).map(|_| p(rnd() * 40.0 - 5.0, rnd() * 15.0)).collect();
            let g = PointGrid::new(&pts, 2.0);
            for _ in 0..200 {
                let x = p(rnd() * 80.0 - 20.0, rnd() * 50.0 - 15.0);
                let want = pts.iter().map(|&q| (q - x).len()).fold(f64::INFINITY, f64::min);
                assert_eq!(g.nearest(x), want, "n {n} x {x:?}");
            }
        }
    }

    #[test]
    fn byte_delta_matches_full_svg() {
        let poly = |o: f64, k: usize| {
            let pts: Vec<P> = (0..k)
                .map(|i| {
                    let t = i as f64 / k as f64 * std::f64::consts::TAU;
                    p(o + 9.3 * t.cos() + 0.37 * i as f64, o * 0.7 + 7.1 * t.sin())
                })
                .collect();
            let mut segs: Vec<Seg> = pts[1..].iter().map(|&q| Seg::Line(q)).collect();
            segs[1] = Seg::Cubic(pts[1] + p(1.3, 0.2), pts[2] - p(0.4, 1.1), pts[2]);
            segs.push(Seg::Line(pts[0]));
            to_mshape(&Shape::Path { start: pts[0], segs })
        };
        let m = Model {
            colors: vec![[255, 255, 255], [17, 34, 51], [200, 10, 10]],
            shapes: vec![
                vec![poly(0.0, 6)],
                vec![
                    poly(10.0, 5),
                    MShape::Ellipse { v: [30.25, 20.5, 4.1, 3.0, 0.3], sweep: true },
                    poly(40.0, 7),
                    poly(41.0, 4),
                    poly(12.5, 8),
                ],
                vec![poly(25.0, 6)],
            ],
            strokes: vec![
                vec![],
                vec![],
                vec![Stroke { start: p(1.0, 1.0), segs: vec![Seg::Line(p(20.0, 5.0))], width: 2.0, closed: false }],
            ],
            groups: vec![vec![], vec![], vec![]],
        };
        let ctx = Ctx { w: 64, h: 64, target: &[], prec: 1, tol: 1.0 };
        let bd = ByteDelta::new(&ctx, &m);
        let base = ctx.svg(&m, ctx.prec).len() as f64;
        let mut n = 0;
        for li in 0..m.shapes.len() {
            for si in 0..m.shapes[li].len() {
                let ns = match &m.shapes[li][si] {
                    MShape::Path { segs, .. } => segs.len(),
                    MShape::Ellipse { .. } => 0,
                };
                let kinds = [Cand::Remove, Cand::Round, Cand::Unellipse]
                    .into_iter()
                    .chain((0..ns).map(Cand::Merge))
                    .chain((0..ns).flat_map(|j| (1..=3).map(move |k| Cand::Curve(j, k))));
                for kind in kinds {
                    let (Some(new), Some(t)) = (apply_shape(&m, li, si, kind), apply(&m, li, si, kind)) else { continue };
                    let want = ctx.svg(&t, ctx.prec).len() as f64 - base;
                    assert_eq!(bd.delta(&m, li, si, new.as_ref()), want, "layer {li} shape {si} {kind:?}");
                    n += 1;
                }
            }
        }
        assert!(n > 30, "{n}");
    }

    #[test]
    fn local_optimize_keeps_strokes() {
        let (w, h) = (32, 32);
        let target = vec![[1.0f32, 1.0, 1.0, 0.0]; w * h];
        let ctx = Ctx { w, h, target: &target, prec: 1, tol: 1.0 };
        let line = |x: f64, width: f64| Stroke { start: p(x, 2.0), segs: vec![Seg::Line(p(x, 30.0))], width, closed: false };
        let mut m = Model {
            colors: vec![[0, 0, 0]],
            shapes: vec![vec![MShape::Ellipse { v: [16.0, 16.0, 6.0, 4.0, 0.0], sweep: true }]],
            strokes: vec![vec![line(4.0, 4.0), line(12.0, 4.25), line(20.0, 4.4)]],
            groups: vec![vec![]],
        };
        let before = format!("{:?}", m.strokes);
        optimize(&ctx, &mut m, 3, 0.1, false, false, Some(&[Part::Shape(0, 0)]));
        assert_eq!(format!("{:?}", m.strokes), before);
        optimize(&ctx, &mut m, 1, 0.0, false, false, None);
        let w: Vec<f64> = m.strokes[0].iter().map(|s| s.width).collect();
        assert!(w[0] == w[1] && w[2] == 4.4, "{w:?}");
    }

    /// 入力によらず、TARGETS の順に (0.5, asinh(10), −2, asinh(−30)) を出すモデル
    fn constant_model() -> crate::mlp::Mlp {
        let n = FEATURE_NAMES.len();
        let k = crate::mlp::TARGETS.len();
        let rep = |v: &str, c: usize| vec![v; c].join(" ");
        let text = format!(
            "{}\nfeatures\t{}\ntarget\t{}\n---\n{n} {k}\n{}\n{}\n{}\n0.5 {:e} -2 {:e}\n",
            crate::mlp::FORMAT,
            FEATURE_NAMES.join(","),
            crate::mlp::TARGETS.join(","),
            rep("0", n),
            rep("1", n),
            rep("0", k * n),
            10f64.asinh(),
            (-30f64).asinh()
        );
        crate::mlp::Mlp::load(&text).unwrap()
    }

    /// 予測 ΔJ は ByteSource に応じて、見積もり・1 手先の予測・丸め後の予測を使い分ける
    #[test]
    fn predicted_gap_chooses_bytes_source() {
        let net = constant_model();
        let x = vec![0.0; FEATURE_NAMES.len()];
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        // 見積もり −5 bytes、λ = 0.1: 損益分岐点は ΔSSE = 0.5
        close(predicted_gap(&net, &x, -5.0, ByteSource::Est, 0.1), 0.5 - 0.5f64.asinh());
        // 予測 +10 bytes: 損益分岐点は ΔSSE = −1
        close(predicted_gap(&net, &x, -5.0, ByteSource::Pred, 0.1), 0.5 + 1f64.asinh());
        // 丸め後: ΔSSE は −2 (asinh 空間)、−30 bytes で損益分岐点は ΔSSE = 3
        close(predicted_gap(&net, &x, -5.0, ByteSource::Rnd, 0.1), -2.0 - 3f64.asinh());
    }

    /// 局所最適化するのは統合と曲線化だけ。反復 0 なら何もしない
    #[test]
    fn only_merge_and_curve_are_optimized() {
        assert!(Cand::Merge(0).optimized(30));
        assert!(Cand::Curve(0, 2).optimized(30));
        assert!(!Cand::Round.optimized(30));
        assert!(!Cand::Remove.optimized(30));
        assert!(!Cand::Merge(0).optimized(0));
        // 最適化しない候補は、指定によらず見積もりを使う
        let opts = |bytes| ReduceOpts {
            lambda: 0.1,
            local_iters: 30,
            max_dev: 4.0,
            lr: 0.1,
            oracle: Oracle::Render,
            bytes,
            goal: None,
            memo: None,
        };
        assert_eq!(Cand::Merge(0).source(&opts(ByteSource::Rnd)), ByteSource::Rnd);
        assert_eq!(Cand::Round.source(&opts(ByteSource::Rnd)), ByteSource::Est);
        assert_eq!(Cand::Remove.source(&opts(ByteSource::Pred)), ByteSource::Est);
    }

    /// 指標の変化は画素数と 1/1000 画素の単位で表し、足し戻すと元の指標になる
    #[test]
    fn goal_delta_roundtrip() {
        let a = crate::eval::Metrics { repro: 0.99, bad: 0.001, edge_dist: 0.05, edge_max: 1.0, psnr: 30.0, ..Default::default() };
        let b = crate::eval::Metrics { repro: 0.98, bad: 0.004, edge_dist: 0.08, edge_max: 1.5, ..Default::default() };
        let d = GoalDelta::between(&a, &b, 1000.0);
        let close = |x: f64, y: f64| assert!((x - y).abs() < 1e-9, "{x} vs {y}");
        close(d.nonrepro_px, 10.0);
        close(d.bad_px, 3.0);
        close(d.dist_mpx, 30.0);
        close(d.edge_max, 0.5);
        let c = d.apply(&a, 1000.0);
        close(c.repro, b.repro);
        close(c.bad, b.bad);
        close(c.edge_dist, b.edge_dist);
        close(c.edge_max, b.edge_max);
        // 目標に使わない指標は元のまま
        close(c.psnr, 30.0);
    }

    /// 目標のモデルの予測: 変化を今の指標に足して目標と比べる。最適化しない候補の Δbytes は見積もり
    #[test]
    fn predicted_goal_applies_delta() {
        let n = FEATURE_NAMES.len();
        let k = crate::mlp::GOAL_TARGETS.len();
        let rep = |v: &str, c: usize| vec![v; c].join(" ");
        // 入力によらず、再現できない画素 +100、ほかの指標は変わらず、Δbytes −20 を出すモデル
        let text = format!(
            "{}\nfeatures\t{}\ntarget\t{}\n---\n{n} {k}\n{}\n{}\n{}\n{:e} 0 0 0 {:e}\n",
            crate::mlp::FORMAT,
            FEATURE_NAMES.join(","),
            crate::mlp::GOAL_TARGETS.join(","),
            rep("0", n),
            rep("1", n),
            rep("0", k * n),
            100f64.asinh(),
            (-20f64).asinh()
        );
        let net = crate::mlp::Mlp::load(&text).unwrap();
        let x = vec![0.0; n];
        let goal = crate::eval::Goal::default();
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        let cur = crate::eval::Metrics { repro: 0.995, ..Default::default() };
        // 10000 画素で 100 画素減ると再現度 0.985: 目標 0.98 を満たす
        let (ex, db) = predicted_goal(&net, &x, 5.0, true, (&cur, &goal, 10000.0));
        close(ex, 0.0);
        close(db, -20.0);
        // 1000 画素なら再現度 0.895: 非再現 0.105 は上限 0.02 の (0.105 − 0.02) / 0.02 = 4.25 はみ出す
        let (ex, db) = predicted_goal(&net, &x, 5.0, false, (&cur, &goal, 1000.0));
        close(ex, 4.25);
        close(db, 5.0);
    }
}
