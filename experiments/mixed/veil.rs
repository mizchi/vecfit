//! 写真に重ねた、透ける単色の面を探す。
//!
//! 不透明度 α・色 C の面を重ねると、下の写真の色 B は αC + (1 − α)B になる。写真は面の縁の両側で続いているので、
//! 縁に沿って並べた内側の色は、外側の色の 1 次式 (傾き 1 − α、切片 αC) で表せる。
//! 1. 画像を横切る直線の縁を探す (straight)
//! 2. 縁の両側の色に 1 次式を当て、傾きが小さく相関の高いものを、透ける面の縁とする (cuts, fit)。
//!    細かい模様の上では相関が下がるので、縁に沿って色をならしたものも試し、低めの相関のものを弱い候補として残す。
//!    面の中では奥まで色の揺れが縮んでいるはずなので、縮んでいないもの (写真の上の細い線など) は外す (calm)
//! 3. その式に合う縁を、改めて全体から探す (sides_of)。1 本では弱い縁も、式が分かっていれば見つかる
//! 4. 式で作れる色 (αC 〜 αC + (1 − α)255) の画素を、縁からつながる所まで集める (gather)
//! 5. 集めた領域の輪郭が、式に合う直線の縁か、画像の外周でできているものだけを残す (enclose, is_veil)。
//!    面とみなせなければ、透けて見える写真の縁で切れていることがあるので、辺を 1 本外して集め直す。
//!    弱い候補と、辺を外したものは、広い面に限り、輪郭の条件も厳しくする
//! 6. それでも面とみなせなければ、同じ式に合う縁から上下左右を 1 本ずつ選んで四角形を作り、その 4 辺で確かめる (corner, quad)。
//!    面の上の文字や、面と似た色の写真で、色から集めた領域の形が崩れていても、縁がそろっていれば見つかる
//! 7. 広い面は、輪郭の一部しか直線の縁に乗っていなくても、輪郭に沿って並べた内外の色が同じ式に合えば残す (rim, traced)。
//!    残りの辺がどれも画像の外周で、縁が 1 本しか見えない面も、その縁の端から端までの色で確かめる (half)

use super::flat;

/// 縁とみなす、両側の色の差 (チャンネルの差の最大)。式に合うかを確かめるときは、少し大きめにする
const STEP: f64 = 10.0;
const STEP_SURE: f64 = 12.0;
/// 縁の傾きの範囲と刻み [度]
const TILT: i32 = 45;
const TILT_STEP: f64 = 0.5;
/// 1 枚から取り出す直線の数の上限
const LINES: usize = 40;
/// 縁の途切れの上限 [px]、縁の長さの下限 (画像の短い方に対する割合)、縁の画素が続いている割合の下限
const GAP: usize = 16;
const LENGTH: f64 = 0.25;
const LENGTH_SURE: f64 = 0.12;
const DENSITY: f64 = 0.6;
/// 透ける面の縁とみなす条件: 相関の下限 (線の全体・一部分)、傾き (1 − α) の範囲、外側の色の揺れの下限、残差の上限、C の範囲
const CORR: f64 = 0.7;
const CORR_PART: f64 = 0.85;
/// 細かい模様の上では、縁の両側の色のずれで相関が下がる。ここまでは候補に残し、囲んだ輪郭を厳しく確かめる (CLEAR)
const CORR_WEAK: f64 = 0.4;
const CORR_PART_WEAK: f64 = 0.7;
/// 弱い候補の、残差の上限 (外側の色の揺れに対する割合)。透ける面では 0.25 まで
const FLAT: f64 = 0.3;
/// 縁に沿って色をならす幅の半分 [px]
const SMOOTH: usize = 4;
const SLOPE: std::ops::RangeInclusive<f64> = 0.02..=0.32;
const VARIED: f64 = 8.0;
const RESIDUAL: f64 = 12.0;
const COLOR: std::ops::RangeInclusive<f64> = -12.0..=285.0;
/// 線の外側を確かめる距離 [px]
const FAR: [usize; 4] = [4, 12, 24, 36];
/// 領域の中の穴と切れ目を埋める距離 [px]
const CLOSE: f64 = 6.0;
/// 領域の輪郭のうち、縁に乗っている割合の下限と、領域の広さの下限 (画像に対する割合)
const ON_CUT: f64 = 0.9;
const AREA: f64 = 0.03;
/// 輪郭のうち、式が成り立っている割合の下限。縁が画像を長く横切るほど、偶然では起きにくいので緩める。
/// 透ける面では中央値 0.70、写真の中の紛らわしい所では 0.26 だった
const HELD: f64 = 0.75;
const ACROSS: f64 = 0.4;
/// 傾いた縁から囲んだときは緩めない代わりの、割合の下限
const HELD_SLANTED: f64 = 0.65;
/// 広い面 (画像に対する割合が BROAD 以上) では、輪郭のほとんどで式が成り立っていれば (CLEAR)、最初の縁の相関と長さを問わず、
/// 角の丸みの分だけ、縁に乗っていない所も許す (ON_ROUND)。写真の中の広い所では 0.71 までだった
const BROAD: f64 = 0.12;
const CLEAR: f64 = 0.72;
const ON_ROUND: f64 = 0.85;
/// 広い面で、最初の縁が画像を横切りきっていれば (長さの割合が FULL 以上)、輪郭のうち見える所 (両側の色が近すぎない所) だけで
/// HELD を確かめる。式の成り立つ所が輪郭の HELD_SEEN に満たないものは、確かめようがないので使わない
const FULL: f64 = 0.9;
const HELD_SEEN: f64 = 0.2;
/// 辺を 1 本外して囲み直してよい、最初の縁の相関 (CLEAR を満たさないとき) と、外す前の輪郭が縁に乗っている割合の下限
const CORR_SURE: f64 = 0.9;
const ON_AGAIN: f64 = 0.5;
/// 四角形の辺のうち、式の成り立つ縁のある割合の下限、式に合わない割合の上限、中の色を式で作れる割合の下限、残差の上限。
/// 残差が大きいと「式に合う」の幅も広がり、写真の中の四角い物 (扉や看板) も通ってしまう
const SIDES_HIT: f64 = 0.4;
const SIDES_MISS: f64 = 0.2;
const SIDES_FILL: f64 = 0.7;
const SIDES_RESIDUAL: f64 = 5.0;
/// 残りの辺が画像の外周のとき (端から端まで渡る帯など) の、式の成り立つ縁のある割合の下限と、合わない割合・残差の上限。
/// 向かい合う 2 辺がそろった広い面 (BROAD 以上) で、辺の色をまとめて当て直しても式に合うものに限る代わりに、少し緩める
const OPEN_HIT: f64 = 0.5;
const OPEN_MISS: f64 = 0.3;
const OPEN_RESIDUAL: f64 = 8.0;
/// 広い面は、輪郭が直線の縁に乗っていなくても、輪郭に沿った内外の色が式に合うかで確かめる:
/// 式の成り立つ割合の下限、当て直した相関の下限、残差の上限、使う画素の数の下限
const RIM_HIT: f64 = 0.6;
const RIM_CORR: f64 = 0.6;
const RIM_RESIDUAL: f64 = 5.0;
const RIM: usize = 25;
/// 輪郭のすぐ外の色のうち、面の色で作れるものの割合の上限。外も作れる色ばかりなら、縁とはいえない。
/// 調整用の画像の正しい面では 0.56 まで、取り違えでは 0.91 だった
const RIM_MADE: f64 = 0.7;
/// 輪郭に沿った色から、まわり FINE px の平均を引いた残り (細かい揺れ) の、内と外の相関の下限。
/// 白い本や壁のような明るい物の縁でも、なだらかな明るさの変化は内と外で同じになるが、細かい模様は続かない。
/// 調整用の画像では、正しい面 93 個のうち 87 個が 0.33 以上で、取り違え 13 個のうち 10 個がそれより低かった
const FINE: f64 = 24.0;
const FINE_CORR: f64 = 0.33;
/// 輪郭から INNER px 奥の色が、外側よりも内側の色に近い画素の割合の下限。枠線の縁を輪郭にしたときは、奥も外も
/// 線の下の写真なので低い。調整用の画像では、正しい面は 0.72 以上で、枠線では 0.14 だった
const INNER: f64 = 10.0;
const INNER_NEAR: f64 = 0.5;
/// 輪郭を 1 px 横切る間に進む色の変化の最大 (内外の色の差に対する割合) の、中央値の下限。
/// 描いた縁は 1〜2 px で切り替わるが、写真に写った物の縁は、ぼけて広がっていることが多い。
/// 調整用の画像では、正しい面 152 個のうち 150 個がこれ以上で、取り違え 18 個のうち 6 個がこれより低かった
const SHARP: f64 = 0.45;
/// 辺を外して囲み直した領域は、画像の LOOSE_AREA より狭ければ、相関の下限をこちらにする
const LOOSE_AREA: f64 = 0.25;
const LOOSE_CORR: f64 = 0.9;
/// 弱い候補からできた、広くない (BROAD 未満) 四角形の、式の成り立つ縁のある割合の下限
const SIDES_HIT_WEAK: f64 = 0.8;
/// 縁から奥へ入った所 [px] で、縁に沿った色のばらつきが、外側の CALM 倍まで縮んでいること (もともと小さければよい)。
/// 写真の上の細い線の縁では、線と写真の混ざった色がたまたま式に合うが、奥には写真がそのまま続くので縮まない
const DEEP: [usize; 3] = [6, 10, 16];
const CALM: f64 = 0.7;
/// 四角形のうち、先に見つけた面と重なる割合が、これより大きければ、残りの所だけで式を確かめる。
/// 重なる所の縁は式に合うに決まっているので、数えると、面の隣の写真まで面に含めてしまう
const TAKEN: f64 = 0.1;
/// 同じ面を 2 度見つけたとみなす、互いに重なる割合の下限。調整用の画像では、重なる面の組はどれも 0.87 以上だった
const SAME: f64 = 0.8;
/// 下の写真が見えているかを確かめる、縁からの距離の範囲 [px] と、外側で縁のにじみとして除く距離 [px]
const BAND: [f64; 2] = [6.0, 16.0];
const OUTSIDE: f64 = 3.0;
/// 見えているとみなす、面の中の色の揺れの、外側の写真を面を通して見たときの揺れに対する割合の下限
const SHOWS: f64 = 0.2;
/// 中の色と一緒に変わるかを確かめる、外側の画素の、縁からの距離 [px]。縁取りや影が面のすぐ外にあると、近くでは写真の色が取れない
const BEYOND: [f64; 2] = [3.0, 6.0];
/// 一緒に変わっているとみなす、変わる度合い (面の透け具合に対する割合) と、相関の下限。
/// 調整用の画像では、不透明な面を取り違えたもの 229 面のうち、SHOWS だけでは 24 面、これも合わせると 7 面が残り、
/// 本当に透ける面は 350 面のうち 342 面が 335 面になった
const FOLLOW: f64 = 0.2;
const FOLLOW_CORR: f64 = 0.3;
/// 辺の端で確かめない長さ [px] (角の丸みやにじみ) と、辺の長さの下限 [px]
const CORNER: usize = 3;
const SIDE: f64 = 12.0;
/// 向かい合う辺の傾きの差の上限 [度]。写真の縁を辺と取り違えると、平行から外れる
const PARALLEL: f64 = 5.0;
/// 水平・垂直に近いとみなす、縁の傾きの上限 [度]。これより傾いた縁は、写真の中の縁であることが多いので、
/// 弱い候補では色から集めた輪郭だけで面とみなさず、辺としても、傾いていない辺だけでは囲めないときに限って使う
const LEVEL: f64 = 14.0;

/// 色の近い塊: 色の刻みと、塊の色とみなす差 (チャンネルごと)、調べる色の数の上限、塊の広さの下限 (画像に対する割合)
const BIN: usize = 8;
const ALIKE: [u8; 2] = [16, 28];
const BLOBS: usize = 16;
const BLOB: f64 = 0.012;
/// 塊の輪郭のうち、内外の色の差が見えない割合の上限。描いた面の輪郭は、ほとんどの所で見える
const BLOB_BLANK: f64 = 0.02;
/// 塊の輪郭では、細かい揺れをまわり FINE_NEAR px の平均からのずれで測り、輪郭を 4 つに分けたどこでも、相関が FINE_PART 以上であること。
/// 写真に写った物でも、外側が 2 つの色に分かれていると、その境目の 1〜2 か所だけで全体の相関は高くなる。
/// 画素が FINE_LEAST 個より少ない所は、確かめない
const FINE_NEAR: f64 = 16.0;
const FINE_PART: f64 = 0.1;
const FINE_LEAST: usize = 8;

/// 写真に写った物ではなく、重ねた面らしいかの点数 (`Veil::likely`) の重みと、面とみなす下限。
/// 重みは、レイヤを重ね直した画像と写真で見つけた面から、ロジスティック回帰で決めた
const LIKELY: [f64; 5] = [2.1, 3.5, 1.2, -1.5, 0.7];
pub const LIKELY_LEAST: f64 = 6.75;
/// 外の色の種類を数えるときの色の刻みと、外の色が面の色とはっきり違うとみなす差
const KIND: usize = 24;
const DISTINCT: f64 = 40.0;

/// 面をはがすときの、不透明度の上限
const PEEL_MAX: f64 = 0.95;

type Rgb = [f64; 3];
/// 直線と、その端から数えた (画像の中にある所, 式の成り立つ所, 合わない所) の数の累計
type Edge = (Line, Vec<[u32; 3]>);

/// 横向きに近い直線 v = at + tilt (u − width / 2)。縦向きの線は x と y を入れ替えて表す
#[derive(Clone, Copy)]
struct Line {
    upright: bool,
    at: usize,
    tilt: f64,
    /// u 方向の画像の幅
    width: usize,
    /// 面が線の下 (右) 側か
    below: bool,
}

impl Line {
    fn v(&self, u: usize) -> usize {
        (self.at as i64 + shift(self.tilt, u, self.width)) as usize
    }
    /// 線からの符号付きの距離 (v 方向)
    fn off(&self, i: usize, w: usize) -> f64 {
        let (u, v) = if self.upright { (i / w, i % w) } else { (i % w, i / w) };
        v as f64 - self.at as f64 - self.tilt * (u as f64 - self.width as f64 / 2.0)
    }
    /// 水平・垂直に近いか
    fn level(&self) -> bool {
        self.tilt.atan().abs() <= LEVEL.to_radians()
    }
    /// 線の、面のある側か
    fn holds(&self, i: usize, w: usize) -> bool {
        (self.off(i, w) >= 0.0) == self.below
    }
    /// 縁のすぐ内側の画素
    fn seed(&self, u: usize, w: usize) -> usize {
        let v = if self.below { self.v(u) + 3 } else { self.v(u) - 4 };
        if self.upright { u * w + v } else { v * w + u }
    }
}

fn shift(tilt: f64, u: usize, width: usize) -> i64 {
    (tilt * (u as f64 - width as f64 / 2.0)).round() as i64
}

/// 内側の色 = base + slope × 外側の色
#[derive(Clone, Copy)]
struct Mix {
    slope: f64,
    base: Rgb,
    corr: f64,
    /// 外側の色の平均
    outer: Rgb,
    /// 残差と、外側の色の揺れ (RMS)
    residual: f64,
    varied: f64,
    /// 相関が低いか、色をならして初めて合ったもの
    weak: bool,
}

impl Mix {
    fn is_veil(&self, corr: f64) -> bool {
        let fair = |c: &f64| COLOR.contains(&(c / (1.0 - self.slope)));
        self.corr >= corr && SLOPE.contains(&self.slope) && self.varied >= VARIED && self.residual <= RESIDUAL && self.base.iter().all(fair)
    }
    fn miss(&self, inner: &Rgb, outer: &Rgb) -> f64 {
        (0..3).map(|k| (inner[k] - self.base[k] - self.slope * outer[k]).abs()).fold(0.0, f64::max)
    }
}

impl Mix {
    /// 下の写真が何色であれ、この式で作れる色か
    fn makes(&self, c: [u8; 3]) -> bool {
        let tol = 6.0 + self.residual;
        (0..3).all(|k| (self.base[k] - tol..=self.base[k] + 255.0 * self.slope + tol).contains(&(c[k] as f64)))
    }
}

/// 透ける面
pub struct Veil {
    /// 面の画素 (上に載った文字や図は含まない)
    pub body: Vec<usize>,
    /// 面の範囲 (上に載った文字や図も含む)
    pub face: Vec<bool>,
    pub paint: Tint,
}

impl Veil {
    fn new(px: &[[u8; 3]], mix: &Mix, face: Vec<bool>) -> Veil {
        let body = (0..px.len()).filter(|&i| face[i] && mix.makes(px[i])).collect();
        Veil { body, face, paint: Tint::new(mix) }
    }

    /// 下の写真が見えているか。不透明な面でも、縁のにじみ (JPEG や縮小による) だけで式に合うことがある
    pub fn shows(&self, px: &[[u8; 3]], w: usize, h: usize) -> bool {
        // 一番近い、面の外の画素までの距離。画像全体が面なら、比べる外の写真が無い
        let Some(depth) = crate::eval::distance_to(&self.face.iter().map(|f| !f).collect::<Vec<_>>(), w, h) else { return false };
        self.varies(px, &depth, w, h) && self.follows(px, &depth, w, h)
    }

    /// 写真に写った物ではなく、重ねた面らしいか。写真の物でも、外の色が 2〜3 色しか無ければ、その境目だけで内と外の色が一緒に変わって見える。
    /// 縁の外の写真が多彩で細かく、それでも内の色が式に合うほど、重ねた面らしい
    #[cfg(test)]
    pub fn likely(&self, px: &[[u8; 3]], w: usize, h: usize) -> bool {
        self.score(px, w, h) >= LIKELY_LEAST
    }

    /// likely の点数。輪郭が短くて決められなければ、一番低い点数にする
    fn score(&self, px: &[[u8; 3]], w: usize, h: usize) -> f64 {
        let rim = pairs(px, w, h, &self.face, every_other(edge(&self.face, w, h), w)).0;
        if rim.len() < RIM {
            return f64::NEG_INFINITY;
        }
        let n = rim.len() as f64;
        // 外の色が実質何種類あるか
        let mut kinds = std::collections::BTreeMap::new();
        rim.iter().for_each(|(_, (_, o))| *kinds.entry(o.map(|v| v as usize / KIND)).or_insert(0.0) += 1.0 / n);
        let kinds = (-kinds.values().map(|p: &f64| p * p.ln()).sum::<f64>()).exp();
        // 外の色が面の色とはっきり違う所だけでも、内と外の色が一緒に変わるか。暗い写真に重ねた黒い面のように、そういう所が足りなければ、輪郭全体で見る
        let color = self.paint.color.map(f64::from);
        let all: Vec<(Rgb, Rgb)> = rim.iter().map(|p| p.1).collect();
        let far: Vec<(Rgb, Rgb)> = all.iter().filter(|(_, o)| step(&color, o) >= DISTINCT).copied().collect();
        let whole = fit_by(&all, false);
        let corr = if far.len() < RIM { whole.corr } else { fit_by(&far, false).corr };
        // 外の細かい模様の強さ
        let detail = ripples(&rim, FINE).iter().flat_map(|(_, o)| o).map(|v| v * v / (3.0 * n)).sum::<f64>().sqrt();
        // 内の色の、式で作った色からのずれ。面の式は 1 本の縁から決めたもので、外れていることもあるので、輪郭全体で当て直した式とも比べる
        let made = |o: &Rgb| std::array::from_fn(|k| self.paint.opacity * color[k] + (1.0 - self.paint.opacity) * o[k]);
        let middle = |miss: &dyn Fn(&Rgb, &Rgb) -> f64| {
            let mut miss: Vec<f64> = all.iter().map(|(i, o)| miss(i, o)).collect();
            miss.sort_unstable_by(f64::total_cmp);
            miss[miss.len() / 2]
        };
        let miss = middle(&|i, o| step(i, &made(o))).min(middle(&|i, o| whole.miss(i, o)));
        let area = self.face.iter().filter(|f| **f).count() as f64 / self.face.len() as f64;
        let log = |v: f64| v.max(0.01).ln();
        let signs = [log(kinds), corr, log(detail), log(miss), log(area)];
        LIKELY.iter().zip(signs).map(|(a, b)| a * b).sum()
    }

    /// 面をはがして、下の写真に戻した画像。ほとんど不透明な面では、画素の値の丸めが大きく広がるので、不透明度を PEEL_MAX までとみなす
    pub fn peeled(&self, px: &[[u8; 3]]) -> Vec<[u8; 3]> {
        let a = self.paint.opacity.min(PEEL_MAX);
        let under = |v: u8, c: u8| ((v as f64 - a * c as f64) / (1.0 - a)).round() as u8;
        let peel = |(p, on): (&[u8; 3], &bool)| if *on { std::array::from_fn(|k| under(p[k], self.paint.color[k])) } else { *p };
        px.iter().zip(&self.face).map(peel).collect()
    }

    /// 縁から少し入った所の色の揺れが、外側の写真を面を通して見たときの揺れに近いか。にじみは奥まで届かないので、そこでは揺れが無くなる
    fn varies(&self, px: &[[u8; 3]], depth: &[f64], w: usize, h: usize) -> bool {
        let Some(away) = crate::eval::distance_to(&self.face, w, h) else { return true };
        let near = |d: f64, from: f64| d > from && d <= BAND[1];
        let inner: Vec<[u8; 3]> = self.body.iter().filter(|&&i| near(depth[i], BAND[0])).map(|&i| px[i]).collect();
        let outer = (0..w * h).filter(|&i| near(away[i], OUTSIDE)).map(|i| self.paint.over(px[i])).collect();
        match (wobble(inner), wobble(outer)) {
            (Some(inner), Some(outer)) => inner >= SHOWS * outer.max(0.3),
            _ => true,
        }
    }

    /// そこの色が、縁の外の写真の色と一緒に変わるか。JPEG の荒れや、写真の中の別の物の模様は、外の色とは関係なく変わる。
    /// 上下左右で外の様子が違い、透ける面の一部だけを囲んでいることもあるので、どれか 1 つの辺で確かめられればよい
    fn follows(&self, px: &[[u8; 3]], depth: &[f64], w: usize, h: usize) -> bool {
        self.across(px, depth, w, h).iter().filter(|p| p.len() >= 50).any(|p| {
            let mix = fit_by(p, false);
            mix.varied >= VARIED && mix.corr >= FOLLOW_CORR && mix.slope >= FOLLOW * (1.0 - self.paint.opacity)
        })
    }

    /// 画素 i から、一番近い面の外の画素 (距離 d) への向き。距離が分かっているので、ちょうどその距離にある画素だけを見る
    pub fn nearest(&self, i: usize, d: f64, w: usize, h: usize) -> Option<(f64, f64)> {
        let (x, y, dd) = ((i % w) as i64, (i / w) as i64, (d * d).round() as i64);
        let r = d as i64;
        let out = |&(dx, dy): &(i64, i64)| {
            let (x, y) = (x + dx, y + dy);
            (0..w as i64).contains(&x) && (0..h as i64).contains(&y) && !self.face[y as usize * w + x as usize]
        };
        let at = (-r..=r).filter_map(|dx| Some((dx, (dd - dx * dx).isqrt())).filter(|(dx, dy)| dx * dx + dy * dy == dd));
        at.flat_map(|(dx, dy)| [(dx, dy), (dx, -dy)]).find(out).map(|(dx, dy)| (dx as f64, dy as f64))
    }

    /// 縁から少し入った面の画素と、そこから一番近い縁の外の写真の、色の組 (内, 外)。外側の距離と、縁が画素の上・下・左・右のどれにあるかで分ける
    fn across(&self, px: &[[u8; 3]], depth: &[f64], w: usize, h: usize) -> [Vec<(Rgb, Rgb)>; 4 * BEYOND.len()] {
        let mut body = vec![false; w * h];
        self.body.iter().for_each(|&i| body[i] = true);
        // 荒れをならした色: まわり 3 x 3 のうち、同じ側の画素の平均
        let mean = |i: usize, side: &dyn Fn(usize) -> bool| {
            let (x, y) = (i % w, i / w);
            let rows = y.saturating_sub(1)..(y + 2).min(h);
            let all = rows.flat_map(|y| (x.saturating_sub(1)..(x + 2).min(w)).map(move |x| y * w + x)).filter(|&j| side(j));
            let (sum, n) = all.fold(([0.0; 3], 0.0), |(s, n): (Rgb, f64), j| (std::array::from_fn(|k| s[k] + px[j][k] as f64), n + 1.0));
            sum.map(|s| s / n)
        };
        let mut out: [Vec<(Rgb, Rgb)>; 4 * BEYOND.len()] = Default::default();
        for &i in &self.body {
            let d = depth[i];
            if !(BAND[0]..=BAND[1]).contains(&d) {
                continue;
            }
            let Some((dx, dy)) = self.nearest(i, d, w, h) else { continue };
            let (ex, ey) = ((i % w) as f64 + dx, (i / w) as f64 + dy);
            let side = if dy.abs() >= dx.abs() { (dy > 0.0) as usize } else { 2 + (dx > 0.0) as usize };
            for (k, beyond) in BEYOND.iter().enumerate() {
                let (ox, oy) = ((ex + beyond * dx / d).round(), (ey + beyond * dy / d).round());
                if ox < 0.0 || oy < 0.0 || ox >= w as f64 || oy >= h as f64 {
                    continue;
                }
                let o = oy as usize * w + ox as usize;
                if !self.face[o] {
                    out[4 * k + side].push((mean(i, &|j| body[j]), mean(o, &|j| !self.face[j])));
                }
            }
        }
        out
    }
}

/// 色の揺れ: 真ん中の色からの差の RMS。上に載った文字の縁などを除くため、差の小さい方から 8 割で測る。画素が少なければ None
fn wobble(px: Vec<[u8; 3]>) -> Option<f64> {
    if px.len() < 50 {
        return None;
    }
    let all: Vec<usize> = (0..px.len()).collect();
    let mid = super::text::median_color(&px, &all);
    let mut d: Vec<i32> = px.iter().map(|p| (0..3).map(|k| (p[k] as i32 - mid[k] as i32).pow(2)).sum()).collect();
    d.sort_unstable();
    d.truncate(d.len() * 4 / 5);
    Some((d.iter().map(|&d| d as f64).sum::<f64>() / d.len() as f64).sqrt())
}

/// 透ける面の塗り: 色と不透明度
#[derive(Clone, Copy)]
pub struct Tint {
    pub color: [u8; 3],
    pub opacity: f64,
}

impl Tint {
    fn new(mix: &Mix) -> Tint {
        // 縁の内と外では、下の写真の色が少しずれているので、当てた傾きは小さめに出る。写真の揺れの大きさは内と外で同じとみて直す
        let slope = mix.slope / mix.corr;
        let color = std::array::from_fn(|k| {
            let base = mix.base[k] + (mix.slope - slope) * mix.outer[k];
            (base / (1.0 - slope)).round().clamp(0.0, 255.0) as u8
        });
        Tint { color, opacity: ((1.0 - slope) * 1000.0).round() / 1000.0 }
    }
    /// 重ねて c になる、下の色。無ければ一番近いもの
    pub fn below(&self, c: [u8; 3]) -> [u8; 3] {
        std::array::from_fn(|k| {
            ((c[k] as f64 - self.opacity * self.color[k] as f64) / (1.0 - self.opacity)).round().clamp(0.0, 255.0) as u8
        })
    }
    /// 色 c の上に重ねた色
    pub fn over(&self, c: [u8; 3]) -> [u8; 3] {
        std::array::from_fn(|k| (self.opacity * self.color[k] as f64 + (1.0 - self.opacity) * c[k] as f64).round() as u8)
    }
}

struct Cut {
    line: Line,
    /// 縁のある範囲 (u 座標、両端を含む)
    span: [usize; 2],
    mix: Mix,
}

fn step(a: &Rgb, b: &Rgb) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).abs()).fold(0.0, f64::max)
}

/// 画像を縦横に見るための入れ物。u は線に沿う向き、v は線を横切る向き
struct View {
    px: Vec<[u8; 3]>,
    w: usize,
    h: usize,
    upright: bool,
    /// v 方向に、そこから 3px の平均
    mean: Vec<Rgb>,
}

impl View {
    fn new(px: Vec<[u8; 3]>, w: usize, h: usize, upright: bool) -> View {
        let near = |i: usize| (0..3).fold([0.0; 3], |a, d| std::array::from_fn(|k| a[k] + px[i + d * w][k] as f64 / 3.0));
        let mean = (0..w * (h - 2)).map(near).collect();
        View { px, w, h, upright, mean }
    }
    /// 線 v のすぐ (上, 下) の色。にじみの 1px (v − 1) は避け、JPEG の荒れをならすために 3px を平均する
    fn beside(&self, u: usize, v: usize) -> (Rgb, Rgb) {
        (self.mean[(v - 5) * self.w + u], self.mean[(v + 2) * self.w + u])
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Mark {
    /// 縁らしい
    Hit,
    /// 縁かどうか分からない
    Blank,
    /// 縁ではない
    Miss,
}

/// 横向きに近い直線の縁を探す: 傾きと高さごとに縁らしい画素を数え、多いものから取り出す。
/// 取り出した線の縁の画素は消すので、同じ縁を少し違う傾きで何度も拾うことはない。
/// 返り値は、線の (高さ, 傾き) と、縁が続いている範囲
fn straight(mut mark: Vec<Mark>, w: usize, h: usize, length: f64) -> Vec<(usize, f64, [usize; 2])> {
    let n = (2.0 * TILT as f64 / TILT_STEP) as usize + 1;
    let shifts: Vec<Vec<i64>> = (0..n).map(tilt).map(|t| (0..w).map(|x| shift(t, x, w)).collect()).collect();
    let mut score = vec![0i32; n * h];
    // 傾きごとに、画素を列の順に数える。続けて触る範囲が狭いので、画素ごとに全部の傾きを数えるより速い
    let add = |score: &mut [i32], hits: &[[u32; 2]], d: i32| {
        let columns: Vec<&[[u32; 2]]> = hits.chunk_by(|a, b| a[0] == b[0]).collect();
        for (score, shifts) in score.chunks_exact_mut(h).zip(&shifts) {
            for column in &columns {
                let shift = shifts[column[0][0] as usize];
                for [_, y] in *column {
                    if let Some(s) = score.get_mut((*y as i64 - shift) as usize) {
                        *s += d;
                    }
                }
            }
        }
    };
    let mut hits: Vec<[u32; 2]> = (0..w)
        .flat_map(|x| (0..h).map(move |y| [x, y]))
        .filter(|[x, y]| mark[y * w + x] == Mark::Hit)
        .map(|p| p.map(|v| v as u32))
        .collect();
    add(&mut score, &hits, 1);
    let least = length * w.min(h) as f64;
    let mut out = Vec::new();
    for _ in 0..LINES {
        let s = score.iter().fold(0, |a, &s| if s > a { s } else { a });
        let best = score.iter().position(|v| *v == s).unwrap_or(0);
        if (s as f64) < DENSITY * least {
            break;
        }
        let (k, y) = (best / h, best % h);
        let v = |x: usize| y as i64 + shifts[k][x];
        // 縁でない画素が GAP を超えて続く所で区切る: [最初の縁, 最後の縁, 縁の画素の数, 縁でない画素の数]
        let mut runs: Vec<[usize; 4]> = Vec::new();
        let mut miss = GAP + 1;
        for x in 0..w {
            let m = if v(x) >= 6 && v(x) < h as i64 - 6 { mark[v(x) as usize * w + x] } else { Mark::Miss };
            match (m, runs.last_mut()) {
                (Mark::Hit, Some(r)) if miss <= GAP => {
                    (r[1], r[2], r[3]) = (x, r[2] + 1, r[3] + miss);
                    miss = 0;
                }
                (Mark::Hit, _) => {
                    runs.push([x, x, 1, 0]);
                    miss = 0;
                }
                (Mark::Miss, _) => miss += 1,
                (Mark::Blank, _) => {}
            }
        }
        for r in runs {
            if r[2] as f64 >= DENSITY * least.max((r[2] + r[3]) as f64) && (r[1] - r[0]) as f64 >= least {
                out.push((y, tilt(k), [r[0], r[1]]));
            }
        }
        hits.clear();
        for x in 0..w {
            for q in (v(x) - 3).max(0)..(v(x) + 4).min(h as i64) {
                let i = q as usize * w + x;
                if mark[i] == Mark::Hit {
                    mark[i] = Mark::Blank;
                    hits.push([x as u32, q as u32]);
                }
            }
        }
        add(&mut score, &hits, -1);
        // 縁でない画素に数え直されないように消したので、同じ線は二度と選ばれない
        score[best] = 0;
    }
    out
}

fn tilt(k: usize) -> f64 {
    (k as f64 * TILT_STEP - TILT as f64).to_radians().tan()
}

/// 透ける面の縁を探す
fn cuts(im: &View) -> Vec<Cut> {
    let (w, h) = (im.w, im.h);
    let at = |x: usize, y: usize, c: usize| im.px[y * w + x][c] as f64;
    // にじみの 1px を挟んだ、上下の色の差
    let mut mark = vec![Mark::Miss; w * h];
    for y in 4..h - 4 {
        for x in 0..w {
            let d = |c: usize| (at(x, y, c) + at(x, y + 1, c) - at(x, y - 2, c) - at(x, y - 3, c)).abs() / 2.0;
            if (0..3).any(|c| d(c) >= STEP) {
                mark[y * w + x] = Mark::Hit;
            }
        }
    }
    let part = (LENGTH * w.min(h) as f64) as usize;
    let mut out = Vec::new();
    for (at, tilt, span) in straight(mark, w, h, LENGTH) {
        for below in [true, false] {
            let line = Line { upright: im.upright, at, tilt, width: w, below };
            let pairs: Vec<(Rgb, Rgb)> = (span[0]..=span[1])
                .map(|u| {
                    let (up, down) = im.beside(u, line.v(u));
                    if below { (down, up) } else { (up, down) }
                })
                .collect();
            let whole = fit(&pairs, CORR, CORR_WEAK);
            if let Some(mix) = whole.filter(|m| !m.weak) {
                out.push(Cut { line, span, mix });
                continue;
            }
            // 写真の模様が線の続きに見えて、縁より長くつながることがある。一部分ずつ試し、式に合う範囲まで延ばす
            let parts = (0..=pairs.len().saturating_sub(part)).step_by((part / 2).max(1));
            let best = parts
                .filter_map(|s| Some((s, fit(&pairs[s..(s + part).min(pairs.len())], CORR_PART, CORR_PART_WEAK)?)))
                .max_by(|a, b| b.1.weak.cmp(&a.1.weak).then(a.1.corr.total_cmp(&b.1.corr)));
            out.extend(whole.map(|mix| Cut { line, span, mix }));
            let Some((s, mix)) = best.filter(|b| whole.is_none() || !b.1.weak) else { continue };
            let limit = (2.0 * mix.residual).max(8.0);
            let ok = |i: usize| mix.miss(&pairs[i].0, &pairs[i].1) <= limit;
            let (mut a, mut b) = (s, (s + part).min(pairs.len()) - 1);
            while a >= GAP && 2 * (a - GAP..a).filter(|&i| ok(i)).count() >= GAP {
                a -= GAP;
            }
            while b + GAP < pairs.len() && 2 * (b + 1..=b + GAP).filter(|&i| ok(i)).count() >= GAP {
                b += GAP;
            }
            // 弱い候補から延ばしたものは、延ばした後で相関が上がっても弱いまま
            let mix = fit(&pairs[a..=b], CORR_PART, CORR_PART_WEAK).map_or(mix, |m| Mix { weak: mix.weak || m.weak, ..m });
            out.push(Cut { line, span: [span[0] + a, span[0] + b], mix });
        }
    }
    out
}

/// 縁の (内側, 外側) の色に、3 チャンネル共通の傾きの 1 次式を当てる。
/// JPEG では色差がにじむので、合わなければ、傾きを明るさだけで決める。
/// それでも合わなければ、縁に沿って色をならして細かい模様を消すか、相関の下限を緩めて、弱い候補とする
fn fit(pairs: &[(Rgb, Rgb)], corr: f64, weak: f64) -> Option<Mix> {
    let plain = [false, true].map(|luma| fit_by(pairs, luma));
    if let Some(m) = plain.iter().find(|m| m.is_veil(corr)) {
        return Some(*m);
    }
    let near = smooth(pairs);
    let all = plain.into_iter().chain([false, true].map(|luma| fit_by(&near, luma)));
    let fair = all.filter(|m| m.is_veil(weak) && m.residual <= FLAT * m.varied);
    fair.max_by(|a, b| a.corr.total_cmp(&b.corr)).map(|m| Mix { weak: true, ..m })
}

fn smooth(pairs: &[(Rgb, Rgb)]) -> Vec<(Rgb, Rgb)> {
    let mean =
        |q: &[(Rgb, Rgb)], f: fn(&(Rgb, Rgb)) -> &Rgb| std::array::from_fn(|k| q.iter().map(|p| f(p)[k]).sum::<f64>() / q.len() as f64);
    let around = |i: usize| &pairs[i.saturating_sub(SMOOTH)..(i + SMOOTH + 1).min(pairs.len())];
    (0..pairs.len()).map(|i| (mean(around(i), |p| &p.0), mean(around(i), |p| &p.1))).collect()
}

/// 1 次式を当てる。上に載った文字などの外れた所は、2 度外して当て直す
fn fit_by(pairs: &[(Rgb, Rgb)], luma: bool) -> Mix {
    let y = |c: &Rgb| [0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]; 3];
    let mut keep = vec![true; pairs.len()];
    let mut mix = Mix { weak: false, slope: 0.0, base: [0.0; 3], corr: 0.0, outer: [0.0; 3], residual: 0.0, varied: 0.0 };
    for round in 0..3 {
        let used: Vec<&(Rgb, Rgb)> = pairs.iter().zip(&keep).filter(|(_, k)| **k).map(|(s, _)| s).collect();
        let n = used.len() as f64;
        let mean = used.iter().fold([[0.0; 3]; 2], |m, s| [0, 1].map(|i| std::array::from_fn(|k| m[i][k] + [s.0, s.1][i][k] / n)));
        // 平均からのずれの積和 (内×内, 内×外, 外×外)
        let sums = |f: &dyn Fn(&Rgb) -> Rgb| {
            let (ma, mb) = (f(&mean[0]), f(&mean[1]));
            used.iter().fold([0.0; 3], |t, s| {
                let (a, b) = (f(&s.0), f(&s.1));
                (0..3).fold(t, |t, k| {
                    let (a, b) = (a[k] - ma[k], b[k] - mb[k]);
                    [t[0] + a * a, t[1] + a * b, t[2] + b * b]
                })
            })
        };
        let all = sums(&|c| *c);
        let t = if luma { sums(&y) } else { all };
        mix.slope = t[1] / t[2].max(1e-9);
        mix.base = std::array::from_fn(|k| mean[0][k] - mix.slope * mean[1][k]);
        mix.outer = mean[1];
        mix.corr = t[1] / (t[0] * t[2]).sqrt().max(1e-9);
        mix.varied = (t[2] / (3.0 * n)).sqrt();
        mix.residual = ((all[0] - 2.0 * mix.slope * all[1] + mix.slope * mix.slope * all[2]).max(0.0) / (3.0 * n)).sqrt();
        if round < 2 {
            let d: Vec<f64> = pairs.iter().map(|s| mix.miss(&s.0, &s.1)).collect();
            let mut sorted = d.clone();
            sorted.sort_unstable_by(f64::total_cmp);
            // 外すのは 3 割まで
            let limit = (3.0 * sorted[d.len() / 2]).max(4.0).max(sorted[(d.len() - 1) * 7 / 10]);
            keep = d.iter().map(|v| *v <= limit).collect();
        }
    }
    mix
}

/// 式に合う縁を、画像の全体から探す
fn sides_of(mix: &Mix, im: &View) -> (Vec<Line>, [Vec<Mark>; 2]) {
    let (w, h) = (im.w, im.h);
    let limit = (2.0 * mix.residual).max(8.0);
    let made: Vec<bool> = im.px.iter().map(|c| mix.makes(*c)).collect();
    // 線の外側が、少し離れた所まで式で作れない色か。面の中の文字の列や、透けて見える模様の縁では、離れると面の色に戻る
    let outside = |u: usize, v: usize, below: bool| {
        let far = FAR.iter().filter_map(|d| if below { v.checked_sub(d + 1) } else { Some(v + d).filter(|v| *v < h) });
        let (n, out) = far.fold((0, 0), |a, v| (a.0 + 1, a.1 + !made[v * w + u] as usize));
        2 * out > n
    };
    let judge = |inner: &Rgb, outer: &Rgb, u: usize, v: usize, below: bool| {
        let (miss, step) = (mix.miss(inner, outer), step(inner, outer));
        match () {
            _ if miss > limit => Mark::Miss,
            _ if step >= STEP_SURE && step > 2.0 * miss && outside(u, v, below) => Mark::Hit,
            _ => Mark::Blank,
        }
    };
    let mut marks = [vec![Mark::Miss; w * h], vec![Mark::Miss; w * h]];
    for v in 6..h - 6 {
        for u in 0..w {
            let (up, down) = im.beside(u, v);
            marks[0][v * w + u] = judge(&down, &up, u, v, true);
            marks[1][v * w + u] = judge(&up, &down, u, v, false);
        }
    }
    let mut out = Vec::new();
    for (mark, below) in marks.iter().cloned().zip([true, false]) {
        out.extend(straight(mark, w, h, LENGTH_SURE).into_iter().map(|(at, tilt, _)| Line {
            upright: im.upright,
            at,
            tilt,
            width: w,
            below,
        }));
    }
    (out, marks)
}

/// 写真に重ねた、下が透けて見える面を、縁のはっきりしたものから順に探す
pub fn find(px: &[[u8; 3]], w: usize, h: usize) -> Vec<Veil> {
    find_by(px, w, h, &|_, score| score >= LIKELY_LEAST)
}

/// find と同じ。見つけた面を残すかを、面とその点数 (Veil::likely) から judge で決める
pub fn find_by(px: &[[u8; 3]], w: usize, h: usize, judge: &dyn Fn(&Veil, f64) -> bool) -> Vec<Veil> {
    if w < 32 || h < 32 {
        return Vec::new();
    }
    let turned = (0..w * h).map(|i| px[(i % h) * w + i / h]).collect();
    let views = [View::new(px.to_vec(), w, h, false), View::new(turned, h, w, true)];
    let mut all: Vec<Cut> = views.iter().flat_map(cuts).collect();
    let weight = |c: &Cut| c.mix.corr * (c.span[1] - c.span[0]) as f64;
    all.sort_by(|a, b| weight(b).total_cmp(&weight(a)));
    let mut taken = vec![false; w * h];
    // 見つけた面と、その輪郭のうち式の成り立つ割合
    let mut out: Vec<(Veil, f64)> = Vec::new();
    let hit = |q: &Cut, face: &[bool]| agree(&rim(px, w, h, face), &q.mix).0;
    // 辺で囲めた面を先に決める。見える縁が 1 本だけの面と、辺を外して輪郭の色だけで確かめた面は、後から足す
    let mut later: Vec<(Cut, Option<Vec<bool>>)> = Vec::new();
    for q in all {
        let mid = q.line.seed((q.span[0] + q.span[1]) / 2, w);
        if taken[mid] || !calm(&q, &views[q.line.upright as usize]) {
            continue;
        }
        let found = views.each_ref().map(|v| sides_of(&q.mix, v));
        let mut bounds: Vec<Line> = found.iter().flat_map(|f| &f.0).copied().filter(|l| l.holds(mid, w)).collect();
        bounds.push(q.line);
        let marks = found.map(|f| f.1);
        // 傾いた辺は、傾いていない辺だけでは囲めないときに限って使う
        let mut usual = bounds.clone();
        usual.pop();
        usual.retain(Line::level);
        usual.push(q.line);
        let slanted = usual.len() < bounds.len();
        let mut loose: Option<Loose> = None;
        let mut look = |bounds: Vec<Line>| {
            let found = search(px, w, h, &q, bounds, &marks);
            found.map_err(|l| loose = loose.take().into_iter().chain(l).max_by(|a, b| a.0.total_cmp(&b.0))).ok()
        };
        let first = look(usual);
        let found = first.or_else(|| slanted.then(|| look(bounds.clone()))?);
        if let Some(face) = found.or_else(|| quad(px, w, h, &q, &corner(&q, &bounds, &marks), &views, &taken)) {
            taken.iter_mut().zip(&face).for_each(|(t, m)| *t |= m);
            let hit = hit(&q, &face);
            out.push((Veil::new(px, &q.mix, face), hit));
        }
        later.push((q, loose.map(|l| l.1)));
    }
    for (q, loose) in later {
        let Some(face) = half(px, w, h, &q, &taken).or(loose) else { continue };
        let hit = hit(&q, &face);
        settle(&mut out, &mut taken, Veil::new(px, &q.mix, face), hit);
    }
    // 塊は、下の写真が見えていることだけを根拠に面とみなす。見えていなければ、写真に写った物かもしれない。
    // 縁から見つけた面と同じものは、縁で決めた範囲の方が正確なので、加えない
    for face in blobs(px, w, h) {
        if out.iter().any(|(v, _)| same(&v.face, &face)) {
            continue;
        }
        let found = outlined(&rim_at(px, w, h, &face, every_other(edge(&face, w, h), w)));
        let veil = found.map(|(mix, hit)| (Veil::new(px, &mix, face), hit));
        if let Some((veil, hit)) = veil.filter(|(v, _)| v.shows(px, w, h)) {
            settle(&mut out, &mut taken, veil, hit);
        }
    }
    out.into_iter().map(|(v, _)| v).filter(|v| judge(v, v.score(px, w, h))).collect()
}

/// 色の近い画素の塊。多い色から順に、その色に近い画素のつながりを、穴と小さな切れ目を埋めて返す
fn blobs(px: &[[u8; 3]], w: usize, h: usize) -> Vec<Vec<bool>> {
    const SIDE: usize = 256 / BIN;
    let bin = |c: [usize; 3]| (c[0] * SIDE + c[1]) * SIDE + c[2];
    let color = |b: usize| [b / SIDE / SIDE, b / SIDE % SIDE, b % SIDE].map(|v| (v * BIN + BIN / 2) as u8);
    let mut count = vec![0usize; SIDE * SIDE * SIDE];
    px.iter().for_each(|c| count[bin(c.map(|v| v as usize / BIN))] += 1);
    // 隣の刻みも合わせた数
    let mut near = vec![0usize; count.len()];
    for b in (0..count.len()).filter(|b| count[*b] > 0) {
        let c = [b / SIDE / SIDE, b / SIDE % SIDE, b % SIDE];
        for d in 0..27 {
            let e = [c[0] + d / 9, c[1] + d / 3 % 3, c[2] + d % 3];
            if e.iter().all(|v| (1..=SIDE).contains(v)) {
                near[bin(e.map(|v| v - 1))] += count[b];
            }
        }
    }
    let least = |share: f64| (share * (w * h) as f64) as usize;
    let pw = w + 2;
    let mut m = Vec::new();
    let mut out: Vec<(usize, Vec<bool>)> = Vec::new();
    for _ in 0..BLOBS {
        let Some(best) = (0..near.len()).max_by_key(|b| near[*b]).filter(|b| near[*b] >= least(BLOB)) else { break };
        let c = color(best);
        let alike = |a: [u8; 3], d: u8| (a[0].abs_diff(c[0]) <= d) & (a[1].abs_diff(c[1]) <= d) & (a[2].abs_diff(c[2]) <= d);
        (0..near.len()).filter(|b| alike(color(*b), ALIKE[0])).for_each(|b| near[b] = 0);
        for d in ALIKE {
            // まわりに 1 画素の余白を付けて、画像の外に出ないかを確かめずに隣を見る
            let mut left = vec![false; pw * (h + 2)];
            for (row, line) in left.chunks_exact_mut(pw).skip(1).zip(px.chunks_exact(w)) {
                row[1..].iter_mut().zip(line).for_each(|(l, p)| *l = alike(*p, d));
            }
            for i in pw..pw * (h + 1) {
                if !std::mem::replace(&mut left[i], false) {
                    continue;
                }
                m.clear();
                m.push(i);
                let mut k = 0;
                while k < m.len() {
                    for j in [m[k] - pw, m[k] - 1, m[k] + 1, m[k] + pw] {
                        if std::mem::replace(&mut left[j], false) {
                            m.push(j);
                        }
                    }
                    k += 1;
                }
                if m.len() < least(BLOB) {
                    continue;
                }
                m.iter_mut().for_each(|i| *i = (*i / pw - 1) * w + *i % pw - 1);
                let Some(mask) = whole(&m, w, h) else { continue };
                let n = mask.iter().filter(|m| **m).count();
                // 同じ塊を 2 度は返さない
                let same = |(m, o): &(usize, Vec<bool>)| {
                    let both = || o.iter().zip(&mask).filter(|(a, b)| **a && **b).count();
                    let near = |both: usize| both as f64 > 0.97 * (n + m - both) as f64;
                    near(n.min(*m)) && near(both())
                };
                if (least(AREA)..=least(1.0 - BROAD)).contains(&n) && !out.iter().any(same) {
                    out.push((n, mask));
                }
            }
        }
    }
    out.into_iter().map(|(_, m)| m).collect()
}

/// 塊の輪郭のどこでも、内外の色が 1 つの式に合えば、その式と、式の成り立つ割合
fn outlined(rim: &Rim) -> Option<(Mix, f64)> {
    let blank = rim.iter().filter(|p| step(&p.1.0, &p.1.1) < STEP_SURE).count();
    if rim.len() < RIM || blank as f64 > BLOB_BLANK * rim.len() as f64 {
        return None;
    }
    let mix = fit_by(&rim.iter().map(|p| p.1).collect::<Vec<_>>(), false);
    let hit = traced(rim, &mix, RIM_CORR);
    if hit == 0.0 {
        return None;
    }
    let (all, worst) = fine(&agree(rim, &mix).1, FINE_NEAR);
    (all >= FINE_CORR && worst >= FINE_PART).then_some((mix, hit))
}

/// 範囲を、距離 CLOSE まで広げる
fn grow(mask: Vec<bool>, w: usize, h: usize) -> Vec<bool> {
    const R: usize = CLOSE as usize;
    // 行の中での、一番近い範囲の画素までの距離 (R を超えたら R + 1)
    let mut along = vec![R as u8 + 1; w * h];
    for (row, m) in along.chunks_exact_mut(w).zip(mask.chunks_exact(w)) {
        let mut d = R as u8 + 1;
        for x in 0..w {
            d = if m[x] { 0 } else { (d + 1).min(R as u8 + 1) };
            row[x] = d;
        }
        d = R as u8 + 1;
        for x in (0..w).rev() {
            d = if m[x] { 0 } else { (d + 1).min(R as u8 + 1) };
            row[x] = row[x].min(d);
        }
    }
    let mut out = vec![false; w * h];
    for (y, row) in out.chunks_exact_mut(w).enumerate() {
        for v in y.saturating_sub(R)..(y + R + 1).min(h) {
            let reach = (R * R - y.abs_diff(v) * y.abs_diff(v)).isqrt() as u8;
            row.iter_mut().zip(&along[v * w..][..w]).for_each(|(o, d)| *o |= *d <= reach);
        }
    }
    out
}

/// 塊の、CLOSE までの切れ目と、穴を埋めたもの
fn whole(block: &[usize], w: usize, h: usize) -> Option<Vec<bool>> {
    // 塊のある範囲。閉じる幅より広く余白を取れば、外は変わらない
    let pad = CLOSE as usize + 2;
    let span = |n: usize, f: &dyn Fn(usize) -> usize| {
        let (a, b) = block.iter().map(|&i| f(i)).fold((n, 0), |(a, b), v| (a.min(v), b.max(v)));
        (a.saturating_sub(pad), (b + 1 + pad).min(n))
    };
    let ((x0, x1), (y0, y1)) = (span(w, &|i| i % w), span(h, &|i| i / w));
    let (bw, bh) = (x1.checked_sub(x0)?, y1 - y0);
    let mut part = vec![false; bw * bh];
    block.iter().for_each(|&i| part[(i / w - y0) * bw + i % w - x0] = true);
    // 小さな切れ目を閉じてから、穴 (上に載った文字や図) を埋める
    let far = grow(part, bw, bh).into_iter().map(|m| !m).collect();
    let part: Vec<bool> = grow(far, bw, bh).into_iter().map(|m| !m).collect();
    let part = flat::fill_inside(&part, bw, bh);
    let mut mask = vec![false; w * h];
    part.chunks_exact(bw).enumerate().for_each(|(y, r)| mask[(y0 + y) * w + x0..][..bw].copy_from_slice(r));
    Some(mask)
}

/// 後から見つけた面 new を、見つけた面 out に加える。hit は、輪郭のうち式の成り立つ割合。taken は、out の面の占める所。
/// 先に見つけた面が、同じ面の一部なら、輪郭が式によく合う方を残し、逆なら加えない。
/// 中に重ねた別の色の面は、色が合わないので、どちらも残る
pub(super) fn settle(out: &mut Vec<(Veil, f64)>, taken: &mut [bool], new: Veil, hit: f64) {
    let part = |a: &Veil, b: &Veil| {
        let both = a.body.iter().filter(|i| b.body.binary_search(i).is_ok()).count();
        both as f64 >= SAME * a.body.len() as f64
    };
    let inside: Vec<bool> = out.iter().map(|(v, _)| part(v, &new)).collect();
    let better = out.iter().zip(&inside).any(|((_, h), i)| *i && *h > hit);
    if better || !inside.contains(&true) && out.iter().any(|(v, _)| part(&new, v)) {
        return;
    }
    // 面の重なる所は先の面の色とみなすので、残す面の順は変えない
    let mut inside = inside.into_iter();
    out.retain(|_| inside.next() == Some(false));
    out.push((new, hit));
    // 除いた面だけが占めていた所は、空きに戻す
    taken.iter_mut().enumerate().for_each(|(i, t)| *t = out.iter().any(|(v, _)| v.face[i]));
}

/// 同じ面の範囲か (SAME 以上が互いに重なる)
fn same(a: &[bool], b: &[bool]) -> bool {
    let size = |f: &[bool]| f.iter().filter(|f| **f).count();
    let common = a.iter().zip(b).filter(|(a, b)| **a && **b).count();
    common as f64 >= SAME * size(a).max(size(b)) as f64
}

/// 同じ面を別の縁からもう一度見つけたものを、先に見つけた方にまとめる
pub fn join(veils: impl IntoIterator<Item = Veil>) -> Vec<Veil> {
    let mut out: Vec<Veil> = Vec::new();
    for v in veils {
        match out.iter_mut().find(|u| same(&u.face, &v.face)) {
            Some(u) => {
                u.body.extend(&v.body);
                u.body.sort_unstable();
                u.body.dedup();
                u.face.iter_mut().zip(&v.face).for_each(|(a, b)| *a |= b);
            }
            None => out.push(v),
        }
    }
    out
}

/// 縁から奥へ入った所で、縁に沿った色のばらつきが、外側より縮んでいるか
fn calm(q: &Cut, view: &View) -> bool {
    // 縁から dist だけ離れた所の、色の 2 割と 8 割の値の差
    let spread = |below: bool, dist: usize| {
        let along = (q.span[0]..=q.span[1]).filter_map(|u| {
            let v = if below { q.line.v(u) + dist } else { q.line.v(u).checked_sub(dist)? };
            (6..view.h - 6).contains(&v).then(|| view.beside(u, v)).map(|(up, down)| if below { down } else { up })
        });
        let colors: Vec<Rgb> = along.collect();
        let range = |k: usize| {
            let mut c: Vec<f64> = colors.iter().map(|c| c[k]).collect();
            c.sort_unstable_by(f64::total_cmp);
            c[c.len() * 4 / 5] - c[c.len() / 5]
        };
        (!colors.is_empty()).then(|| (0..3).map(range).fold(0.0, f64::max))
    };
    let Some(outer) = spread(!q.line.below, 0) else { return false };
    DEEP.iter().filter_map(|d| spread(q.line.below, *d)).any(|s| s <= (CALM * outer).max(VARIED))
}

/// 輪郭に沿った色だけで確かめた領域: 式の成り立つ割合と範囲
type Loose = (f64, Vec<bool>);

/// 縁 q から、辺 bounds の中で色の合う所を集め、直線の縁か、輪郭に沿った色で、透ける面とみなせれば、その領域を返す。
/// みなせなければ、辺を外した領域のうち、輪郭に沿った色が式に一番よく合うものを返す
fn search(
    px: &[[u8; 3]],
    w: usize,
    h: usize,
    q: &Cut,
    mut bounds: Vec<Line>,
    marks: &[[Vec<Mark>; 2]; 2],
) -> Result<Vec<bool>, Option<Loose>> {
    let made: Vec<bool> = px.iter().map(|c| q.mix.makes(*c)).collect();
    let around = |b: &[Line], block: &[usize]| enclose(&made, w, h, b, marks, block);
    let (mut block, mut stops) = gather(&made, w, h, q, &bounds);
    let Some(mut best) = around(&bounds, &block) else { return Err(None) };
    // 透けて見える模様の縁を、面の辺と取り違えて、面が切れていることがある。面とみなせなければ、辺を 1 本外して囲み直し、
    // みなせるもののうち一番広いものを採る。みなせるなら、ほかの辺も、外しても面とみなせる限り外して広げる。
    // 広い面は、どちらの場合も厳しい方の条件で確かめる。
    // 外しても塊が変わらない辺は、外しても結果は変わらない
    // 直線の縁に乗っていない所の多い、広い領域は、輪郭に沿った色で確かめる
    let fits = |r: &Region, corr: f64| if r.area < BROAD { 0.0 } else { traced(&rim(px, w, h, &r.mask), &q.mix, corr) };
    let mut found = best.is_veil(q, false);
    // 囲んだままの領域の輪郭も式に合うなら、辺を外した領域は、輪郭が同じかそれ以上に式に合うものだけを採る
    let first = if found { 0.0 } else { fits(&best, RIM_CORR) };
    let mut loose: Option<Loose> = None;
    if !found && best.on >= ON_AGAIN {
        for k in (0..bounds.len() - 1).filter(|k| stops[*k]) {
            let rest: Vec<Line> = bounds.iter().enumerate().filter(|(i, _)| *i != k).map(|(_, b)| *b).collect();
            let (wider, _) = gather(&made, w, h, q, &rest);
            if wider.len() <= block.len() || (wider.len() as f64) < BROAD / 2.0 * (w * h) as f64 {
                continue;
            }
            let Some(r) = around(&rest, &wider) else { continue };
            let hit = fits(&r, if r.area < LOOSE_AREA { LOOSE_CORR } else { RIM_CORR });
            if !r.is_veil(q, true) || hit < first {
                if hit > loose.as_ref().map_or(0.0, |l| l.0) {
                    loose = Some((hit, r.mask));
                }
            } else if !found || r.size > best.size {
                (best, found) = (r, true);
            }
        }
    } else if found {
        for k in (0..bounds.len() - 1).rev() {
            if !stops[k] {
                continue;
            }
            let l = bounds.remove(k);
            let (wider, next) = gather(&made, w, h, q, &bounds);
            let more = wider.len() > block.len();
            match more.then(|| around(&bounds, &wider)).flatten().filter(|r| r.is_veil(q, r.area >= BROAD)) {
                Some(r) if r.size > best.size => (best, block, stops) = (r, wider, next),
                _ => bounds.insert(k, l),
            }
        }
    }
    match loose {
        Some((hit, wider)) if !found && first > 0.0 && hit >= first => Ok(wider),
        _ if found || first > 0.0 => Ok(best.mask),
        _ => Err(loose),
    }
}

/// 四角形の辺 (上・下・左・右)。None は画像の外周
struct Sides {
    lines: [Option<Line>; 4],
    /// 辺のうち、式の成り立つ縁のある割合と、式に合わない割合
    hit: f64,
    miss: f64,
}

/// 同じ式に合う縁から、上下左右を 1 本ずつ選ぶ。q はそのうちの 1 本で、bounds の最後にある。
/// 式の成り立つ縁が長く、合わない所の短いものを採る
fn corner(q: &Cut, bounds: &[Line], marks: &[[Vec<Mark>; 2]; 2]) -> Sides {
    let side = |l: &Line| 2 * l.upright as usize + !l.below as usize;
    // 縁の端から数えた、(画像の中にある所, 式の成り立つ所, 合わない所) の数。1px のずれは許す
    let count = |l: &Line| {
        let m = &marks[l.upright as usize][!l.below as usize];
        let height = (m.len() / l.width) as i64;
        let mut sum = vec![[0u32; 3]; l.width + 1];
        for u in 0..l.width {
            let v = l.at as i64 + shift(l.tilt, u, l.width);
            let inside = (0..height).contains(&v);
            let near = (v - 1..v + 2).filter(|v| (0..height).contains(v)).map(|v| m[v as usize * l.width + u]);
            let (hit, miss) = near.fold((false, true), |a, m| (a.0 || m == Mark::Hit, a.1 && m == Mark::Miss));
            let add = [inside, inside && hit, inside && miss].map(u32::from);
            sum[u + 1] = std::array::from_fn(|c| sum[u][c] + add[c]);
        }
        sum
    };
    let mut groups: [Vec<Option<Edge>>; 4] = std::array::from_fn(|_| vec![None]);
    groups[side(&q.line)].clear();
    for l in bounds.iter().filter(|l| side(l) != side(&q.line)).chain([&q.line]) {
        groups[side(l)].push(Some((*l, count(l))));
    }
    // 辺 a と、向きの違う辺 b の交点の、a に沿った座標
    let cross = |a: &Line, b: &Line| {
        let half = |l: &Line| l.width as f64 / 2.0;
        (b.at as f64 + b.tilt * (a.at as f64 - a.tilt * half(a) - half(b))) / (1.0 - a.tilt * b.tilt)
    };
    let mut best = (f64::MIN, Sides { lines: [None; 4], hit: 0.0, miss: 1.0 });
    let all = |k: usize| groups[k].iter().map(|g| g.as_ref());
    let parallel = |a: Option<Line>, b: Option<Line>| match (a, b) {
        (Some(a), Some(b)) => (a.tilt.atan() - b.tilt.atan()).abs() <= PARALLEL.to_radians(),
        _ => true,
    };
    for t in all(0) {
        for b in all(1) {
            for l in all(2) {
                for r in all(3) {
                    let sides = [t, b, l, r];
                    let line = |k: usize| sides[k].map(|s| s.0);
                    if !parallel(line(0), line(1)) || !parallel(line(2), line(3)) {
                        continue;
                    }
                    // [長さ, 式の成り立つ長さ, 合わない長さ]。辺が短すぎるか、隣の辺と平行に近ければ四角形にしない
                    let total = sides.iter().enumerate().filter_map(|(k, s)| Some((k, (*s)?))).try_fold([0.0; 3], |sum, (k, (a, n))| {
                        let ends = if k < 2 { [line(2), line(3)] } else { [line(0), line(1)] };
                        if ends.iter().flatten().any(|e| 1.0 - a.tilt * e.tilt < 0.3) {
                            return None;
                        }
                        let lo = ends[0].map_or(0.0, |e| cross(a, &e)).max(0.0);
                        let hi = ends[1].map_or(a.width as f64, |e| cross(a, &e)).min(a.width as f64);
                        if hi < lo + SIDE {
                            return None;
                        }
                        let (lo, hi) = (lo as usize + CORNER, hi as usize - CORNER);
                        let part: [f64; 3] = std::array::from_fn(|c| (n[hi][c] - n[lo][c]) as f64);
                        (part[0] >= SIDE - 2.0 * CORNER as f64).then(|| std::array::from_fn(|c| sum[c] + part[c]))
                    });
                    let Some([length, hit, miss]) = total else { continue };
                    if hit - 2.0 * miss > best.0 {
                        let lines = std::array::from_fn(line);
                        best = (hit - 2.0 * miss, Sides { lines, hit: hit / length, miss: miss / length });
                    }
                }
            }
        }
    }
    best.1
}

/// 辺で囲んだ四角形を、透ける面とみなせれば返す。写真の中の四角い物は、4 辺がそろっていても 1 つの式には合わない。
/// 1 辺か 2 辺が画像の外周のときは紛れやすいので、向かい合う 2 辺がそろった広い面で、辺の色をまとめて当て直しても式に合うものに限る。
/// taken は、先に見つけた面
fn quad(px: &[[u8; 3]], w: usize, h: usize, q: &Cut, sides: &Sides, views: &[View; 2], taken: &[bool]) -> Option<Vec<bool>> {
    let lines: Vec<Line> = sides.lines.iter().flatten().copied().collect();
    let closed = lines.len() == 4;
    let (hit, miss, residual) = if closed { (SIDES_HIT, SIDES_MISS, SIDES_RESIDUAL) } else { (OPEN_HIT, OPEN_MISS, OPEN_RESIDUAL) };
    let facing = sides.lines[..2].iter().all(Option::is_some) || sides.lines[2..].iter().all(Option::is_some);
    if !facing || q.mix.residual > residual || sides.hit < hit || sides.miss > miss {
        return None;
    }
    let holds = &|i: usize| lines.iter().all(|l| l.holds(i, w));
    let mask: Vec<bool> = (0..w * h).map(holds).collect();
    let area = mask.iter().filter(|m| **m).count();
    let fill = (0..w * h).filter(|&i| mask[i] && q.mix.makes(px[i])).count();
    let share = area as f64 / (w * h) as f64;
    if share < if closed { AREA } else { BROAD }
        || (fill as f64) < SIDES_FILL * area as f64
        || q.mix.weak && share < BROAD && sides.hit < SIDES_HIT_WEAK
    {
        return None;
    }
    let sure = || {
        let along = |l: &Line| {
            let (l, view) = (*l, &views[l.upright as usize]);
            let inside = move |u: &usize| (6..view.h as i64 - 6).contains(&(l.at as i64 + shift(l.tilt, *u, l.width)));
            (0..l.width).filter(inside).filter(move |&u| holds(l.seed(u, w)) && !taken[l.seed(u, w)]).map(move |u| {
                let (up, down) = view.beside(u, l.v(u));
                if l.below { (down, up) } else { (up, down) }
            })
        };
        let pairs: Vec<(Rgb, Rgb)> = lines.iter().flat_map(along).collect();
        !pairs.is_empty() && fit_by(&pairs, false).is_veil(CORR)
    };
    let seen = (0..w * h).filter(|&i| mask[i] && taken[i]).count();
    (closed && seen as f64 <= TAKEN * area as f64 || sure()).then_some(mask)
}

/// 縁 q から画像の外周までが、すべて 1 つの面か (縁が 1 本しか見えない帯やパネル)。
/// taken は、先に見つけた面
fn half(px: &[[u8; 3]], w: usize, h: usize, q: &Cut, taken: &[bool]) -> Option<Vec<bool>> {
    let mask: Vec<bool> = (0..w * h).map(|i| q.line.holds(i, w)).collect();
    let share = |n: usize| n as f64 / (w * h) as f64;
    let area = share(mask.iter().filter(|m| **m).count());
    let rest = || (0..w * h).filter(|&i| mask[i] && !taken[i]);
    let (left, made) = (rest().count(), rest().filter(|&i| q.mix.makes(px[i])).count());
    if !(BROAD..=1.0 - BROAD).contains(&area) || share(left) < AREA || (made as f64) < SIDES_FILL * left as f64 {
        return None;
    }
    (traced(&rim(px, w, h, &mask), &q.mix, RIM_CORR) > 0.0).then_some(mask)
}

/// 輪郭の画素の位置と、すぐ内側・外側の色
type Rim = Vec<([f64; 2], (Rgb, Rgb))>;

/// 範囲の輪郭に沿った、すぐ内側と外側の色の組。輪郭が枠線の縁か、ぼけた縁なら空。縁の向きは、まわりで範囲の外にある画素の向きから決める。
/// 画像の外周と、角や細い所で内か外の色を取れない画素は使わない
fn rim(px: &[[u8; 3]], w: usize, h: usize, mask: &[bool]) -> Rim {
    // 上の行から順に 1 つおきなので、縦の辺は左右の片側だけになることがある。縁から見つけた面のしきい値は、この選び方で決めた
    rim_at(px, w, h, mask, edge(mask, w, h).step_by(2))
}

/// 範囲の縁の画素
fn edge(mask: &[bool], w: usize, h: usize) -> impl Iterator<Item = usize> {
    (0..w * h).filter(move |&i| mask[i] && flat::neighbors(i, w, h).any(|j| !mask[j]))
}

/// 画素を行ごとに 1 つおきに選ぶ。始まりは行ごとに交互にずらすので、行に左右の縁の 2 つしか無くても、片側だけにはならない
fn every_other(edge: impl Iterator<Item = usize>, w: usize) -> impl Iterator<Item = usize> {
    let (mut row, mut skip) = (usize::MAX, false);
    edge.filter(move |i| {
        skip = if i / w == row { !skip } else { i / w % 2 == 1 };
        row = i / w;
        !skip
    })
}

/// 縁の画素 edge での、すぐ内側と外側の色の組 (rim)
fn rim_at(px: &[[u8; 3]], w: usize, h: usize, mask: &[bool], edge: impl Iterator<Item = usize>) -> Rim {
    let (rim, clean) = pairs(px, w, h, mask, edge);
    if clean { rim } else { Vec::new() }
}

/// 縁の画素 edge での、すぐ内側と外側の色の組と、輪郭が枠線の縁でも、ぼけた縁でもないか
fn pairs(px: &[[u8; 3]], w: usize, h: usize, mask: &[bool], edge: impl Iterator<Item = usize>) -> (Rim, bool) {
    const AROUND: i64 = 5;
    let at = |x: f64, y: f64| ((0.0..w as f64).contains(&x) && (0.0..h as f64).contains(&y)).then(|| y as usize * w + x as usize);
    let mut deep = [0; 2];
    let mut jumps = Vec::new();
    let mut pair = |i: usize| {
        let (x, y) = ((i % w) as f64, (i / w) as f64);
        let near = (-AROUND..=AROUND).flat_map(|dy| (-AROUND..=AROUND).map(move |dx| (dx as f64, dy as f64)));
        let out = near.filter(|(dx, dy)| at(x + dx, y + dy).is_some_and(|j| !mask[j]));
        let (nx, ny) = out.fold((0.0, 0.0), |s, d| (s.0 + d.0, s.1 + d.1));
        let far = f64::hypot(nx, ny);
        // 縁を横切る線の上の、外へ d 進んだ画素
        let across = |d: f64| at((x + d * nx / far).round(), (y + d * ny / far).round());
        // 縁から from だけ離れた所から 3px の平均。にじみの画素は避ける
        let mean = |from: f64, inside: bool| {
            (0..3).try_fold([0.0; 3], |sum: Rgb, k| {
                let d = (from + k as f64) * if inside { -1.0 } else { 1.0 };
                let j = across(d).filter(|j| mask[*j] == inside)?;
                Some(std::array::from_fn(|c| sum[c] + px[j][c] as f64 / 3.0))
            })
        };
        if far == 0.0 {
            return None;
        }
        let (inner, outer) = (mean(2.0, true)?, mean(3.0, false)?);
        if let Some(c) = mean(INNER, true) {
            deep[(step(&c, &inner) < step(&c, &outer)) as usize] += 1;
        }
        let way: Rgb = std::array::from_fn(|c| outer[c] - inner[c]);
        let long = way.iter().map(|v| v * v).sum::<f64>();
        // 内側を 0、外側を 1 とした、縁を横切る間の色
        let part = |d: i64| across(d as f64).map(|j| (0..3).map(|c| (px[j][c] as f64 - inner[c]) * way[c]).sum::<f64>() / long);
        let run: Option<Vec<f64>> = (-4..=5).map(part).collect();
        if let Some(run) = run.filter(|_| step(&inner, &outer) >= STEP_SURE) {
            jumps.push(run.windows(2).map(|p| p[1] - p[0]).fold(0.0, f64::max));
        }
        Some(([x, y], (inner, outer)))
    };
    let all: Rim = edge.filter_map(&mut pair).collect();
    jumps.sort_unstable_by(f64::total_cmp);
    let sharp = jumps.get(jumps.len().saturating_sub(1) / 2).is_some_and(|j| *j >= SHARP);
    (all, sharp && deep[1] as f64 >= INNER_NEAR * (deep[0] + deep[1]) as f64)
}

/// 輪郭に沿った内外の色の組のうち、式 mix の成り立つ割合と、その組
fn agree(rim: &Rim, mix: &Mix) -> (f64, Rim) {
    let limit = (2.0 * mix.residual).max(8.0);
    let holds = |(i, o): &(Rgb, Rgb)| mix.miss(i, o) <= limit && step(i, o) >= STEP_SURE;
    let good: Rim = rim.iter().filter(|p| holds(&p.1)).copied().collect();
    (good.len() as f64 / rim.len().max(1) as f64, good)
}

/// 輪郭に沿った内外の色の組のうち、式 mix の成り立つ割合。面の輪郭とみなせなければ 0。corr は、当て直した相関の下限
fn traced(rim: &Rim, mix: &Mix, corr: f64) -> f64 {
    let (hit, good) = agree(rim, mix);
    let made = rim.iter().filter(|p| mix.makes(p.1.1.map(|v| v.round() as u8))).count();
    if rim.len() < RIM || hit < RIM_HIT || made as f64 > RIM_MADE * rim.len() as f64 {
        return 0.0;
    }
    let all = fit_by(&rim.iter().map(|p| p.1).collect::<Vec<_>>(), false);
    let fair = all.is_veil(corr) && all.residual <= RIM_RESIDUAL;
    if fair && fine(&good, FINE).0 >= FINE_CORR { hit } else { 0.0 }
}

/// 輪郭に沿った内外の色の、細かい揺れ: まわり near px の平均からのずれ
fn ripples(rim: &Rim, near: f64) -> Vec<(Rgb, Rgb)> {
    let off = |([x, y], (i, o)): &([f64; 2], (Rgb, Rgb))| {
        let near = rim.iter().filter(|([u, v], _)| (u - x).hypot(v - y) <= near);
        let (n, si, so) = near.fold((0.0, [0.0; 3], [0.0; 3]), |(n, si, so): (f64, Rgb, Rgb), (_, (i, o))| {
            (n + 1.0, std::array::from_fn(|c| si[c] + i[c]), std::array::from_fn(|c| so[c] + o[c]))
        });
        (std::array::from_fn(|c| i[c] - si[c] / n), std::array::from_fn(|c| o[c] - so[c] / n))
    };
    rim.iter().map(off).collect()
}

/// 輪郭に沿った内外の色の、細かい揺れ (ripples) の相関と、輪郭を右上・右下・左上・左下に分けたときの、一番低い所の相関
fn fine(rim: &Rim, near: f64) -> (f64, f64) {
    let n = rim.len().max(1) as f64;
    let mid: [f64; 2] = std::array::from_fn(|k| rim.iter().map(|p| p.0[k]).sum::<f64>() / n);
    // 4 か所それぞれの、画素の数と、内 × 外・内 × 内・外 × 外の和
    let mut parts = [(0, [0.0; 3]); 4];
    for (([x, y], _), (i, o)) in rim.iter().zip(ripples(rim, near)) {
        let (count, sums) = &mut parts[2 * (*x < mid[0]) as usize + (*y > mid[1]) as usize];
        *count += 1;
        for (a, b) in i.into_iter().zip(o) {
            sums.iter_mut().zip([a * b, a * a, b * b]).for_each(|(s, v)| *s += v);
        }
    }
    let corr = |[both, inner, outer]: [f64; 3]| both / (inner * outer).sqrt().max(1e-9);
    let all = parts.iter().fold([0.0; 3], |a, (_, s)| std::array::from_fn(|k| a[k] + s[k]));
    (corr(all), parts.iter().filter(|(n, _)| *n >= FINE_LEAST).map(|(_, s)| corr(*s)).fold(1.0, f64::min))
}

/// 縁の内側から、辺を越えずに、式で作れる色の画素を集める。
/// 2 つめの返り値は、辺ごとに、その 1 本だけに止められた画素があったか。無い辺は、外しても集まるものは変わらない
fn gather(made: &[bool], w: usize, h: usize, q: &Cut, bounds: &[Line]) -> (Vec<usize>, Vec<bool>) {
    let seeds: Vec<usize> = (q.span[0]..=q.span[1]).map(|u| q.line.seed(u, w)).collect();
    let mut stops = vec![false; bounds.len()];
    let mut open = |i: usize| {
        let mut out = bounds.iter().enumerate().filter(|(_, b)| !b.holds(i, w)).map(|(k, _)| k);
        match (made[i], out.next(), out.next()) {
            (true, None, _) => return true,
            (true, Some(k), None) => stops[k] = true,
            _ => {}
        }
        false
    };
    // 縁に一番長く接している塊を取る
    let mut seen = vec![false; w * h];
    let mut best: (usize, Vec<usize>) = (0, Vec::new());
    let mut seed = vec![false; w * h];
    seeds.iter().for_each(|&i| seed[i] = true);
    for s in seeds {
        if std::mem::replace(&mut seen[s], true) || !open(s) {
            continue;
        }
        let mut m = vec![s];
        let mut k = 0;
        while k < m.len() {
            for j in flat::neighbors(m[k], w, h) {
                if !std::mem::replace(&mut seen[j], true) && open(j) {
                    m.push(j);
                }
            }
            k += 1;
        }
        let touch = m.iter().filter(|&&i| seed[i]).count();
        if touch > best.0 {
            best = (touch, m);
        }
    }
    (best.1, stops)
}

/// 集めた塊の穴を埋め、輪郭が縁に乗っているかを測る
fn enclose(made: &[bool], w: usize, h: usize, bounds: &[Line], marks: &[[Vec<Mark>; 2]; 2], block: &[usize]) -> Option<Region> {
    let mask = whole(block, w, h)?;
    let area = mask.iter().filter(|m| **m).count();
    // 画像の外周は、輪郭に数えない
    let edge: Vec<usize> = (0..w * h).filter(|&i| mask[i] && flat::neighbors(i, w, h).any(|j| !mask[j])).collect();
    let on = edge.iter().filter(|&&i| bounds.iter().any(|b| b.off(i, w).abs() <= 4.0)).count();
    // 輪郭の画素のそばの辺の印
    let mark = |i: &&usize| {
        let near = bounds.iter().map(|b| (b.off(**i, w).abs(), b)).filter(|(d, _)| *d <= 4.0).min_by(|a, b| a.0.total_cmp(&b.0));
        near.and_then(|(_, b)| {
            let u = if b.upright { **i / w } else { **i % w };
            // 傾いた辺は、延ばすと画像の外へ出る。外には印が無い
            let row = usize::try_from(b.at as i64 + shift(b.tilt, u, b.width)).ok();
            row.and_then(|v| marks[b.upright as usize][!b.below as usize].get(v * b.width + u))
        })
    };
    let ratio = |n: usize| n as f64 / edge.len().max(1) as f64;
    let held = ratio(edge.iter().filter(|i| mark(i) == Some(&Mark::Hit)).count());
    let blank = ratio(edge.iter().filter(|i| mark(i) == Some(&Mark::Blank)).count());
    let size = (0..w * h).filter(|&i| mask[i] && made[i]).count();
    Some(Region { mask, size, area: area as f64 / (w * h) as f64, on: ratio(on), held, blank })
}

struct Region {
    /// 穴を埋めた領域
    mask: Vec<bool>,
    /// そのうち、式で作れる色の画素の数
    size: usize,
    /// 広さ (画像に対する割合)
    area: f64,
    /// 輪郭のうち、縁に乗っている割合と、そこで式が成り立っている割合
    on: f64,
    held: f64,
    /// 輪郭のうち、縁に乗っているが、両側の色が近すぎて式を確かめられない割合
    blank: f64,
}

impl Region {
    /// 縁 q から囲んだ領域を、透ける面とみなせるか。again は、辺を外して囲み直したものか
    fn is_veil(&self, q: &Cut, again: bool) -> bool {
        let length = (q.span[1] - q.span[0] + 1) as f64 / q.line.width as f64;
        let held = if q.line.level() { self.held + ACROSS * length >= HELD } else { self.held >= HELD_SLANTED };
        let sure = held && self.on >= ON_CUT;
        if (!q.mix.weak || q.line.level())
            && self.area >= BROAD
            && (self.on >= ON_ROUND && self.held >= CLEAR || q.mix.corr >= CORR_SURE && sure)
        {
            return true;
        }
        // 暗い面を暗い写真に重ねると、縁の多くは見えない。最初の縁が画像を横切りきっていれば、見える所だけで確かめる
        let seen = self.held / (1.0 - self.blank).max(self.held).max(1e-9);
        if !q.mix.weak && self.area >= BROAD && self.on >= ON_CUT && self.held >= HELD_SEEN && length >= FULL && seen >= HELD {
            return true;
        }
        !again && !q.mix.weak && self.area >= AREA && sure
    }
}
