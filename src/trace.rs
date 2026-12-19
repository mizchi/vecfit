//! 2値マスクの境界追跡。
//!
//! cv2.findContours はピクセル中心を結ぶので図形が 0.5px 痩せる。
//! ここでは potrace と同じく「ピクセルの辺 (crack)」をたどり、
//! 整数座標の正確な境界ループを得る。
//! 向き: 画面座標 (y 下向き) で、外周は時計回り、穴は反時計回り。
//! シューレース面積が外周で正、穴で負になるので、SVG の fill-rule=nonzero で
//! そのまま穴が抜ける。

const DIRS: [(i32, i32); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)]; // E S W N

pub struct Loop {
    /// 境界の頂点 (整数座標、1px 刻み)
    pub verts: Vec<(i32, i32)>,
    /// 符号付き面積。外周 > 0、穴 < 0
    pub area: f64,
}

pub fn trace_loops(mask: &[bool], w: usize, h: usize) -> Vec<Loop> {
    let vw = w + 1;
    let idx = |x: usize, y: usize| y * vw + x;
    let inside = |x: i32, y: i32| {
        x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h && mask[y as usize * w + x as usize]
    };
    // 各頂点から出る有向辺 (方向ビット)。領域が進行方向の右側に来るように張る。
    let mut out = vec![0u8; vw * (h + 1)];
    for y in 0..h {
        for x in 0..w {
            if !mask[y * w + x] {
                continue;
            }
            let (xi, yi) = (x as i32, y as i32);
            if !inside(xi, yi - 1) {
                out[idx(x, y)] |= 1 << 0; // 上辺: 東へ
            }
            if !inside(xi + 1, yi) {
                out[idx(x + 1, y)] |= 1 << 1; // 右辺: 南へ
            }
            if !inside(xi, yi + 1) {
                out[idx(x + 1, y + 1)] |= 1 << 2; // 下辺: 西へ
            }
            if !inside(xi - 1, yi) {
                out[idx(x, y + 1)] |= 1 << 3; // 左辺: 北へ
            }
        }
    }

    let mut loops = Vec::new();
    for sy in 0..=h {
        for sx in 0..=w {
            while out[idx(sx, sy)] != 0 {
                let d0 = out[idx(sx, sy)].trailing_zeros() as usize;
                out[idx(sx, sy)] &= !(1 << d0);
                let mut verts = vec![(sx as i32, sy as i32)];
                let (mut x, mut y) = (sx as i32 + DIRS[d0].0, sy as i32 + DIRS[d0].1);
                let mut d = d0;
                while (x, y) != (sx as i32, sy as i32) {
                    verts.push((x, y));
                    let bits = out[idx(x as usize, y as usize)];
                    // 鞍点では右折を優先 (= 斜めにだけ接する画素を別領域として扱う)
                    let nd = [(d + 1) % 4, d, (d + 3) % 4]
                        .into_iter()
                        .find(|&c| bits & (1 << c) != 0)
                        .expect("broken boundary");
                    out[idx(x as usize, y as usize)] &= !(1 << nd);
                    d = nd;
                    x += DIRS[d].0;
                    y += DIRS[d].1;
                }
                let n = verts.len();
                let mut a2 = 0i64;
                for i in 0..n {
                    let (x0, y0) = verts[i];
                    let (x1, y1) = verts[(i + 1) % n];
                    a2 += x0 as i64 * y1 as i64 - x1 as i64 * y0 as i64;
                }
                loops.push(Loop {
                    verts,
                    area: a2 as f64 / 2.0,
                });
            }
        }
    }
    loops
}
