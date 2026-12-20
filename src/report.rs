//! eval-set --out-dir の目視用ページ (index.html)。データを JSON にして src/report.html に埋め込む。
//! 外部のスクリプトやフォントを読まない 1 枚のページで、GitHub Pages にそのまま置ける。

use crate::eval;

/// 1 画像・1 段階の表示
pub struct Panel {
    pub stage: String,
    /// 出力 SVG (index.html からの相対パス)
    pub svg: String,
    /// 誤差の分布図 PNG (相対パス)
    pub heat: String,
    pub bytes: usize,
    pub gzip: usize,
    /// 元画像と 1× で比べた指標
    pub m: eval::Metrics,
    pub pass: bool,
    pub violations: Vec<String>,
}

pub struct ImageEntry {
    pub name: String,
    /// 入力画像 PNG (相対パス)
    pub input: String,
    pub w: usize,
    pub h: usize,
    /// 元の SVG (あれば)
    pub reference: Option<Panel>,
    pub outputs: Vec<Panel>,
}

pub struct Report {
    /// 目標の説明 (goal_text)
    pub goal: String,
    /// 評価の設定の説明
    pub config: String,
    pub images: Vec<ImageEntry>,
}

/// JSON の文字列。`</script>` で埋め込みが切れないよう `<` も逃がす
fn js(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o += "\\\"",
            '\\' => o += "\\\\",
            '<' => o += "\\u003c",
            c if (c as u32) < 0x20 => o += &format!("\\u{:04x}", c as u32),
            c => o.push(c),
        }
    }
    o + "\""
}

/// JSON の数値 (有限でなければ null)
fn num(v: f64) -> String {
    if v.is_finite() { format!("{v}") } else { "null".into() }
}

fn panel_json(p: &Panel) -> String {
    let v: Vec<String> = p.violations.iter().map(|s| js(s)).collect();
    format!(
        "{{\"stage\":{},\"svg\":{},\"heat\":{},\"bytes\":{},\"gzip\":{},\"repro\":{},\"bad\":{},\"de_mean\":{},\"ssim\":{},\"edge_dist\":{},\"edge_max\":{},\"pass\":{},\"violations\":[{}]}}",
        js(&p.stage),
        js(&p.svg),
        js(&p.heat),
        p.bytes,
        p.gzip,
        num(p.m.repro),
        num(p.m.bad),
        num(p.m.de_mean),
        num(p.m.ssim),
        num(p.m.edge_dist),
        num(p.m.edge_max),
        p.pass,
        v.join(",")
    )
}

pub fn data_json(r: &Report) -> String {
    let images: Vec<String> = r
        .images
        .iter()
        .map(|e| {
            let outs: Vec<String> = e.outputs.iter().map(panel_json).collect();
            format!(
                "{{\"name\":{},\"input\":{},\"w\":{},\"h\":{},\"reference\":{},\"outputs\":[{}]}}",
                js(&e.name),
                js(&e.input),
                e.w,
                e.h,
                e.reference.as_ref().map_or("null".into(), panel_json),
                outs.join(",")
            )
        })
        .collect();
    format!(
        "{{\"goal\":{},\"config\":{},\"version\":{},\"images\":[{}]}}",
        js(&r.goal),
        js(&r.config),
        js(env!("CARGO_PKG_VERSION")),
        images.join(",\n")
    )
}

const TEMPLATE: &str = include_str!("report.html");

pub fn index_html(r: &Report) -> String {
    TEMPLATE.replacen("/*DATA*/null", &data_json(r), 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_escapes_strings_and_non_finite() {
        assert_eq!(js("a\"b\\c</script>\n"), "\"a\\\"b\\\\c\\u003c/script>\\u000a\"");
        assert_eq!(num(f64::INFINITY), "null");
        assert_eq!(num(0.5), "0.5");
        assert!(TEMPLATE.matches("/*DATA*/null").count() == 1);
    }
}
