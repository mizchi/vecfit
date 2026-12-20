//! 簡約候補の学習データ (TSV) の契約。2 種類ある:
//! - 簡約の学習データ (SCHEMA): λ の簡約。キーは (seed, lambda, round, cand)
//! - 目標の学習データ (GOAL_SCHEMA): 目標モードの簡約。キーは (seed, round, cand)
//!
//! どちらも 1 行 = 描画で確かめた簡約候補 1 件の試行。
//! 列の意味と単位は docs/dataset.md にまとめてある。列は名前で引くので、列の追加や並べ替えでは読み込みが壊れない。
//! 意味や単位を変えるときは、列名を変えるか SCHEMA の版を上げる。

use crate::refine::{FEATURE_NAMES, GoalDelta, GoalTrial, Sample};
use std::collections::HashSet;

pub const SCHEMA: &str = "vecfit-reduce-trials/3";
const KEYS: [&str; 5] = ["seed", "lambda", "round", "cand", "kind"];
const MEASURES: [&str; 5] = ["dsse", "dbytes_obs", "dsse_rnd", "dbytes_rnd", "accepted"];

/// 読み込んだ 1 行
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub seed: u64,
    pub lambda: f64,
    pub round: usize,
    pub cand: String,
    pub kind: String,
    pub x: Vec<f64>,
    pub dsse: f64,
    pub dbytes: i64,
    pub dsse_rnd: f64,
    pub dbytes_rnd: i64,
    pub accepted: bool,
}

pub fn header() -> String {
    let cols: Vec<&str> = KEYS.iter().chain(FEATURE_NAMES.iter()).chain(MEASURES.iter()).copied().collect();
    cols.join("\t")
}

pub fn format_row(seed: u64, lambda: f64, s: &Sample) -> String {
    let xs: Vec<String> = s.x.iter().map(|v| format!("{v:.6}")).collect();
    format!(
        "{seed}\t{lambda}\t{}\t{}\t{}\t{}\t{:.6}\t{}\t{:.6}\t{}\t{}",
        s.round,
        s.cand,
        s.kind,
        xs.join("\t"),
        s.dsse,
        s.dbytes,
        s.dsse_rnd,
        s.dbytes_rnd,
        u8::from(s.accepted)
    )
}

/// 見出しを読み、列名の重複と必須列の欠けを確かめる。戻り値は (見出し, 残りの行)
fn read_head<'a>(text: &'a str, need: &[&str], schema: &str) -> Result<(Vec<&'a str>, std::str::Lines<'a>), String> {
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().ok_or("空のファイル")?.split('\t').collect();
    if let Some(d) = head.iter().enumerate().find_map(|(i, h)| head[..i].contains(h).then_some(*h)) {
        return Err(format!("見出しに同じ列名が 2 回ある: {d}"));
    }
    let missing: Vec<&str> = need.iter().filter(|n| !head.contains(n)).copied().collect();
    if !missing.is_empty() {
        return Err(format!("列が足りない: {} (gen-data で作り直す。{schema} が必要)", missing.join(", ")));
    }
    Ok((head, lines))
}

/// TSV を読み、必須列とキーの一意性を確かめる
pub fn parse(text: &str) -> Result<Vec<Row>, String> {
    let need: Vec<&str> = KEYS.iter().chain(FEATURE_NAMES.iter()).chain(MEASURES.iter()).copied().collect();
    let (head, lines) = read_head(text, &need, SCHEMA)?;
    let col = |name: &str| head.iter().position(|h| *h == name).unwrap();
    let feat_cols: Vec<usize> = FEATURE_NAMES.iter().map(|n| col(n)).collect();
    let [c_seed, c_lambda, c_round, c_cand, c_kind] = KEYS.map(col);
    let [c_dsse, c_dbytes, c_dsse_rnd, c_dbytes_rnd, c_acc] = MEASURES.map(col);

    let mut rows = Vec::new();
    let mut keys = HashSet::new();
    for (ln, line) in lines.enumerate() {
        let at = |e: String| format!("{} 行目: {e}", ln + 2);
        let v: Vec<&str> = line.split('\t').collect();
        if v.len() != head.len() {
            return Err(at(format!("列数 {} (見出しは {})", v.len(), head.len())));
        }
        let num = |c: usize| v[c].parse::<f64>().map_err(|e| at(format!("{}: {e}", head[c])));
        let row = Row {
            seed: v[c_seed].parse().map_err(|e| at(format!("seed: {e}")))?,
            lambda: num(c_lambda)?,
            round: v[c_round].parse().map_err(|e| at(format!("round: {e}")))?,
            cand: v[c_cand].to_string(),
            kind: v[c_kind].to_string(),
            x: feat_cols.iter().map(|&c| num(c)).collect::<Result<_, _>>()?,
            dsse: num(c_dsse)?,
            dbytes: v[c_dbytes].parse().map_err(|e| at(format!("dbytes_obs: {e}")))?,
            dsse_rnd: num(c_dsse_rnd)?,
            dbytes_rnd: v[c_dbytes_rnd].parse().map_err(|e| at(format!("dbytes_rnd: {e}")))?,
            accepted: match v[c_acc] {
                "0" => false,
                "1" => true,
                a => return Err(at(format!("accepted は 0 か 1: {a:?}"))),
            },
        };
        let finite = [("lambda", row.lambda), ("dsse", row.dsse), ("dsse_rnd", row.dsse_rnd)]
            .into_iter()
            .chain(FEATURE_NAMES.iter().copied().zip(row.x.iter().copied()));
        if let Some((name, v)) = finite.into_iter().find(|(_, v)| !v.is_finite()) {
            return Err(at(format!("{name} が有限でない: {v}")));
        }
        if !keys.insert((row.seed, row.lambda.to_bits(), row.round, row.cand.clone())) {
            return Err(at(format!("キーの重複: seed={} lambda={} round={} cand={}", row.seed, row.lambda, row.round, row.cand)));
        }
        rows.push(row);
    }
    Ok(rows)
}

pub const GOAL_SCHEMA: &str = "vecfit-goal-trials/1";
const GOAL_KEYS: [&str; 4] = ["seed", "round", "cand", "kind"];
/// 今のモデルの状態 (候補を当てる前)。特徴量ではなく、予測した変化から目標の判定を作り直すのに使う
const GOAL_STATE: [&str; 5] = ["cur_repro", "cur_bad", "cur_dist", "cur_edge_max", "npx"];
const GOAL_MEASURES: [&str; 7] = ["dbytes_obs", "d_nonrepro_px", "d_bad_px", "d_dist_mpx", "d_edge_max", "pass", "accepted"];

/// 目標の学習データの 1 行
#[derive(Debug, Clone, PartialEq)]
pub struct GoalRow {
    pub seed: u64,
    pub round: usize,
    pub cand: String,
    pub kind: String,
    pub x: Vec<f64>,
    pub dbytes: i64,
    /// 状態・変化・判定 (GoalTrial と同じ)
    pub trial: GoalTrial,
    pub accepted: bool,
}

pub fn goal_header() -> String {
    let cols: Vec<&str> =
        GOAL_KEYS.iter().chain(FEATURE_NAMES.iter()).chain(GOAL_STATE.iter()).chain(GOAL_MEASURES.iter()).copied().collect();
    cols.join("\t")
}

/// 目標モードで記録した試行を 1 行にする。目標の指標の無い試行と、指標が有限でない試行
/// (輪郭が片方にしか無いと輪郭のずれは無限大になる) は None
pub fn format_goal_row(seed: u64, s: &Sample) -> Option<String> {
    let g = s.goal?;
    let d = g.delta;
    if !g.cur.iter().chain([d.nonrepro_px, d.bad_px, d.dist_mpx, d.edge_max].iter()).all(|v| v.is_finite()) {
        return None;
    }
    let xs: Vec<String> = s.x.iter().map(|v| format!("{v:.6}")).collect();
    let [repro, bad, dist, edge] = g.cur;
    Some(format!(
        "{seed}\t{}\t{}\t{}\t{}\t{repro:.8}\t{bad:.8}\t{dist:.6}\t{edge:.6}\t{}\t{}\t{:.3}\t{:.3}\t{:.6}\t{:.6}\t{}\t{}",
        s.round,
        s.cand,
        s.kind,
        xs.join("\t"),
        g.npx,
        s.dbytes,
        d.nonrepro_px,
        d.bad_px,
        d.dist_mpx,
        d.edge_max,
        u8::from(g.pass),
        u8::from(s.accepted)
    ))
}

/// 目標の学習データを読み、必須列とキーの一意性を確かめる
pub fn parse_goal(text: &str) -> Result<Vec<GoalRow>, String> {
    let need: Vec<&str> =
        GOAL_KEYS.iter().chain(FEATURE_NAMES.iter()).chain(GOAL_STATE.iter()).chain(GOAL_MEASURES.iter()).copied().collect();
    let (head, lines) = read_head(text, &need, GOAL_SCHEMA)?;
    let col = |name: &str| head.iter().position(|h| *h == name).unwrap();
    let feat_cols: Vec<usize> = FEATURE_NAMES.iter().map(|n| col(n)).collect();
    let [c_seed, c_round, c_cand, c_kind] = GOAL_KEYS.map(col);
    let [c_repro, c_bad0, c_dist0, c_edge0, c_npx] = GOAL_STATE.map(col);
    let [c_dbytes, c_nonrepro, c_bad, c_dist, c_edge, c_pass, c_acc] = GOAL_MEASURES.map(col);
    let mut rows = Vec::new();
    let mut keys = HashSet::new();
    for (ln, line) in lines.enumerate() {
        let at = |e: String| format!("{} 行目: {e}", ln + 2);
        let v: Vec<&str> = line.split('\t').collect();
        if v.len() != head.len() {
            return Err(at(format!("列数 {} (見出しは {})", v.len(), head.len())));
        }
        let num = |c: usize| {
            v[c].parse::<f64>()
                .map_err(|e| at(format!("{}: {e}", head[c])))
                .and_then(|x| if x.is_finite() { Ok(x) } else { Err(at(format!("{} が有限でない: {x}", head[c]))) })
        };
        let flag = |c: usize| match v[c] {
            "0" => Ok(false),
            "1" => Ok(true),
            a => Err(at(format!("{} は 0 か 1: {a:?}", head[c]))),
        };
        let row = GoalRow {
            seed: v[c_seed].parse().map_err(|e| at(format!("seed: {e}")))?,
            round: v[c_round].parse().map_err(|e| at(format!("round: {e}")))?,
            cand: v[c_cand].to_string(),
            kind: v[c_kind].to_string(),
            x: feat_cols.iter().map(|&c| num(c)).collect::<Result<_, _>>()?,
            dbytes: v[c_dbytes].parse().map_err(|e| at(format!("dbytes_obs: {e}")))?,
            trial: GoalTrial {
                cur: [num(c_repro)?, num(c_bad0)?, num(c_dist0)?, num(c_edge0)?],
                npx: num(c_npx)?,
                delta: GoalDelta { nonrepro_px: num(c_nonrepro)?, bad_px: num(c_bad)?, dist_mpx: num(c_dist)?, edge_max: num(c_edge)? },
                pass: flag(c_pass)?,
            },
            accepted: flag(c_acc)?,
        };
        if row.trial.npx < 1.0 {
            return Err(at(format!("npx は 1 以上: {}", row.trial.npx)));
        }
        if !keys.insert((row.seed, row.round, row.cand.clone())) {
            return Err(at(format!("キーの重複: seed={} round={} cand={}", row.seed, row.round, row.cand)));
        }
        rows.push(row);
    }
    Ok(rows)
}

/// 再実行や取り込みの照合に使う集計値
pub struct Summary {
    pub rows: usize,
    pub images: usize,
    pub accepted: usize,
    pub sum_dsse: f64,
}

pub fn summarize(rows: &[Row]) -> Summary {
    Summary {
        rows: rows.len(),
        images: rows.iter().map(|r| r.seed).collect::<HashSet<_>>().len(),
        accepted: rows.iter().filter(|r| r.accepted).count(),
        sum_dsse: rows.iter().map(|r| r.dsse).sum(),
    }
}

/// 出どころの記録に使う 64bit FNV-1a (暗号用ではない)
pub fn fnv1a(bytes: &[u8]) -> String {
    let h = bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    format!("{h:016x}")
}

/// `key<TAB>value` の行を読む (.meta ファイルとモデルの見出し)
pub fn parse_meta(text: &str) -> Vec<(String, String)> {
    text.lines().filter_map(|l| l.split_once('\t')).map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

pub fn meta_get<'a>(meta: &'a [(String, String)], key: &str) -> Option<&'a str> {
    meta.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(round: usize, cand: &str) -> Sample {
        Sample {
            round,
            cand: cand.into(),
            kind: "merge",
            x: (0..FEATURE_NAMES.len()).map(|i| i as f64 * 0.5).collect(),
            dsse: -1.25,
            dbytes: -7,
            dsse_rnd: 0.5,
            dbytes_rnd: -20,
            accepted: true,
            goal: None,
        }
    }

    fn goal_sample(round: usize, cand: &str) -> Sample {
        let delta = GoalDelta { nonrepro_px: 12.0, bad_px: -3.0, dist_mpx: 1.5, edge_max: 0.25 };
        let trial = GoalTrial { cur: [0.99, 0.001, 0.05, 1.0], npx: 25600.0, delta, pass: false };
        Sample { goal: Some(trial), accepted: false, ..sample(round, cand) }
    }

    #[test]
    fn goal_roundtrip_and_checks() {
        // 目標の指標の無い試行は行にならない
        assert!(format_goal_row(3, &sample(0, "1/2/merge:3")).is_none());
        // 輪郭が消えて輪郭のずれが無限大になった試行も行にならない
        let mut inf = goal_sample(0, "1/2/remove");
        inf.goal.as_mut().unwrap().delta.dist_mpx = f64::INFINITY;
        assert!(format_goal_row(3, &inf).is_none());
        let r0 = format_goal_row(3, &goal_sample(0, "1/2/merge:3")).unwrap();
        let r1 = format_goal_row(3, &goal_sample(1, "1/2/merge:3")).unwrap();
        let rows = parse_goal(&format!("{}\n{r0}\n{r1}\n", goal_header())).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].round, 1);
        assert_eq!(rows[0].x, sample(0, "").x);
        assert_eq!(rows[0].trial, goal_sample(0, "").goal.unwrap());
        assert_eq!((rows[0].dbytes, rows[0].accepted), (-7, false));
        // キーの重複、0/1 でない値、有限でない値、列の欠け (簡約の学習データを渡したとき)
        assert!(parse_goal(&format!("{}\n{r0}\n{r0}\n", goal_header())).unwrap_err().contains("キーの重複"));
        let bad_pass = r0.rsplitn(3, '\t').last().unwrap().to_string() + "\t2\t0";
        assert!(parse_goal(&format!("{}\n{bad_pass}\n", goal_header())).unwrap_err().contains("pass"));
        let nan = r0.replacen("\t12.000\t", "\tNaN\t", 1);
        assert!(parse_goal(&format!("{}\n{nan}\n", goal_header())).unwrap_err().contains("d_nonrepro_px"));
        let lam = format!("{}\n{}\n", header(), format_row(3, 0.05, &sample(0, "1/2/merge:3")));
        assert!(parse_goal(&lam).unwrap_err().contains("列が足りない"));
        assert!(goal_header().split('\t').collect::<HashSet<_>>().len() == goal_header().split('\t').count());
    }

    #[test]
    fn roundtrip() {
        let text = format!(
            "{}\n{}\n{}\n",
            header(),
            format_row(3, 0.05, &sample(0, "1/2/merge:3")),
            format_row(3, 0.05, &sample(1, "1/2/merge:3"))
        );
        let rows = parse(&text).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].seed, 3);
        assert_eq!(rows[0].x, sample(0, "").x);
        assert_eq!((rows[1].round, rows[1].dsse, rows[1].dbytes, rows[1].accepted), (1, -1.25, -7, true));
        assert_eq!((rows[1].dsse_rnd, rows[1].dbytes_rnd), (0.5, -20));
    }

    #[test]
    fn columns_are_read_by_name() {
        // 列の順序を入れ替えても同じ値が読める
        let text = format!("{}\n{}\n", header(), format_row(3, 0.05, &sample(0, "0/0/round")));
        let mut cols: Vec<Vec<&str>> = text.lines().map(|l| l.split('\t').collect()).collect();
        for c in &mut cols {
            c.reverse();
        }
        let rev: String = cols.iter().map(|c| c.join("\t") + "\n").collect();
        assert_eq!(parse(&rev).unwrap(), parse(&text).unwrap());
    }

    #[test]
    fn rejects_duplicate_keys() {
        let r = format_row(3, 0.05, &sample(0, "1/2/merge:3"));
        let err = parse(&format!("{}\n{r}\n{r}\n", header())).unwrap_err();
        assert!(err.contains("キーの重複"), "{err}");
    }

    #[test]
    fn header_names_are_unique() {
        let h = header();
        let cols: Vec<&str> = h.split('\t').collect();
        let set: HashSet<&str> = cols.iter().copied().collect();
        assert_eq!(set.len(), cols.len(), "{h}");
        let err = parse("seed\tseed\n1\t1\n").unwrap_err();
        assert!(err.contains("同じ列名"), "{err}");
    }

    #[test]
    fn rejects_bad_values() {
        let good = format_row(3, 0.05, &sample(0, "1/2/merge:3"));
        let bad_acc = good.rsplit_once('\t').unwrap().0.to_string() + "\t2";
        let err = parse(&format!("{}\n{bad_acc}\n", header())).unwrap_err();
        assert!(err.contains("accepted"), "{err}");
        let bad_lambda = good.replacen("\t0.05\t", "\tNaN\t", 1);
        let err = parse(&format!("{}\n{bad_lambda}\n", header())).unwrap_err();
        assert!(err.contains("lambda"), "{err}");
    }

    #[test]
    fn rejects_missing_columns() {
        let err = parse("img\tdsse\n0\t1.0\n").unwrap_err();
        assert!(err.contains("列が足りない"), "{err}");
    }
}
