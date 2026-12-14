//! MPS format reader and writer (fixed and free dialects).
//!
//! MPS is a column-oriented archival format. Comment lines begin with `*` in
//! column 1 and blank lines are ignored. Section headers start in column 1;
//! data lines are indented.
//!
//! # Free vs. Fixed Format
//!
//! - [`MpsFormat::Free`] (default): fields are separated by whitespace and
//!   names may not contain spaces.
//! - [`MpsFormat::Fixed`]: fields occupy fixed 1-based column spans
//!   `2–3`, `5–12`, `15–22`, `25–36`, `40–47`, and `50–61`, allowing spaces
//!   inside names.
//!
//! # Supported Sections
//!
//! | Section | Notes |
//! |---|---|
//! | `NAME` | Optional model name |
//! | `OBJSENSE` | Optional direction (`MIN`/`MINIMIZE` or `MAX`/`MAXIMIZE`, same or next line; default minimize) |
//! | `ROWS` | `N` (free; first `N` row is the objective), `L` (`<=`), `G` (`>=`), `E` (`=`) |
//! | `COLUMNS` | Matrix & objective entries; integer blocks bracketed by `'MARKER' 'INTORG'` / `'INTEND'` |
//! | `RHS` | Right-hand sides (first vector used; entry on objective row is the *negated* constant) |
//! | `RANGES` | Optional range widths turning `L`/`G`/`E` rows into double-bounded rows (first vector used) |
//! | `BOUNDS` | `LO` (lower), `UP` (upper), `FX` (fixed), `FR` (free), `MI` (`-inf`), `PL` (`+inf`), `BV` (binary), `LI`/`UI` (integer lower/upper); first vector used |
//! | `QUADOBJ` / `QMATRIX` | Optional quadratic objective Hessian entries (`col1 col2 value`) |
//! | `ENDATA` | Terminates the document |
//!
//! # Example
//!
//! ```
//! use feasible::io::{MpsFormat, mps};
//! use feasible::Options;
//!
//! let src = "\
//! * Minimal free-MPS LP
//! NAME DEMO
//! ROWS
//!  N obj
//!  L c1
//! COLUMNS
//!  x obj -2 c1 1
//! RHS
//!  RHS c1 4
//! ENDATA
//! ";
//!
//! let model = mps::parse(src, MpsFormat::Free)?;
//! let sol = model.solve(&Options::default())?.into_optimal().unwrap();
//! assert!((sol.objective() - (-8.0)).abs() < 1e-9);
//! # Ok::<(), feasible::Error>(())
//! ```

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use super::{Bnd, classify};
use super::{Error, fmt_num, parse_err};
use crate::model::Model;
use crate::problem::{LinExpr, Names, Problem, Sense, SosKind, Var};

/// MPS dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MpsFormat {
    /// Fixed (card image) format: fields at fixed columns, names may contain spaces.
    Fixed,
    /// Free format: whitespace-separated fields, names without spaces.
    #[default]
    Free,
}

#[derive(Clone, Copy, PartialEq)]
enum Section {
    None,
    ObjSense,
    Rows,
    Columns,
    Rhs,
    Ranges,
    Bounds,
    QuadObj,
    QMatrix,
    QcMatrix(usize, bool),
    Sos,
    Indicators,
}

struct RowInfo {
    kind: char,
    rhs: f64,
    range: Option<f64>,
}

struct ColInfo {
    name: String,
    obj: Vec<f64>,
    coefs: Vec<(usize, f64)>,
    int: bool,
    lb: f64,
    ub: f64,
    lb_set: bool,
    ub_set: bool,
}

/// Split a fixed-format data line into its six fields (handling `$` inline comments).
fn fixed_fields(line: &str) -> Vec<String> {
    const SPANS: [(usize, usize); 6] = [(1, 3), (4, 12), (14, 22), (24, 36), (39, 47), (49, 61)];
    let chars: Vec<char> = line.chars().collect();
    let mut fields: Vec<String> = SPANS
        .iter()
        .map(|&(a, b)| {
            if a >= chars.len() {
                String::new()
            } else {
                chars[a..b.min(chars.len())].iter().collect::<String>().trim().to_string()
            }
        })
        .collect();
    if fields[0].starts_with('$') || fields[1].starts_with('$') {
        for f in &mut fields {
            f.clear();
        }
    } else if fields[2].starts_with('$') {
        for f in &mut fields[2..] {
            f.clear();
        }
    } else if fields[4].starts_with('$') {
        for f in &mut fields[4..] {
            f.clear();
        }
    }
    fields
}

/// Parse an MPS document.
pub fn parse(text: &str, format: MpsFormat) -> Result<Model, Error> {
    let (prob, names) = parse_problem(text, format)?;
    Ok(Model::from_parts(prob, names))
}

pub(crate) fn parse_problem(text: &str, format: MpsFormat) -> Result<(Problem, Names), Error> {
    parse_with(text, format, &mut Default::default())
}

pub(super) fn parse_with(
    text: &str,
    format: MpsFormat,
    numbers: &mut super::numbers::Numbers,
) -> Result<(Problem, Names), Error> {
    let mut name = String::new();
    let mut dir = Sense::Minimize;
    let mut obj_row: Option<String> = None;
    let mut row_ix: HashMap<String, usize> = HashMap::new();
    let mut rows: Vec<(String, RowInfo)> = Vec::new();
    let mut col_ix: HashMap<String, usize> = HashMap::new();
    let mut cols: Vec<ColInfo> = Vec::new();
    let mut obj_const = 0.0;
    let mut in_int = false;
    let mut rhs_set: Option<String> = None;
    let mut rng_set: Option<String> = None;
    let mut bnd_set: Option<String> = None;
    let mut quad_entries: Vec<(usize, usize, f64)> = Vec::new();
    let mut qmatrix_seen: HashSet<(usize, usize)> = HashSet::new();
    let mut qc_rows: HashMap<usize, Vec<(usize, usize, f64)>> = HashMap::new();
    let mut qc_seen: HashSet<(usize, usize, usize)> = HashSet::new();
    let mut sos_sets: Vec<(SosKind, Vec<(usize, f64)>)> = Vec::new();
    let mut ind_rows: HashMap<usize, (usize, bool)> = HashMap::new();
    let mut section = Section::None;
    let mut ended = false;

    let raw_num = |s: &str, ln: usize| -> Result<f64, Error> {
        match s.parse::<f64>() {
            Ok(v) if v.is_finite() => Ok(v),
            _ => parse_err(ln, format!("invalid number '{s}'")),
        }
    };

    let strict = numbers.strict;
    let num = |s: &str, ln: usize| {
        let v = raw_num(s, ln)?;
        super::numbers::Numbers::check(strict, s, v)?;
        Ok::<_, Error>(v)
    };
    for (idx, raw) in text.lines().enumerate() {
        let ln = idx + 1;
        let line = raw.trim_end();
        if line.trim().is_empty() || line.starts_with('*') {
            continue;
        }
        if !line.starts_with(|c: char| c.is_whitespace()) {
            if section == Section::ObjSense
                && let Ok(s) = parse_sense(line.trim(), ln)
            {
                dir = s;
                section = Section::None;
                continue;
            }
            // section header
            let mut it = line.split_whitespace();
            let head = it.next().unwrap().to_ascii_uppercase();
            let rest: Vec<&str> = it.collect();
            section = match head.as_str() {
                "NAME" => {
                    name = match format {
                        MpsFormat::Free => rest.join(" "),
                        MpsFormat::Fixed => line.chars().skip(14).collect::<String>().trim().to_string(),
                    };
                    if name.is_empty() {
                        name = rest.join(" ");
                    }
                    Section::None
                }
                "OBJSENSE" => {
                    if let Some(s) = rest.first() {
                        dir = parse_sense(s, ln)?;
                        Section::None
                    } else {
                        Section::ObjSense
                    }
                }
                "ROWS" => Section::Rows,
                "COLUMNS" => Section::Columns,
                "RHS" => Section::Rhs,
                "RANGES" => Section::Ranges,
                "BOUNDS" => Section::Bounds,
                "QUADOBJ" => Section::QuadObj,
                "QMATRIX" => Section::QMatrix,
                "QCMATRIX" | "QSECTION" => {
                    let rname = rest.first().copied().unwrap_or("");
                    let Some(&ri) = row_ix.get(rname) else {
                        return parse_err(ln, format!("unknown row '{rname}' in {head}"));
                    };
                    Section::QcMatrix(ri, head == "QSECTION")
                }
                "SOS" => Section::Sos,
                "INDICATORS" => Section::Indicators,
                "ENDATA" => {
                    ended = true;
                    break;
                }
                other => return parse_err(ln, format!("unknown section '{other}'")),
            };
            continue;
        }

        // integer markers (both formats)
        if section == Section::Columns && line.contains("'MARKER'") {
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.iter().any(|t| t.eq_ignore_ascii_case("'INTORG'")) {
                in_int = true;
            } else if toks.iter().any(|t| t.eq_ignore_ascii_case("'INTEND'")) {
                in_int = false;
            } else {
                return parse_err(ln, "invalid MARKER line");
            }
            continue;
        }

        let fixed_buf: Vec<String>;
        let f: Vec<&str> = match format {
            MpsFormat::Fixed => {
                fixed_buf = fixed_fields(line);
                if fixed_buf.iter().all(String::is_empty) {
                    continue;
                }
                fixed_buf.iter().map(String::as_str).collect()
            }
            MpsFormat::Free => {
                let v: Vec<&str> = line.split_whitespace().take_while(|t| !t.starts_with('$')).collect();
                if v.is_empty() {
                    continue;
                }
                v
            }
        };
        let field = |i: usize| f.get(i).copied().unwrap_or("");

        match section {
            Section::None => return parse_err(ln, "data line outside of a section"),
            Section::ObjSense => {
                dir = parse_sense(line.trim(), ln)?;
                section = Section::None;
            }
            Section::Rows => {
                let (kind, rname) = (field(0), field(1));
                let kind = kind.to_ascii_uppercase();
                let k = match kind.as_str() {
                    "N" | "L" | "G" | "E" => kind.chars().next().unwrap(),
                    _ => return parse_err(ln, format!("invalid row type '{kind}'")),
                };
                if rname.is_empty() {
                    return parse_err(ln, "missing row name");
                }
                if k == 'N' && obj_row.is_none() {
                    obj_row = Some(rname.to_string());
                    continue;
                }
                if row_ix.contains_key(rname) || obj_row.as_deref() == Some(rname) {
                    return parse_err(ln, format!("duplicate row '{rname}'"));
                }
                row_ix.insert(rname.to_string(), rows.len());
                rows.push((rname.to_string(), RowInfo { kind: k, rhs: 0.0, range: None }));
            }
            Section::Columns => {
                let fs: &[&str] = match format {
                    MpsFormat::Fixed => &f[1..6],
                    MpsFormat::Free => &f,
                };
                let cname = fs.first().copied().unwrap_or("");
                if cname.is_empty() {
                    return parse_err(ln, "missing column name");
                }
                let j = match col_ix.get(cname) {
                    Some(&j) if j == cols.len() - 1 => j,
                    Some(_) => return parse_err(ln, format!("column '{cname}' is not contiguous")),
                    None => {
                        col_ix.insert(cname.to_string(), cols.len());
                        cols.push(ColInfo {
                            name: cname.to_string(),
                            obj: Default::default(),
                            coefs: Vec::new(),
                            int: in_int,
                            lb: 0.0,
                            ub: f64::INFINITY,
                            lb_set: false,
                            ub_set: false,
                        });
                        cols.len() - 1
                    }
                };
                for pair in fs[1..].chunks(2) {
                    if pair.iter().all(|s| s.is_empty()) {
                        continue;
                    }
                    if pair.len() != 2 || pair[1].is_empty() {
                        return parse_err(ln, "row name without value");
                    }
                    let v = num(pair[1], ln)?;
                    if obj_row.as_deref() == Some(pair[0]) {
                        cols[j].obj.push(v);
                    } else if let Some(&i) = row_ix.get(pair[0]) {
                        cols[j].coefs.push((i, v));
                    } else {
                        return parse_err(ln, format!("unknown row '{}'", pair[0]));
                    }
                }
            }
            Section::Rhs | Section::Ranges => {
                let (set, pairs): (&str, &[&str]) = match format {
                    MpsFormat::Fixed => (field(1), &f[2..6]),
                    MpsFormat::Free => {
                        if f.len() % 2 == 1 {
                            (field(0), &f[1..])
                        } else {
                            ("", &f)
                        }
                    }
                };
                let chosen = if section == Section::Rhs { &mut rhs_set } else { &mut rng_set };
                match chosen {
                    None => *chosen = Some(set.to_string()),
                    Some(_) if format == MpsFormat::Free && set.is_empty() => {}
                    Some(s) if s != set => continue,
                    _ => {}
                }
                for pair in pairs.chunks(2) {
                    if pair.iter().all(|s| s.is_empty()) {
                        continue;
                    }
                    if pair.len() != 2 || pair[1].is_empty() {
                        return parse_err(ln, "row name without value");
                    }
                    let v = raw_num(pair[1], ln)?;
                    if obj_row.as_deref() == Some(pair[0]) {
                        super::numbers::Numbers::check(strict, pair[1], v)?;
                        if section == Section::Rhs {
                            obj_const = -v;
                        } else {
                            return parse_err(ln, "range on objective row");
                        }
                        continue;
                    }
                    let Some(&i) = row_ix.get(pair[0]) else {
                        return parse_err(ln, format!("unknown row '{}'", pair[0]));
                    };
                    if section == Section::Rhs {
                        numbers.token(i, pair[1], v)?;
                        rows[i].1.rhs = v;
                    } else {
                        numbers.range(i, pair[1], v)?;
                        if rows[i].1.kind == 'N' {
                            return parse_err(ln, "range on free row");
                        }
                        rows[i].1.range = Some(v);
                    }
                }
            }
            Section::Bounds => {
                let typ = field(0).to_ascii_uppercase();
                let known_no_val = matches!(typ.as_str(), "FR" | "MI" | "PL" | "BV");
                let needs_value = !known_no_val;
                let (set, cname, val): (&str, &str, &str) = match format {
                    MpsFormat::Fixed => (field(1), field(2), field(3)),
                    MpsFormat::Free => match (f.len(), needs_value) {
                        (4, _) => (field(1), field(2), field(3)),
                        (3, true) => ("", field(1), field(2)),
                        (3, false) => {
                            if (bnd_set.as_deref() == Some("") || !col_ix.contains_key(field(2)))
                                && col_ix.contains_key(field(1))
                                && field(2).parse::<f64>().is_ok()
                            {
                                ("", field(1), "")
                            } else {
                                (field(1), field(2), "")
                            }
                        }
                        (2, false) => ("", field(1), ""),
                        _ => return parse_err(ln, "invalid BOUNDS line"),
                    },
                };
                match &bnd_set {
                    None => bnd_set = Some(set.to_string()),
                    Some(_) if format == MpsFormat::Free && set.is_empty() => {}
                    Some(s) if s != set => continue,
                    _ => {}
                }
                if !matches!(typ.as_str(), "UP" | "UI" | "LO" | "LI" | "FX" | "FR" | "MI" | "PL" | "BV") {
                    return parse_err(ln, format!("unsupported bound type '{typ}'"));
                }
                let Some(&j) = col_ix.get(cname) else {
                    return parse_err(ln, format!("unknown column '{cname}'"));
                };
                let v = if needs_value && !strict {
                    raw_num(val, ln)?
                } else if needs_value || !val.is_empty() {
                    num(val, ln)?
                } else {
                    0.0
                };
                let c = &mut cols[j];
                let source = if needs_value && !strict { numbers.source(val, v)? } else { None };
                match typ.as_str() {
                    "UP" | "UI" => {
                        numbers.column(j, false, source);
                        c.ub = v;
                        c.ub_set = true;
                        if v < 0.0 && c.lb == 0.0 && !c.lb_set {
                            c.lb = f64::NEG_INFINITY;
                        }
                        if typ == "UI" {
                            c.int = true;
                        }
                    }
                    "LO" | "LI" => {
                        numbers.column(j, true, source);
                        c.lb = v;
                        c.lb_set = true;
                        if typ == "LI" {
                            c.int = true;
                            if !c.ub_set {
                                c.ub = f64::INFINITY;
                                c.ub_set = true;
                            }
                        }
                    }
                    "FX" => {
                        numbers.column(j, true, source.clone());
                        numbers.column(j, false, source);
                        c.lb = v;
                        c.ub = v;
                        c.lb_set = true;
                        c.ub_set = true;
                    }
                    "FR" => {
                        numbers.column(j, true, None);
                        numbers.column(j, false, None);
                        c.lb = f64::NEG_INFINITY;
                        c.ub = f64::INFINITY;
                        c.lb_set = true;
                        c.ub_set = true;
                    }
                    // The lower bound alone, as the format is now read and documented; the
                    // first MPS readers also set the upper bound to zero.
                    "MI" => {
                        numbers.column(j, true, None);
                        c.lb = f64::NEG_INFINITY;
                        c.lb_set = true;
                    }
                    "PL" => {
                        numbers.column(j, false, None);
                        c.ub = f64::INFINITY;
                        c.ub_set = true;
                    }
                    "BV" => {
                        numbers.column(j, true, None);
                        numbers.column(j, false, None);
                        c.int = true;
                        c.lb = 0.0;
                        c.ub = 1.0;
                        c.lb_set = true;
                        c.ub_set = true;
                    }
                    other => return parse_err(ln, format!("unsupported bound type '{other}'")),
                }
            }
            Section::QuadObj | Section::QMatrix => {
                let fs: &[&str] = match format {
                    MpsFormat::Fixed => &f[1..6],
                    MpsFormat::Free => &f,
                };
                let c1 = fs.first().copied().unwrap_or("");
                if c1.is_empty() {
                    return parse_err(ln, "missing column name in quadratic section");
                }
                let Some(&i) = col_ix.get(c1) else {
                    return parse_err(ln, format!("unknown column '{c1}'"));
                };
                for pair in fs[1..].chunks(2) {
                    if pair.iter().all(|s| s.is_empty()) {
                        continue;
                    }
                    if pair.len() != 2 || pair[1].is_empty() {
                        return parse_err(ln, "column name without value in quadratic section");
                    }
                    let Some(&j) = col_ix.get(pair[0]) else {
                        return parse_err(ln, format!("unknown column '{}'", pair[0]));
                    };
                    let v = num(pair[1], ln)?;
                    if v == 0.0 {
                        continue;
                    }
                    let (a, b) = if i <= j { (i, j) } else { (j, i) };
                    if section == Section::QMatrix && !qmatrix_seen.insert((a, b)) {
                        continue;
                    }
                    quad_entries.push((a, b, v));
                }
            }
            Section::QcMatrix(ri, half_scaled) => {
                let fs: &[&str] = match format {
                    MpsFormat::Fixed => &f[1..6],
                    MpsFormat::Free => &f,
                };
                let c1 = fs.first().copied().unwrap_or("");
                if c1.is_empty() {
                    return parse_err(ln, "missing column name in QCMATRIX");
                }
                let Some(&i) = col_ix.get(c1) else {
                    return parse_err(ln, format!("unknown column '{c1}'"));
                };
                for pair in fs[1..].chunks(2) {
                    if pair.iter().all(|s| s.is_empty()) {
                        continue;
                    }
                    if pair.len() != 2 || pair[1].is_empty() {
                        return parse_err(ln, "column name without value in QCMATRIX");
                    }
                    let Some(&j) = col_ix.get(pair[0]) else {
                        return parse_err(ln, format!("unknown column '{}'", pair[0]));
                    };
                    let v = num(pair[1], ln)?;
                    if v == 0.0 {
                        continue;
                    }
                    let (a, b) = if i <= j { (i, j) } else { (j, i) };
                    if !qc_seen.insert((ri, a, b)) {
                        continue;
                    }
                    // `QCMATRIX` gives `x^T M x` (so `(i,i)` is `M_ii`, `(i,j)+(j,i)` is `2 M_ij`),
                    // while `QSECTION` gives `0.5 * x^T Q x`. `try_add_quad_constr` expects `coef * x_i * x_j`.
                    let coef = match (half_scaled, a == b) {
                        (false, true) => v,
                        (false, false) => 2.0 * v,
                        (true, true) => 0.5 * v,
                        (true, false) => v,
                    };
                    qc_rows.entry(ri).or_default().push((a, b, coef));
                }
            }
            Section::Sos => {
                let typ = field(0).to_ascii_uppercase();
                if typ == "S1" || typ == "S2" {
                    let kind = if typ == "S1" { SosKind::Sos1 } else { SosKind::Sos2 };
                    sos_sets.push((kind, Vec::new()));
                } else {
                    let Some((_, members)) = sos_sets.last_mut() else {
                        return parse_err(ln, "SOS member before S1/S2 header");
                    };
                    let cname = if format == MpsFormat::Fixed { field(2) } else { field(0) };
                    let w_str = if format == MpsFormat::Fixed { field(3) } else { field(1) };
                    let Some(&j) = col_ix.get(cname) else {
                        return parse_err(ln, format!("unknown SOS column '{cname}'"));
                    };
                    let w = if w_str.is_empty() { (members.len() + 1) as f64 } else { num(w_str, ln)? };
                    members.push((j, w));
                }
            }
            Section::Indicators => {
                let tag = field(0).to_ascii_uppercase();
                if tag != "IF" {
                    return parse_err(ln, format!("unsupported indicator type '{tag}' (expected IF)"));
                }
                let rname = field(1);
                let cname = field(2);
                let v_str = field(3);
                let Some(&ri) = row_ix.get(rname) else {
                    return parse_err(ln, format!("unknown indicator row '{rname}'"));
                };
                let Some(&ci) = col_ix.get(cname) else {
                    return parse_err(ln, format!("unknown indicator binary column '{cname}'"));
                };
                let aval = if v_str.is_empty() { 1.0 } else { num(v_str, ln)? };
                let active_val = if (aval - 1.0).abs() == 0.0 {
                    true
                } else if aval == 0.0 {
                    false
                } else {
                    return parse_err(ln, "indicator active value must be 0 or 1");
                };
                ind_rows.insert(ri, (ci, active_val));
            }
        }
    }
    if !ended {
        return parse_err(text.lines().count(), "missing ENDATA");
    }

    // build the model
    let mut p = Problem::new(dir);
    let mut nm = Names::default();
    if !name.is_empty() {
        nm.name = Some(name);
    }
    if let Some(o) = &obj_row {
        nm.obj_name = Some(o.clone());
    }
    p.set_obj_offset(obj_const);
    // Partition rows into standard linear rows vs QCMATRIX / INDICATORS rows.
    let mut row_bounds = Vec::with_capacity(rows.len());
    let mut lin_row_map = vec![usize::MAX; rows.len()];
    for (ri, (rname, info)) in rows.iter().enumerate() {
        let r = info.rhs;
        let (l, u) = match (info.kind, info.range) {
            ('N', _) => (f64::NEG_INFINITY, f64::INFINITY),
            ('L', None) => (f64::NEG_INFINITY, r),
            ('G', None) => (r, f64::INFINITY),
            ('E', None) => (r, r),
            ('L', Some(rg)) => (numbers.add(r, -rg.abs())?, r),
            ('G', Some(rg)) => (r, numbers.add(r, rg.abs())?),
            ('E', Some(rg)) if rg >= 0.0 => (r, numbers.add(r, rg)?),
            ('E', Some(rg)) => (numbers.add(r, rg)?, r),
            _ => unreachable!(),
        };
        if l.is_nan() || u.is_nan() || l == f64::INFINITY || u == f64::NEG_INFINITY || l > u {
            return parse_err(0, format!("invalid bounds on row '{rname}'"));
        }
        row_bounds.push((l, u));
        if !qc_rows.contains_key(&ri) && !ind_rows.contains_key(&ri) {
            let c = p.add_constr(LinExpr::new(), (l, u));
            lin_row_map[ri] = c.0;
            if info.kind != 'N' {
                numbers.mps_row(ri, c.0, info.kind, r, info.range.is_some())?;
            }
            nm.constr_names.insert(c.0, rname.clone());
        }
    }
    let mut special_row_terms: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
    for mut c in cols {
        // (an integer column with no upper bound is binary, unless `MI` opened it below)
        if c.int && !c.ub_set && c.lb <= 1.0 && c.lb != f64::NEG_INFINITY {
            c.ub = 1.0;
        }
        if c.lb > c.ub {
            return parse_err(0, format!("column '{}' has lower bound above upper bound", c.name));
        }
        let mut coefs = c.coefs;
        coefs.sort_unstable_by_key(|&(i, _)| i);
        if let Some(w) = coefs.windows(2).find(|w| w[0].0 == w[1].0) {
            return parse_err(0, format!("duplicate coefficient in row '{}'", rows[w[0].0].0));
        }
        coefs.retain(|&(_, a)| a != 0.0);
        let obj = numbers.sum(c.obj.iter().copied())?.value();
        if !obj.is_finite() {
            return parse_err(0, format!("non-finite objective coefficient on '{}'", c.name));
        }
        let v = if c.int { p.add_int_var((c.lb, c.ub), obj) } else { p.add_var((c.lb, c.ub), obj) };
        let mut mapped_coefs = Vec::with_capacity(coefs.len());
        for (ri, a) in coefs {
            let mi = lin_row_map[ri];
            if mi != usize::MAX {
                mapped_coefs.push((mi, a));
            } else {
                special_row_terms.entry(ri).or_default().push((v.0, a));
            }
        }
        p.cols[v.0].coefs = mapped_coefs;
        nm.var_names.insert(v.0, c.name);
    }
    for (i, j, q) in quad_entries {
        if let Err(msg) = p.try_add_hessian_entry(Var(i), Var(j), q) {
            return parse_err(0, msg);
        }
    }
    let mut qc_indices: Vec<usize> = qc_rows.keys().copied().collect();
    qc_indices.sort_unstable();
    for ri in qc_indices {
        let qraw = &qc_rows[&ri];
        let (lo, hi) = row_bounds[ri];
        if lo.is_finite() && hi.is_finite() {
            return parse_err(0, format!("quadratic row '{}' cannot be an equality or ranged row", rows[ri].0));
        }
        let mut lin_e = LinExpr::new();
        if let Some(lt) = special_row_terms.get(&ri) {
            for &(j, a) in lt {
                lin_e.add_term(Var(j), a);
            }
        }
        let (qv, le, rhs) = if hi.is_finite() {
            let qv: Vec<(Var, Var, f64)> = qraw.iter().map(|&(u, v, c)| (Var(u), Var(v), c)).collect();
            (qv, lin_e, hi)
        } else {
            let qv: Vec<(Var, Var, f64)> = qraw.iter().map(|&(u, v, c)| (Var(u), Var(v), -c)).collect();
            (qv, -lin_e, -lo)
        };
        if let Err(msg) = p.try_add_quad_constr(&qv, le, rhs) {
            return parse_err(0, msg);
        }
    }
    let mut ind_indices: Vec<usize> = ind_rows.keys().copied().collect();
    ind_indices.sort_unstable();
    for ri in ind_indices {
        if qc_rows.contains_key(&ri) {
            return parse_err(0, "indicator row cannot also have a QCMATRIX");
        }
        let (bcol, active_val) = ind_rows[&ri];
        let mut lin_e = LinExpr::new();
        if let Some(lt) = special_row_terms.get(&ri) {
            for &(j, a) in lt {
                lin_e.add_term(Var(j), a);
            }
        }
        if let Err(msg) = p.try_add_indicator(Var(bcol), active_val, lin_e, row_bounds[ri]) {
            return parse_err(0, msg);
        }
    }
    for (kind, members) in sos_sets {
        let mv: Vec<(Var, f64)> = members.into_iter().map(|(j, w)| (Var(j), w)).collect();
        if let Err(msg) = p.try_add_sos(kind, &mv) {
            return parse_err(0, msg);
        }
    }
    Ok((p, nm))
}

fn parse_sense(s: &str, ln: usize) -> Result<Sense, Error> {
    match s.to_ascii_uppercase().as_str() {
        "MAX" | "MAXIMIZE" => Ok(Sense::Maximize),
        "MIN" | "MINIMIZE" => Ok(Sense::Minimize),
        other => parse_err(ln, format!("invalid objective sense '{other}'")),
    }
}

/// Names used when writing: the stored name if usable and not taken, else a
/// generated one (`prefix` and a number) that no other name uses.
fn names(stored: impl Iterator<Item = Option<String>>, prefix: char, fixed: bool) -> Vec<String> {
    let stored: Vec<Option<String>> = stored.collect();
    let mut used = std::collections::HashSet::with_capacity(stored.len());
    let keep: Vec<Option<&str>> =
        stored.iter().map(|s| s.as_deref().filter(|n| writable_name(n, fixed) && used.insert(n.to_string()))).collect();
    let mut next = 1usize;
    keep.iter()
        .enumerate()
        .map(|(i, s)| match s {
            Some(s) => s.to_string(),
            None => {
                let mut cand = format!("{prefix}{}", i + 1);
                while !used.insert(cand.clone()) {
                    cand = format!("{prefix}{next}");
                    next += 1;
                }
                cand
            }
        })
        .collect()
}

/// Whether `s` can be written as a name in MPS (`fixed`: in fixed MPS).
pub(super) fn writable_name(s: &str, fixed: bool) -> bool {
    !s.is_empty()
        && !s.contains(char::is_whitespace)
        && !s.starts_with('$')
        && !s.eq_ignore_ascii_case("'MARKER'")
        && (!fixed || s.chars().count() <= 8)
}

fn fixed_num(v: f64) -> String {
    let s = fmt_num(v);
    if s.len() <= 12 {
        return s;
    }
    for prec in (0..12).rev() {
        let s = format!("{v:.prec$e}");
        if s.len() <= 12 {
            return s;
        }
    }
    s
}

struct Writer {
    out: String,
    fixed: bool,
}

impl Writer {
    /// Write a data line with fields 1-6 (type code, then up to five fields).
    fn line(&mut self, fields: &[&str]) {
        if self.fixed {
            let mut l = String::new();
            let mut char_len = 0usize;
            const STARTS: [usize; 6] = [1, 4, 14, 24, 39, 49];
            for (k, fv) in fields.iter().enumerate() {
                if fv.is_empty() {
                    continue;
                }
                while char_len < STARTS[k] {
                    l.push(' ');
                    char_len += 1;
                }
                l.push_str(fv);
                char_len += fv.chars().count();
            }
            self.out.push_str(l.trim_end());
        } else {
            for fv in fields.iter().filter(|f| !f.is_empty()) {
                self.out.push(' ');
                self.out.push_str(fv);
            }
        }
        self.out.push('\n');
    }

    fn num(&self, v: f64) -> String {
        if self.fixed { fixed_num(v) } else { fmt_num(v) }
    }
}

/// Serialize a problem in MPS format.
pub fn to_string(p: &Model, format: MpsFormat) -> String {
    p.to_mps_string(format)
}

pub(crate) fn write_problem(p: &Problem, nm: &Names, format: MpsFormat) -> String {
    let with_cone_bounds = p.with_cone_signs_as_bounds();
    let p = with_cone_bounds.as_ref().unwrap_or(p);
    let fixed = format == MpsFormat::Fixed;
    let rnames = names((0..p.num_constrs()).map(|i| nm.constr_names.get(&i).cloned()), 'R', fixed);
    let cnames = names((0..p.num_vars()).map(|j| nm.var_names.get(&j).cloned()), 'C', fixed);
    let rname_set: HashSet<&str> = rnames.iter().map(String::as_str).collect();
    let mut obj = nm.obj_name.as_deref().filter(|s| !s.is_empty()).unwrap_or("OBJ").to_string();
    if (fixed && obj.chars().count() > 8)
        || obj.contains(char::is_whitespace)
        || obj.starts_with('$')
        || obj.eq_ignore_ascii_case("'MARKER'")
        || rname_set.contains(obj.as_str())
    {
        obj = "OBJ".to_string();
        let mut k = 0usize;
        while rname_set.contains(obj.as_str()) {
            obj = if fixed && k >= 100_000 { format!("O{k}") } else { format!("OBJ{k}") };
            k += 1;
        }
    }

    let mut split_upper: Vec<Option<String>> = vec![None; p.num_constrs()];
    let mut used_rnames: HashSet<String> = rnames.iter().cloned().collect();
    used_rnames.insert(obj.clone());
    let mut next_split = 1usize;
    for i in 0..p.num_constrs() {
        if let Bnd::Double(l, u) = classify(p.rows[i].lb, p.rows[i].ub)
            && !(u - l).is_finite()
        {
            let mut cand = format!("U{next_split}");
            while !used_rnames.insert(cand.clone()) {
                next_split += 1;
                cand = format!("U{next_split}");
            }
            next_split += 1;
            split_upper[i] = Some(cand);
        }
    }

    // Allocate unique row names for quadratic constraints and indicator rows.
    let mut qc_rnames = Vec::with_capacity(p.qconstrs.len());
    for k in 0..p.qconstrs.len() {
        let mut cand = format!("QC{}", k + 1);
        while !used_rnames.insert(cand.clone()) {
            next_split += 1;
            cand = format!("Q{next_split}");
        }
        qc_rnames.push(cand);
    }
    let mut ind_rnames = Vec::with_capacity(p.indicators.len());
    for k in 0..p.indicators.len() {
        let mut cand = format!("IN{}", k + 1);
        while !used_rnames.insert(cand.clone()) {
            next_split += 1;
            cand = format!("I{next_split}");
        }
        ind_rnames.push(cand);
    }

    let mut col_extra_rows: Vec<Vec<(String, f64)>> = vec![Vec::new(); p.num_vars()];
    for (qi, qc) in p.qconstrs.iter().enumerate() {
        for &(j, a) in &qc.lin {
            col_extra_rows[j].push((qc_rnames[qi].clone(), a));
        }
    }
    for (ii, ind) in p.indicators.iter().enumerate() {
        for &(j, a) in &ind.terms {
            col_extra_rows[j].push((ind_rnames[ii].clone(), a));
        }
    }

    let mut w = Writer { out: String::new(), fixed };
    let _ = writeln!(w.out, "* Problem written by feasible");
    let prob_name: String =
        nm.name.as_deref().unwrap_or("").chars().map(|c| if c == '\n' || c == '\r' { ' ' } else { c }).collect();
    let _ = writeln!(w.out, "NAME          {prob_name}");
    if p.sense() == Sense::Maximize {
        w.out.push_str("OBJSENSE\n    MAX\n");
    }
    w.out.push_str("ROWS\n");
    w.line(&["N", &obj]);
    for i in 0..p.num_constrs() {
        let t = match classify(p.rows[i].lb, p.rows[i].ub) {
            Bnd::Free => "N",
            Bnd::Lower(_) | Bnd::Double(..) => "G",
            Bnd::Upper(_) => "L",
            Bnd::Fixed(_) => "E",
        };
        w.line(&[t, &rnames[i]]);
        if let Some(ref u_name) = split_upper[i] {
            w.line(&["L", u_name]);
        }
    }
    for qr in &qc_rnames {
        w.line(&["L", qr]);
    }
    for (ii, ind) in p.indicators.iter().enumerate() {
        let t = match classify(ind.lb, ind.ub) {
            Bnd::Free => "N",
            Bnd::Lower(_) | Bnd::Double(..) => "G",
            Bnd::Upper(_) => "L",
            Bnd::Fixed(_) => "E",
        };
        w.line(&[t, &ind_rnames[ii]]);
    }

    w.out.push_str("COLUMNS\n");
    let mut in_int = false;
    let mut marker = 0;
    let mut entries: Vec<(&str, f64)> = Vec::new();
    for j in 0..p.num_vars() {
        let is_int = p.cols[j].integer;
        if is_int != in_int {
            let tag = if is_int { "'INTORG'" } else { "'INTEND'" };
            let mname = format!("M{marker}");
            marker += 1;
            w.line(&["", &mname, "'MARKER'", "", tag]);
            in_int = is_int;
        }
        entries.clear();
        if p.cols[j].obj != 0.0 {
            entries.push((&obj, p.cols[j].obj));
        }
        for &(i, a) in &p.cols[j].coefs {
            entries.push((&rnames[i], a));
            if let Some(ref u_name) = split_upper[i] {
                entries.push((u_name, a));
            }
        }
        for (er, ea) in &col_extra_rows[j] {
            entries.push((er.as_str(), *ea));
        }
        if entries.is_empty() {
            entries.push((&obj, 0.0));
        }
        for chunk in entries.chunks(2) {
            let v0 = w.num(chunk[0].1);
            match chunk.get(1) {
                Some(&(r1, a1)) => {
                    let v1 = w.num(a1);
                    w.line(&["", &cnames[j], chunk[0].0, &v0, r1, &v1]);
                }
                None => w.line(&["", &cnames[j], chunk[0].0, &v0]),
            }
        }
    }
    if in_int {
        w.line(&["", &format!("M{marker}"), "'MARKER'", "", "'INTEND'"]);
    }

    w.out.push_str("RHS\n");
    if p.obj_offset() != 0.0 {
        let v = w.num(-p.obj_offset());
        w.line(&["", "RHS", &obj, &v]);
    }
    let mut ranges = Vec::new();
    for i in 0..p.num_constrs() {
        let (rhs, range) = match classify(p.rows[i].lb, p.rows[i].ub) {
            Bnd::Free => continue,
            Bnd::Lower(v) | Bnd::Upper(v) | Bnd::Fixed(v) => (v, None),
            Bnd::Double(l, _) if split_upper[i].is_some() => (l, None),
            Bnd::Double(l, u) => (l, Some(u - l)),
        };
        if rhs != 0.0 {
            let v = w.num(rhs);
            w.line(&["", "RHS", &rnames[i], &v]);
        }
        if let Some(ref u_name) = split_upper[i]
            && p.rows[i].ub != 0.0
        {
            let vu = w.num(p.rows[i].ub);
            w.line(&["", "RHS", u_name, &vu]);
        }
        if let Some(r) = range {
            ranges.push((rnames[i].as_str(), r));
        }
    }
    for (qi, qc) in p.qconstrs.iter().enumerate() {
        let rhs = if qc.soc_rhs.is_some() { 0.0 } else { qc.ub };
        if rhs != 0.0 {
            let v = w.num(rhs);
            w.line(&["", "RHS", &qc_rnames[qi], &v]);
        }
    }
    for (ii, ind) in p.indicators.iter().enumerate() {
        let (rhs, range) = match classify(ind.lb, ind.ub) {
            Bnd::Free => continue,
            Bnd::Lower(v) | Bnd::Upper(v) | Bnd::Fixed(v) => (v, None),
            Bnd::Double(l, u) => (l, Some(u - l)),
        };
        if rhs != 0.0 {
            let v = w.num(rhs);
            w.line(&["", "RHS", &ind_rnames[ii], &v]);
        }
        if let Some(r) = range
            && r.is_finite()
        {
            ranges.push((ind_rnames[ii].as_str(), r));
        }
    }
    if !ranges.is_empty() {
        w.out.push_str("RANGES\n");
        for (rn_s, r) in ranges {
            let v = w.num(r);
            w.line(&["", "RNG", rn_s, &v]);
        }
    }

    let mut bounds = String::new();
    std::mem::swap(&mut bounds, &mut w.out);
    for j in 0..p.num_vars() {
        let c = &cnames[j];
        let (l, u) = (p.cols[j].lb, p.cols[j].ub);
        match classify(p.cols[j].lb, p.cols[j].ub) {
            Bnd::Lower(0.0) => {
                if p.cols[j].integer {
                    w.line(&["PL", "BND", c]);
                }
            }
            Bnd::Lower(v) => {
                let s = w.num(v);
                w.line(&["LO", "BND", c, &s]);
                if p.cols[j].integer {
                    w.line(&["PL", "BND", c]);
                }
            }
            Bnd::Free => w.line(&["FR", "BND", c]),
            Bnd::Fixed(v) => {
                let s = w.num(v);
                w.line(&["FX", "BND", c, &s]);
            }
            Bnd::Upper(v) => {
                w.line(&["MI", "BND", c]);
                let s = w.num(v);
                w.line(&["UP", "BND", c, &s]);
            }
            Bnd::Double(..) => {
                if l != 0.0 || u < 0.0 {
                    let s = w.num(l);
                    w.line(&["LO", "BND", c, &s]);
                }
                let s = w.num(u);
                w.line(&["UP", "BND", c, &s]);
            }
        }
    }
    let body = std::mem::replace(&mut w.out, bounds);
    if !body.is_empty() {
        w.out.push_str("BOUNDS\n");
        w.out.push_str(&body);
    }
    if p.has_quadratic() {
        w.out.push_str("QUADOBJ\n");
        for (i, j, q) in p.hessian_entries() {
            let v = w.num(q);
            w.line(&["", &cnames[i], &cnames[j], &v]);
        }
    }
    for (qi, qc) in p.qconstrs.iter().enumerate() {
        let _ = writeln!(w.out, "QCMATRIX   {}", qc_rnames[qi]);
        for &(i, j, q) in &qc.q {
            let m_val = 0.5 * q;
            let v = w.num(m_val);
            w.line(&["", &cnames[i], &cnames[j], &v]);
            if i != j {
                w.line(&["", &cnames[j], &cnames[i], &v]);
            }
        }
        if let Some((t, beta)) = qc.soc_rhs {
            let v = w.num(-(beta * beta));
            w.line(&["", &cnames[t], &cnames[t], &v]);
        }
    }
    if !p.sos.is_empty() {
        w.out.push_str("SOS\n");
        for (si, s) in p.sos.iter().enumerate() {
            let stype = match s.kind {
                SosKind::Sos1 => "S1",
                SosKind::Sos2 => "S2",
            };
            let sname = format!("SOS{}", si + 1);
            w.line(&[stype, &sname]);
            for &(j, wt) in &s.members {
                let ws = w.num(wt);
                if w.fixed {
                    w.line(&["", "", &cnames[j], &ws]);
                } else {
                    w.line(&[&cnames[j], &ws]);
                }
            }
        }
    }
    if !p.indicators.is_empty() {
        w.out.push_str("INDICATORS\n");
        for (ii, ind) in p.indicators.iter().enumerate() {
            let aval = if ind.active_val { "1" } else { "0" };
            w.line(&["IF", &ind_rnames[ii], &cnames[ind.bin], aval]);
        }
    }
    w.out.push_str("ENDATA\n");
    w.out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::{Constr, Var};

    const SAMPLE: &str = "\
NAME          TESTLP
ROWS
 N  COST
 L  LIM1
 G  LIM2
 E  MYEQN
COLUMNS
    X1        COST               1.0   LIM1               1.0
    X1        LIM2               1.0
    MARKER    'MARKER'                 'INTORG'
    X2        COST               2.0   LIM1               1.0
    X2        MYEQN             -1.0
    MARKER    'MARKER'                 'INTEND'
    X3        COST              -1.0   MYEQN              1.0
RHS
    RHS       COST              -2.5
    RHS       LIM1               4.0   LIM2               1.0
    RHS       MYEQN              7.0
RANGES
    RNG       LIM1               2.5
BOUNDS
 UP BND       X1                 4.0
 LO BND       X2                -1.0
 UP BND       X2                 1.0
 MI BND       X3
ENDATA
";

    fn check(p: &Model) {
        let inf = f64::INFINITY;
        assert_eq!(p.name(), Some("TESTLP"));
        assert_eq!(p.num_constrs(), 3);
        assert_eq!(p.num_vars(), 3);
        assert_eq!(p.obj_offset(), 2.5);
        assert_eq!(p.constr_bounds(Constr(0)), (1.5, 4.0));
        assert_eq!(p.constr_bounds(Constr(1)), (1.0, inf));
        assert_eq!(p.constr_bounds(Constr(2)), (7.0, 7.0));
        assert_eq!(p.bounds(Var(0)), (0.0, 4.0));
        assert_eq!(p.bounds(Var(1)), (-1.0, 1.0));
        assert_eq!(p.bounds(Var(2)), (-inf, inf));
        assert!(p.is_integer(Var(1)));
        assert!(!p.is_integer(Var(2)));
        assert_eq!(p.column(Var(1)).collect::<Vec<_>>(), vec![(Constr(0), 1.0), (Constr(2), -1.0)]);
        assert_eq!(p.obj(Var(2)), -1.0);
    }

    #[test]
    fn parse_fixed_and_free() {
        check(&parse(SAMPLE, MpsFormat::Fixed).unwrap());
        check(&parse(SAMPLE, MpsFormat::Free).unwrap());
    }

    #[test]
    fn round_trip() {
        let p = parse(SAMPLE, MpsFormat::Free).unwrap();
        for fmt in [MpsFormat::Free, MpsFormat::Fixed] {
            let s = to_string(&p, fmt);
            let q = parse(&s, fmt).unwrap_or_else(|e| panic!("{e}\n{s}"));
            check(&q);
        }
    }

    #[test]
    fn bounds_fr_mi_and_intorg_defaults() {
        let doc = "\
NAME          BNDS
OBJSENSE
MAX
ROWS
 N  OBJ
 L  R1
COLUMNS
    X_FR      OBJ  1.0  R1  1.0
    X_MI      OBJ  1.0  R1  1.0
    X_MIUP    OBJ  1.0  R1  1.0
    M0        'MARKER'  'INTORG'
    I_BIN     OBJ  1.0  R1  1.0
    I_GEN     OBJ  1.0  R1  1.0
    I_LI      OBJ  1.0  R1  1.0
    M1        'MARKER'  'INTEND'
RHS
    RHS       R1  10.0
BOUNDS
 FR BND       X_FR
 MI BND       X_MI
 MI BND       X_MIUP
 UP BND       X_MIUP  5.0
 PL BND       I_GEN
 LI BND       I_LI    2.0
ENDATA
";
        let inf = f64::INFINITY;
        let p = parse(doc, MpsFormat::Free).unwrap();
        assert_eq!(p.sense(), Sense::Maximize);
        assert_eq!(p.bounds(p.var_by_name("X_FR").unwrap()), (-inf, inf));
        assert_eq!(p.bounds(p.var_by_name("X_MI").unwrap()), (-inf, inf));
        assert_eq!(p.bounds(p.var_by_name("X_MIUP").unwrap()), (-inf, 5.0));
        assert_eq!(p.bounds(p.var_by_name("I_BIN").unwrap()), (0.0, 1.0));
        assert!(p.is_integer(p.var_by_name("I_BIN").unwrap()));
        assert_eq!(p.bounds(p.var_by_name("I_GEN").unwrap()), (0.0, inf));
        assert!(p.is_integer(p.var_by_name("I_GEN").unwrap()));
        assert_eq!(p.bounds(p.var_by_name("I_LI").unwrap()), (2.0, inf));
        assert!(p.is_integer(p.var_by_name("I_LI").unwrap()));

        // round-trip preserves general [0, +inf) integer variables and MI/FR bounds
        for fmt in [MpsFormat::Free, MpsFormat::Fixed] {
            let s = to_string(&p, fmt);
            let q = parse(&s, fmt).unwrap_or_else(|e| panic!("{e}\n{s}"));
            assert_eq!(q.sense(), Sense::Maximize);
            assert_eq!(q.bounds(Var(0)), (-inf, inf));
            assert_eq!(q.bounds(Var(1)), (-inf, inf));
            assert_eq!(q.bounds(Var(2)), (-inf, 5.0));
            assert_eq!(q.bounds(Var(3)), (0.0, 1.0));
            assert_eq!(q.bounds(Var(4)), (0.0, inf));
            assert_eq!(q.bounds(Var(5)), (2.0, inf));
        }
    }

    #[test]
    fn quadobj_and_qmatrix_round_trip() {
        let qobj = "\
NAME          QP1
ROWS
 N  OBJ
 G  C1
COLUMNS
    X1        OBJ                2.0   C1                 1.0
    X2        OBJ               -3.0   C1                 1.0
RHS
    RHS       C1                 1.0
QUADOBJ
    X1        X1                 4.0
    X1        X2                 6.0
    X2        X2                10.0
ENDATA
";
        // QMATRIX lists both symmetric off-diagonal entries (X1, X2) and (X2, X1).
        let qmat = qobj.replace("QUADOBJ\n    X1        X1                 4.0\n    X1        X2                 6.0\n    X2        X2                10.0", "QMATRIX\n    X1        X1                 4.0\n    X1        X2                 6.0\n    X2        X1                 6.0\n    X2        X2                10.0");
        let pt = [3.0, -2.0];
        let expected = 2.0 * 3.0 - 3.0 * (-2.0) + 2.0 * 9.0 + 6.0 * 3.0 * (-2.0) + 5.0 * 4.0;
        let m1 = parse(qobj, MpsFormat::Free).unwrap();
        let m2 = parse(&qmat, MpsFormat::Free).unwrap();
        assert!((m1.eval_objective(&pt) - expected).abs() < 1e-12);
        assert!((m2.eval_objective(&pt) - expected).abs() < 1e-12);
        assert_eq!(m1.hessian_entries().collect::<Vec<_>>(), m2.hessian_entries().collect::<Vec<_>>());
        for fmt in [MpsFormat::Free, MpsFormat::Fixed] {
            let s = to_string(&m1, fmt);
            let m3 = parse(&s, fmt).unwrap_or_else(|e| panic!("{e}\n{s}"));
            assert!((m3.eval_objective(&pt) - expected).abs() < 1e-12);
            assert_eq!(m1.hessian_entries().collect::<Vec<_>>(), m3.hessian_entries().collect::<Vec<_>>());
        }
    }

    #[test]
    fn qcmatrix_sos_and_indicators_round_trip() {
        let mut m = Model::new(Sense::Minimize);
        let x = m.add_var(.., -1.0);
        let y = m.add_var(.., -2.0);
        let z = m.add_bin_var(5.0);
        m.add_quad_constr(&[(x, x, 1.0), (y, y, 1.0)], 0.0, 4.0);
        m.add_indicator(z, true, x + y, 2.5..);
        m.add_sos1(&[(x, 1.0), (y, 2.0)]);
        for fmt in [MpsFormat::Free, MpsFormat::Fixed] {
            let text = to_string(&m, fmt);
            let m2 = parse(&text, fmt).unwrap_or_else(|e| panic!("{e}\n{text}"));
            assert_eq!(m2.num_quad_constrs(), 1);
            assert_eq!(m2.num_indicators(), 1);
            assert_eq!(m2.num_sos(), 1);
            let s = m2.solve(&crate::Options::default()).unwrap().into_optimal().unwrap();
            assert!((s.objective() - (-4.0)).abs() < 1e-5, "got {}", s.objective());
        }
    }
}
