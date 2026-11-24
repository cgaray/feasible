//! CPLEX LP format.
//!
//! Supported: objective sense and (optional) label, linear objective with an
//! optional constant term, `Subject To` constraints (`<=`, `>=`, `=`, also with
//! the constant on the left and double-bounded `lb <= expr <= ub`), `Bounds`
//! (including `free` and `[-+]inf`), `General(s)`, `Binary`/`Binaries` and
//! `End`. Comments start with `\`. Section keywords are recognized only at
//! the beginning of a line.
//!
//! The writer follows GLPK's conventions: ranged rows get a `~r_<i>` slack
//! column and free rows are omitted.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use super::{Bnd, classify};
use super::{Error, fmt_num, parse_err};
use crate::model::Model;
use crate::problem::{LinExpr, Names, Problem, Sense, Var};

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Name(String),
    Num(f64),
    Plus,
    Minus,
    Colon,
    Cmp(Cmp),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Cmp {
    Le,
    Ge,
    Eq,
}

#[derive(Debug, Clone)]
struct Token {
    tok: Tok,
    line: usize,
    line_start: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Keyword {
    Minimize,
    Maximize,
    SubjectTo,
    Bounds,
    General,
    Binary,
    End,
}

fn is_name_start(c: char) -> bool {
    c.is_ascii_alphabetic() || "!\"#$%&()/,;?@_`'{}|~".contains(c)
}

fn is_name_char(c: char) -> bool {
    is_name_start(c) || c.is_ascii_digit() || c == '.'
}

fn tokenize(text: &str) -> Result<Vec<Token>, Error> {
    let mut out = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let line = idx + 1;
        let content = match raw.find('\\') {
            Some(p) => &raw[..p],
            None => raw,
        };
        let chars: Vec<char> = content.chars().collect();
        let mut i = 0;
        let mut first = true;
        while i < chars.len() {
            let c = chars[i];
            if c.is_whitespace() {
                i += 1;
                continue;
            }
            let start = i;
            let tok = if c.is_ascii_digit() || (c == '.' && chars.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                // exponent only if followed by digits
                if i < chars.len() && (chars[i] == 'e' || chars[i] == 'E') {
                    let mut k = i + 1;
                    if k < chars.len() && (chars[k] == '+' || chars[k] == '-') {
                        k += 1;
                    }
                    if k < chars.len() && chars[k].is_ascii_digit() {
                        i = k;
                        while i < chars.len() && chars[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                }
                let s: String = chars[start..i].iter().collect();
                match s.parse::<f64>() {
                    Ok(v) if v.is_finite() => Tok::Num(v),
                    _ => return parse_err(line, format!("invalid number '{s}'")),
                }
            } else if is_name_start(c) {
                while i < chars.len() && is_name_char(chars[i]) {
                    i += 1;
                }
                Tok::Name(chars[start..i].iter().collect())
            } else {
                i += 1;
                let next = chars.get(i).copied();
                match (c, next) {
                    ('+', _) => Tok::Plus,
                    ('-', _) => Tok::Minus,
                    (':', _) => Tok::Colon,
                    ('<', Some('=')) | ('=', Some('<')) => {
                        i += 1;
                        Tok::Cmp(Cmp::Le)
                    }
                    ('>', Some('=')) | ('=', Some('>')) => {
                        i += 1;
                        Tok::Cmp(Cmp::Ge)
                    }
                    ('<', _) => Tok::Cmp(Cmp::Le),
                    ('>', _) => Tok::Cmp(Cmp::Ge),
                    ('=', _) => Tok::Cmp(Cmp::Eq),
                    ('[', _) => return parse_err(line, "quadratic terms are not supported"),
                    _ => return parse_err(line, format!("unexpected character '{c}'")),
                }
            };
            out.push(Token { tok, line, line_start: first });
            first = false;
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Token>,
    pos: usize,
    p: Problem,
    names: Names,
    cols: HashMap<String, usize>,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos).map(|t| &t.tok)
    }

    fn peek_at(&self, k: usize) -> Option<&Tok> {
        self.toks.get(self.pos + k).map(|t| &t.tok)
    }

    fn line(&self) -> usize {
        self.toks.get(self.pos).or(self.toks.last()).map(|t| t.line).unwrap_or(0)
    }

    /// If a section keyword starts at the current token, return it with its length.
    fn keyword(&self) -> Option<(Keyword, usize)> {
        let t = self.toks.get(self.pos)?;
        if !t.line_start {
            return None;
        }
        let Tok::Name(w) = &t.tok else { return None };
        let w = w.to_ascii_lowercase();
        let next = match self.peek_at(1) {
            Some(Tok::Name(n)) if self.toks[self.pos + 1].line == t.line => n.to_ascii_lowercase(),
            _ => String::new(),
        };
        // A keyword followed by ':' is a label, except for the objective sense.
        let colon_next = matches!(self.peek_at(1), Some(Tok::Colon));
        let kw = match w.as_str() {
            "minimize" | "minimum" | "min" => (Keyword::Minimize, 1),
            "maximize" | "maximum" | "max" => (Keyword::Maximize, 1),
            "subject" if next == "to" => (Keyword::SubjectTo, 2),
            "such" if next == "that" => (Keyword::SubjectTo, 2),
            "st" | "s.t." | "st." => (Keyword::SubjectTo, 1),
            "bounds" | "bound" => (Keyword::Bounds, 1),
            "general" | "generals" | "gen" | "integer" | "integers" => (Keyword::General, 1),
            "binary" | "binaries" | "bin" => (Keyword::Binary, 1),
            "end" => (Keyword::End, 1),
            _ => return None,
        };
        if colon_next && !matches!(kw.0, Keyword::Minimize | Keyword::Maximize) {
            return None;
        }
        Some(kw)
    }

    fn col(&mut self, name: &str) -> usize {
        if let Some(&j) = self.cols.get(name) {
            return j;
        }
        let v = self.p.add_var(0.0.., 0.0);
        self.names.var_names.insert(v.0, name.to_string());
        self.cols.insert(name.to_string(), v.0);
        v.0
    }

    fn is_inf(name: &str) -> bool {
        name.eq_ignore_ascii_case("inf") || name.eq_ignore_ascii_case("infinity")
    }

    /// Parse `[sign] (number | inf)`, if present.
    fn try_number(&mut self) -> Option<f64> {
        let save = self.pos;
        let mut sign = 1.0;
        while let Some(t) = self.peek() {
            match t {
                Tok::Plus => {}
                Tok::Minus => sign = -sign,
                _ => break,
            }
            self.pos += 1;
        }
        let v = match self.peek() {
            Some(Tok::Num(v)) => *v,
            Some(Tok::Name(n)) if Self::is_inf(n) => f64::INFINITY,
            _ => {
                self.pos = save;
                return None;
            }
        };
        self.pos += 1;
        Some(sign * v)
    }

    fn number(&mut self) -> Result<f64, Error> {
        match self.try_number() {
            Some(v) => Ok(v),
            None => parse_err(self.line(), "number expected"),
        }
    }

    fn cmp(&mut self) -> Result<Cmp, Error> {
        match self.peek() {
            Some(Tok::Cmp(c)) => {
                let c = *c;
                self.pos += 1;
                Ok(c)
            }
            _ => parse_err(self.line(), "comparison operator expected"),
        }
    }

    /// Parse a linear expression; returns its terms and constant part.
    fn expr(&mut self) -> Result<(Vec<(usize, f64)>, f64), Error> {
        let mut terms: Vec<(usize, f64)> = Vec::new();
        let mut constant = 0.0;
        loop {
            if self.keyword().is_some() && !terms.is_empty() {
                break;
            }
            let save = self.pos;
            let mut sign = 1.0;
            let mut saw_sign = false;
            while let Some(t) = self.peek() {
                match t {
                    Tok::Plus => {}
                    Tok::Minus => sign = -sign,
                    _ => break,
                }
                saw_sign = true;
                self.pos += 1;
            }
            let mut coef = sign;
            let mut saw_num = false;
            if let Some(Tok::Num(v)) = self.peek() {
                coef *= *v;
                saw_num = true;
                self.pos += 1;
            }
            let name = match self.peek() {
                Some(Tok::Name(n)) if !Self::is_inf(n) && !matches!(self.peek_at(1), Some(Tok::Colon)) => {
                    // a name at line start that begins a new section ends the expression
                    if self.keyword().is_some() { None } else { Some(n.clone()) }
                }
                _ => None,
            };
            match name {
                Some(n) => {
                    self.pos += 1;
                    let j = self.col(&n);
                    terms.push((j, coef));
                }
                None if saw_num => constant += coef,
                None if saw_sign => return parse_err(self.line(), "term expected after sign"),
                None => {
                    self.pos = save;
                    break;
                }
            }
        }
        Ok((terms, constant))
    }

    fn label(&mut self) -> Option<String> {
        if let (Some(Tok::Name(n)), Some(Tok::Colon)) = (self.peek(), self.peek_at(1)) {
            let n = n.clone();
            self.pos += 2;
            Some(n)
        } else {
            None
        }
    }

    fn objective(&mut self) -> Result<(), Error> {
        let line = self.line();
        if let Some(name) = self.label() {
            self.names.obj_name = Some(name);
        }
        let (terms, constant) = self.expr()?;
        if !constant.is_finite() {
            return parse_err(line, "non-finite objective constant");
        }
        for (j, c) in terms {
            if !c.is_finite() {
                return parse_err(line, "non-finite objective coefficient");
            }
            self.p.cols[j].obj += c;
            if !self.p.cols[j].obj.is_finite() {
                return parse_err(line, "non-finite objective coefficient");
            }
        }
        self.p.set_obj_offset(constant);
        Ok(())
    }

    fn constraints(&mut self) -> Result<(), Error> {
        while self.pos < self.toks.len() && self.keyword().is_none() {
            let line = self.line();
            let name = self.label();
            // optional leading "number op" for double-bounded or reversed constraints
            let lead = {
                let save = self.pos;
                match self.try_number() {
                    Some(v) if matches!(self.peek(), Some(Tok::Cmp(_))) => Some((v, self.cmp()?)),
                    _ => {
                        self.pos = save;
                        None
                    }
                }
            };
            let (terms, constant) = self.expr()?;
            if !constant.is_finite() {
                return parse_err(line, "non-finite constraint constant");
            }
            if terms.is_empty() {
                return parse_err(line, "constraint has no variables");
            }
            let tail = match self.peek() {
                Some(Tok::Cmp(_)) => {
                    let c = self.cmp()?;
                    Some((c, self.number()? - constant))
                }
                _ => None,
            };
            let lead = lead.map(|(v, c)| (v - constant, c));
            let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
            // `v op expr` is equivalent to `expr op' v` with the operator reversed
            let mut apply = |cmp: Cmp, v: f64, expr_on_left: bool| {
                let cmp = match (cmp, expr_on_left) {
                    (Cmp::Le, false) => Cmp::Ge,
                    (Cmp::Ge, false) => Cmp::Le,
                    (c, _) => c,
                };
                match cmp {
                    Cmp::Le => hi = hi.min(v),
                    Cmp::Ge => lo = lo.max(v),
                    Cmp::Eq => {
                        lo = v;
                        hi = v;
                    }
                }
            };
            match (lead, tail) {
                (None, None) => return parse_err(line, "comparison operator expected"),
                (lead, tail) => {
                    if let Some((v, c)) = lead {
                        apply(c, v, false);
                    }
                    if let Some((c, v)) = tail {
                        apply(c, v, true);
                    }
                }
            }
            if lo.is_nan() || hi.is_nan() || lo == f64::INFINITY || hi == f64::NEG_INFINITY || lo > hi {
                return parse_err(line, "inconsistent constraint bounds");
            }
            let mut e = LinExpr::new();
            for (j, a) in terms {
                e.add_term(Var(j), a);
            }
            let (norm_terms, _) = e.normalized();
            if norm_terms.iter().any(|&(_, a)| !a.is_finite()) {
                return parse_err(line, "non-finite constraint coefficient");
            }
            let mut e = LinExpr::new();
            for (j, a) in norm_terms {
                e.add_term(Var(j), a);
            }
            let c = self.p.add_constr(e, (lo, hi));
            if let Some(n) = name {
                self.names.constr_names.insert(c.0, n);
            }
        }
        Ok(())
    }

    fn bounds(&mut self) -> Result<(), Error> {
        while self.pos < self.toks.len() && self.keyword().is_none() {
            let line = self.line();
            let mut lbub: Option<(usize, Option<f64>, Option<f64>)> = None;
            if let Some(v) = self.try_number() {
                // v op x [op w]
                let c1 = self.cmp()?;
                let Some(Tok::Name(n)) = self.peek().cloned() else {
                    return parse_err(line, "variable name expected");
                };
                self.pos += 1;
                let j = self.col(&n);
                let (mut lb, mut ub) = (None, None);
                match c1 {
                    Cmp::Le => lb = Some(v),
                    Cmp::Ge => ub = Some(v),
                    Cmp::Eq => {
                        lb = Some(v);
                        ub = Some(v);
                    }
                }
                if let Some(Tok::Cmp(_)) = self.peek() {
                    let c2 = self.cmp()?;
                    let w = self.number()?;
                    match c2 {
                        Cmp::Le => ub = Some(w),
                        Cmp::Ge => lb = Some(w),
                        Cmp::Eq => return parse_err(line, "invalid bound"),
                    }
                }
                lbub = Some((j, lb, ub));
            } else if let Some(Tok::Name(n)) = self.peek().cloned() {
                self.pos += 1;
                let j = self.col(&n);
                match self.peek().cloned() {
                    Some(Tok::Name(f)) if f.eq_ignore_ascii_case("free") => {
                        self.pos += 1;
                        lbub = Some((j, Some(f64::NEG_INFINITY), Some(f64::INFINITY)));
                    }
                    Some(Tok::Cmp(c)) => {
                        self.pos += 1;
                        let v = self.number()?;
                        lbub = Some(match c {
                            Cmp::Le => (j, None, Some(v)),
                            Cmp::Ge => (j, Some(v), None),
                            Cmp::Eq => (j, Some(v), Some(v)),
                        });
                    }
                    _ => return parse_err(line, "invalid bound"),
                }
            }
            let Some((j, lb, ub)) = lbub else {
                return parse_err(line, "invalid bound");
            };
            let (cur_lb, cur_ub) = self.p.bounds(Var(j));
            let lb = lb.unwrap_or(cur_lb);
            let ub = ub.unwrap_or(cur_ub);
            if lb == f64::INFINITY || ub == f64::NEG_INFINITY || lb > ub {
                return parse_err(line, "inconsistent bounds");
            }
            self.p.set_bounds(Var(j), (lb, ub));
        }
        Ok(())
    }

    fn names_section(&mut self, binary: bool) -> Result<(), Error> {
        while self.pos < self.toks.len() && self.keyword().is_none() {
            let line = self.line();
            let Some(Tok::Name(n)) = self.peek().cloned() else {
                return parse_err(line, "variable name expected");
            };
            self.pos += 1;
            let j = self.col(&n);
            self.p.set_integer(Var(j), true);
            if binary {
                let (l, u) = self.p.bounds(Var(j));
                let nl = l.max(0.0);
                let nu = u.min(1.0);
                if nl > nu {
                    return parse_err(line, format!("inconsistent bounds for binary variable '{n}'"));
                }
                self.p.set_bounds(Var(j), (nl, nu));
            }
        }
        Ok(())
    }
}

/// Parse a CPLEX LP document.
pub fn parse(text: &str) -> Result<Model, Error> {
    let (prob, names) = parse_problem(text)?;
    Ok(Model::from_parts(prob, names))
}

pub(crate) fn parse_problem(text: &str) -> Result<(Problem, Names), Error> {
    let toks = tokenize(text)?;
    let mut ps = Parser { toks, pos: 0, p: Problem::new(Sense::Minimize), names: Names::default(), cols: HashMap::new() };
    let mut seen_obj = false;
    while ps.pos < ps.toks.len() {
        let Some((kw, len)) = ps.keyword() else {
            let t = &ps.toks[ps.pos];
            if let Tok::Name(w) = &t.tok {
                let w = w.to_ascii_lowercase();
                if t.line_start && (w.starts_with("semi") || w == "sos") {
                    return parse_err(t.line, format!("section '{w}' is not supported"));
                }
            }
            return parse_err(ps.line(), "section keyword expected");
        };
        ps.pos += len;
        match kw {
            Keyword::Minimize | Keyword::Maximize => {
                if seen_obj {
                    return parse_err(ps.line(), "duplicate objective section");
                }
                seen_obj = true;
                ps.p.set_sense(if kw == Keyword::Maximize { Sense::Maximize } else { Sense::Minimize });
                ps.objective()?;
            }
            Keyword::SubjectTo => ps.constraints()?,
            Keyword::Bounds => ps.bounds()?,
            Keyword::General => ps.names_section(false)?,
            Keyword::Binary => ps.names_section(true)?,
            Keyword::End => break,
        }
    }
    if !seen_obj {
        return parse_err(1, "objective section missing");
    }
    Ok((ps.p, ps.names))
}

/// Whether `s` can be written as a name in LP format.
fn valid_name(s: &str) -> bool {
    let mut it = s.chars();
    let Some(c0) = it.next() else { return false };
    if !is_name_start(c0) || !s.chars().all(is_name_char) || s.len() > 255 {
        return false;
    }
    let lower = s.to_ascii_lowercase();
    // avoid names that could be confused with keywords or infinity
    let reserved = [
        "inf", "infinity", "free", "st", "s.t.", "st.", "bounds", "bound", "end", "subject", "such", "minimize", "maximize",
        "min", "max", "minimum", "maximum", "general", "generals", "gen", "binary", "binaries", "bin", "integer", "integers",
    ];
    !reserved.contains(&lower.as_str())
}

/// Serialize a problem in CPLEX LP format.
pub fn to_string(p: &Model) -> String {
    p.to_lp_string()
}

pub(crate) fn write_problem(p: &Problem, nm: &Names) -> String {
    let m = p.num_constrs();
    let n = p.num_vars();
    let mut used_constrs: HashSet<String> = (0..m)
        .filter_map(|i| nm.constr_names.get(&i).map(String::as_str).filter(|s| valid_name(s)).map(str::to_string))
        .collect();
    let mut rn: Vec<String> = Vec::with_capacity(m);
    let mut next_row = 1usize;
    for i in 0..m {
        if let Some(s) = nm.constr_names.get(&i).map(String::as_str).filter(|s| valid_name(s)) {
            rn.push(s.to_string());
        } else {
            let mut cand = format!("r_{}", i + 1);
            while !used_constrs.insert(cand.clone()) {
                cand = format!("r_{next_row}");
                next_row += 1;
            }
            rn.push(cand);
        }
    }
    let mut used_vars: HashSet<String> =
        (0..n).filter_map(|j| nm.var_names.get(&j).map(String::as_str).filter(|s| valid_name(s)).map(str::to_string)).collect();
    let mut cn: Vec<String> = Vec::with_capacity(n);
    let mut next_var = 1usize;
    for j in 0..n {
        if let Some(s) = nm.var_names.get(&j).map(String::as_str).filter(|s| valid_name(s)) {
            cn.push(s.to_string());
        } else {
            let mut cand = format!("x_{}", j + 1);
            while !used_vars.insert(cand.clone()) {
                cand = format!("x_{next_var}");
                next_var += 1;
            }
            cn.push(cand);
        }
    }

    let mut out = String::new();
    let _ = writeln!(out, "\\* Problem: {} *\\\n", nm.name.as_deref().unwrap_or("Unknown"));
    out.push_str(match p.sense() {
        Sense::Minimize => "Minimize\n",
        Sense::Maximize => "Maximize\n",
    });
    let obj_name = nm.obj_name.as_deref().filter(|s| valid_name(s)).unwrap_or("obj");
    let obj_terms: Vec<(String, f64)> =
        (0..n).filter(|&j| p.cols[j].obj != 0.0).map(|j| (cn[j].clone(), p.cols[j].obj)).collect();
    let mut line = format!(" {obj_name}:");
    write_terms(&mut out, &mut line, &obj_terms, cn.first());
    if p.obj_offset() != 0.0 {
        push_piece(&mut out, &mut line, &signed(p.obj_offset()));
    }
    out.push_str(&line);
    out.push_str("\n\nSubject To\n");

    // row-wise matrix
    let mut row_terms: Vec<Vec<(String, f64)>> = vec![Vec::new(); m];
    for j in 0..n {
        for &(i, a) in &p.cols[j].coefs {
            row_terms[i].push((cn[j].clone(), a));
        }
    }
    let mut slacks: Vec<(String, f64)> = Vec::new();
    let mut next_slack = 1usize;
    for i in 0..m {
        let (op, rhs) = match classify(p.rows[i].lb, p.rows[i].ub) {
            Bnd::Free => continue,
            Bnd::Lower(v) => (">=", v),
            Bnd::Upper(v) => ("<=", v),
            Bnd::Fixed(v) => ("=", v),
            Bnd::Double(l, u) => {
                let mut s = format!("~r_{}", i + 1);
                while !used_vars.insert(s.clone()) {
                    s = format!("~r_{next_slack}");
                    next_slack += 1;
                }
                row_terms[i].push((s.clone(), -1.0));
                slacks.push((s, u - l));
                ("=", l)
            }
        };
        let mut line = format!(" {}:", rn[i]);
        write_terms(&mut out, &mut line, &row_terms[i], cn.first());
        push_piece(&mut out, &mut line, &format!("{op} {}", fmt_num(rhs)));
        out.push_str(&line);
        out.push('\n');
    }

    let mut bounds = String::new();
    for (s, r) in &slacks {
        let _ = writeln!(bounds, " 0 <= {s} <= {}", fmt_num(*r));
    }
    for j in 0..n {
        let c = &cn[j];
        let _ = match classify(p.cols[j].lb, p.cols[j].ub) {
            Bnd::Lower(0.0) => Ok(()),
            Bnd::Lower(v) => writeln!(bounds, " {c} >= {}", fmt_num(v)),
            Bnd::Upper(v) => writeln!(bounds, " -inf <= {c} <= {}", fmt_num(v)),
            Bnd::Double(l, u) => writeln!(bounds, " {} <= {c} <= {}", fmt_num(l), fmt_num(u)),
            Bnd::Fixed(v) => writeln!(bounds, " {c} = {}", fmt_num(v)),
            Bnd::Free => writeln!(bounds, " {c} free"),
        };
    }
    if !bounds.is_empty() {
        out.push_str("\nBounds\n");
        out.push_str(&bounds);
    }

    let ints: Vec<&String> = (0..n).filter(|&j| p.cols[j].integer).map(|j| &cn[j]).collect();
    if !ints.is_empty() {
        out.push_str("\nGenerals\n");
        let mut line = String::new();
        for c in ints {
            push_piece(&mut out, &mut line, c);
        }
        out.push_str(&line);
        out.push('\n');
    }
    out.push_str("\nEnd\n");
    out
}

fn signed(v: f64) -> String {
    if v < 0.0 { format!("- {}", fmt_num(-v)) } else { format!("+ {}", fmt_num(v)) }
}

/// Append a piece to the current line, wrapping long lines.
fn push_piece(out: &mut String, line: &mut String, piece: &str) {
    if line.len() + piece.len() > 72 && !line.trim().is_empty() && !line.trim().ends_with(':') {
        out.push_str(line);
        out.push('\n');
        line.clear();
    }
    line.push(' ');
    line.push_str(piece);
}

fn write_terms(out: &mut String, line: &mut String, terms: &[(String, f64)], fallback: Option<&String>) {
    if terms.is_empty() {
        if let Some(c) = fallback {
            push_piece(out, line, &format!("0 {c}"));
        }
        return;
    }
    for (name, a) in terms {
        let piece = match *a {
            1.0 => format!("+ {name}"),
            -1.0 => format!("- {name}"),
            a => format!("{} {name}", signed(a)),
        };
        push_piece(out, line, &piece);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::Constr;

    const SAMPLE: &str = r"\* example *\
Maximize
 value: 3 x1 + 2x2 - 0.5 x3 + 4
Subject To
 c1: x1 + x2 + x3 <= 10
 c2: x1 - x2 >= -2
 c3: -3 <= x1 - x3 <= 5
 4 >= x2 + x3
 c5: 2 x1 + x2 - 1 = 3
Bounds
 x1 <= 4
 -1 <= x3 <= 1
 y free
General
 x1
Binary
 b
End
";

    #[test]
    fn parse_sample() {
        let p = parse(SAMPLE).unwrap();
        assert_eq!(p.sense(), Sense::Maximize);
        assert_eq!(p.obj_name(), Some("value"));
        assert_eq!(p.obj_offset(), 4.0);
        assert_eq!(p.num_constrs(), 5);
        assert_eq!(p.num_vars(), 5);
        let x1 = p.var_by_name("x1").unwrap();
        let x2 = p.var_by_name("x2").unwrap();
        assert_eq!(p.obj(x2), 2.0);
        assert_eq!(p.bounds(x1), (0.0, 4.0));
        assert!(p.is_integer(x1));
        let inf = f64::INFINITY;
        assert_eq!(p.bounds(p.var_by_name("y").unwrap()), (-inf, inf));
        assert_eq!(p.bounds(p.var_by_name("b").unwrap()), (0.0, 1.0));
        assert_eq!(p.constr_bounds(Constr(1)), (-2.0, inf));
        assert_eq!(p.constr_bounds(Constr(2)), (-3.0, 5.0));
        assert_eq!(p.constr_bounds(Constr(3)), (-inf, 4.0));
        assert_eq!(p.constr_name(Constr(3)), None);
        assert_eq!(p.constr_bounds(Constr(4)), (4.0, 4.0));
        assert_eq!(p.coef(Constr(4), x1), 2.0);
        assert_eq!(p.coef(Constr(4), x2), 1.0);
    }

    #[test]
    fn round_trip_preserves_optimum() {
        let p = parse(SAMPLE).unwrap();
        let q = parse(&to_string(&p)).unwrap();
        let opts = crate::Options::default();
        let a = p.solve(&opts).unwrap().into_optimal().unwrap().objective();
        let b = q.solve(&opts).unwrap().into_optimal().unwrap().objective();
        assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    }

    #[test]
    fn rejects_garbage() {
        assert!(parse("Minimize\n obj: x +\nEnd\n").is_err());
        assert!(parse("Subject To\n c: x <= 1\nEnd\n").is_err());
        assert!(parse("Minimize\n obj: x\nSubject To\n c: x 1\nEnd\n").is_err());
    }
}
