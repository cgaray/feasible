//! CPLEX LP format reader and writer.
//!
//! CPLEX LP is a human-readable algebraic format. Comments start with `\` and
//! extend to the end of the line. Section keywords are recognized only at the
//! start of a line (case-insensitive).
//!
//! # Supported Sections
//!
//! | Section | Aliases | Notes |
//! |---|---|---|
//! | `Minimize` / `Maximize` | `Min`, `Minimum`, `Max`, `Maximum` | Optional `label:`, linear terms, optional constant, and optional quadratic block `[ ... ] / 2` with `x ^ 2` and `x * y` terms |
//! | `Subject To` | `Such That`, `s.t.`, `st` | Optional `label:`, `<=`, `>=`, `=`, constant on either side, and double-bounded `lb <= expr <= ub` |
//! | `Bounds` | — | Variables default to `0 <= x < +inf`; supports `l <= x <= u`, one-sided bounds, `x = v`, `x free`, and `[-+]inf` / `infinity` |
//! | `Generals` | `General`, `Gen`, `Integer`, `Integers` | General integer variables |
//! | `Binaries` | `Binary`, `Bin` | 0/1 integer variables |
//! | `End` | — | Terminates the model |
//!
//! When writing, ranged rows are emitted with a `~r_<i>` slack column, and a free row
//! is written as `>= -inf`, so that the rows keep their indices. The variables keep
//! theirs too: where a reader, numbering variables as it meets them, would end up with
//! another order, the objective names every variable, with a coefficient of zero for
//! those not in it. The slack columns of ranged rows then come after the model's own, so
//! a model with ranged rows is read back with those extra columns at the end. Variables and constraints without a name are written as `x_<j>` and
//! `r_<i>`, and have those names when read back.
//!
//! # Example
//!
//! ```
//! use feasible::io::lp;
//! use feasible::Options;
//!
//! let src = r#"
//! \ Convex QP in CPLEX LP format
//! Minimize
//!   obj: -2 x - 6 y + [ 2 x ^ 2 - 2 x * y + 2 y ^ 2 ] / 2
//! Subject To
//!   c1: x + y <= 2
//!   c2: -x + 2 y <= 2
//! End
//! "#;
//!
//! let model = lp::parse(src)?;
//! let sol = model.solve(&Options::default())?.into_optimal().unwrap();
//! assert!((sol.objective() - (-8.0)).abs() < 1e-6);
//! # Ok::<(), feasible::Error>(())
//! ```

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use super::{Bnd, classify};
use super::{Error, fmt_num, parse_err};
use crate::model::Model;

use crate::problem::{LinExpr, Names, Problem, Sense, SosKind, Var};

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Name(String),
    Num(f64),
    Plus,
    Minus,
    Colon,
    LBracket,
    RBracket,
    Slash,
    Star,
    Caret,
    Arrow,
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
    Sos,
    Indicators,
    End,
}

fn is_name_start(c: char) -> bool {
    c.is_ascii_alphabetic() || "!\"#$%&()/,;?@_`'{}|~".contains(c)
}

fn is_name_char(c: char) -> bool {
    is_name_start(c) || c.is_ascii_digit() || c == '.'
}

fn tokenize(text: &str, numbers: &mut super::numbers::Numbers) -> Result<Vec<Token>, Error> {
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
                    Ok(v) if v.is_finite() => {
                        numbers.token(out.len(), &s, v)?;
                        Tok::Num(v)
                    }
                    _ => return parse_err(line, format!("invalid number '{s}'")),
                }
            } else if c == '/' && out.last().is_some_and(|t: &Token| t.tok == Tok::RBracket) {
                i += 1;
                Tok::Slash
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
                    ('-', Some('>')) => {
                        i += 1;
                        Tok::Arrow
                    }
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
                    ('[', _) => Tok::LBracket,
                    (']', _) => Tok::RBracket,
                    ('*', _) => Tok::Star,
                    ('^', _) => Tok::Caret,
                    _ => return parse_err(line, format!("unexpected character '{c}'")),
                }
            };
            out.push(Token { tok, line, line_start: first });
            first = false;
        }
    }
    Ok(out)
}

struct Parser<'a> {
    numbers: &'a mut super::numbers::Numbers,
    toks: Vec<Token>,
    pos: usize,
    p: Problem,
    names: Names,
    cols: HashMap<String, usize>,
    /// The names given to rows so far: a name names one row.
    row_names: HashSet<String>,
    col_lb: Vec<Option<f64>>,
    col_ub: Vec<Option<f64>>,
    col_bin: Vec<bool>,
    seen_obj: bool,
    pending_indicators: Vec<(usize, usize, bool, LinExpr, (f64, f64))>,
}

impl Parser<'_> {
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
        let (kw, base_len) = match w.as_str() {
            "minimize" | "minimum" | "min" => (Keyword::Minimize, 1),
            "maximize" | "maximum" | "max" => (Keyword::Maximize, 1),
            "subject" if next == "to" => (Keyword::SubjectTo, 2),
            "such" if next == "that" => (Keyword::SubjectTo, 2),
            "st" | "s.t." | "st." => (Keyword::SubjectTo, 1),
            "bounds" | "bound" => (Keyword::Bounds, 1),
            "general" | "generals" | "gen" | "integer" | "integers" => (Keyword::General, 1),
            "binary" | "binaries" | "bin" => (Keyword::Binary, 1),
            "sos" => (Keyword::Sos, 1),
            "indicators" | "indicator" => (Keyword::Indicators, 1),
            "end" => (Keyword::End, 1),
            _ => return None,
        };
        if matches!(self.peek_at(base_len), Some(Tok::Colon))
            && self.toks.get(self.pos + base_len).is_some_and(|c| c.line == t.line)
        {
            // A trailing ':' with more tokens on the same line is a row/objective
            // label (e.g. `min: x + y <= 1`). A standalone header line like
            // `Subject To:` or `Bounds:` (nothing else on that line) is a section
            // header with an optional colon.
            let more_on_line = self.toks.get(self.pos + base_len + 1).is_some_and(|after| after.line == t.line);
            if more_on_line || (self.seen_obj && matches!(kw, Keyword::Minimize | Keyword::Maximize)) {
                return None;
            }
            return Some((kw, base_len + 1));
        }
        Some((kw, base_len))
    }

    fn is_reserved_var(name: &str) -> bool {
        Self::is_inf(name) || name.eq_ignore_ascii_case("free") || name.eq_ignore_ascii_case("end")
    }

    fn col(&mut self, name: &str) -> usize {
        if let Some(&j) = self.cols.get(name) {
            return j;
        }
        let v = self.p.add_var(0.0.., 0.0);
        self.names.var_names.insert(v.0, name.to_string());
        self.cols.insert(name.to_string(), v.0);
        self.col_lb.push(None);
        self.col_ub.push(None);
        self.col_bin.push(false);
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
    fn expr(&mut self) -> Result<(Vec<(usize, f64)>, Vec<f64>), Error> {
        let mut terms: Vec<(usize, f64)> = Vec::new();
        let mut constant = Vec::new();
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
                Some(Tok::Name(n)) if !Self::is_reserved_var(n) && !matches!(self.peek_at(1), Some(Tok::Colon)) => {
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
                None if matches!(self.peek(), Some(Tok::LBracket))
                    || (saw_num && matches!(self.peek(), Some(Tok::Star)) && matches!(self.peek_at(1), Some(Tok::LBracket))) =>
                {
                    self.pos = save;
                    break;
                }
                None if saw_num => constant.push(coef),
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
        if let (Some(Tok::Name(n)), Some(Tok::Colon)) = (self.peek(), self.peek_at(1))
            && !matches!(self.peek_at(2), Some(Tok::Colon))
        {
            let n = n.clone();
            self.pos += 2;
            Some(n)
        } else {
            None
        }
    }

    /// Parse `[ ... ] [/ divisor]` and return `(col1, col2, scaled_coef)` terms.
    fn parse_quad_terms(&mut self, block_sign: f64) -> Result<(usize, Vec<(usize, usize, f64)>), Error> {
        let open_line = self.line();
        if !matches!(self.peek(), Some(Tok::LBracket)) {
            return parse_err(open_line, "'[' expected");
        }
        self.pos += 1;
        let mut qterms: Vec<(usize, usize, f64)> = Vec::new();
        while !matches!(self.peek(), Some(Tok::RBracket)) {
            if self.pos >= self.toks.len() {
                return parse_err(open_line, "unclosed '[' in quadratic objective");
            }
            let line = self.line();
            let mut sign = 1.0;
            while let Some(t) = self.peek() {
                match t {
                    Tok::Plus => {}
                    Tok::Minus => sign = -sign,
                    _ => break,
                }
                self.pos += 1;
            }
            let mut coef = sign;
            if let Some(Tok::Num(v)) = self.peek() {
                coef *= *v;
                self.pos += 1;
            }
            let Some(Tok::Name(n1)) = self.peek().cloned() else {
                return parse_err(line, "variable name expected in quadratic term");
            };
            if Self::is_reserved_var(&n1) {
                return parse_err(line, format!("reserved word '{n1}' cannot be used as a variable name"));
            }
            self.pos += 1;
            let j1 = self.col(&n1);
            let j2 = match self.peek() {
                Some(Tok::Caret) => {
                    self.pos += 1;
                    match self.peek() {
                        Some(Tok::Num(exp)) if (*exp - 2.0).abs() == 0.0 => {
                            self.pos += 1;
                            j1
                        }
                        _ => return parse_err(self.line(), "only exponent '^ 2' is supported in quadratic objective"),
                    }
                }
                Some(Tok::Star) => {
                    self.pos += 1;
                    let Some(Tok::Name(n2)) = self.peek().cloned() else {
                        return parse_err(self.line(), "variable name expected after '*'");
                    };
                    if Self::is_reserved_var(&n2) {
                        return parse_err(self.line(), format!("reserved word '{n2}' cannot be used as a variable name"));
                    }
                    self.pos += 1;
                    self.col(&n2)
                }
                _ => return parse_err(self.line(), "'^ 2' or '* var' expected in quadratic term"),
            };
            if !coef.is_finite() {
                return parse_err(line, "non-finite quadratic objective coefficient");
            }
            qterms.push((j1, j2, coef));
        }
        self.pos += 1; // consume ']'
        // Optional `/ divisor` (standard CPLEX LP writes `] / 2` or `]/2`).
        let mut divisor = 1.0;
        if matches!(self.peek(), Some(Tok::Slash)) {
            self.pos += 1;
            let d = self.number()?;
            if !d.is_finite() || d == 0.0 {
                return parse_err(self.line(), "invalid quadratic divisor");
            }
            divisor = d;
        } else if let Some(Tok::Name(s)) = self.peek().cloned()
            && let Some(rest) = s.strip_prefix('/')
        {
            self.pos += 1;
            let d = if rest.is_empty() {
                self.number()?
            } else {
                match rest.parse::<f64>() {
                    Ok(v) if v.is_finite() => v,
                    _ => return parse_err(self.line(), format!("invalid quadratic divisor '{rest}'")),
                }
            };
            if !d.is_finite() || d == 0.0 {
                return parse_err(self.line(), "invalid quadratic divisor");
            }
            divisor = d;
        }
        let mut out = Vec::with_capacity(qterms.len());
        for (j1, j2, c) in qterms {
            out.push((j1, j2, block_sign * c / divisor));
        }
        Ok((open_line, out))
    }

    fn quad_block(&mut self, block_sign: f64) -> Result<(), Error> {
        let (open_line, qterms) = self.parse_quad_terms(block_sign)?;
        for (j1, j2, scaled) in qterms {
            let q = if j1 == j2 { 2.0 * scaled } else { scaled };
            if let Err(msg) = self.p.try_add_hessian_entry(Var(j1), Var(j2), q) {
                return parse_err(open_line, msg);
            }
        }
        Ok(())
    }

    fn objective(&mut self) -> Result<(), Error> {
        let line = self.line();
        if let Some(name) = self.label() {
            self.names.obj_name = Some(name);
        }
        let mut objective = LinExpr::new();
        let mut constants = Vec::new();
        loop {
            let (terms, c_part) = self.expr()?;
            constants.extend(c_part);
            for (j, c) in terms {
                objective.add_term(Var(j), c);
            }
            // Check for an optional `[ ... ] / 2` quadratic block (possibly preceded by `[+/-] [num [*]]`).
            let save = self.pos;
            let mut block_sign = 1.0;
            while let Some(t) = self.peek() {
                match t {
                    Tok::Plus => {}
                    Tok::Minus => block_sign = -block_sign,
                    _ => break,
                }
                self.pos += 1;
            }
            if let Some(Tok::Num(v)) = self.peek() {
                block_sign *= *v;
                self.pos += 1;
                if matches!(self.peek(), Some(Tok::Star)) {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(Tok::LBracket)) {
                if !block_sign.is_finite() {
                    return parse_err(self.line(), "non-finite quadratic multiplier");
                }
                self.quad_block(block_sign)?;
                continue;
            }
            self.pos = save;
            break;
        }
        objective.constant = self.numbers.sum(constants)?;
        self.numbers.group(&mut objective)?;
        let (terms, constant) =
            crate::problem::check_expr(&self.p, objective).map_err(|e| Error::Parse { line, msg: e.to_string() })?;
        for (j, c) in terms {
            self.p.cols[j].obj = c;
        }
        self.p.set_obj_offset(constant.value());
        Ok(())
    }

    fn try_indicator_prefix(&mut self) -> Result<Option<(usize, bool)>, Error> {
        let save = self.pos;
        let Some(Tok::Name(vname)) = self.peek().cloned() else {
            return Ok(None);
        };
        if Self::is_reserved_var(&vname) || !matches!(self.peek_at(1), Some(Tok::Cmp(Cmp::Eq))) {
            return Ok(None);
        }
        self.pos += 2;
        let Some(val) = self.try_number() else {
            self.pos = save;
            return Ok(None);
        };
        if !matches!(self.peek(), Some(Tok::Arrow)) {
            self.pos = save;
            return Ok(None);
        }
        self.pos += 1;
        let active_val = if (val - 1.0).abs() == 0.0 {
            true
        } else if val == 0.0 {
            false
        } else {
            return parse_err(self.line(), "indicator value must be 0 or 1");
        };
        let bcol = self.col(&vname);
        Ok(Some((bcol, active_val)))
    }

    fn constraints(&mut self) -> Result<(), Error> {
        while self.pos < self.toks.len() && self.keyword().is_none() {
            let line = self.line();
            let name = self.label();
            if let Some(n) = &name
                && !self.row_names.insert(n.clone())
            {
                return parse_err(line, format!("duplicate constraint name '{n}'"));
            }
            let ind_prefix = self.try_indicator_prefix()?;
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
            let lead_token = self.pos.saturating_sub(2);
            let (mut terms, mut constant) = self.expr()?;
            let mut quad_c_terms: Vec<(usize, usize, f64)> = Vec::new();
            loop {
                let save_q = self.pos;
                let mut qsign = 1.0;
                while let Some(t) = self.peek() {
                    match t {
                        Tok::Plus => {}
                        Tok::Minus => qsign = -qsign,
                        _ => break,
                    }
                    self.pos += 1;
                }
                if let Some(Tok::Num(v)) = self.peek() {
                    qsign *= *v;
                    self.pos += 1;
                    if matches!(self.peek(), Some(Tok::Star)) {
                        self.pos += 1;
                    }
                }
                if matches!(self.peek(), Some(Tok::LBracket)) {
                    let (_, qt) = self.parse_quad_terms(qsign)?;
                    quad_c_terms.extend(qt);
                    let (more_t, more_c) = self.expr()?;
                    terms.extend(more_t);
                    constant.extend(more_c);
                    continue;
                }
                self.pos = save_q;
                break;
            }
            let constant = self.numbers.sum(constant)?;
            if !constant.value().is_finite() {
                return parse_err(line, "non-finite constraint constant");
            }
            if terms.is_empty() && quad_c_terms.is_empty() {
                return parse_err(line, "constraint has no variables");
            }
            let tail = match self.peek() {
                Some(Tok::Cmp(_)) => {
                    let c = self.cmp()?;
                    let v = self.number()?;
                    Some((c, v))
                }
                _ => None,
            };
            // Capture the LP sign before shifting can change the sign of an underflowed zero.
            let source = match (lead, tail) {
                (Some((v, _)), None) => Some((lead_token, v)),
                (None, Some((_, v))) => Some((self.pos - 1, v)),
                _ => None,
            };
            let tail = match tail {
                Some((c, v)) => Some((c, self.numbers.shift(v, &constant)?)),
                None => None,
            };
            let lead = match lead {
                Some((v, c)) => Some((self.numbers.shift(v, &constant)?, c)),
                None => None,
            };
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
                (Some((v1, c1)), Some((c2, v2))) => match (c1, c2) {
                    (Cmp::Le, Cmp::Le) => {
                        lo = v1;
                        hi = v2;
                    }
                    (Cmp::Ge, Cmp::Ge) => {
                        lo = v2;
                        hi = v1;
                    }
                    _ => return parse_err(line, "invalid chained constraint"),
                },
                (lead, tail) => {
                    if let Some((v, c)) = lead {
                        apply(c, v, false);
                    }
                    if let Some((c, v)) = tail {
                        apply(c, v, true);
                    }
                }
            }
            if matches!(self.peek(), Some(Tok::Cmp(_))) {
                return parse_err(line, "unexpected extra comparison operator");
            }
            if lo.is_nan() || hi.is_nan() || lo == f64::INFINITY || hi == f64::NEG_INFINITY || lo > hi {
                return parse_err(line, "inconsistent constraint bounds");
            }
            let mut e = LinExpr::new();
            for (j, a) in terms {
                e.add_term(Var(j), a);
            }
            self.numbers.group(&mut e)?;
            if !quad_c_terms.is_empty() {
                if ind_prefix.is_some() {
                    return parse_err(line, "indicator constraint cannot contain quadratic terms");
                }
                if lo.is_finite() && hi.is_finite() {
                    return parse_err(line, "quadratic equality/ranged constraints are not convex");
                }
                let (qvec, lin_e, rhs) = if hi.is_finite() {
                    let qv: Vec<(Var, Var, f64)> = quad_c_terms.into_iter().map(|(u, v, c)| (Var(u), Var(v), c)).collect();
                    (qv, e, hi)
                } else {
                    let qv: Vec<(Var, Var, f64)> = quad_c_terms.into_iter().map(|(u, v, c)| (Var(u), Var(v), -c)).collect();
                    (qv, -e, -lo)
                };
                if let Err(msg) = self.p.try_add_quad_constr(&qvec, lin_e, rhs) {
                    return parse_err(line, msg);
                }
                continue;
            }
            if let Some((bcol, active_val)) = ind_prefix {
                self.pending_indicators.push((line, bcol, active_val, e, (lo, hi)));
                continue;
            }
            let c = self.p.try_add_constr(e, (lo, hi)).map_err(|err| Error::Parse { line, msg: err.to_string() })?;
            if constant.value() == 0.
                && lo.is_finite() != hi.is_finite()
                && let Some((index, v)) = source
            {
                self.numbers.row(index, c.0, v.is_sign_negative());
            }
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
                if Self::is_reserved_var(&n) {
                    return parse_err(line, format!("reserved word '{n}' cannot be used as a variable name"));
                }
                self.pos += 1;
                let j = self.col(&n);
                let (lb, ub) = if let Some(Tok::Cmp(_)) = self.peek() {
                    let c2 = self.cmp()?;
                    let w = self.number()?;
                    match (c1, c2) {
                        (Cmp::Le, Cmp::Le) => (Some(v), Some(w)),
                        (Cmp::Ge, Cmp::Ge) => (Some(w), Some(v)),
                        _ => return parse_err(line, "invalid bound"),
                    }
                } else {
                    match c1 {
                        Cmp::Le => (Some(v), None),
                        Cmp::Ge => (None, Some(v)),
                        Cmp::Eq => (Some(v), Some(v)),
                    }
                };
                if matches!(self.peek(), Some(Tok::Cmp(_))) {
                    return parse_err(line, "invalid bound");
                }
                lbub = Some((j, lb, ub));
            } else if let Some(Tok::Name(n)) = self.peek().cloned() {
                if Self::is_reserved_var(&n) {
                    return parse_err(line, format!("reserved word '{n}' cannot be used as a variable name"));
                }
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
                        if matches!(self.peek(), Some(Tok::Cmp(_))) {
                            return parse_err(line, "invalid bound");
                        }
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
            if let Some(l) = lb {
                if l.is_nan() || l == f64::INFINITY {
                    return parse_err(line, "inconsistent bounds");
                }
                self.col_lb[j] = Some(l);
            }
            if let Some(u) = ub {
                if u.is_nan() || u == f64::NEG_INFINITY {
                    return parse_err(line, "inconsistent bounds");
                }
                self.col_ub[j] = Some(u);
            }
            if let (Some(l), Some(u)) = (lb, ub)
                && l > u
            {
                return parse_err(line, "inconsistent bounds");
            }
        }
        Ok(())
    }

    fn names_section(&mut self, binary: bool) -> Result<(), Error> {
        while self.pos < self.toks.len() && self.keyword().is_none() {
            let line = self.line();
            let Some(Tok::Name(n)) = self.peek().cloned() else {
                return parse_err(line, "variable name expected");
            };
            if Self::is_reserved_var(&n) {
                return parse_err(line, format!("reserved word '{n}' cannot be used as a variable name"));
            }
            self.pos += 1;
            let j = self.col(&n);
            self.p.set_integer(Var(j), true);
            if binary {
                self.col_bin[j] = true;
            }
        }
        Ok(())
    }

    fn sos_section(&mut self) -> Result<(), Error> {
        while self.pos < self.toks.len() && self.keyword().is_none() {
            let line = self.line();
            let _ = self.label();
            let Some(Tok::Name(kind_tok)) = self.peek().cloned() else {
                return parse_err(line, "SOS type ('S1' or 'S2') expected");
            };
            let kind = match kind_tok.to_ascii_uppercase().as_str() {
                "S1" => SosKind::Sos1,
                "S2" => SosKind::Sos2,
                other => return parse_err(line, format!("invalid SOS type '{other}' (expected S1 or S2)")),
            };
            self.pos += 1;
            if !matches!((self.peek(), self.peek_at(1)), (Some(Tok::Colon), Some(Tok::Colon))) {
                return parse_err(line, "'::' expected after SOS type");
            }
            self.pos += 2;
            let mut members: Vec<(Var, f64)> = Vec::new();
            let mut auto_w = 1.0f64;
            while self.pos < self.toks.len() && self.keyword().is_none() {
                if let Some(Tok::Name(n)) = self.peek() {
                    let is_s = n.eq_ignore_ascii_case("S1") || n.eq_ignore_ascii_case("S2");
                    if is_s && matches!((self.peek_at(1), self.peek_at(2)), (Some(Tok::Colon), Some(Tok::Colon))) {
                        break;
                    }
                    if matches!(self.peek_at(1), Some(Tok::Colon))
                        && let Some(Tok::Name(n2)) = self.peek_at(2)
                        && (n2.eq_ignore_ascii_case("S1") || n2.eq_ignore_ascii_case("S2"))
                        && matches!((self.peek_at(3), self.peek_at(4)), (Some(Tok::Colon), Some(Tok::Colon)))
                    {
                        break;
                    }
                }
                let mline = self.line();
                let Some(Tok::Name(vname)) = self.peek().cloned() else {
                    break;
                };
                if Self::is_reserved_var(&vname) {
                    return parse_err(mline, format!("reserved word '{vname}' cannot be used as a variable name"));
                }
                self.pos += 1;
                // a set orders variables the model already has: a new name here is a typo
                let Some(&j) = self.cols.get(vname.as_str()) else {
                    return parse_err(mline, format!("SOS member '{vname}' does not appear earlier in the model"));
                };
                let w = if matches!(self.peek(), Some(Tok::Colon)) {
                    self.pos += 1;
                    self.number()?
                } else {
                    let v = auto_w;
                    auto_w += 1.0;
                    v
                };
                members.push((Var(j), w));
            }
            if let Err(msg) = self.p.try_add_sos(kind, &members) {
                return parse_err(line, msg);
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
    parse_with(text, &mut Default::default())
}

pub(super) fn parse_with(text: &str, numbers: &mut super::numbers::Numbers) -> Result<(Problem, Names), Error> {
    let toks = tokenize(text, numbers)?;
    let mut ps = Parser {
        numbers,
        toks,
        pos: 0,
        p: Problem::new(Sense::Minimize),
        names: Names::default(),
        cols: HashMap::new(),
        row_names: Default::default(),
        col_lb: Vec::new(),
        col_ub: Vec::new(),
        col_bin: Vec::new(),
        seen_obj: false,
        pending_indicators: Vec::new(),
    };
    while ps.pos < ps.toks.len() {
        let Some((kw, len)) = ps.keyword() else {
            let t = &ps.toks[ps.pos];
            if let Tok::Name(w) = &t.tok {
                let w = w.to_ascii_lowercase();
                if t.line_start && w.starts_with("semi") {
                    return parse_err(t.line, format!("section '{w}' is not supported"));
                }
            }
            return parse_err(ps.line(), "section keyword expected");
        };
        ps.pos += len;
        match kw {
            Keyword::Minimize | Keyword::Maximize => {
                if ps.seen_obj {
                    return parse_err(ps.line(), "duplicate objective section");
                }
                ps.seen_obj = true;
                ps.p.set_sense(if kw == Keyword::Maximize { Sense::Maximize } else { Sense::Minimize });
                ps.objective()?;
            }
            Keyword::SubjectTo | Keyword::Indicators => ps.constraints()?,
            Keyword::Bounds => ps.bounds()?,
            Keyword::General => ps.names_section(false)?,
            Keyword::Binary => ps.names_section(true)?,
            Keyword::Sos => ps.sos_section()?,
            Keyword::End => break,
        }
    }
    if !ps.seen_obj {
        return parse_err(1, "objective section missing");
    }
    for j in 0..ps.p.num_vars() {
        let (l, u) = if ps.col_bin[j] {
            (ps.col_lb[j].unwrap_or(0.0).max(0.0), ps.col_ub[j].unwrap_or(1.0).min(1.0))
        } else {
            match (ps.col_lb[j], ps.col_ub[j]) {
                (Some(l), Some(u)) => (l, u),
                (Some(l), None) => (l, f64::INFINITY),
                (None, Some(u)) if u < 0.0 => (f64::NEG_INFINITY, u),
                (None, Some(u)) => (0.0, u),
                (None, None) => (0.0, f64::INFINITY),
            }
        };
        if l.is_nan() || u.is_nan() || l == f64::INFINITY || u == f64::NEG_INFINITY || l > u {
            let vname = ps.names.var_names.get(&j).map_or("?", String::as_str);
            return parse_err(ps.line(), format!("inconsistent bounds for variable '{vname}'"));
        }
        ps.p.set_bounds(Var(j), (l, u));
    }
    for (iline, bcol, active_val, expr, bnds) in ps.pending_indicators {
        if let Err(msg) = ps.p.try_add_indicator(Var(bcol), active_val, expr, bnds) {
            return parse_err(iline, msg);
        }
    }
    Ok((ps.p, ps.names))
}

/// Whether `s` can be written as a name in LP format.
pub(super) fn valid_name(s: &str) -> bool {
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
    // (and the sections of the extensions, which open wherever they start a line)
    !reserved.contains(&lower.as_str()) && !matches!(lower.as_str(), "sos" | "indicator" | "indicators")
}

/// Serialize a problem in CPLEX LP format.
pub fn to_string(p: &Model) -> String {
    p.to_lp_string()
}

pub(crate) fn write_problem(p: &Problem, nm: &Names) -> String {
    let with_cone_bounds = p.with_cone_signs_as_bounds();
    let p = with_cone_bounds.as_ref().unwrap_or(p);
    let m = p.num_constrs();
    let n = p.num_vars();
    let mut used_constrs: HashSet<String> = HashSet::with_capacity(m);
    let mut rn: Vec<String> = Vec::with_capacity(m);
    let mut next_row = 1usize;
    for i in 0..m {
        if let Some(s) = nm.constr_names.get(&i).map(String::as_str).filter(|s| valid_name(s))
            && used_constrs.insert(s.to_string())
        {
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
    let mut used_vars: HashSet<String> = HashSet::with_capacity(n);
    let mut cn: Vec<String> = Vec::with_capacity(n);
    let mut next_var = 1usize;
    for j in 0..n {
        if let Some(s) = nm.var_names.get(&j).map(String::as_str).filter(|s| valid_name(s))
            && used_vars.insert(s.to_string())
        {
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
    let prob_name: String =
        nm.name.as_deref().unwrap_or("Unknown").chars().map(|c| if c == '\n' || c == '\r' { ' ' } else { c }).collect();
    let _ = writeln!(out, "\\* Problem: {prob_name} *\\\n");
    out.push_str(match p.sense() {
        Sense::Minimize => "Minimize\n",
        Sense::Maximize => "Maximize\n",
    });
    let obj_name = nm.obj_name.as_deref().filter(|s| valid_name(s)).unwrap_or("obj");
    // A reader numbers the variables in the order it meets them. When that is not the
    // order of the model, the objective names every variable, the absent ones with a
    // coefficient of zero, so that the model read back has its columns where they were.
    let name_all = !keeps_column_order(p);
    let obj_terms: Vec<(String, f64)> =
        (0..n).filter(|&j| name_all || p.cols[j].obj != 0.0).map(|j| (cn[j].clone(), p.cols[j].obj)).collect();
    let mut referenced = vec![name_all; n];
    for j in 0..n {
        if p.cols[j].obj != 0.0 || p.cols[j].integer || !p.cols[j].coefs.is_empty() {
            referenced[j] = true;
        }
    }
    for (i, j, _) in p.hessian_entries() {
        referenced[i] = true;
        referenced[j] = true;
    }
    for qc in &p.qconstrs {
        for &(i, j, _) in &qc.q {
            referenced[i] = true;
            referenced[j] = true;
        }
        for &(j, _) in &qc.lin {
            referenced[j] = true;
        }
        if let Some((t, _)) = qc.soc_rhs {
            referenced[t] = true;
        }
    }
    for ind in &p.indicators {
        referenced[ind.bin] = true;
        for &(j, _) in &ind.terms {
            referenced[j] = true;
        }
    }
    for s in &p.sos {
        for &(j, _) in &s.members {
            referenced[j] = true;
        }
    }
    if obj_terms.is_empty() && n > 0 {
        referenced[0] = true;
    }
    let mut line = format!(" {obj_name}:");
    write_terms(&mut out, &mut line, &obj_terms, cn.first());
    if p.obj_offset() != 0.0 {
        push_piece(&mut out, &mut line, &signed(p.obj_offset()));
    }
    if p.has_quadratic() {
        push_piece(&mut out, &mut line, "+ [");
        let mut first = true;
        let mut push_qterm = |val: f64, term: String| {
            let sign = if val < 0.0 {
                "- "
            } else if first {
                ""
            } else {
                "+ "
            };
            first = false;
            let mag = val.abs();
            let coef_str = if mag == 1.0 { String::new() } else { format!("{} ", fmt_num(mag)) };
            push_piece(&mut out, &mut line, &format!("{sign}{coef_str}{term}"));
        };
        for (i, j, q) in p.hessian_entries() {
            // Inside `[ ... ] / 2`: diagonal `q x_i ^ 2` contributes `0.5 * q * x_i^2`,
            // off-diagonal `(2*q) x_i * x_j` contributes `q * x_i * x_j`.
            if i == j {
                push_qterm(q, format!("{} ^ 2", cn[i]));
            } else if (2.0 * q).is_finite() {
                push_qterm(2.0 * q, format!("{} * {}", cn[i], cn[j]));
            } else {
                // Split into two terms so `2.0 * q` never overflows to `inf`.
                push_qterm(q, format!("{} * {}", cn[i], cn[j]));
                push_qterm(q, format!("{} * {}", cn[i], cn[j]));
            }
        }
        push_piece(&mut out, &mut line, "] / 2");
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
    let mut slacks: Vec<(String, f64, f64)> = Vec::new();
    let mut next_slack = 1usize;
    for i in 0..m {
        if row_terms[i].is_empty() && n == 0 && p.rows[i].lb <= 0.0 && 0.0 <= p.rows[i].ub {
            continue;
        }
        if row_terms[i].is_empty() && n > 0 {
            referenced[0] = true;
        }
        let (op, rhs) = match classify(p.rows[i].lb, p.rows[i].ub) {
            // a free row constrains nothing, and is written all the same: leaving it out
            // would move every later row up by one
            Bnd::Free => (">=", f64::NEG_INFINITY),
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
                slacks.push((s, l, u));
                ("=", 0.0)
            }
        };
        let mut line = format!(" {}:", rn[i]);
        write_terms(&mut out, &mut line, &row_terms[i], cn.first());
        push_piece(&mut out, &mut line, &format!("{op} {}", fmt_num(rhs)));
        out.push_str(&line);
        out.push('\n');
    }
    for (qi, qc) in p.qconstrs.iter().enumerate() {
        let mut line = format!(" ~qc_{}:", qi + 1);
        let lterms: Vec<(String, f64)> = qc.lin.iter().map(|&(j, a)| (cn[j].clone(), a)).collect();
        if !lterms.is_empty() {
            write_terms(&mut out, &mut line, &lterms, None);
        }
        push_piece(&mut out, &mut line, "+ [");
        let mut first = true;
        let mut push_qt = |val: f64, term: String| {
            let sign = if val < 0.0 {
                "- "
            } else if first {
                ""
            } else {
                "+ "
            };
            first = false;
            let mag = val.abs();
            let cs = if mag == 1.0 { String::new() } else { format!("{} ", fmt_num(mag)) };
            push_piece(&mut out, &mut line, &format!("{sign}{cs}{term}"));
        };
        for &(i, j, q) in &qc.q {
            if i == j {
                push_qt(0.5 * q, format!("{} ^ 2", cn[i]));
            } else {
                push_qt(q, format!("{} * {}", cn[i], cn[j]));
            }
        }
        if let Some((t, beta)) = qc.soc_rhs {
            push_qt(-(beta * beta), format!("{} ^ 2", cn[t]));
        }
        let rhs = if qc.soc_rhs.is_some() { 0.0 } else { qc.ub };
        push_piece(&mut out, &mut line, &format!("] <= {}", fmt_num(rhs)));
        out.push_str(&line);
        out.push('\n');
    }
    for (ii, ind) in p.indicators.iter().enumerate() {
        let aval = if ind.active_val { 1 } else { 0 };
        let ind_terms: Vec<(String, f64)> = ind.terms.iter().map(|&(j, a)| (cn[j].clone(), a)).collect();
        let emit_side = |out: &mut String, tag: &str, op: &str, rhs: f64| {
            let mut line = format!(" {tag}: {} = {aval} ->", cn[ind.bin]);
            write_terms(out, &mut line, &ind_terms, cn.first());
            push_piece(out, &mut line, &format!("{op} {}", fmt_num(rhs)));
            out.push_str(&line);
            out.push('\n');
        };
        match classify(ind.lb, ind.ub) {
            Bnd::Free => {}
            Bnd::Upper(u) => emit_side(&mut out, &format!("~ind_{}", ii + 1), "<=", u),
            Bnd::Lower(l) => emit_side(&mut out, &format!("~ind_{}", ii + 1), ">=", l),
            Bnd::Fixed(v) => emit_side(&mut out, &format!("~ind_{}", ii + 1), "=", v),
            Bnd::Double(l, u) => {
                emit_side(&mut out, &format!("~ind_{}_l", ii + 1), ">=", l);
                emit_side(&mut out, &format!("~ind_{}_u", ii + 1), "<=", u);
            }
        }
    }

    let mut bounds = String::new();
    for (s, l, u) in &slacks {
        let _ = writeln!(bounds, " {} <= {s} <= {}", fmt_num(*l), fmt_num(*u));
    }
    for j in 0..n {
        let c = &cn[j];
        let _ = match classify(p.cols[j].lb, p.cols[j].ub) {
            Bnd::Lower(0.0) if referenced[j] => Ok(()),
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
    if !p.sos.is_empty() {
        out.push_str("\nSOS\n");
        for (si, s) in p.sos.iter().enumerate() {
            let stype = match s.kind {
                SosKind::Sos1 => "S1",
                SosKind::Sos2 => "S2",
            };
            let mut line = format!(" s{}: {stype} ::", si + 1);
            for &(j, w) in &s.members {
                push_piece(&mut out, &mut line, &format!("{} : {}", cn[j], fmt_num(w)));
            }
            out.push_str(&line);
            out.push('\n');
        }
    }
    out.push_str("\nEnd\n");
    out
}

/// Whether a reader that numbers variables as it meets them, reading what
/// [`write_problem`] writes, gives every variable the index it has in `p`.
///
/// It meets the objective's variables first, then each row's, then those the `Bounds`
/// section names. Anything else in the model (quadratic terms, indicators, SOS sets,
/// the slack of a ranged row) names variables in between, so such a model is taken not
/// to keep its order.
fn keeps_column_order(p: &Problem) -> bool {
    let n = p.num_vars();
    if n == 0 {
        return true;
    }
    if p.has_quadratic() || p.has_extensions() {
        return false;
    }
    // a ranged row is written with a slack column of its own, which a reader meets in the
    // middle of the row: naming the model's variables first puts the slacks after them
    if p.rows.iter().any(|r| matches!(classify(r.lb, r.ub), Bnd::Double(..))) {
        return false;
    }
    let mut rows: Vec<Vec<usize>> = vec![Vec::new(); p.num_constrs()];
    for j in 0..n {
        for &(i, _) in &p.cols[j].coefs {
            rows[i].push(j);
        }
    }
    let mut met = vec![false; n];
    let mut next = 0usize;
    let mut meet = |j: usize| {
        if met[j] {
            return true;
        }
        met[j] = true;
        next += 1;
        j + 1 == next
    };
    let objective: Vec<usize> = (0..n).filter(|&j| p.cols[j].obj != 0.0).collect();
    // an objective or a row with no terms is written as zero times the first variable
    let first = [0usize];
    let lines = std::iter::once(&objective).chain(rows.iter());
    for line in lines {
        let line: &[usize] = if line.is_empty() { &first } else { line };
        if !line.iter().all(|&j| meet(j)) {
            return false;
        }
    }
    // the rest are met in the bounds section, in order, if each has a line there: a
    // variable that is in no objective and no row always has one, unless it is an integer
    // with the default bounds, which is first named among the generals
    (0..n).all(|j| met[j] || !(p.cols[j].integer && matches!(classify(p.cols[j].lb, p.cols[j].ub), Bnd::Lower(0.0))))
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
        assert!(parse("Minimize\n obj: x\nSubject To\n c: [ x ^ 2 ] = 1\nEnd\n").is_err());
    }

    #[test]
    fn a_constraint_name_names_one_row() {
        let err = parse("Minimize\n obj: x\nSubject To\n c: x >= 1\n c: x >= 2\nEnd\n").unwrap_err();
        assert!(err.to_string().contains("duplicate constraint name 'c'"), "{err}");
        // a name on a quadratic or an unnamed row does not clash with one on a linear row
        let m = parse("Minimize\n obj: x\nSubject To\n c: x >= 1\n d: [ x ^ 2 ] <= 4\n x >= 0.5\nEnd\n").unwrap();
        assert_eq!(m.num_constrs() + m.num_quad_constrs(), 3);
        let err = parse("Minimize\n obj: x\nSubject To\n c: x >= 1\n c: [ x ^ 2 ] <= 4\nEnd\n").unwrap_err();
        assert!(err.to_string().contains("duplicate constraint name"), "{err}");
    }

    #[test]
    fn an_sos_set_names_only_variables_the_model_has() {
        let base = "Minimize\n obj: x + y\nSubject To\n c: x + y >= 1\nBounds\n w <= 3\nSOS\n";
        let err = parse(&format!("{base} s1: S1:: x:1 zz:2\nEnd\n")).unwrap_err();
        assert!(err.to_string().contains("SOS member 'zz'"), "{err}");
        // one that only has a bound is in the model
        let m = parse(&format!("{base} s1: S1:: x:1 w:2\nEnd\n")).unwrap();
        assert_eq!(m.num_sos(), 1);
        // a variable used only by a set is written where the reader finds it
        let mut m = Model::new(Sense::Minimize);
        let x = m.add_var(0.0..=1.0, 1.0);
        let only = m.add_var(0.0.., 0.0);
        m.add_sos1(&[(x, 1.0), (only, 2.0)]);
        let back = parse(&m.to_lp_string()).unwrap();
        assert_eq!((back.num_vars(), back.num_sos()), (2, 1));
    }

    #[test]
    fn qcp_indicator_and_sos_round_trip() {
        let doc = "\
Minimize
 obj: -x - 2 y + 5 z
Subject To
 qc1: [ x ^ 2 + y ^ 2 ] <= 4
 ind1: z = 1 -> x + y >= 2.5
Bounds
 x free
 y free
Binary
 z
SOS
 s1: S1 :: x : 1  y : 2
End
";
        let m = parse(doc).unwrap();
        assert_eq!(m.num_quad_constrs(), 1);
        assert_eq!(m.num_indicators(), 1);
        assert_eq!(m.num_sos(), 1);
        let written = to_string(&m);
        let m2 = parse(&written).unwrap_or_else(|e| panic!("{e}\n{written}"));
        let opts = crate::Options::default();
        let s1 = m.solve(&opts).unwrap().into_optimal().unwrap();
        let s2 = m2.solve(&opts).unwrap().into_optimal().unwrap();
        assert!((s1.objective() - (-4.0)).abs() < 1e-5, "got {}", s1.objective());
        assert!((s1.objective() - s2.objective()).abs() < 1e-5);
        assert!(m.violations(&s1, false).max_primal() < 1e-5);
    }

    #[test]
    fn quadratic_objective_round_trip() {
        // min 2 x - 3 y + 5 + 0.5 * (4 x^2 + 6 x y + 6 y x + 10 y^2)
        //   = 2 x - 3 y + 5 + 2 x^2 + 6 x y + 5 y^2
        let doc = "\
Minimize
 obj: 2 x - 3 y + 5 + [ 4 x ^ 2 + 12 x * y + 10 y ^ 2 ] / 2
Subject To
 c1: x + y >= 1
End
";
        let m = parse(doc).unwrap();
        assert!(m.has_quadratic());
        let pt = [3.0, -2.0];
        let expected = 2.0 * 3.0 - 3.0 * (-2.0) + 5.0 + 2.0 * 9.0 + 6.0 * 3.0 * (-2.0) + 5.0 * 4.0;
        assert!((m.eval_objective(&pt) - expected).abs() < 1e-12);
        let written = to_string(&m);
        let m2 = parse(&written).unwrap_or_else(|e| panic!("{e}\n{written}"));
        assert!((m2.eval_objective(&pt) - expected).abs() < 1e-12);
        let h1: Vec<_> = m.hessian_entries().collect();
        let h2: Vec<_> = m2.hessian_entries().collect();
        assert_eq!(h1, h2);
        let opts = crate::Options::default();
        let z1 = m.solve(&opts).unwrap().into_optimal().unwrap().objective();
        let z2 = m2.solve(&opts).unwrap().into_optimal().unwrap().objective();
        assert!((z1 - z2).abs() < 1e-6 * (1.0 + z1.abs()), "{z1} vs {z2}");
    }

    /// Everything a caller holds by index: bounds, costs and entries of each column, and
    /// the bounds of each row.
    fn by_index(m: &Model) -> (Vec<(f64, f64, f64, bool, Vec<(usize, u64)>)>, Vec<(f64, f64)>) {
        let cols = m
            .vars()
            .map(|v| {
                let (l, u) = m.bounds(v);
                let mut entries: Vec<(usize, u64)> = m.column(v).map(|(c, a)| (c.index(), a.to_bits())).collect();
                entries.sort_unstable();
                (l, u, m.obj(v), m.is_integer(v), entries)
            })
            .collect();
        (cols, m.constrs().map(|c| m.constr_bounds(c)).collect())
    }

    #[test]
    fn a_round_trip_keeps_every_variable_and_row_where_it_was() {
        // issue #98: the objective names the second variable first, a row names the third
        // before the first, and one row is empty and free
        let mut m = Model::new(Sense::Maximize);
        let x = m.add_var((0.0, 1.0), 0.0);
        let _y = m.add_var((0.0, 2.0), 1.0);
        let z = m.add_var((0.0, 3.0), 0.0);
        m.add_constr(crate::LinExpr::new(), (f64::NEG_INFINITY, f64::INFINITY));
        let mut e = crate::LinExpr::new();
        e.add_term(z, 1.0);
        e.add_term(x, 1.0);
        m.add_constr(e, (f64::NEG_INFINITY, 2.5));
        let written = to_string(&m);
        let back = parse(&written).unwrap_or_else(|e| panic!("{e}\n{written}"));
        assert_eq!(by_index(&m), by_index(&back), "{written}");
    }

    #[test]
    fn a_model_already_in_reading_order_is_written_without_padding() {
        let mut m = Model::new(Sense::Minimize);
        let x = m.add_var((0.0, 4.0), 1.0);
        let y = m.add_var((0.0, f64::INFINITY), 0.0);
        let _unused = m.add_var((-1.0, 1.0), 0.0);
        m.add_constr(x + y, 1.0..);
        let written = to_string(&m);
        assert!(!written.contains("0 x_"), "{written}");
        let back = parse(&written).unwrap();
        assert_eq!(by_index(&m), by_index(&back), "{written}");
    }

    #[test]
    fn round_trips_keep_indices_whatever_the_order_of_first_mention() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = |k: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % k
        };
        for case in 0..200 {
            let mut m = Model::new(if next(2) == 0 { Sense::Minimize } else { Sense::Maximize });
            let n = 1 + next(7) as usize;
            let vars: Vec<_> = (0..n)
                .map(|_| {
                    let bounds = match next(5) {
                        0 => (0.0, f64::INFINITY),
                        1 => (f64::NEG_INFINITY, f64::INFINITY),
                        2 => (-(next(9) as f64), next(9) as f64 + 0.5),
                        3 => (f64::NEG_INFINITY, next(9) as f64 - 4.0),
                        _ => (2.0, 2.0),
                    };
                    let obj = if next(3) == 0 { next(9) as f64 - 4.0 } else { 0.0 };
                    if next(6) == 0 { m.add_int_var(bounds, obj) } else { m.add_var(bounds, obj) }
                })
                .collect();
            for _ in 0..next(6) {
                let mut e = crate::LinExpr::new();
                for &v in &vars {
                    if next(3) == 0 {
                        e.add_term(v, next(7) as f64 - 3.5);
                    }
                }
                let bounds = match next(4) {
                    0 => (f64::NEG_INFINITY, f64::INFINITY),
                    1 => (next(5) as f64, f64::INFINITY),
                    2 => (f64::NEG_INFINITY, next(5) as f64),
                    _ => (1.0, 1.0),
                };
                m.add_constr(e, bounds);
            }
            let written = to_string(&m);
            let back = parse(&written).unwrap_or_else(|e| panic!("case {case}: {e}\n{written}"));
            assert_eq!(by_index(&m), by_index(&back), "case {case}\n{written}");
        }
    }

    #[test]
    fn the_slack_of_a_ranged_row_comes_after_the_variables_of_the_model() {
        let mut m = Model::new(Sense::Minimize);
        let x = m.add_var((0.0, 4.0), 1.0);
        let y = m.add_var((0.0, f64::INFINITY), 0.0);
        m.add_constr(x, (1.0, 2.0));
        m.add_constr(x + y, 1.0..);
        let written = to_string(&m);
        let back = parse(&written).unwrap();
        assert_eq!((back.num_vars(), back.num_constrs()), (3, 2), "{written}");
        for (v, w) in m.vars().zip(back.vars()) {
            assert_eq!((m.bounds(v), m.obj(v)), (back.bounds(w), back.obj(w)), "{written}");
        }
        assert_eq!(back.var_name(crate::Var::from_index(2)), Some("~r_1"));
        let (a, b) = (m.solve(&crate::Options::default()).unwrap(), back.solve(&crate::Options::default()).unwrap());
        assert!((a.into_optimal().unwrap().objective() - b.into_optimal().unwrap().objective()).abs() < 1e-9);
    }
}
