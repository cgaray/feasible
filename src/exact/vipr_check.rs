//! Independent pure-Rust exact rational verifier for VIPR 1.0 MILP certificates.
//!
//! Implements Cheung, Gleixner & Steffy, *"Verifying Integer Programming
//! Results"* (IPCO 2017; VIPR 1.0 specification) with zero shared logic from
//! the solver or certificate emitter.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::BufRead;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::error::Error;

/// Proven claim verified from the `RTP` and `DER` sections of a VIPR 1.0 certificate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ViprClaim {
    /// Model is proven infeasible.
    Infeasible,
    /// Optimal objective value is proven to lie in `[lower, upper]` (`None` = `-inf` / `+inf`).
    Range {
        /// Proven lower bound (`None` = `-inf`).
        lower: Option<BigRational>,
        /// Proven upper bound (`None` = `+inf`).
        upper: Option<BigRational>,
    },
}

/// Summary returned by [`verify_vipr`].
#[derive(Debug, Clone)]
pub struct ViprVerifySummary {
    /// VIPR specification version (e.g. `"1.0"`).
    pub version: String,
    /// Verified certificate claim.
    pub claim: ViprClaim,
    /// Best objective among verified feasible solutions in `SOL`, if any.
    pub best_objective: Option<BigRational>,
    /// Total number of derived constraints (`DER`) verified.
    pub derivations: usize,
}

#[derive(Clone)]
struct Con {
    sense: u8, // b'E', b'L', b'G'
    rhs: BigRational,
    /// Canonical strictly sorted `(var_idx, non_zero_coef)`.
    coefs: Vec<(usize, BigRational)>,
    asm: BTreeSet<usize>,
}

struct TokenStream<R: BufRead> {
    reader: R,
    line_buf: String,
    tokens: Vec<String>,
    pos: usize,
}

impl<R: BufRead> TokenStream<R> {
    fn new(reader: R) -> Self {
        Self { reader, line_buf: String::new(), tokens: Vec::new(), pos: 0 }
    }

    fn next_tok(&mut self) -> Result<String, Error> {
        while self.pos >= self.tokens.len() {
            self.line_buf.clear();
            let n = self.reader.read_line(&mut self.line_buf).map_err(Error::Io)?;
            if n == 0 {
                return Err(inv("unexpected end of VIPR certificate"));
            }
            let trimmed = self.line_buf.trim_start();
            if trimmed.is_empty() || trimmed.starts_with('%') {
                continue;
            }
            self.tokens = trimmed.split_whitespace().map(str::to_string).collect();
            self.pos = 0;
        }
        let t = std::mem::take(&mut self.tokens[self.pos]);
        self.pos += 1;
        Ok(t)
    }

    fn expect(&mut self, word: &str) -> Result<(), Error> {
        let t = self.next_tok()?;
        if t != word { Err(inv(format!("expected '{word}', found '{t}'"))) } else { Ok(()) }
    }

    fn next_usize(&mut self) -> Result<usize, Error> {
        let t = self.next_tok()?;
        t.parse::<usize>().map_err(|_| inv(format!("invalid non-negative integer '{t}'")))
    }

    fn next_isize(&mut self) -> Result<isize, Error> {
        let t = self.next_tok()?;
        t.parse::<isize>().map_err(|_| inv(format!("invalid integer '{t}'")))
    }
}

fn inv(msg: impl Into<String>) -> Error {
    Error::Parse { line: 0, msg: format!("invalid VIPR certificate: {}", msg.into()) }
}

/// The largest power of ten accepted in a decimal token. No certificate needs a larger one,
/// and one too large for `BigInt::pow` must never wrap around to a small one.
const MAX_POW10: u64 = 1_000_000;

/// Parse an exact rational token (`p/q`, integer, or decimal/scientific notation).
fn parse_rat(tok: &str) -> Result<BigRational, Error> {
    let low = tok.to_ascii_lowercase();
    if matches!(low.as_str(), "inf" | "+inf" | "-inf" | "nan" | "+nan" | "-nan") {
        return Err(inv(format!("non-finite rational '{tok}'")));
    }
    if let Some((p_s, q_s)) = tok.split_once('/') {
        let p: BigInt = p_s.parse().map_err(|_| inv(format!("invalid numerator in '{tok}'")))?;
        let q: BigInt = q_s.parse().map_err(|_| inv(format!("invalid denominator in '{tok}'")))?;
        if q.is_zero() || q.is_negative() {
            return Err(inv(format!("invalid denominator in '{tok}'")));
        }
        return Ok(BigRational::new(p, q));
    }
    if !tok.contains('.') && !tok.contains('e') && !tok.contains('E') {
        let n: BigInt = tok.parse().map_err(|_| inv(format!("invalid integer rational '{tok}'")))?;
        return Ok(BigRational::from_integer(n));
    }
    // Exact decimal `[+-]int[.frac][e[+-]exp]`.
    let (neg, rest) = if let Some(r) = tok.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = tok.strip_prefix('+') {
        (false, r)
    } else {
        (false, tok)
    };
    let (mant, exp_i64) = match rest.split_once(['e', 'E']) {
        Some((m, e)) => {
            let ex: i64 = e.parse().map_err(|_| inv(format!("invalid exponent in '{tok}'")))?;
            (m, ex)
        }
        None => (rest, 0i64),
    };
    let (ip, fp) = mant.split_once('.').unwrap_or((mant, ""));
    if (ip.is_empty() && fp.is_empty()) || !ip.chars().all(|c| c.is_ascii_digit()) || !fp.chars().all(|c| c.is_ascii_digit()) {
        return Err(inv(format!("invalid decimal rational '{tok}'")));
    }
    let digits_str = format!("{ip}{fp}");
    let mut num: BigInt = digits_str.parse().map_err(|_| inv(format!("invalid digits in '{tok}'")))?;
    if neg {
        num = -num;
    }
    let pow10 = exp_i64.saturating_sub(fp.len() as i64);
    if pow10.unsigned_abs() > MAX_POW10 {
        return Err(inv(format!("exponent out of range in '{tok}'")));
    }
    if pow10 >= 0 {
        let scale = BigInt::from(10u32).pow(pow10 as u32);
        Ok(BigRational::from_integer(num * scale))
    } else {
        let den = BigInt::from(10u32).pow((-pow10) as u32);
        Ok(BigRational::new(num, den))
    }
}

#[derive(Clone, PartialEq, Eq)]
enum RtpBound {
    NegInf,
    PosInf,
    Fin(BigRational),
}

fn parse_rtp_bound(tok: &str) -> Result<RtpBound, Error> {
    match tok {
        "inf" | "+inf" => Ok(RtpBound::PosInf),
        "-inf" => Ok(RtpBound::NegInf),
        _ => Ok(RtpBound::Fin(parse_rat(tok)?)),
    }
}

fn normalize_coefs(mut raw: Vec<(usize, BigRational)>) -> Vec<(usize, BigRational)> {
    raw.sort_unstable_by_key(|&(i, _)| i);
    let mut out: Vec<(usize, BigRational)> = Vec::with_capacity(raw.len());
    for (i, c) in raw {
        if c.is_zero() {
            continue;
        }
        match out.last_mut() {
            Some(last) if last.0 == i => {
                last.1 += c;
                if last.1.is_zero() {
                    out.pop();
                }
            }
            _ => out.push((i, c)),
        }
    }
    out
}

fn read_constraint<R: BufRead>(
    tk: &mut TokenStream<R>,
    obj: &[(usize, BigRational)],
    n: usize,
) -> Result<(String, u8, BigRational, Vec<(usize, BigRational)>), Error> {
    let name = tk.next_tok()?;
    let s_tok = tk.next_tok()?;
    let sense = match s_tok.as_str() {
        "E" => b'E',
        "L" => b'L',
        "G" => b'G',
        _ => return Err(inv(format!("{name}: invalid constraint sense '{s_tok}'"))),
    };
    let rhs = parse_rat(&tk.next_tok()?)?;
    let t = tk.next_tok()?;
    let coefs = if t == "OBJ" {
        obj.to_vec()
    } else {
        let k: usize = t.parse().map_err(|_| inv(format!("{name}: invalid term count '{t}'")))?;
        let mut raw = Vec::with_capacity(k);
        for _ in 0..k {
            let idx = tk.next_usize()?;
            if idx >= n {
                return Err(inv(format!("{name}: variable index {idx} out of range 0..{n}")));
            }
            let c = parse_rat(&tk.next_tok()?)?;
            if !c.is_zero() {
                raw.push((idx, c));
            }
        }
        normalize_coefs(raw)
    };
    Ok((name, sense, rhs, coefs))
}

fn is_absurd(sense: u8, rhs: &BigRational, coefs: &[(usize, BigRational)]) -> bool {
    if !coefs.is_empty() {
        return false;
    }
    match sense {
        b'G' => rhs.is_positive(),
        b'L' => rhs.is_negative(),
        b'E' => !rhs.is_zero(),
        _ => false,
    }
}

fn dominates(c1: (u8, &BigRational, &[(usize, BigRational)]), c2: (u8, &BigRational, &[(usize, BigRational)])) -> bool {
    let (s1, b1, a1) = c1;
    let (s2, b2, a2) = c2;
    if is_absurd(s1, b1, a1) {
        return true;
    }
    if a1 != a2 {
        return false;
    }
    match s2 {
        b'G' => matches!(s1, b'G' | b'E') && b1 >= b2,
        b'L' => matches!(s1, b'L' | b'E') && b1 <= b2,
        b'E' => s1 == b'E' && b1 == b2,
        _ => false,
    }
}

fn combine_linear(
    cons: &[Option<Con>],
    pairs: &[(usize, BigRational)],
) -> Result<(u8, BigRational, Vec<(usize, BigRational)>), Error> {
    let mut raw: Vec<(usize, BigRational)> = Vec::new();
    let mut rhs = BigRational::zero();
    let mut dir: i8 = 0; // 0 = E, +1 = G, -1 = L
    for (idx, lam) in pairs {
        if lam.is_zero() {
            continue;
        }
        let c = cons[*idx].as_ref().ok_or_else(|| inv(format!("reference {idx} was already discarded")))?;
        let s_dir: i8 = match c.sense {
            b'G' => 1,
            b'L' => -1,
            b'E' => 0,
            _ => unreachable!(),
        };
        if s_dir != 0 {
            let term_dir = if (lam.is_positive() && s_dir > 0) || (lam.is_negative() && s_dir < 0) { 1 } else { -1 };
            if dir != 0 && dir != term_dir {
                return Err(inv("linear combination multipliers violate VIPR sign rule"));
            }
            dir = term_dir;
        }
        for (j, coef) in &c.coefs {
            raw.push((*j, lam * coef));
        }
        rhs += lam * &c.rhs;
    }
    let sense = match dir {
        0 => b'E',
        1 => b'G',
        _ => b'L',
    };
    Ok((sense, rhs, normalize_coefs(raw)))
}

/// Verify a VIPR 1.0 certificate from `reader` in exact rational arithmetic.
pub fn verify_vipr(reader: impl BufRead) -> Result<ViprVerifySummary, Error> {
    let mut tk = TokenStream::new(reader);
    tk.expect("VER")?;
    let version = tk.next_tok()?;
    if !version.starts_with("1.") {
        return Err(inv(format!("unsupported VIPR version '{version}'")));
    }

    tk.expect("VAR")?;
    let n = tk.next_usize()?;
    let mut var_names = Vec::with_capacity(n);
    for _ in 0..n {
        var_names.push(tk.next_tok()?);
    }

    tk.expect("INT")?;
    let n_int = tk.next_usize()?;
    let mut is_int = vec![false; n];
    for _ in 0..n_int {
        let j = tk.next_usize()?;
        if j >= n {
            return Err(inv(format!("INT variable index {j} out of range 0..{n}")));
        }
        is_int[j] = true;
    }

    tk.expect("OBJ")?;
    let obj_sense_str = tk.next_tok()?;
    let is_min = match obj_sense_str.as_str() {
        "min" => true,
        "max" => false,
        _ => return Err(inv(format!("invalid OBJ sense '{obj_sense_str}'"))),
    };
    let n_obj = tk.next_usize()?;
    let mut obj_raw = Vec::with_capacity(n_obj);
    for _ in 0..n_obj {
        let j = tk.next_usize()?;
        if j >= n {
            return Err(inv(format!("OBJ variable index {j} out of range 0..{n}")));
        }
        let c = parse_rat(&tk.next_tok()?)?;
        if !c.is_zero() {
            obj_raw.push((j, c));
        }
    }
    let obj = normalize_coefs(obj_raw);

    tk.expect("CON")?;
    let m = tk.next_usize()?;
    let _b_cnt = tk.next_usize()?; // informative bound count
    let mut cons: Vec<Option<Con>> = Vec::with_capacity(m);
    for _ in 0..m {
        let (_, sense, rhs, coefs) = read_constraint(&mut tk, &obj, n)?;
        cons.push(Some(Con { sense, rhs, coefs, asm: BTreeSet::new() }));
    }

    tk.expect("RTP")?;
    let rtp_kind = tk.next_tok()?;
    let (is_infeas, rtp_lb, rtp_ub) = match rtp_kind.as_str() {
        "infeas" => (true, RtpBound::NegInf, RtpBound::PosInf),
        "range" => {
            let lb = parse_rtp_bound(&tk.next_tok()?)?;
            let ub = parse_rtp_bound(&tk.next_tok()?)?;
            if lb == RtpBound::PosInf || ub == RtpBound::NegInf {
                return Err(inv("invalid infinite RTP range"));
            }
            if let (RtpBound::Fin(l), RtpBound::Fin(u)) = (&lb, &ub)
                && l > u
            {
                return Err(inv("RTP lower bound exceeds upper bound"));
            }
            (false, lb, ub)
        }
        _ => return Err(inv(format!("unknown RTP claim '{rtp_kind}'"))),
    };

    tk.expect("SOL")?;
    let n_sol = tk.next_usize()?;
    if is_infeas && n_sol > 0 {
        return Err(inv("infeasibility claimed but solutions are listed in SOL"));
    }
    let mut best_obj: Option<BigRational> = None;
    let mut sol_map: HashMap<usize, BigRational> = HashMap::new();
    for _ in 0..n_sol {
        let _sol_name = tk.next_tok()?;
        let nnz = tk.next_usize()?;
        sol_map.clear();
        for _ in 0..nnz {
            let j = tk.next_usize()?;
            if j >= n {
                return Err(inv(format!("SOL variable index {j} out of range 0..{n}")));
            }
            let val = parse_rat(&tk.next_tok()?)?;
            if is_int[j] && !val.is_integer() {
                return Err(inv(format!("SOL variable '{}' = {val} is not integral", var_names[j])));
            }
            if !val.is_zero() {
                sol_map.insert(j, val);
            }
        }
        for (ci, c_opt) in cons[..m].iter().enumerate() {
            let c = c_opt.as_ref().unwrap();
            let mut act = BigRational::zero();
            for (j, a) in &c.coefs {
                if let Some(xv) = sol_map.get(j) {
                    act += a * xv;
                }
            }
            let ok = match c.sense {
                b'E' => act == c.rhs,
                b'L' => act <= c.rhs,
                b'G' => act >= c.rhs,
                _ => false,
            };
            if !ok {
                return Err(inv(format!("SOL violates problem constraint {ci}")));
            }
        }
        let mut z = BigRational::zero();
        for (j, c) in &obj {
            if let Some(xv) = sol_map.get(j) {
                z += c * xv;
            }
        }
        let better = match &best_obj {
            None => true,
            Some(cur) => {
                if is_min {
                    &z < cur
                } else {
                    &z > cur
                }
            }
        };
        if better {
            best_obj = Some(z);
        }
    }

    if !is_infeas {
        let primal_req = if is_min { &rtp_ub } else { &rtp_lb };
        if let RtpBound::Fin(req) = primal_req {
            let Some(best) = &best_obj else {
                return Err(inv("finite RTP primal bound requires a feasible solution in SOL"));
            };
            if (is_min && best > req) || (!is_min && best < req) {
                return Err(inv(format!("best SOL objective {best} does not attain RTP primal bound {req}")));
            }
        }
    }

    tk.expect("DER")?;
    let d = tk.next_usize()?;
    cons.reserve(d);
    let mut drop_at: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut used_refs: HashSet<usize> = HashSet::new();

    for k in 0..d {
        let idx = m + k;
        let (name, s, b, a) = read_constraint(&mut tk, &obj, n)?;
        tk.expect("{")?;
        let reason = tk.next_tok()?;
        let asm = match reason.as_str() {
            "asm" => {
                let mut set = BTreeSet::new();
                set.insert(idx);
                set
            }
            "lin" | "rnd" => {
                let p = tk.next_usize()?;
                used_refs.clear();
                let mut pairs = Vec::with_capacity(p);
                for _ in 0..p {
                    let r_idx = tk.next_usize()?;
                    let lam = parse_rat(&tk.next_tok()?)?;
                    if r_idx >= idx || !used_refs.insert(r_idx) {
                        return Err(inv(format!("{name}: invalid or duplicate reference {r_idx}")));
                    }
                    if cons[r_idx].is_none() {
                        return Err(inv(format!("{name}: reference {r_idx} was already discarded")));
                    }
                    pairs.push((r_idx, lam));
                }
                let (cs, mut cb, ca) = combine_linear(&cons, &pairs)?;
                let mut u_asm = BTreeSet::new();
                for &(r_idx, _) in &pairs {
                    for &as_id in &cons[r_idx].as_ref().unwrap().asm {
                        u_asm.insert(as_id);
                    }
                }
                if reason == "rnd" {
                    if cs == b'E' {
                        return Err(inv(format!("{name}: 'rnd' cannot be applied to an equality")));
                    }
                    for (j, coef) in &ca {
                        if !is_int[*j] || !coef.is_integer() {
                            return Err(inv(format!("{name}: 'rnd' requires integer coefficients on integer variables")));
                        }
                    }
                    cb = if cs == b'G' { cb.ceil() } else { cb.floor() };
                }
                if !dominates((cs, &cb, &ca), (s, &b, &a)) {
                    return Err(inv(format!("{name}: derived combination does not dominate stated constraint")));
                }
                u_asm
            }
            "uns" => {
                let i1 = tk.next_usize()?;
                let l1 = tk.next_usize()?;
                let i2 = tk.next_usize()?;
                let l2 = tk.next_usize()?;
                for r_idx in [i1, l1, i2, l2] {
                    if r_idx >= idx || cons[r_idx].is_none() {
                        return Err(inv(format!("{name}: invalid or discarded reference {r_idx} in 'uns'")));
                    }
                }
                for r_idx in [i1, i2] {
                    let rc = cons[r_idx].as_ref().unwrap();
                    if !dominates((rc.sense, &rc.rhs, &rc.coefs), (s, &b, &a)) {
                        return Err(inv(format!("{name}: branch result {r_idx} does not dominate stated constraint")));
                    }
                }
                let cl1 = cons[l1].as_ref().unwrap();
                let cl2 = cons[l2].as_ref().unwrap();
                let (le_c, ge_c) = if cl1.sense == b'G' && cl2.sense == b'L' { (cl2, cl1) } else { (cl1, cl2) };
                let one = BigRational::one();
                if le_c.sense != b'L'
                    || ge_c.sense != b'G'
                    || le_c.coefs != ge_c.coefs
                    || !le_c.rhs.is_integer()
                    || ge_c.rhs != &le_c.rhs + &one
                {
                    return Err(inv(format!("{name}: {l1} and {l2} do not form an integer split disjunction")));
                }
                for (j, coef) in &le_c.coefs {
                    if !is_int[*j] || !coef.is_integer() {
                        return Err(inv(format!("{name}: split disjunction uses non-integer variable or coefficient")));
                    }
                }
                let mut u_asm = cons[i1].as_ref().unwrap().asm.clone();
                u_asm.remove(&l1);
                for &as_id in &cons[i2].as_ref().unwrap().asm {
                    if as_id != l2 {
                        u_asm.insert(as_id);
                    }
                }
                u_asm
            }
            "sol" => {
                let Some(best) = &best_obj else {
                    return Err(inv(format!("{name}: 'sol' derivation without solutions in SOL")));
                };
                if a != obj {
                    return Err(inv(format!("{name}: 'sol' derivation must have OBJ coefficients")));
                }
                let ok = (is_min && s == b'L' && &b >= best) || (!is_min && s == b'G' && &b <= best);
                if !ok {
                    return Err(inv(format!("{name}: 'sol' bound is not implied by listed solutions")));
                }
                BTreeSet::new()
            }
            other => return Err(inv(format!("{name}: unknown derivation reason '{other}'"))),
        };
        tk.expect("}")?;
        let last = tk.next_isize()?;
        cons.push(Some(Con { sense: s, rhs: b, coefs: a, asm }));
        if k + 1 < d {
            if last < 0 {
                cons[idx] = None;
            } else {
                let lu = last as usize;
                if lu <= idx {
                    return Err(inv(format!("{name}: last-use index {lu} does not follow {idx}")));
                }
                drop_at.entry(lu).or_default().push(idx);
            }
        }
        if let Some(to_drop) = drop_at.remove(&idx) {
            for di in to_drop {
                cons[di] = None;
            }
        }
    }

    let need_proof = is_infeas || (is_min && rtp_lb != RtpBound::NegInf) || (!is_min && rtp_ub != RtpBound::PosInf);
    if need_proof {
        if d == 0 {
            return Err(inv("RTP claim requires derivations, got DER 0"));
        }
        let final_con = cons.last().and_then(|c| c.as_ref()).ok_or_else(|| inv("final derived constraint was discarded"))?;
        if !final_con.asm.is_empty() {
            return Err(inv("final derived constraint still depends on active assumptions"));
        }
        if is_infeas {
            if !is_absurd(final_con.sense, &final_con.rhs, &final_con.coefs) {
                return Err(inv("final derived constraint is not an absurdity (`0 >= c > 0`)"));
            }
        } else if is_min {
            if let RtpBound::Fin(lb) = &rtp_lb
                && !dominates((final_con.sense, &final_con.rhs, &final_con.coefs), (b'G', lb, &obj))
            {
                return Err(inv("final derived constraint does not prove OBJ >= lower_bound"));
            }
        } else if let RtpBound::Fin(ub) = &rtp_ub
            && !dominates((final_con.sense, &final_con.rhs, &final_con.coefs), (b'L', ub, &obj))
        {
            return Err(inv("final derived constraint does not prove OBJ <= upper_bound"));
        }
    }

    let claim = if is_infeas {
        ViprClaim::Infeasible
    } else {
        let lower = match rtp_lb {
            RtpBound::Fin(v) => Some(v),
            _ => None,
        };
        let upper = match rtp_ub {
            RtpBound::Fin(v) => Some(v),
            _ => None,
        };
        ViprClaim::Range { lower, upper }
    };
    Ok(ViprVerifySummary { version, claim, best_objective: best_obj, derivations: d })
}
