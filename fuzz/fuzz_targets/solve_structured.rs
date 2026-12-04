#![no_main]

use std::time::Duration;

use feasible::{LinExpr, Method, Model, Options, Outcome, Sense, Var};
use libfuzzer_sys::fuzz_target;

struct ByteStream<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteStream<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn u8(&mut self) -> u8 {
        if self.pos >= self.buf.len() {
            return 0;
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        b
    }

    fn small_f64(&mut self) -> f64 {
        let raw = (self.u8() as i16) - 128;
        (raw as f64) * 0.25
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 6 {
        return;
    }
    let mut bs = ByteStream::new(data);
    let flags = bs.u8();
    let sense = if flags & 1 == 0 { Sense::Minimize } else { Sense::Maximize };
    let kind = (flags >> 1) & 0b11; // 0 = LP, 1 = MIP, 2 = QP/MIQP, 3 = QCP/Indicator/SOS
    let method = match (flags >> 3) & 0b11 {
        0 => Method::Auto,
        1 => Method::Primal,
        2 => Method::Barrier,
        _ => Method::Pdlp,
    };
    let presolve = (flags & 32) != 0;

    let n = ((bs.u8() % 6) + 1) as usize;
    let m = (bs.u8() % 6) as usize;

    let mut model = Model::new(sense);
    let mut vars: Vec<Var> = Vec::with_capacity(n);
    let mut bins: Vec<Var> = Vec::new();
    for _ in 0..n {
        let vtype = bs.u8() % 4;
        let obj = bs.small_f64();
        let a = bs.small_f64().clamp(-10.0, 10.0);
        let b = bs.small_f64().clamp(-10.0, 10.0);
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        let v = if kind >= 1 && vtype == 0 {
            let bv = model.add_bin_var(obj);
            bins.push(bv);
            bv
        } else if kind >= 1 && vtype == 1 {
            model.add_int_var(lo.floor()..=hi.ceil().max(lo.floor()), obj)
        } else if vtype == 2 {
            model.add_var(lo.., obj)
        } else {
            model.add_var(lo..=hi, obj)
        };
        vars.push(v);
    }

    for _ in 0..m {
        let rtype = bs.u8() % 3;
        let nnz = ((bs.u8() as usize) % n) + 1;
        let mut expr = LinExpr::new();
        for _ in 0..nnz {
            let idx = (bs.u8() as usize) % n;
            let coef = bs.small_f64();
            if coef != 0.0 {
                expr.add_term(vars[idx], coef);
            }
        }
        let rhs = bs.small_f64();
        match rtype {
            0 => {
                model.add_constr(expr, ..=rhs);
            }
            1 => {
                model.add_constr(expr, rhs..);
            }
            _ => {
                model.add_constr(expr, rhs);
            }
        }
    }

    if kind == 2 {
        // Diagonal PSD quadratic objective.
        let sgn = if sense == Sense::Maximize { -1.0 } else { 1.0 };
        for &v in vars.iter().take(3) {
            let diag = (bs.u8() % 8) as f64 * 0.5;
            if diag > 0.0 {
                model.add_quad_term(v, v, sgn * diag);
            }
        }
    } else if kind == 3 {
        // Optional convex quadratic constraint, indicator, and SOS1.
        let q_ub = (bs.u8() % 20) as f64 + 1.0;
        let q_terms: Vec<(Var, Var, f64)> = vars.iter().take(2).map(|&v| (v, v, 1.0)).collect();
        model.add_quad_constr(&q_terms, 0.0, q_ub);
        if let Some(&bv) = bins.first() {
            model.add_indicator(bv, true, vars[0], ..=5.0);
        }
        if vars.len() >= 2 && (bs.u8() & 1) != 0 {
            model.add_sos1(&[(vars[0], 1.0), (vars[1], 2.0)]);
        }
    }

    let opts =
        Options::default().method(method).presolve(presolve).threads(1).concurrent(false).time_limit(Duration::from_millis(50));

    if let Ok(outcome) = model.solve(&opts) {
        match outcome {
            Outcome::Optimal(sol) => {
                let viol = model.violations(&sol, false);
                assert!(
                    viol.bound_rel <= 1e-3 && viol.constr_rel <= 1e-3,
                    "excessive primal violation on optimal solve: {viol:?}"
                );
                if let Some(cb) = sol.certified_bound() {
                    let tol = 1e-4 * (1.0 + sol.objective().abs());
                    match sense {
                        Sense::Minimize => assert!(cb <= sol.objective() + tol),
                        Sense::Maximize => assert!(cb >= sol.objective() - tol),
                    }
                }
                if kind == 0 && sol.basis().is_some() {
                    let _ = model.sensitivity(&sol);
                }
            }
            Outcome::Infeasible if kind <= 1 => {
                let _ = model.compute_iis(&opts);
            }
            _ => {}
        }
    }
});
