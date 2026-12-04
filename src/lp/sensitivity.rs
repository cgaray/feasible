//! Post-optimality LP sensitivity analysis (objective coefficient and
//! constraint right-hand-side stability intervals).

use super::{Engine, LpData, LpParams, LuFactor};
use crate::problem::{Constr, Problem, Sense, Var};
use crate::solution::{BasisStatus as St, Error, Solution};

/// Post-optimality stability intervals for an optimal LP basis.
///
/// Each interval `(lo, hi)` gives the range over which a single objective
/// coefficient (holding all other data fixed) or a single constraint's active
/// right-hand side (holding all other data fixed) can vary while keeping the
/// current optimal basis primal- and dual-feasible.
#[derive(Debug, Clone)]
pub struct Sensitivity {
    /// Objective coefficient stability range `(min_obj, max_obj)` for each variable.
    pub obj_range: Vec<(f64, f64)>,
    /// Active right-hand-side stability range `(min_rhs, max_rhs)` for each constraint.
    pub constr_range: Vec<(f64, f64)>,
}

impl Sensitivity {
    /// Stability interval `(min_obj, max_obj)` of variable `v`'s objective coefficient.
    pub fn var_obj_range(&self, v: Var) -> (f64, f64) {
        self.obj_range[v.0]
    }

    /// Stability interval `(min_rhs, max_rhs)` of constraint `c`'s right-hand side.
    pub fn constr_rhs_range(&self, c: Constr) -> (f64, f64) {
        self.constr_range[c.0]
    }
}

pub(crate) fn compute_sensitivity(prob: &Problem, sol: &Solution) -> Result<Sensitivity, Error> {
    if prob.has_quadratic() || prob.has_extensions() {
        return Err(Error::Unsupported("sensitivity analysis is only supported for linear programs".into()));
    }
    let Some(basis) = sol.basis() else {
        return Err(Error::Unsupported("solution does not carry an LP simplex basis".into()));
    };
    let (m, n) = (prob.num_constrs(), prob.num_vars());
    let Some(stat) = basis.to_internal(m, n) else {
        return Err(Error::Unsupported("solution basis dimensions do not match this model".into()));
    };

    let data = LpData::from_model(prob);
    let params = LpParams::default();
    let mut eng = Engine::new(&data, &params, LuFactor::new(), None, Some(&stat));
    eng.init_tableau();

    const PIV_TOL: f64 = 1e-11;
    let nt = m + n;
    let maximize = prob.sense == Sense::Maximize;

    // 1. Objective coefficient stability ranges `obj_range[j]`.
    let mut obj_range = Vec::with_capacity(n);
    let mut rho_buf = vec![0.0; m];
    for j in 0..n {
        let v = m + j;
        let orig_obj = prob.cols[j].obj;
        let (dc_min, dc_max) = match eng.status(v) {
            St::AtLower => (-eng.reduced_cost_k(v).max(0.0), f64::INFINITY),
            St::AtUpper => (f64::NEG_INFINITY, -eng.reduced_cost_k(v).min(0.0)),
            St::Free => {
                let dv = -eng.reduced_cost_k(v);
                (dv, dv)
            }
            St::Fixed => (f64::NEG_INFINITY, f64::INFINITY),
            St::Basic => {
                let Some((_, rho)) = eng.tableau_multipliers(v) else {
                    return Err(Error::Numerical("failed to extract basis row multipliers".into()));
                };
                rho_buf.copy_from_slice(rho);
                let mut lo = f64::NEG_INFINITY;
                let mut hi = f64::INFINITY;
                for k in 0..nt {
                    let sk = eng.status(k);
                    if matches!(sk, St::Basic | St::Fixed) {
                        continue;
                    }
                    let alpha = eng.tableau_col_dot(&rho_buf, k);
                    if alpha.abs() <= PIV_TOL {
                        continue;
                    }
                    let dk = eng.reduced_cost_k(k);
                    match sk {
                        St::AtLower => {
                            let ratio = dk.max(0.0) / alpha;
                            if alpha > 0.0 {
                                hi = hi.min(ratio);
                            } else {
                                lo = lo.max(ratio);
                            }
                        }
                        St::AtUpper => {
                            let ratio = dk.min(0.0) / alpha;
                            if alpha > 0.0 {
                                lo = lo.max(ratio);
                            } else {
                                hi = hi.min(ratio);
                            }
                        }
                        St::Free => {
                            lo = 0.0;
                            hi = 0.0;
                        }
                        St::Basic | St::Fixed => {}
                    }
                }
                (lo.min(0.0), hi.max(0.0))
            }
        };
        let user_interval =
            if maximize { (orig_obj - dc_max, orig_obj - dc_min) } else { (orig_obj + dc_min, orig_obj + dc_max) };
        obj_range.push(user_interval);
    }

    // 2. Constraint RHS stability ranges `constr_range[i]`.
    let mut constr_range = Vec::with_capacity(m);
    let mut f_buf = vec![0.0; m];
    for i in 0..m {
        let (rl, ru) = (prob.rows[i].lb, prob.rows[i].ub);
        let st_i = eng.status(i);
        let range = match st_i {
            St::Basic => {
                let act = eng.value(i);
                match (rl.is_finite(), ru.is_finite()) {
                    (false, false) => (f64::NEG_INFINITY, f64::INFINITY),
                    (false, true) => (act.min(ru), f64::INFINITY),
                    (true, false) => (f64::NEG_INFINITY, act.max(rl)),
                    (true, true) => {
                        // Additive shift `db` on `[rl + db, ru + db]` keeping `act` feasible:
                        // reported relative to `ru`.
                        (act, act + (ru - rl))
                    }
                }
            }
            St::Free => (f64::NEG_INFINITY, f64::INFINITY),
            St::AtUpper | St::AtLower | St::Fixed => {
                let base_rhs = match st_i {
                    St::AtUpper => ru,
                    St::AtLower | St::Fixed => rl,
                    _ => unreachable!(),
                };
                f_buf.copy_from_slice(eng.ftran_unit_row(i));
                let mut db_min = f64::NEG_INFINITY;
                let mut db_max = f64::INFINITY;
                if st_i == St::AtUpper && rl.is_finite() {
                    db_min = db_min.max(rl - ru);
                } else if st_i == St::AtLower && ru.is_finite() {
                    db_max = db_max.min(ru - rl);
                }
                for (p, &fp) in f_buf.iter().enumerate() {
                    if fp.abs() <= PIV_TOL {
                        continue;
                    }
                    let q = eng.basic_var_at(p);
                    let xq = eng.value(q);
                    let lq = data.lb[q];
                    let uq = data.ub[q];
                    // Need `lq <= xq - db * fp <= uq`.
                    if fp > 0.0 {
                        if uq.is_finite() {
                            db_min = db_min.max(((xq - uq).min(0.0)) / fp);
                        }
                        if lq.is_finite() {
                            db_max = db_max.min(((xq - lq).max(0.0)) / fp);
                        }
                    } else {
                        if uq.is_finite() {
                            db_max = db_max.min(((xq - uq).min(0.0)) / fp);
                        }
                        if lq.is_finite() {
                            db_min = db_min.max(((xq - lq).max(0.0)) / fp);
                        }
                    }
                }
                (base_rhs + db_min.min(0.0), base_rhs + db_max.max(0.0))
            }
        };
        constr_range.push(range);
    }

    Ok(Sensitivity { obj_range, constr_range })
}

#[cfg(test)]
mod tests {
    use crate::{Model, Options, Sense};

    #[test]
    fn sensitivity_matches_parametric_lp_resolves() {
        // Maximize 10 x + 6 y + 4 z
        // s.t.  c0:  x +  y +  z <= 100
        //       c1: 10 x + 4 y + 5 z <= 600
        //       c2:  2 x + 2 y + 6 z <= 300
        let mut m = Model::new(Sense::Maximize);
        let x = m.add_var(0.0.., 10.0);
        let y = m.add_var(0.0.., 6.0);
        let z = m.add_var(0.0.., 4.0);
        let c0 = m.add_constr(x + y + z, ..=100.0);
        let c1 = m.add_constr(10.0 * x + 4.0 * y + 5.0 * z, ..=600.0);
        let c2 = m.add_constr(2.0 * x + 2.0 * y + 6.0 * z, ..=300.0);

        let sol = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
        let sens = m.sensitivity(&sol).unwrap();

        // Exact analytical stability ranges:
        // c_x in [6, 15], c_y in [4, 10], c_z in (-inf, 20/3]
        assert!((sens.var_obj_range(x).0 - 6.0).abs() < 1e-8);
        assert!((sens.var_obj_range(x).1 - 15.0).abs() < 1e-8);
        assert!((sens.var_obj_range(y).0 - 4.0).abs() < 1e-8);
        assert!((sens.var_obj_range(y).1 - 10.0).abs() < 1e-8);
        assert_eq!(sens.var_obj_range(z).0, f64::NEG_INFINITY);
        assert!((sens.var_obj_range(z).1 - 20.0 / 3.0).abs() < 1e-8);

        // RHS ranges: b_0 in [60, 150], b_1 in [400, 1000], b_2 in [200, +inf)
        assert!((sens.constr_rhs_range(c0).0 - 60.0).abs() < 1e-8);
        assert!((sens.constr_rhs_range(c0).1 - 150.0).abs() < 1e-8);
        assert!((sens.constr_rhs_range(c1).0 - 400.0).abs() < 1e-8);
        assert!((sens.constr_rhs_range(c1).1 - 1000.0).abs() < 1e-8);
        assert!((sens.constr_rhs_range(c2).0 - 200.0).abs() < 1e-8);
        assert_eq!(sens.constr_rhs_range(c2).1, f64::INFINITY);

        // Independent parametric oracle: inside `(lo, hi)` the primal vertex `sol.values()`
        // stays optimal; outside `(lo, hi)` the optimal vertex changes!
        let mut m_in = m.clone();
        m_in.set_obj(x, 14.5);
        let s_in = m_in.solve(&Options::default()).unwrap().into_optimal().unwrap();
        assert!((s_in[x] - sol[x]).abs() < 1e-7 && (s_in[y] - sol[y]).abs() < 1e-7);

        let mut m_out = m.clone();
        m_out.set_obj(x, 15.5);
        let s_out = m_out.solve(&Options::default()).unwrap().into_optimal().unwrap();
        assert!((s_out[x] - sol[x]).abs() > 1.0);
    }

    #[test]
    fn mip_solution_pool_finds_exact_top_k_distinct_solutions() {
        // Maximize 8*x0 + 5*x1 + 4*x2 + 2*x3  s.t.  3*x0 + 2*x1 + 2*x2 + x3 <= 4, binary.
        // Feasible binary vectors & objectives:
        //   (1,0,0,1) -> 10,  (0,1,1,0) -> 9,  (1,0,0,0) -> 8,
        //   (0,1,0,1) -> 7,   (0,0,1,1) -> 6,  (0,1,0,0) -> 5, ...
        // Top-4 objectives in strictly descending order: [10, 9, 8, 7].
        let mut m = Model::new(Sense::Maximize);
        let x0 = m.add_bin_var(8.0);
        let x1 = m.add_bin_var(5.0);
        let x2 = m.add_bin_var(4.0);
        let x3 = m.add_bin_var(2.0);
        m.add_constr(3.0 * x0 + 2.0 * x1 + 2.0 * x2 + x3, ..=4.0);

        let sol = m.solve(&Options::default().pool_limit(4)).unwrap().into_optimal().unwrap();
        assert!((sol.objective() - 10.0).abs() < 1e-6);
        assert_eq!(sol.pool().len(), 4);
        let objs: Vec<f64> = sol.pool().iter().map(|(z, _)| *z).collect();
        for (got, exp) in objs.iter().zip([10.0, 9.0, 8.0, 7.0]) {
            assert!((got - exp).abs() < 1e-6, "pool objectives {objs:?}");
        }
        // Every pooled point is distinct and feasible.
        for i in 0..sol.pool().len() {
            let xi = &sol.pool()[i].1;
            let act = 3.0 * xi[0] + 2.0 * xi[1] + 2.0 * xi[2] + xi[3];
            assert!(act <= 4.0 + 1e-6);
            for j in i + 1..sol.pool().len() {
                let xj = &sol.pool()[j].1;
                assert!(xi.iter().zip(xj).any(|(a, b)| (a - b).abs() > 0.5));
            }
        }
    }
}
