use crate::{Model, Options, Outcome, Sense};

#[test]
fn a_warm_basis_projects_onto_the_reduced_model() {
    use crate::solution::{Basis, BasisStatus};

    // `fixed` is at a single value, so presolve removes its column; the two rows over `a`
    // and `b` are neither singletons nor redundant, so they and their columns survive
    let mut m = Model::new(Sense::Maximize);
    let fixed = m.add_var(2.0..=2.0, 1.0);
    let a = m.add_var(0.0..=5.0, 1.0);
    let b = m.add_var(0.0..=5.0, 3.0);
    m.add_constr(fixed + a + b, ..=6.0);
    m.add_constr(a + 2.0 * b, ..=7.0);
    let pre = super::presolve(&m.prob, None).expect("a fixed column is a reduction");
    assert_eq!(pre.model.num_vars(), 2, "the fixed column should be gone and the rest kept");
    assert_eq!(pre.model.num_constrs(), 2);

    // the status of every row and column the reduction kept carries over
    let basis = Basis::new(
        vec![BasisStatus::Basic, BasisStatus::AtUpper],
        vec![BasisStatus::Basic, BasisStatus::AtUpper, BasisStatus::Basic],
    );
    let (rstat, cstat) = pre.project_basis(&basis.constrs, &basis.vars).expect("the basis fits the model");
    assert_eq!(rstat, vec![BasisStatus::Basic, BasisStatus::AtUpper]);
    assert_eq!(cstat, vec![BasisStatus::AtUpper, BasisStatus::Basic]);

    // and what comes back is a basis: as many basic variables as the reduced model has rows
    let basic = rstat.iter().chain(&cstat).filter(|&&s| s == BasisStatus::Basic).count();
    assert_eq!(basic, pre.model.num_constrs());

    // a basis of some other model is not projected
    assert!(pre.project_basis(&[], &[]).is_none());
}

#[test]
fn a_projection_with_too_many_basic_variables_is_repaired() {
    use crate::solution::{Basis, BasisStatus};

    let mut m = Model::new(Sense::Maximize);
    let fixed = m.add_var(2.0..=2.0, 1.0);
    let a = m.add_var(0.0..=5.0, 1.0);
    let b = m.add_var(0.0..=5.0, 3.0);
    m.add_constr(fixed + a + b, ..=6.0);
    m.add_constr(a + 2.0 * b, ..=7.0);
    let pre = super::presolve(&m.prob, None).expect("a fixed column is a reduction");

    // everything basic at once is not a basis of a model with two rows
    let basis = Basis::new(vec![BasisStatus::Basic; 2], vec![BasisStatus::Basic; 3]);
    let (rstat, cstat) = pre.project_basis(&basis.constrs, &basis.vars).expect("the basis fits the model");
    let basic = rstat.iter().chain(&cstat).filter(|&&s| s == BasisStatus::Basic).count();
    assert_eq!(basic, pre.model.num_constrs(), "a surplus of basic variables must be repaired");

    // nothing basic at all is not one either, and the row slacks make it up
    let basis = Basis::new(vec![BasisStatus::AtUpper; 2], vec![BasisStatus::AtLower; 3]);
    let (rstat, cstat) = pre.project_basis(&basis.constrs, &basis.vars).expect("the basis fits the model");
    let basic = rstat.iter().chain(&cstat).filter(|&&s| s == BasisStatus::Basic).count();
    assert_eq!(basic, pre.model.num_constrs(), "a shortfall must be made up from the slacks");
    assert!(rstat.iter().all(|&s| s == BasisStatus::Basic), "the slacks are what is made basic");
}

#[test]
fn lp_presolve_depth_rules() {
    // 1) Exact-integer FreeColSingleton:
    //    z in [0, 5] is implied free by x + y - z = 0 (x, y binary),
    //    and all ratios are exact integers => z is eliminated.
    let mut m1 = Model::new(Sense::Minimize);
    let x = m1.add_bin_var(1.0);
    let y = m1.add_bin_var(2.0);
    let z = m1.add_int_var(0.0..=5.0, -3.0);
    m1.add_constr(x + y - z, 0.0);
    m1.add_constr(x + y, ..=1.0);
    let pre1 = super::presolve(&m1.prob, None).expect("expected integer FreeColSingleton");
    assert!(pre1.model.num_vars() < m1.prob.num_vars());
    let Outcome::Optimal(sol1) = m1.solve(&Options::default()).unwrap() else {
        panic!("expected optimal");
    };
    assert!((sol1.objective() - (-2.0)).abs() < 1e-6);
    assert!((sol1.value(z) - 1.0).abs() < 1e-6);

    // 2) Depth-1 implied bounds unlock FreeColSingleton without circularity:
    //    x1 >= -inf, x2 >= 0, x3 >= 0, x1 - x2 - x3 = 0 => imp_lb[x1] = 0
    //    x4 >= 0, x5 >= 0, x4 - x1 - x5 = 0 => x4 is implied free (singleton)
    let mut m2 = Model::new(Sense::Minimize);
    let x1 = m2.add_var(..=10.0, 0.0);
    let x2 = m2.add_var(0.0..=5.0, 1.0);
    let x3 = m2.add_var(0.0..=5.0, 2.0);
    let x4 = m2.add_var(0.0.., 1.0);
    let x5 = m2.add_var(0.0..=5.0, 1.0);
    m2.add_constr(x1 - x2 - x3, 0.0);
    m2.add_constr(x4 - x1 - x5, 0.0);
    m2.add_constr(x2 + x3 + x5, 3.0..);
    let pre2 = super::presolve(&m2.prob, None).expect("expected implied-bound reduction");
    assert!(pre2.ops.iter().any(|op| matches!(op, super::Op::FreeColSingleton { j, .. } if *j == x4.index())));
    let Outcome::Optimal(sol2) = m2.solve(&Options::default()).unwrap() else {
        panic!("expected optimal");
    };
    let Outcome::Optimal(ref2) = m2.solve(&Options { presolve: false, ..Options::default() }).unwrap() else {
        panic!("expected optimal");
    };
    assert!((sol2.objective() - ref2.objective()).abs() < 1e-6);

    // 3) Generalized two-column dominance (non-parallel columns):
    //    min 1*j + 2*k + 10*s
    //    s.t. 1*j + 2*k <= 10   (<=: a_j=1 <= a_k=2)
    //         2*j + 1*k + s >= 6 (>=: a_j=2 >= a_k=1)
    //    j in [0, inf), k in [0, 5], s in [0, inf) => j dominates k => k = 0.
    let mut m3 = Model::new(Sense::Minimize);
    let j = m3.add_var(0.0.., 1.0);
    let k = m3.add_var(0.0..=5.0, 2.0);
    let s = m3.add_var(0.0.., 10.0);
    m3.add_constr(1.0 * j + 2.0 * k, ..=10.0);
    m3.add_constr(2.0 * j + 1.0 * k + s, 6.0..);
    let pre3 = super::presolve(&m3.prob, None).expect("expected two-column dominance");
    assert!(pre3.ops.iter().any(|op| matches!(op, super::Op::FixCol { j: col, v, .. } if *col == k.index() && *v == 0.0)));
    let Outcome::Optimal(sol3) = m3.solve(&Options::default()).unwrap() else {
        panic!("expected optimal");
    };
    let Outcome::Optimal(ref3) = m3.solve(&Options { presolve: false, ..Options::default() }).unwrap() else {
        panic!("expected optimal");
    };
    assert!((sol3.objective() - ref3.objective()).abs() < 1e-6);
    assert!(sol3.duals.is_some() && sol3.basis.is_some());
}

/// Singletons in a row over 64 entries are checked against the row's
/// summed activity, kept up to date as the column pass removes columns
/// and turns rows dirty (in test builds `implied_free` also checks the
/// sums against a fresh scan of the row). Random models with such a row:
/// fixed, narrow and wide boxed columns, and unbounded columns bounded
/// through a short row with a partner column right after them; half of
/// those partners are fixed by the pass, which turns their row dirty.
/// Presolve must keep the optimum.
#[test]
fn presolve_keeps_the_optimum_of_models_with_a_long_row() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let inf = f64::INFINITY;
    for case in 0..60 {
        let mut m = Model::new(Sense::Minimize);
        let n = 70 + (rand() * 60.0) as usize;
        let mut row = crate::LinExpr::new();
        let mut act = 0.0;
        for _ in 0..n {
            let r = rand();
            let (lo, hi) = if r < 0.15 {
                let v = (rand() * 4.0).round();
                (v, v)
            } else if r < 0.6 {
                (0.0, 1.0 + (rand() * 3.0).round())
            } else if r < 0.7 {
                (-1000.0, 1000.0)
            } else if r < 0.8 {
                (-5.0, inf)
            } else if r < 0.9 {
                (-inf, 5.0)
            } else {
                (-inf, inf)
            };
            let point = if lo.is_finite() && hi.is_finite() {
                lo.max(0.0).min(hi)
            } else if lo.is_finite() {
                lo
            } else {
                hi.min(0.0)
            };
            let cost = if lo.is_finite() && hi.is_finite() { rand() * 2.0 - 1.0 } else { 0.0 };
            let x = m.add_var((lo, hi), cost);
            let a = (1.0 + (rand() * 4.0).round()) * if rand() < 0.3 { -1.0 } else { 1.0 };
            row += a * x;
            act += a * point;
            if !(lo.is_finite() && hi.is_finite()) {
                // x + p in [b - 10, b + 10] bounds x; a partner pushed to its
                // upper bound by its cost, with only the lower side of the row,
                // is fixed by the pass and makes the row dirty
                let one_sided = rand() < 0.5;
                let p = m.add_var(0.0..=3.0, if one_sided { -1.0 } else { rand() });
                let b = point;
                if one_sided {
                    m.add_constr(x + p, (b - 10.0, inf));
                } else {
                    m.add_constr(x + p, (b - 10.0, b + 10.0));
                }
            }
        }
        if rand() < 0.5 {
            m.add_constr(row, (act, act));
        } else {
            m.add_constr(row, (act - 3.0, act + 3.0));
        }
        // solve the reduced model and restore, without the repairs a
        // full solve would make to a wrong reduction
        let plain = Options { presolve: false, ..Options::default() };
        let best = match m.solve(&plain).unwrap() {
            Outcome::Optimal(sol) => sol,
            Outcome::Unbounded => continue,
            other => panic!("case {case}: {other:?}"),
        };
        let pre = super::presolve(&m.prob, None).expect("the fixed columns are reductions");
        let Outcome::Optimal(red) = crate::solve::solve_problem(&pre.model, &plain).unwrap() else {
            panic!("case {case}: the reduced model is not optimal")
        };
        let x = pre.postsolve(&m.prob, &red.x, None, None).x;
        let p = &m.prob;
        for (j, c) in p.cols.iter().enumerate() {
            assert!(x[j] >= c.lb - 1e-6 && x[j] <= c.ub + 1e-6, "case {case}: x{j} = {} outside [{}, {}]", x[j], c.lb, c.ub);
        }
        for (i, (r, a)) in p.rows.iter().zip(p.eval_activities(&x)).enumerate() {
            assert!(a >= r.lb - 1e-6 && a <= r.ub + 1e-6, "case {case}: row {i} = {a} outside [{}, {}]", r.lb, r.ub);
        }
        let obj = p.eval_objective(&x);
        assert!((obj - best.objective()).abs() <= 1e-6 * (1.0 + obj.abs()), "case {case}: {obj} vs {}", best.objective());
    }
}

#[test]
fn redundant_rows_before_singleton_and_forcing_rows() {
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0..=5.0, 1.0);
    let y = m.add_var(0.0..=5.0, 1.0);
    let z = m.add_var(0.0..=5.0, 1.0);
    m.add_constr(x + y, ..=11.0);
    m.add_constr(x + z, ..=12.0);
    m.add_constr(x, ..=3.0);
    m.add_constr(y + z, ..=11.0);
    m.add_constr(y + z, ..=0.0);

    // Postsolve needs the column as it stood at each reduction. A stale
    // entry can be invisible in the primal answer when its row has zero dual.
    let pre = super::presolve(&m.prob, None).unwrap();
    let mut dropped = vec![false; m.prob.num_constrs()];
    for op in &pre.ops {
        let check = |col: &super::Snapshot| {
            for &(r, _) in &col.entries {
                assert!(!dropped[r], "snapshot contains dropped row {r}: {op:?}");
            }
        };
        match op {
            super::Op::DropRow { i } => dropped[*i] = true,
            super::Op::SingletonRow { col, .. } => check(col),
            super::Op::ForcingRow { cols, .. } => {
                for (_, _, _, _, col) in cols {
                    check(col);
                }
            }
            _ => {}
        }
    }
    let sol = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
    assert_eq!([sol[x], sol[y], sol[z]], [3.0, 0.0, 0.0]);
}

#[test]
fn redundant_singletons_leave_the_dual_on_the_tightening_row() {
    let mut m = Model::new(Sense::Maximize);
    let x = m.add_var(0.0..=10.0, 2.0);
    let loose = m.add_constr(x, ..=12.0);
    let tight = m.add_constr(x, ..=3.0);
    let duplicate = m.add_constr(-x, -3.0..);
    let pre = super::presolve(&m.prob, None).unwrap();
    assert_eq!(pre.ops.iter().filter(|op| matches!(op, super::Op::SingletonRow { .. })).count(), 1);
    let sol = m.solve(&Options::default()).unwrap().into_optimal().unwrap();
    assert_eq!(sol[x], 3.0);
    assert_eq!(sol.dual(tight), Some(2.0));
    for row in [loose, duplicate] {
        assert_eq!(sol.dual(row), Some(0.0));
        assert_eq!(sol.basis().unwrap().constr_status(row), super::St::Basic);
    }
}
