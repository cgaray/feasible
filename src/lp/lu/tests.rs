use super::*;

/// xorshift64* generator.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// Uniform in [-1, 1] with magnitude at least 0.05.
    fn val(&mut self) -> f64 {
        let u = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        let mag = 0.05 + 0.95 * u;
        if self.next() & 1 == 0 { mag } else { -mag }
    }
    fn perm(&mut self, n: usize) -> Vec<usize> {
        let mut p: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            p.swap(i, self.below(i + 1));
        }
        p
    }
}

type Cols = Vec<Vec<(usize, f64)>>;

fn csc(cols: &Cols) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut cs = vec![0];
    let mut ri = Vec::new();
    let mut vs = Vec::new();
    for c in cols {
        for &(i, v) in c {
            ri.push(i);
            vs.push(v);
        }
        cs.push(ri.len());
    }
    (cs, ri, vs)
}

fn factor(lu: &mut LuFactor, cols: &Cols) -> Result<(), Singular> {
    let (cs, ri, vs) = csc(cols);
    lu.factorize(cols.len(), &cs, &ri, &vs)
}

/// B x (x indexed by position) -> by row.
fn mul(cols: &Cols, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; cols.len()];
    for (k, c) in cols.iter().enumerate() {
        for &(i, v) in c {
            y[i] += v * x[k];
        }
    }
    y
}

/// B^T y (y indexed by row) -> by position.
fn mul_t(cols: &Cols, y: &[f64]) -> Vec<f64> {
    cols.iter().map(|c| c.iter().map(|&(i, v)| v * y[i]).sum()).collect()
}

fn norm_inf(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |a, x| a.max(x.abs()))
}

/// Check the index list invariant of a solve result.
fn check_vec(x: &SparseVec) {
    assert!(x.sparse);
    let mut seen = vec![false; x.dim()];
    for &i in &x.idx {
        assert!(!seen[i], "duplicate index {i}");
        seen[i] = true;
        assert!(x.val[i] != 0.0);
    }
    for (i, &v) in x.val.iter().enumerate() {
        assert!(v == 0.0 || seen[i], "unlisted non-zero at {i}");
    }
}

fn rel_resid(r: &[f64], b: &[f64], x: &[f64], bnorm: f64) -> f64 {
    let d: Vec<f64> = r.iter().zip(b).map(|(a, b)| a - b).collect();
    norm_inf(&d) / (norm_inf(b) + bnorm * x.iter().map(|v| v.abs()).sum::<f64>() + 1e-300)
}

fn mat_norm(cols: &Cols) -> f64 {
    cols.iter().flatten().fold(0.0, |a, &(_, v)| a.max(v.abs()))
}

fn random_rhs(rng: &mut Rng, m: usize, nnz: usize) -> SparseVec {
    let mut v = SparseVec::new(m);
    for _ in 0..nnz {
        v.add(rng.below(m), rng.val());
    }
    v
}

/// Check ftran and btran residuals for a few right-hand sides.
fn check_solves(lu: &mut LuFactor, cols: &Cols, rng: &mut Rng, tol: f64) {
    let m = cols.len();
    let bn = mat_norm(cols);
    for &nnz in &[1, 2, (m / 20).max(1), m / 2 + 1, 2 * m] {
        let b = random_rhs(rng, m, nnz);
        let mut x = b.clone();
        lu.ftran(&mut x);
        check_vec(&x);
        let r = rel_resid(&mul(cols, &x.val), &b.val, &x.val, bn);
        assert!(r < tol, "ftran residual {r:e} (m={m}, nnz={nnz})");

        let c = random_rhs(rng, m, nnz);
        let mut y = c.clone();
        lu.btran(&mut y);
        check_vec(&y);
        let r = rel_resid(&mul_t(cols, &y.val), &c.val, &y.val, bn);
        assert!(r < tol, "btran residual {r:e} (m={m}, nnz={nnz})");
    }
}

/// Random structurally non-singular sparse matrix: a permuted diagonal plus
/// `extra` random entries per column.
fn random_matrix(rng: &mut Rng, m: usize, extra: usize) -> Cols {
    let p = rng.perm(m);
    (0..m)
        .map(|k| {
            let mut c = vec![(p[k], rng.val())];
            for _ in 0..extra {
                c.push((rng.below(m), rng.val()));
            }
            c
        })
        .collect()
}

#[test]
fn small_known_system() {
    let cols: Cols = vec![vec![(0, 2.0), (1, 1.0)], vec![(0, 1.0), (1, 3.0)]];
    let mut lu = LuFactor::new();
    factor(&mut lu, &cols).unwrap();
    let mut x = SparseVec::from_pairs(2, &[(0, 3.0), (1, 4.0)]);
    lu.ftran(&mut x);
    assert!((x.val[0] - 1.0).abs() < 1e-14 && (x.val[1] - 1.0).abs() < 1e-14);
    // B^T y = (3, 4): [[2,1],[1,3]] y = (3,4) -> y = (1, 1)
    let mut y = SparseVec::from_pairs(2, &[(0, 3.0), (1, 4.0)]);
    lu.btran(&mut y);
    assert!((y.val[0] - 1.0).abs() < 1e-14 && (y.val[1] - 1.0).abs() < 1e-14);
}

#[test]
fn permutation_conventions() {
    // B = [e2, 2 e0, -e1]: position 0 holds row 2, etc.
    let cols: Cols = vec![vec![(2, 1.0)], vec![(0, 2.0)], vec![(1, -1.0)]];
    let mut lu = LuFactor::new();
    factor(&mut lu, &cols).unwrap();
    // B x = e0 -> x = e1 / 2 (indexed by position)
    let mut x = SparseVec::from_pairs(3, &[(0, 1.0)]);
    lu.ftran(&mut x);
    assert_eq!(x.idx, vec![1]);
    assert_eq!(x.val, vec![0.0, 0.5, 0.0]);
    // B^T y = e0 (position 0) -> y_2 = 1 (indexed by row)
    let mut y = SparseVec::from_pairs(3, &[(0, 1.0)]);
    lu.btran(&mut y);
    assert_eq!(y.val, vec![0.0, 0.0, 1.0]);
}

#[test]
fn empty_basis() {
    let mut lu = LuFactor::new();
    lu.factorize(0, &[0], &[], &[]).unwrap();
    let mut x = SparseVec::new(0);
    lu.ftran(&mut x);
    lu.btran(&mut x);
}

#[test]
fn identity_and_slack_bases() {
    let mut rng = Rng::new(1);
    let sizes: &[usize] = if cfg!(miri) { &[1, 7, 40] } else { &[1, 7, 100, 1000] };
    for &m in sizes {
        let p = rng.perm(m);
        let cols: Cols = (0..m).map(|k| vec![(p[k], if k % 3 == 0 { -1.0 } else { 1.0 })]).collect();
        let mut lu = LuFactor::new();
        factor(&mut lu, &cols).unwrap();
        assert_eq!(lu.fill(), (0, 0, 0));
        check_solves(&mut lu, &cols, &mut rng, 1e-15);
    }
}

#[test]
fn triangular_bases() {
    let mut rng = Rng::new(2);
    let sizes: &[usize] = if cfg!(miri) { &[5, 30] } else { &[5, 50, 400] };
    for &m in sizes {
        for upper in [false, true] {
            let pr = rng.perm(m);
            let pc = rng.perm(m);
            let mut cols: Cols = vec![Vec::new(); m];
            for k in 0..m {
                cols[pc[k]].push((pr[k], 1.0 + rng.val().abs()));
                for _ in 0..3 {
                    let j = rng.below(m);
                    if (j > k) == upper && j != k {
                        cols[pc[k]].push((pr[j], rng.val()));
                    }
                }
            }
            let mut lu = LuFactor::new();
            factor(&mut lu, &cols).unwrap();
            check_solves(&mut lu, &cols, &mut rng, 1e-12);
        }
    }
}

#[test]
fn random_sparse_bases() {
    let mut rng = Rng::new(3);
    let cases: &[(usize, usize)] = if cfg!(miri) {
        &[(2, 1), (10, 2), (25, 3), (20, 15)]
    } else {
        &[(2, 1), (10, 2), (50, 3), (200, 2), (500, 4), (1000, 3), (150, 40), (60, 59)]
    };
    let reps = if cfg!(miri) { 1 } else { 3 };
    for &(m, extra) in cases {
        for _ in 0..reps {
            let cols = random_matrix(&mut rng, m, extra);
            for dense_max in [0, LuParams::default().dense_max] {
                let mut lu = LuFactor::new();
                lu.params.dense_max = dense_max;
                if factor(&mut lu, &cols).is_err() {
                    continue; // numerically singular draw (rare)
                }
                check_solves(&mut lu, &cols, &mut rng, 1e-10);
            }
        }
    }
}

#[test]
fn duplicate_entries_are_summed() {
    let cols: Cols = vec![vec![(0, 1.0), (0, 1.0), (1, 1.0)], vec![(1, 2.0), (0, 1.0), (0, -1.0)]];
    // B = [[2, 0], [1, 2]]
    let mut lu = LuFactor::new();
    factor(&mut lu, &cols).unwrap();
    let mut x = SparseVec::from_pairs(2, &[(0, 2.0), (1, 3.0)]);
    lu.ftran(&mut x);
    assert!((x.val[0] - 1.0).abs() < 1e-15 && (x.val[1] - 1.0).abs() < 1e-15);
}

#[test]
fn hypersparse_and_sweep_paths_agree() {
    let mut rng = Rng::new(4);
    let m = if cfg!(miri) { 60 } else { 600 };
    let cols = random_matrix(&mut rng, m, 2);
    let mut hyper = LuFactor::new();
    hyper.params.hyper_in = 2.0;
    hyper.params.hyper_out = 2.0;
    let mut sweep = LuFactor::new();
    sweep.params.hyper_in = 0.0;
    factor(&mut hyper, &cols).unwrap();
    factor(&mut sweep, &cols).unwrap();
    for &nnz in &[1, 3, 30.min(m), m] {
        let b = random_rhs(&mut rng, m, nnz);
        let (mut x1, mut x2) = (b.clone(), b.clone());
        hyper.ftran(&mut x1);
        sweep.ftran(&mut x2);
        let mut y1 = b.clone();
        let mut y2 = b.clone();
        hyper.btran(&mut y1);
        sweep.btran(&mut y2);
        for i in 0..m {
            assert!((x1.val[i] - x2.val[i]).abs() <= 1e-10 * (1.0 + x2.val[i].abs()));
            assert!((y1.val[i] - y2.val[i]).abs() <= 1e-10 * (1.0 + y2.val[i].abs()));
        }
        check_vec(&x1);
        check_vec(&y1);
    }
}

fn singular_case(cols: &Cols, expect_rank_def: usize) {
    singular_case_with(cols, expect_rank_def, 0);
    singular_case_with(cols, expect_rank_def, LuParams::default().dense_max);
}

fn singular_case_with(cols: &Cols, expect_rank_def: usize, dense_max: usize) {
    let m = cols.len();
    let mut lu = LuFactor::new();
    lu.params.dense_max = dense_max;
    let s = factor(&mut lu, cols).expect_err("expected singular");
    assert_eq!(s.bad_positions.len(), expect_rank_def);
    assert_eq!(s.free_rows.len(), expect_rank_def);
    let mut b = s.bad_positions.clone();
    b.sort_unstable();
    b.dedup();
    assert_eq!(b.len(), expect_rank_def);
    // repaired basis must be non-singular, and the returned factor solves it
    let mut fixed = cols.clone();
    for (&p, &r) in s.bad_positions.iter().zip(&s.free_rows) {
        fixed[p] = vec![(r, 1.0)];
    }
    let mut rng = Rng::new(99);
    check_solves(&mut lu, &fixed, &mut rng, 1e-9);
    let mut lu2 = LuFactor::new();
    factor(&mut lu2, &fixed).expect("repaired basis singular");
    // the repaired columns are linearly independent of the kept ones
    let _ = m;
}

#[test]
fn singular_detection() {
    // dependent 2x2
    singular_case(&vec![vec![(0, 1.0), (1, 1.0)], vec![(0, 2.0), (1, 2.0)]], 1);
    // zero column and empty row
    singular_case(&vec![vec![(0, 1.0)], vec![], vec![(2, 1.0), (0, 3.0)]], 1);
    // two identical slack columns
    singular_case(&vec![vec![(1, 1.0)], vec![(1, 1.0)], vec![(0, 1.0), (2, 4.0)]], 1);
    // random matrices with dependent columns (linear combinations) and a zero column
    let mut rng = Rng::new(5);
    let cases: &[(usize, usize, usize)] =
        if cfg!(miri) { &[(20, 2, 2), (35, 8, 3)] } else { &[(30, 2, 3), (200, 3, 5), (120, 30, 4)] };
    for &(m, extra, ndep) in cases {
        let mut cols = random_matrix(&mut rng, m, extra);
        let targets = rng.perm(m);
        for k in 0..ndep {
            let t = targets[k];
            let (a, b) = (targets[ndep + 2 * k], targets[ndep + 2 * k + 1]);
            let (fa, fb) = (rng.val(), rng.val());
            let mut c: Vec<(usize, f64)> = cols[a].iter().map(|&(i, v)| (i, fa * v)).collect();
            c.extend(cols[b].iter().map(|&(i, v)| (i, fb * v)));
            cols[t] = c;
        }
        cols[targets[3 * ndep]] = vec![];
        singular_case(&cols, ndep + 1);
    }
}

/// Long sequences of column replacements, checked against fresh factorizations.
fn run_updates(seed: u64, m: usize, extra: usize, steps: usize) {
    let mut rng = Rng::new(seed);
    let mut cols = random_matrix(&mut rng, m, extra);
    let mut lu = LuFactor::new();
    factor(&mut lu, &cols).unwrap();
    let bn = mat_norm(&cols);
    let (mut refactors, mut rejected, mut done) = (0, 0, 0);
    for step in 0..steps {
        // new column: a few random entries, sometimes a slack
        let a: Vec<(usize, f64)> = if rng.below(4) == 0 {
            vec![(rng.below(m), 1.0)]
        } else {
            (0..1 + rng.below(extra + 2)).map(|_| (rng.below(m), rng.val())).collect()
        };
        let mut alpha = SparseVec::from_pairs(m, &a);
        lu.ftran_for_update(&mut alpha);
        // choose the leaving position like a ratio test would: a large |alpha_p|
        let amax = norm_inf(&alpha.val);
        let Some((p, ap)) = alpha.iter().filter(|&(_, v)| v.abs() > 0.1 * amax).nth(rng.below(3)).or_else(|| alpha.iter().next())
        else {
            continue;
        };
        if ap.abs() < 1e-3 {
            continue;
        }
        cols[p] = a;
        match lu.update(p) {
            Ok(()) => done += 1,
            Err(_) => {
                rejected += 1;
                factor(&mut lu, &cols).unwrap();
            }
        }
        if lu.needs_refactor() {
            refactors += 1;
            factor(&mut lu, &cols).unwrap();
        }
        check_solves(&mut lu, &cols, &mut rng, 1e-9);
        if step % 7 == 0 {
            let mut fresh = LuFactor::new();
            factor(&mut fresh, &cols).unwrap();
            let b = random_rhs(&mut rng, m, 3);
            let (mut x1, mut x2) = (b.clone(), b.clone());
            lu.ftran(&mut x1);
            fresh.ftran(&mut x2);
            let scale = 1.0 + norm_inf(&x2.val);
            for i in 0..m {
                assert!((x1.val[i] - x2.val[i]).abs() < 1e-8 * scale, "step {step}: updated vs fresh");
            }
            let (mut y1, mut y2) = (b.clone(), b.clone());
            lu.btran(&mut y1);
            fresh.btran(&mut y2);
            let scale = 1.0 + norm_inf(&y2.val);
            for i in 0..m {
                assert!((y1.val[i] - y2.val[i]).abs() < 1e-8 * scale, "step {step}: updated vs fresh (btran)");
            }
        }
        let _ = bn;
    }
    assert!(done > steps / 2, "too few successful updates: {done} (rejected {rejected})");
    let _ = refactors;
}

#[test]
fn update_sequences() {
    if cfg!(miri) {
        run_updates(10, 20, 2, 25);
        run_updates(12, 30, 6, 20);
        return;
    }
    run_updates(10, 40, 2, 400);
    run_updates(11, 300, 3, 500);
    run_updates(12, 80, 15, 300);
}

#[test]
fn update_without_ftran_is_rejected() {
    let cols: Cols = vec![vec![(0, 1.0)], vec![(1, 1.0)]];
    let mut lu = LuFactor::new();
    factor(&mut lu, &cols).unwrap();
    assert_eq!(lu.update(0), Err(UpdateError::NoColumn));
}

#[test]
fn update_rejects_singular_replacement() {
    let cols: Cols = vec![vec![(0, 1.0)], vec![(1, 1.0)], vec![(2, 1.0)]];
    let mut lu = LuFactor::new();
    factor(&mut lu, &cols).unwrap();
    // replacing column 2 by e0 + e1 makes B singular: alpha_2 = 0
    let mut a = SparseVec::from_pairs(3, &[(0, 1.0), (1, 1.0)]);
    lu.ftran_for_update(&mut a);
    assert!(lu.update(2).is_err());
    // factor is unchanged and still solves the old basis
    let mut x = SparseVec::from_pairs(3, &[(2, 5.0)]);
    lu.ftran(&mut x);
    assert_eq!(x.val, vec![0.0, 0.0, 5.0]);
}

/// Simplex-like basis: `m - s` slack columns plus `s` structural columns,
/// each with an entry in "its own" structural row plus three more entries:
/// * `banded = false`: anywhere (LP-like; mostly triangular after singletons),
/// * `banded = true`: in structural rows within +-30 (a banded nucleus).
fn bench_basis(rng: &mut Rng, m: usize, s: usize, banded: bool) -> Cols {
    let p = rng.perm(m);
    let srows: Vec<usize> = p[..s].to_vec();
    let mut cols: Cols = p[s..].iter().map(|&r| vec![(r, 1.0)]).collect();
    for k in 0..s {
        let mut c = vec![(srows[k], 2.0 + rng.val())];
        for _ in 0..3 {
            if banded {
                let off = rng.below(61) as isize - 30;
                let kk = (k as isize + off).clamp(0, s as isize - 1) as usize;
                c.push((srows[kk], rng.val()));
            } else {
                c.push((rng.below(m), rng.val()));
            }
        }
        cols.push(c);
    }
    let q = rng.perm(m);
    q.iter().map(|&k| cols[k].clone()).collect()
}

/// Performance check; run with
/// `cargo test --release --lib lu_bench -- --ignored --nocapture`.
#[test]
#[ignore]
fn lu_bench() {
    use crate::time::Instant;
    for &(m, s, banded) in
        &[(50_000usize, 15_000usize, false), (50_000, 15_000, true), (200_000, 60_000, false), (200_000, 60_000, true)]
    {
        let mut rng = Rng::new(42);
        let mut cols = bench_basis(&mut rng, m, s, banded);
        let nnz: usize = cols.iter().map(|c| c.len()).sum();
        let (cs, ri, vs) = csc(&cols);
        let mut lu = LuFactor::new();
        let t = Instant::now();
        let reps = 5;
        for _ in 0..reps {
            lu.factorize(m, &cs, &ri, &vs).unwrap();
        }
        let tf = t.elapsed().as_secs_f64() / reps as f64;
        let (ln, un, _) = lu.fill();
        let kind = if banded { "banded nucleus" } else { "LP-like" };
        println!("m={m} ({kind}) nnz(B)={nnz}: factorize {:.2} ms, nnz(L)={ln} nnz(U)={un}", tf * 1e3);

        // ftran of random 4-nnz columns, btran of unit vectors
        let n = 5000;
        let rhs: Vec<Vec<(usize, f64)>> = (0..n).map(|_| (0..4).map(|_| (rng.below(m), rng.val())).collect()).collect();
        let mut x = SparseVec::new(m);
        let t = Instant::now();
        let mut tot = 0;
        for b in &rhs {
            x.set_pairs(b);
            lu.ftran(&mut x);
            tot += x.idx.len();
        }
        let tft = t.elapsed().as_secs_f64() / n as f64;
        println!("  ftran (4-nnz rhs) {:.2} us  (avg result nnz {})", tft * 1e6, tot / n);
        let t = Instant::now();
        tot = 0;
        for k in 0..n {
            x.set_pairs(&[((k * 7919) % m, 1.0)]);
            lu.btran(&mut x);
            tot += x.idx.len();
        }
        let tbt = t.elapsed().as_secs_f64() / n as f64;
        println!("  btran (unit rhs)  {:.2} us  (avg result nnz {})", tbt * 1e6, tot / n);
        let t = Instant::now();
        for _ in 0..20 {
            x.clear();
            for i in 0..m {
                x.add(i, 1.0);
            }
            lu.ftran(&mut x);
        }
        let tdf = t.elapsed().as_secs_f64() / 20.0;
        let t = Instant::now();
        for _ in 0..20 {
            x.clear();
            for i in 0..m {
                x.add(i, 1.0);
            }
            lu.btran(&mut x);
        }
        let tdb = t.elapsed().as_secs_f64() / 20.0;
        println!("  dense rhs: ftran {:.0} us, btran {:.0} us", tdf * 1e6, tdb * 1e6);

        // simplex-like loop: ftran entering column, btran e_p, update
        let iters = 2000;
        let (mut t_up, mut t_ft, mut t_bt, mut t_ref) = (0.0, 0.0, 0.0, 0.0);
        let (mut nup, mut nref, mut nrej) = (0, 0, 0);
        for _ in 0..iters {
            let a: Vec<(usize, f64)> = (0..4).map(|_| (rng.below(m), rng.val())).collect();
            x.set_pairs(&a);
            let t = Instant::now();
            lu.ftran_for_update(&mut x);
            t_ft += t.elapsed().as_secs_f64();
            // leaving position independent of index-list order: argmax |alpha|
            let mut p = NONE;
            let mut amax = 0.0;
            for (i, &v) in x.val.iter().enumerate() {
                if v.abs() > amax {
                    amax = v.abs();
                    p = i;
                }
            }
            if p == NONE {
                continue;
            }
            let mut e = SparseVec::from_pairs(m, &[(p, 1.0)]);
            let t = Instant::now();
            lu.btran(&mut e);
            t_bt += t.elapsed().as_secs_f64();
            cols[p] = a;
            let t = Instant::now();
            let ok = lu.update(p).is_ok();
            t_up += t.elapsed().as_secs_f64();
            nup += 1;
            if !ok || lu.needs_refactor() {
                nrej += usize::from(!ok);
                nref += 1;
                let (cs, ri, vs) = csc(&cols);
                let t = Instant::now();
                let _ = lu.factorize(m, &cs, &ri, &vs);
                t_ref += t.elapsed().as_secs_f64();
            }
        }
        println!(
            "  simplex loop ({nup} iters, {nref} refactors, {nrej} rejected): ftran_for_update {:.2} us, btran {:.2} us, update {:.2} us, refactor {:.2} ms",
            t_ft / nup as f64 * 1e6,
            t_bt / nup as f64 * 1e6,
            t_up / nup as f64 * 1e6,
            t_ref / nref.max(1) as f64 * 1e3
        );
        let b = random_rhs(&mut rng, m, 10);
        let mut x = b.clone();
        lu.ftran(&mut x);
        let r = rel_resid(&mul(&cols, &x.val), &b.val, &x.val, mat_norm(&cols));
        println!("  final relative residual {r:.1e}");
    }
}

#[test]
fn sparse_vec_remove_prevents_duplicate_indices() {
    let mut v = SparseVec::new(10);
    v.add(3, 1.5);
    v.add(7, -2.0);
    v.remove(3);
    assert_eq!(v.val[3], 0.0);
    assert!(!v.idx.contains(&3));
    // Re-adding a previously removed index must not create duplicates in idx
    v.add(3, 4.0);
    assert_eq!(v.idx.iter().filter(|&&i| i == 3).count(), 1);
    assert_eq!(v.val[3], 4.0);
}

#[test]
fn pool_compact_resets_empty_line_starts() {
    use super::pool::Pool;
    let mut p = Pool::default();
    p.reset(64, true);
    // Allocate enough garbage (> 4096) to trigger compaction, with an empty line at the end.
    for l in 0..50 {
        p.alloc(l, 100);
        p.push(l, l, 1.0);
    }
    // Empty line whose start sits past the post-compaction length
    p.alloc(50, 0);
    for l in 0..45 {
        p.clear(l);
    }
    // Growing line 50 triggers compact() and must not panic on stale start[50]
    p.ensure(50, 4);
    p.push(50, 50, 2.0);
    assert_eq!(p.line_len(50), 1);
    // Empty line 51 must have a valid in-bounds empty range after compaction
    assert_eq!(p.line_len(51), 0);
    p.for_each(51, |_, _| panic!("line 51 should be empty"));
}

#[test]
fn blocked_dense_phase_full_and_singular() {
    // Exercise the `gemm`-blocked panel LU (`NB = 64`) with both full-rank and
    // singular columns inside panels.
    let mut rng = Rng(20261123);
    let m = if cfg!(miri) { 72 } else { 150 };
    let mut cols: Cols = Vec::with_capacity(m);
    for j in 0..m {
        let mut c = Vec::with_capacity(m);
        for i in 0..m {
            let v = if i == j { 4.0 + rng.val().abs() } else { 0.2 * rng.val() };
            c.push((i, v));
        }
        cols.push(c);
    }
    let mut lu = LuFactor::new();
    lu.params.dense_ratio = 0.0; // force dense_phase immediately
    factor(&mut lu, &cols).expect("full-rank dense matrix must factorize");
    check_solves(&mut lu, &cols, &mut rng, 1e-10);

    // Make columns in both the first and second 64-column panels linear
    // combinations of earlier columns.
    let mut scols = cols.clone();
    let second = if cfg!(miri) { 68 } else { 75 };
    scols[10] = cols[3].iter().map(|&(i, v)| (i, 2.0 * v)).collect();
    scols[second] = cols[1].iter().zip(&cols[2]).map(|(&(i, a), &(_, b))| (i, a - 0.5 * b)).collect();
    let err = factor(&mut lu, &scols).expect_err("singular dense matrix must report bad columns");
    assert_eq!(err.bad_positions.len(), 2);
    assert_eq!(err.free_rows.len(), 2);
}
