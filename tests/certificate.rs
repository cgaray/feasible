//! VIPR certificates of random MIPs (optimal and infeasible, minimization
//! and maximization, general integers and continuous columns) must pass the
//! independent checker `tools/vipr_check.py` (skipped without `python3`).

#![cfg(feature = "exact")]

use std::process::Command;

use feasible::{LinExpr, Model, Options, Outcome, Sense, Var};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
}

fn random_model(rng: &mut Rng) -> Model {
    let sense = if rng.int(0, 1) == 0 { Sense::Minimize } else { Sense::Maximize };
    let mut m = Model::new(sense);
    let n = rng.int(3, 7) as usize;
    let x: Vec<Var> = (0..n)
        .map(|k| {
            // decimal costs (a tenth) exercise the exact decimal reading
            let c = rng.int(-20, 20) as f64 / 10.0;
            match k % 3 {
                0 => m.add_bin_var(c),
                1 => m.add_int_var(0.0..=rng.int(1, 4) as f64, c),
                _ => m.add_var(0.0..=rng.int(1, 5) as f64 / 2.0, c),
            }
        })
        .collect();
    for _ in 0..rng.int(2, 5) {
        let mut e = LinExpr::new();
        for &v in &x {
            let a = rng.int(-4, 4);
            if a != 0 {
                e.add_term(v, a as f64 / 2.0);
            }
        }
        let b = rng.int(-3, 8) as f64 / 2.0;
        match rng.int(0, 3) {
            0 => m.add_constr(e, b),
            1 | 2 => m.add_constr(e, ..=b),
            _ => m.add_constr(e, b..),
        };
    }
    if rng.int(0, 3) == 0 {
        // the objective as one column defined by an equality over the
        // integers (on a lattice of step 5/2 here)
        let z = m.add_var(-1000.0..=1000.0, if sense == Sense::Minimize { 1.0 } else { -1.0 });
        let mut e = LinExpr::from(z);
        for (k, &v) in x.iter().enumerate() {
            m.set_obj(v, 0.0);
            if k % 3 != 2 {
                e.add_term(v, -(rng.int(-4, 4) as f64) * 2.5);
            }
        }
        m.add_constr(e, rng.int(-3, 3) as f64 / 2.0);
    }
    m
}

fn python() -> bool {
    Command::new("python3").arg("--version").output().is_ok_and(|o| o.status.success())
}

#[test]
fn random_certificates_pass_the_checker() {
    if !python() {
        eprintln!("python3 not found: skipped");
        return;
    }
    let dir = std::env::temp_dir().join(format!("feasible-vipr-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut rng = Rng(0x5eed_cafe_f00d_d00d);
    let (mut optimal, mut infeasible, mut through_row, mut general) = (0, 0, 0, 0);
    // Batch all valid and strengthened-claim checks into one python3 process
    // to avoid ~200 interpreter startups while still running tools/vipr_check.py
    // on every single certificate.
    let mut manifest = String::new();
    let mut models: Vec<(usize, String)> = Vec::new();
    for trial in 0..120 {
        let model = random_model(&mut rng);
        let path = dir.join(format!("t{trial}.vipr"));
        let file = std::fs::File::create(&path).unwrap();
        let (outcome, _) = match model.write_certificate(&Options::default().threads(1), file) {
            Ok(r) => r,
            Err(feasible::Error::Unsupported(_)) => continue, // unbounded
            Err(e) => panic!("trial {trial}: {e}"),
        };
        match outcome {
            Outcome::Optimal(_) => optimal += 1,
            Outcome::Infeasible => infeasible += 1,
            _ => unreachable!(),
        }
        let text = std::fs::read_to_string(&path).unwrap();
        feasible::verify_vipr(std::io::Cursor::new(text.as_bytes()))
            .unwrap_or_else(|e| panic!("trial {trial}: rust verify_vipr rejected valid cert: {e}"));
        if trial < 15 {
            // Exercise parallel root split-cut certification (`threads = 4`) as well.
            let mut par_buf = Vec::new();
            model.write_certificate(&Options::default().threads(4), &mut par_buf).unwrap();
            feasible::verify_vipr(std::io::Cursor::new(&par_buf)).unwrap();
        }
        // a cut certified on a split over several columns (MIR)
        general += usize::from(text.lines().any(|l| {
            let t: Vec<&str> = l.split_whitespace().collect();
            t.len() > 4
                && t[0].starts_with('s')
                && t[0][1..].parse::<usize>().is_ok()
                && t[3].parse::<usize>().is_ok_and(|k| k > 1)
        }));
        manifest.push_str(&format!("valid\t{trial}\t{}\n", path.display()));
        models.push((trial, feasible::io::lp::to_string(&model)));
        // a claim one unit stronger than proven must be rejected
        if let Outcome::Optimal(_) = outcome {
            // rounding through the equality that defines the objective
            through_row += usize::from(text.contains("{ rnd 2 "));
            let line = text.lines().find(|l| l.starts_with("RTP range")).unwrap().to_string();
            let parts: Vec<&str> = line.split_whitespace().collect();
            let shift = |v: &str, d: i64| {
                let r: feasible::BigRational = v.parse().unwrap();
                (r + feasible::BigRational::from_integer(d.into())).to_string()
            };
            let bad_line = if model.sense() == Sense::Minimize {
                format!("RTP range {} {}", shift(parts[2], 1), parts[3])
            } else {
                format!("RTP range {} {}", parts[2], shift(parts[3], -1))
            };
            let bad = dir.join(format!("t{trial}-bad.vipr"));
            let bad_text = text.replace(&line, &bad_line);
            assert!(
                feasible::verify_vipr(std::io::Cursor::new(bad_text.as_bytes())).is_err(),
                "trial {trial}: rust verify_vipr accepted stronger claim!"
            );
            std::fs::write(&bad, bad_text).unwrap();
            manifest.push_str(&format!("invalid\t{trial}\t{}\n", bad.display()));
        }
    }
    let manifest_path = dir.join("manifest.tsv");
    std::fs::write(&manifest_path, &manifest).unwrap();
    let py = r#"
import sys
sys.path.insert(0, "tools")
import vipr_check

with open(sys.argv[1]) as mf:
    for raw in mf:
        kind, trial, path = raw.rstrip("\n").split("\t", 2)
        try:
            with open(path) as f:
                vipr_check.check(f)
            ok, msg = True, "VALID"
        except (vipr_check.Invalid, ValueError, ZeroDivisionError) as e:
            ok, msg = False, f"INVALID: {e}"
        if kind == "valid" and not ok:
            print(f"FAIL\tvalid\t{trial}\t{msg}")
            sys.exit(1)
        if kind == "invalid" and ok:
            print(f"FAIL\tinvalid\t{trial}\tstronger claim passed")
            sys.exit(1)
"#;
    let out = Command::new("python3").arg("-c").arg(py).arg(&manifest_path).output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        let lp = stdout
            .strip_prefix("FAIL\t")
            .and_then(|s| s.split('\t').nth(1))
            .and_then(|t| t.parse::<usize>().ok())
            .and_then(|t| models.iter().find(|&&(id, _)| id == t))
            .map(|(_, lp)| lp.as_str())
            .unwrap_or("");
        panic!("vipr_check failed:\n{stdout}{stderr}\n{lp}");
    }
    std::fs::remove_dir_all(&dir).ok();
    eprintln!(
        "checked {optimal} optimal ({through_row} on a row-defined lattice) and {infeasible} infeasible certificates, {general} with cuts on general splits"
    );
    assert!(
        optimal >= 30 && infeasible >= 10 && through_row >= 3 && general >= 5,
        "{optimal} optimal, {infeasible} infeasible, {through_row}, {general}"
    );
}

#[test]
fn an_interrupted_proof_is_an_error() {
    // whether the solve or the proof sees the triggered handle first, the
    // result is an error, not a certificate
    let mut m = Model::new(Sense::Maximize);
    let x: Vec<Var> = (0..40).map(|k| m.add_bin_var(10.0 + (k * 7 % 13) as f64)).collect();
    let e: LinExpr = x.iter().enumerate().map(|(k, &v)| (5.0 + (k * 11 % 17) as f64) * v).sum();
    m.add_constr(e, ..=100.5);
    let stop = feasible::Interrupt::new();
    stop.trigger();
    let mut out = Vec::new();
    let r = m.write_certificate(&Options::default().threads(1).interrupt(&stop), &mut out);
    assert!(r.is_err(), "{:?}", r.map(|(o, s)| (o, s.nodes)));
}

#[test]
fn vipr_edge_cases_and_checker_soundness() {
    if !python() {
        eprintln!("python3 not found: skipped");
        return;
    }
    let dir = std::env::temp_dir().join(format!("feasible-vipr-edges-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let check_vipr = |path: &std::path::Path| -> bool {
        Command::new("python3").arg("tools/vipr_check.py").arg(path).output().unwrap().status.success()
    };

    // 1. relax_integrality(true) on a MIP certifies the continuous LP optimum (3.5).
    let mut rel = Model::new(Sense::Maximize);
    let rx = rel.add_int_var(0.0..=10.0, 1.0);
    rel.add_constr(2.0 * rx, ..=7.0);
    let p_rel = dir.join("relax.vipr");
    let (out_rel, _) = rel
        .write_certificate(&Options::default().relax_integrality(true).threads(1), std::fs::File::create(&p_rel).unwrap())
        .unwrap();
    assert!((out_rel.into_optimal().unwrap().objective() - 3.5).abs() < 1e-9);
    assert!(check_vipr(&p_rel), "relaxed MIP certificate failed vipr_check");

    // 2. Infeasible MIP whose LP relaxation has an unbounded objective ray:
    //    min -y s.t. y >= 0, 2 x = 1, x binary => Infeasible.
    let mut inf_unb = Model::new(Sense::Minimize);
    let x_bin = inf_unb.add_bin_var(0.0);
    let _y_ray = inf_unb.add_var(0.0.., -1.0);
    inf_unb.add_constr(2.0 * x_bin, 1.0);
    let p_inf = dir.join("inf_unb.vipr");
    let (out_inf, _) = inf_unb.write_certificate(&Options::default().threads(1), std::fs::File::create(&p_inf).unwrap()).unwrap();
    assert!(matches!(out_inf, Outcome::Infeasible));
    assert!(check_vipr(&p_inf), "infeasible MIP with unbounded LP ray failed vipr_check");

    // 3. Suboptimal MIP stopped via mip_gap(0.5) certifies its proven dual bound cleanly.
    let mut sub = Model::new(Sense::Minimize);
    let s0 = sub.add_bin_var(10.0);
    let s1 = sub.add_bin_var(12.0);
    let s2 = sub.add_bin_var(15.0);
    sub.add_constr(s0 + s1 + s2, 2.0..);
    let p_sub = dir.join("subopt.vipr");
    let (out_sub, _) =
        sub.write_certificate(&Options::default().mip_gap(0.5).threads(1), std::fs::File::create(&p_sub).unwrap()).unwrap();
    assert!(matches!(out_sub, Outcome::Optimal(_)));
    assert!(check_vipr(&p_sub), "suboptimal mip_gap certificate failed vipr_check");

    // 4. Negative soundness checks for tools/vipr_check.py:
    //    - `inf` multiplier in DER linear combination must be rejected.
    //    - out-of-range variable index (>= n) must be rejected.
    let bad_inf = "\
VER 1.0
VAR 1
x0
INT 0
OBJ min
 0
CON 1 0
c0 L 1 1 0 1
RTP infeas
SOL 0
DER 1
d0 G 1 0 { lin 1 0 inf } -1
";
    let p_bad_inf = dir.join("bad_inf.vipr");
    std::fs::write(&p_bad_inf, bad_inf).unwrap();
    assert!(!check_vipr(&p_bad_inf), "vipr_check accepted inf multiplier in DER");

    let bad_idx = "\
VER 1.0
VAR 1
x0
INT 0
OBJ min
 1 5 1
CON 0 0
RTP range -inf inf
SOL 0
DER 0
";
    let p_bad_idx = dir.join("bad_idx.vipr");
    std::fs::write(&p_bad_idx, bad_idx).unwrap();
    assert!(!check_vipr(&p_bad_idx), "vipr_check accepted out-of-range variable index");

    // 5. Certified root binary probing (`probe_binaries`):
    //    `y = 1` forces `w >= 4` and `w <= 2` simultaneously, so root probing
    //    certifies `y <= 0` via `asm` + Farkas + `uns` and cascades `z >= 3`.
    let mut prb = Model::new(Sense::Minimize);
    let y = prb.add_bin_var(-10.0); // would prefer y = 1 if feasible
    let w = prb.add_int_var(0.0..=5.0, 1.0);
    let z = prb.add_int_var(0.0..=5.0, 2.0);
    prb.add_constr(w - 4.0 * y, 0.0..); // y = 1 => w >= 4
    prb.add_constr(w + 3.0 * y, ..=5.0); // y = 1 => w <= 2 (contradiction!)
    prb.add_constr(z + 3.0 * y, 3.0..); // y = 0 => z >= 3 => min obj = 6.0
    let p_prb = dir.join("probing.vipr");
    let (out_prb, _) = prb.write_certificate(&Options::default().threads(1), std::fs::File::create(&p_prb).unwrap()).unwrap();
    assert!((out_prb.into_optimal().unwrap().objective() - 6.0).abs() < 1e-9);
    assert!(check_vipr(&p_prb), "binary-probing VIPR certificate failed vipr_check");

    std::fs::remove_dir_all(&dir).ok();
}

/// `tools/vipr_check.py` built `10**exponent` for any exponent, so a 46-byte certificate could use
/// all of the CPU and memory. Both checkers now accept the same exponents.
#[test]
fn checkers_reject_large_exponents() {
    if !python() {
        eprintln!("python3 not found: skipped");
        return;
    }
    let dir = std::env::temp_dir().join(format!("feasible-vipr-exponents-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("exponent.vipr");
    let cases = [
        ("1e999999999", false),
        ("1E-999999999", false),
        ("1e1000001", false),
        ("1.5e-1000000", false),
        ("1.5e1000001", true),
        ("1e-1000000", true),
        ("2.5e3", true),
    ];
    for (tok, valid) in cases {
        let text = format!("VER 1.0\nVAR 1\nx0\nINT 0\nOBJ min\n 1 0 {tok}\nCON 0 0\nRTP range -inf inf\nSOL 0\nDER 0\n");
        std::fs::write(&path, &text).unwrap();
        let mut child =
            Command::new("python3").arg("tools/vipr_check.py").arg(&path).stdout(std::process::Stdio::null()).spawn().unwrap();
        let start = std::time::Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            if start.elapsed().as_secs() >= 20 {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("vipr_check.py was still reading {tok} after 20 s");
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        assert_eq!(status.success(), valid, "vipr_check.py on {tok}");
        assert_eq!(feasible::verify_vipr(std::io::Cursor::new(text.as_bytes())).is_ok(), valid, "verify_vipr on {tok}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Integer columns with fractional bounds: the search overflowed the stack on the first model
/// and gave up on the second. The last one has no integer between its bounds.
#[test]
fn certificates_of_integer_columns_with_fractional_bounds() {
    let first = "\
NAME r\n\
OBJSENSE\n\
\x20   MAX\n\
ROWS\n\
\x20N obj\n\
\x20L r0\n\
COLUMNS\n\
\x20x0 obj -4\n\
\x20x0 r0 -2\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x1 obj 2\n\
\x20x1 r0 7\n\
\x20M 'MARKER' 'INTEND'\n\
\x20x2 obj -8\n\
\x20x2 r0 -6\n\
RHS\n\
\x20rhs r0 -21\n\
RANGES\n\
\x20rng r0 6\n\
BOUNDS\n\
\x20LO b x0 1\n\
\x20UP b x0 7\n\
\x20LO b x1 -0.7\n\
\x20UP b x1 5.7\n\
\x20LO b x2 -1\n\
\x20UP b x2 3\n\
ENDATA\n\
";
    let second = "\
NAME r\n\
OBJSENSE\n\
\x20   MIN\n\
ROWS\n\
\x20N obj\n\
\x20L r0\n\
\x20G r1\n\
\x20G r2\n\
\x20G r3\n\
\x20L r4\n\
COLUMNS\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x0 obj -9\n\
\x20x0 r1 2\n\
\x20x0 r2 11\n\
\x20x0 r3 -12\n\
\x20x0 r4 7\n\
\x20M 'MARKER' 'INTEND'\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x1 obj 3\n\
\x20x1 r0 12\n\
\x20x1 r1 11\n\
\x20x1 r3 11\n\
\x20M 'MARKER' 'INTEND'\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x2 obj 4\n\
\x20x2 r0 4\n\
\x20x2 r1 -7\n\
\x20x2 r2 -7\n\
\x20x2 r3 5\n\
\x20M 'MARKER' 'INTEND'\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x3 obj -8\n\
\x20x3 r0 -11\n\
\x20x3 r2 8\n\
\x20M 'MARKER' 'INTEND'\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x4 obj -6\n\
\x20x4 r0 -8\n\
\x20x4 r1 11\n\
\x20x4 r2 2\n\
\x20x4 r3 -11\n\
\x20x4 r4 11\n\
\x20M 'MARKER' 'INTEND'\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x5 obj -3\n\
\x20x5 r4 10\n\
\x20M 'MARKER' 'INTEND'\n\
\x20M 'MARKER' 'INTORG'\n\
\x20x6 obj 4\n\
\x20x6 r0 6\n\
\x20x6 r1 -4\n\
\x20x6 r2 -4\n\
\x20x6 r3 5\n\
\x20M 'MARKER' 'INTEND'\n\
RHS\n\
\x20rhs r0 -20\n\
\x20rhs r1 3\n\
\x20rhs r2 14\n\
\x20rhs r3 -13\n\
\x20rhs r4 20\n\
\x20rhs obj 2\n\
RANGES\n\
\x20rng r1 1\n\
BOUNDS\n\
\x20LO b x0 0\n\
\x20UP b x0 1\n\
\x20LO b x1 1\n\
\x20UP b x1 5\n\
\x20LO b x2 -3\n\
\x20UP b x2 3\n\
\x20LO b x3 -0.7\n\
\x20UP b x3 3.7\n\
\x20LO b x4 -1\n\
\x20UP b x4 4\n\
\x20LO b x5 -1\n\
\x20UP b x5 3\n\
\x20LO b x6 -1.7\n\
\x20UP b x6 3.7\n\
ENDATA\n\
";
    for (text, want) in [(first, Some(-30.0)), (second, None)] {
        let m = feasible::io::mps::parse(text, feasible::io::MpsFormat::Free).unwrap();
        let mut out = Vec::new();
        let (outcome, _) = m.write_certificate(&Options::default().threads(1), &mut out).unwrap();
        match (outcome, want) {
            (Outcome::Optimal(sol), Some(z)) => assert!((sol.objective() - z).abs() < 1e-6, "{}", sol.objective()),
            (Outcome::Infeasible, None) => {}
            (other, _) => panic!("{other:?} instead of {want:?}"),
        }
        feasible::verify_vipr(out.as_slice()).unwrap();
    }
    let mut m = Model::new(Sense::Minimize);
    let x = m.add_int_var(0.2..=0.8, 1.0);
    let y = m.add_var(0.0..=1.0, 1.0);
    m.add_constr(x + y, 0.0..);
    let mut out = Vec::new();
    let (outcome, _) = m.write_certificate(&Options::default().threads(1), &mut out).unwrap();
    assert!(matches!(outcome, Outcome::Infeasible));
    feasible::verify_vipr(out.as_slice()).unwrap();
}

/// An exponent of 2^32 was read as 0, so that `x >= 1e4294967296` counted as `x >= 1`.
#[test]
fn the_checker_rejects_exponents_it_cannot_hold() {
    let proof = |e: &str| {
        format!(
            "VER 1.0\nVAR 1\nx\nINT 0\nOBJ min\n1 0 1\nCON 1 0\nc G {e} 1 0 1\nRTP range 1 1\nSOL 1\ns 1 0 1\nDER 1\nd G 1 1 0 1 {{ lin 1 0 1 }} -1\n"
        )
    };
    feasible::verify_vipr(proof("1e0").as_bytes()).unwrap();
    for e in ["1e4294967296", "1e-4294967296", "1e9223372036854775807", "0.1e-9223372036854775808"] {
        assert!(feasible::verify_vipr(proof(e).as_bytes()).is_err(), "{e}");
    }
}
