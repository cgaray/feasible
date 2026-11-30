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
            std::fs::write(&bad, text.replace(&line, &bad_line)).unwrap();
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
