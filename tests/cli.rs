//! End-to-end CLI tests for stdin input (`-`) and `completions`.

use std::io::Write;
use std::process::{Command, Output, Stdio};

use flate2::Compression;
use flate2::write::GzEncoder;

fn run_cli(args: &[&str], stdin_bytes: Option<&[u8]>) -> Output {
    let bin = env!("CARGO_BIN_EXE_feasible");
    let mut cmd = Command::new(bin);
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    if stdin_bytes.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    let mut child = cmd.spawn().expect("failed to spawn feasible");
    if let Some(bytes) = stdin_bytes {
        // the CLI may refuse its arguments and exit before reading its input
        match child.stdin.take().unwrap().write_all(bytes) {
            Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {}
            r => r.unwrap(),
        }
    }
    child.wait_with_output().unwrap()
}

#[test]
fn stdin_solves_lp_mps_and_gzip() {
    // 1. CPLEX LP with leading comment via stdin -> JSON output
    let lp = b"\\ leading LP comment\nMaximize\n obj: 5 x + 8 y\nSubject To\n c1: x + y <= 6\n c2: 5 x + 9 y <= 45\nGenerals\n x y\nEnd\n";
    let out = run_cli(&["-", "--format", "json"], Some(lp));
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
    assert_eq!(json["status"], "optimal");
    assert!((json["objective"].as_f64().unwrap() - 40.0).abs() < 1e-6);

    // 2. Free MPS with leading '*' comment via `solve -`
    let mps = b"* leading MPS comment\nNAME T\nROWS\n N obj\n L c1\nCOLUMNS\n x obj -2 c1 1\nRHS\n RHS c1 4\nENDATA\n";
    let out = run_cli(&["solve", "-", "--format", "json"], Some(mps));
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
    assert_eq!(json["status"], "optimal");
    assert!((json["objective"].as_f64().unwrap() - (-8.0)).abs() < 1e-6);

    // 3. Gzipped MPS stream via stdin
    let mut gz = GzEncoder::new(Vec::new(), Compression::default());
    gz.write_all(mps).unwrap();
    let gz_bytes = gz.finish().unwrap();
    let out = run_cli(&["-", "--format", "json"], Some(&gz_bytes));
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
    assert_eq!(json["status"], "optimal");
    assert!((json["objective"].as_f64().unwrap() - (-8.0)).abs() < 1e-6);
}

#[test]
fn stdin_works_for_info_and_iis() {
    let inf_lp = b"Minimize\n obj: x\nSubject To\n c1: x >= 5\n c2: x <= 2\nEnd\n";

    let info_out = run_cli(&["info", "-"], Some(inf_lp));
    assert!(info_out.status.success(), "stderr: {}", String::from_utf8_lossy(&info_out.stderr));
    let info_stdout = String::from_utf8_lossy(&info_out.stdout);
    assert!(info_stdout.contains("stdin") && info_stdout.contains("2 rows"), "unexpected info: {info_stdout}");

    let iis_out = run_cli(&["iis", "-"], Some(inf_lp));
    assert!(iis_out.status.success(), "stderr: {}", String::from_utf8_lossy(&iis_out.stderr));
    let iis_stdout = String::from_utf8_lossy(&iis_out.stdout);
    assert!(iis_stdout.contains("c1") && iis_stdout.contains("c2"), "missing IIS members: {iis_stdout}");
}

#[test]
fn exact_refuses_the_options_it_cannot_honour() {
    let lp = b"Maximize\n obj: x\nSubject To\n c1: x <= 4\nEnd\n";
    for extra in [&["--sensitivity"][..], &["--certificate", "unused.vipr"], &["--start", "unused.sol"]] {
        let args: Vec<&str> = ["-", "--exact"].iter().chain(extra).copied().collect();
        let out = run_cli(&args, Some(lp));
        assert_eq!(out.status.code(), Some(2), "{extra:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(&format!("{} cannot be used with --exact", extra[0])), "{extra:?}: {stderr}");
    }
    assert!(!std::path::Path::new("unused.vipr").exists());
}

#[cfg(not(feature = "exact"))]
#[test]
fn cli_without_exact_refuses_exact_operations_without_falling_back() {
    let lp = b"Minimize\n obj: x\nSubject To\n c: x >= 1\nEnd\n";
    for args in [&["-", "--exact"][..], &["-", "--certificate", "unused.vipr"], &["verify", "unused.vipr"]] {
        let out = run_cli(args, Some(lp));
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(!out.status.success(), "{args:?}: {stdout}");
        assert!(stderr.contains("--features exact") || stdout.contains("--features exact"), "{args:?}: {stdout}{stderr}");
        assert!(!stdout.contains("optimal"));
    }
}

#[cfg(feature = "exact")]
#[test]
fn exact_reads_the_numbers_as_written() {
    // 0.1 + 0.2 - 0.3 is zero as written and 5.6e-17 as stored: read as stored, the
    // last row holds only at t = 0
    let lp = b"Maximize\n obj: t\nSubject To\n ca: a - t = 0\n cb: b - t = 0\n cc: c - t = 0\n \
mix: 0.1 a + 0.2 b - 0.3 c = 0\nBounds\n t <= 1\n a free\n b free\n c free\nEnd\n";
    let out = run_cli(&["-", "--exact", "--format", "kv"], Some(lp));
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.lines().any(|l| l == "objective_exact: 1"), "{text}");
}

#[test]
fn completions_subcommand() {
    for (shell, marker) in [("bash", "_feasible"), ("zsh", "#compdef feasible"), ("fish", "complete -c feasible")] {
        let out = run_cli(&["completions", shell], None);
        assert!(out.status.success(), "{shell} failed: {}", String::from_utf8_lossy(&out.stderr));
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(text.contains(marker), "{shell} completion missing {marker}");
    }

    let bad = run_cli(&["completions", "tcsh"], None);
    assert_eq!(bad.status.code(), Some(2));
}

#[test]
fn json_check_print_solution_and_subcommand_help() {
    let lp = b"Maximize\n obj: 5 x + 8 y\nSubject To\n c1: x + y <= 6\n c2: 5 x + 9 y <= 45\nGenerals\n x y\nEnd\n";
    let out = run_cli(&["-", "--format", "json", "--check", "--print-solution"], Some(lp));
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("stdout must stay valid JSON");
    assert_eq!(json["status"], "optimal");
    assert!(json["check"]["int_viol"].as_f64().unwrap() <= 1e-6);
    assert!(json["solution"].is_object());

    for sub in ["solve", "info", "iis", "convert", "verify", "mcp", "completions"] {
        let h = run_cli(&[sub, "--help"], None);
        assert!(h.status.success(), "{sub} --help exited with {:?}", h.status.code());
    }

    // LP sensitivity & MIP solution pool via CLI JSON output
    let sens_lp = b"Maximize\n obj: 3 x + 2 y\nSubject To\n c1: x + y <= 4\n c2: 2 x + y <= 6\nEnd\n";
    let sens_out = run_cli(&["-", "--format", "json", "--sensitivity"], Some(sens_lp));
    assert!(sens_out.status.success(), "stderr: {}", String::from_utf8_lossy(&sens_out.stderr));
    let sens_json: serde_json::Value = serde_json::from_slice(&sens_out.stdout).expect("valid JSON");
    assert_eq!(sens_json["status"], "optimal");
    assert!((sens_json["objective"].as_f64().unwrap() - 10.0).abs() < 1e-6);
    // For optimal basis {x=2, y=2}, x's objective range is [2, 4] and c1's RHS range is [3, 6].
    let x_rng = sens_json["sensitivity"]["obj_range"]["x"].as_array().unwrap();
    assert!((x_rng[0].as_f64().unwrap() - 2.0).abs() < 1e-6 && (x_rng[1].as_f64().unwrap() - 4.0).abs() < 1e-6);
    let c1_rng = sens_json["sensitivity"]["constr_range"]["c1"].as_array().unwrap();
    assert!((c1_rng[0].as_f64().unwrap() - 3.0).abs() < 1e-6 && (c1_rng[1].as_f64().unwrap() - 6.0).abs() < 1e-6);

    let pool_lp = b"Maximize\n obj: x + y\nSubject To\n c1: x + y <= 1\nBinary\n x y\nEnd\n";
    let pool_out = run_cli(&["-", "--format", "json", "--pool-limit", "3", "--print-solution"], Some(pool_lp));
    assert!(pool_out.status.success(), "stderr: {}", String::from_utf8_lossy(&pool_out.stderr));
    let pool_json: serde_json::Value = serde_json::from_slice(&pool_out.stdout).expect("valid JSON");
    let pool_arr = pool_json["pool"].as_array().unwrap();
    assert_eq!(pool_arr.len(), 3, "expected all 3 feasible binary solutions (1,0), (0,1), (0,0)");
}

/// A knapsack the root LP does not settle: it needs a search.
fn knapsack() -> Vec<u8> {
    let n = 60;
    let w: Vec<u64> = (0..n).map(|i| 20 + (i * 37 + 11) % 80).collect();
    let obj: Vec<String> = (0..n).map(|i| format!("{} x{i}", w[i as usize] + 1 + i % 9)).collect();
    let cap: Vec<String> = (0..n).map(|i| format!("{} x{i}", w[i as usize])).collect();
    let bins: Vec<String> = (0..n).map(|i| format!("x{i}")).collect();
    let half = w.iter().sum::<u64>() / 2 + 1;
    format!(
        "Maximize\n obj: {}\nSubject To\n cap: {} <= {half}\nBinaries\n {}\nEnd\n",
        obj.join(" + "),
        cap.join(" + "),
        bins.join(" ")
    )
    .into_bytes()
}

#[test]
fn a_time_limit_of_zero_stops_at_once() {
    let lp = knapsack();
    let out = run_cli(&["-", "-t", "0", "-j", "1", "--format", "json"], Some(&lp));
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
    assert_eq!(json["status"], "time_limit");
    let out = run_cli(&["-", "-j", "1", "--format", "json"], Some(&lp));
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
    assert_eq!(json["status"], "optimal");
}

#[test]
fn two_different_methods_are_refused() {
    let lp = b"Minimize\n obj: x\nSubject To\n c: x >= 1\nEnd\n";
    for args in [["--barrier", "--pdlp"], ["--pdlp", "--barrier"]] {
        let out = run_cli(&["-", args[0], args[1]], Some(lp));
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(String::from_utf8_lossy(&out.stderr).contains("different methods"));
    }
    // the same one twice is not a contradiction
    let out = run_cli(&["-", "--pdlp", "--pdlp"], Some(lp));
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn convert_writes_only_the_formats_its_extension_names() {
    let dir = std::env::temp_dir().join(format!("feasible-convert-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.lp");
    std::fs::write(&input, "Minimize\n obj: x\nSubject To\n c: x >= 1\nEnd\n").unwrap();
    for bad in ["out.txt", "out", "out.mps.gz"] {
        let path = dir.join(bad);
        let out = run_cli(&["convert", input.to_str().unwrap(), path.to_str().unwrap()], None);
        assert_eq!(out.status.code(), Some(2), "{bad}");
        assert!(!path.exists(), "{bad} was written");
    }
    for good in ["out.MPS", "out.lp"] {
        let path = dir.join(good);
        let out = run_cli(&["convert", input.to_str().unwrap(), path.to_str().unwrap()], None);
        assert!(out.status.success(), "{good}: {}", String::from_utf8_lossy(&out.stderr));
        assert!(path.exists());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ordinary_integer_rows_keep_the_side_of_decimal_boundaries() {
    for (op, rhs, expected) in [
        (">=", "1.00000000000000001", 2),
        (">=", "9.9999999999999999e-1", 1),
        (">=", "-0.99999999999999999", 0),
        (">=", "1e-14", 1),
        (">=", "1e-400", 1),
        ("<=", "1e-400", 0),
        (">=", "-1e-400", 0),
        ("<=", "-1e-400", -1),
        ("<=", "0.99999999999999999", 0),
    ] {
        let (sense, reverse, kind) = if op == ">=" { ("Minimize", "<=", "G") } else { ("Maximize", ">=", "L") };
        let lp = |row: String| format!("{sense}\n obj: x\nSubject To\n r: {row}\nBounds\n -2 <= x <= 3\nGenerals\n x\nEnd\n");
        let direction = sense[..3].to_uppercase();
        for text in [
            lp(format!("x {op} {rhs}")),
            lp(format!("{rhs} {reverse} x")),
            format!(
                "NAME TEST\nOBJSENSE\n {direction}\nROWS\n N OBJ\n {kind} C\nCOLUMNS\n X OBJ 1 C 1\nRHS\n B C {rhs}\nBOUNDS\n LI BND X -2\n UI BND X 3\nENDATA\n"
            ),
        ] {
            for args in [
                vec!["-", "--format", "json"],
                vec!["-", "--format", "json", "--no-presolve"],
                #[cfg(feature = "exact")]
                vec!["-", "--format", "json", "--exact"],
            ] {
                let out = run_cli(&args, Some(text.as_bytes()));
                let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
                assert_eq!(v["objective"].as_f64(), Some(expected as f64), "{text}{v}");
            }
        }
    }
}
#[cfg(feature = "exact")]
#[test]
fn exact_integer_boundaries_in_both_formats() {
    use num_rational::BigRational;
    let path = std::env::temp_dir().join(format!("feasible-boundary-{}.vipr", std::process::id()));
    let proof = path.to_str().unwrap();
    for sign in [1i128, -1] {
        for places in [0, 1, 8, 14, 15, 16, 17, 18, 20] {
            let unit = 10i128.pow(places);
            let numerator = sign * unit + i128::from(places > 0);
            let rhs = format!("{numerator}e-{places}");
            let fraction = BigRational::new(numerator.into(), unit.into());
            let expected = (0..=3).map(|x| sign * x).filter(|&v| v * unit >= numerator).min().unwrap();
            let expr = if sign == 1 { "x" } else { "- x" };
            for input in [
                format!("Minimize\n obj: {expr}\nSubject To\n c: {expr} >= {rhs}\nBounds\n 0 <= x <= 3\nGenerals\n x\nEnd\n"),
                format!(
                    "NAME TEST\nROWS\n N OBJ\n G C\nCOLUMNS\n X OBJ {sign} C {sign}\nRHS\n B C {rhs}\nBOUNDS\n LI BND X 0\n UI BND X 3\nENDATA\n"
                ),
            ] {
                let out = run_cli(&["-", "--exact"], Some(input.as_bytes()));
                let text = String::from_utf8_lossy(&out.stdout);
                assert!(text.lines().any(|l| l == format!("objective_exact: {expected}")), "{input}{text}");
                let out = run_cli(&["-", "--certificate", proof], Some(input.as_bytes()));
                assert!(out.status.success(), "{input}{}", String::from_utf8_lossy(&out.stdout));
                let cert = std::fs::read_to_string(&path).unwrap();
                assert!(cert.contains(&format!("r0g G {fraction} ")), "{cert}");
                assert!(cert.contains(&format!("RTP range {expected} {expected}\n")), "{cert}");
                assert!(run_cli(&["verify", proof], None).status.success(), "{cert}");
                std::fs::remove_file(&path).unwrap();
            }
        }
    }
}

#[cfg(feature = "exact")]
#[test]
fn decimal_input_never_silently_becomes_a_binary_solve() {
    for (expr, rhs, flags) in [
        ("x", "1.00000000000000001", &["--relax"][..]),
        ("1.00000000000000001 x", "1", &[]),
        ("0.1 x", "1.00000000000000001", &[]),
        ("1e-500 x + x", "1", &[]),
    ] {
        let input = format!("Minimize\n obj: x\nSubject To\n c: {expr} >= {rhs}\nGenerals\n x\nEnd\n");
        let mut args = vec!["-", "--exact"];
        args.extend_from_slice(flags);
        let out = run_cli(&args, Some(input.as_bytes()));
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stdout).contains("precision"));
    }
    let input = b"Minimize\n obj: x\nSubject To\n c: 1e-17 x >= 1\nEnd\n";
    let out = run_cli(&["-", "--exact"], Some(input));
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("2^53"));
    let out =
        run_cli(&["-", "--exact"], Some(b"Minimize\n obj: 0.1 x + 0.2 x\nSubject To\n c: 0.1 x + 0.2 x + 0.1 >= 0.4\nEnd\n"));
    assert!(String::from_utf8_lossy(&out.stdout).contains("objective_exact: 3/10"));
}

#[test]
fn integer_limits_survive_decimal_shifts_and_bound_syntax() {
    for (row, bounds, expected) in [
        ("x + 1 >= 1.00000000000000001", "", 1.),
        ("x + 1e-400 >= 1e-400", "", 0.),
        ("x + 0.1 + 0.2 >= 0.30000000000000001", "", 1.),
        ("x >= 0", "Bounds\n 1e-400 <= x <= 3\n", 1.),
        ("x >= 0", "Bounds\n x >= 1.00000000000000001\n", 2.),
        ("x >= 0", "Bounds\n x >= 1e-400\n x >= 0\n", 0.),
        ("x >= 1e-5000", "", 1.),
        ("x >= 0.1", "", 1.),
    ] {
        let input = format!("Minimize\n obj: x\nSubject To\n c: {row}\n{bounds}Generals\n x\nEnd\n");
        let out = run_cli(&["-", "--format", "json"], Some(input.as_bytes()));
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["objective"].as_f64(), Some(expected), "{input}{v}");
    }
}

#[test]
fn decimal_limits_are_preserved_or_rejected_before_solving() {
    for input in [
        "Maximize\n obj: x\nSubject To\n c: 1e-400 x <= 0\nBounds\n x <= 2\nEnd\n",
        "NAME T\nROWS\n N O\n L C\nCOLUMNS\n X O 1 C 1e-400\nRHS\n B C 0\nENDATA\n",
        "Minimize\n obj: x\nSubject To\n c: x = 1e-400\nGenerals\n x\nEnd\n",
        "Maximize\n obj: x\nSubject To\n c: x <= 12345678901234567891\nGenerals\n x\nEnd\n",
    ] {
        let out = run_cli(&["-", "--format", "json"], Some(input.as_bytes()));
        assert!(!out.status.success(), "{input}");
        assert!(String::from_utf8_lossy(&out.stdout).contains("precision"));
    }
    for input in [
        "Minimize\n obj: x\nSubject To\n c: 1.00000000000000001 <= x <= 4\nGenerals\n x\nEnd\n",
        "NAME T\nROWS\n N O\n L C\nCOLUMNS\n X O 1 C 1\nRHS\n B C 2\nRANGES\n R C 0.99999999999999999\nBOUNDS\n LI B X 0\n UI B X 4\nENDATA\n",
        "NAME T\nROWS\n N O\n L C\nCOLUMNS\n X O 1 C 1\nRHS\n B C 4\nBOUNDS\n LI B X 1.00000000000000001\nENDATA\n",
    ] {
        let out = run_cli(&["-", "--format", "json"], Some(input.as_bytes()));
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["objective"].as_f64(), Some(2.), "{input}{v}");
    }
}

#[test]
fn integer_limits_must_round_trip_at_the_binary64_boundary() {
    for sign in [-1_i64, 1] {
        for delta in -1..=3 {
            let n = sign * ((1_i64 << 53) + delta);
            let representable = (n as f64) as i64 == n;
            for (sense, op) in [("Minimize", ">="), ("Maximize", "<=")] {
                let input = format!("{sense}\n obj: x\nSubject To\n c: x {op} {n}\nBounds\n x free\nGeneral\n x\nEnd\n");
                let out = run_cli(&["-", "--format", "json"], Some(input.as_bytes()));
                let result: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
                if representable {
                    assert_eq!(result["objective"].as_f64(), Some(n as f64), "{input}{result}");
                } else {
                    #[cfg(feature = "exact")]
                    assert!(feasible::io::DecimalModel::parse(&input, None, false).is_err(), "{input}");
                    assert!(!out.status.success(), "{input}{result}");
                    assert!(result["message"].as_str().unwrap().contains("precision"), "{result}");
                }
            }
        }
    }
}
