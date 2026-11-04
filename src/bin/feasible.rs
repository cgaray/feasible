//! The `feasible` command: solve an LP or MIP from an MPS or LP file.
//! Run `feasible --help` for the options (see `HELP` below).

use std::io::Read;
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};

use feasible::io::{MpsFormat, lp, mps};
use feasible::{Limit, Method, Options, Outcome};

const HELP: &str = "\
feasible: solve a linear or mixed-integer program

USAGE:
    feasible FILE [OPTIONS]

FILE is an MPS (free or fixed) or CPLEX LP file, optionally gzip-compressed
(.mps, .lp, .mps.gz, .lp.gz; .gz files are read through the system `gzip`).

OPTIONS:
    --time-limit SECS   stop after SECS seconds (reports the best solution found)
    --threads N         threads to use (default: all cores; 1 = fully serial)
    --mip-gap GAP       relative MIP gap at which to stop (default 1e-6)
    --node-limit N      stop the MIP search after N nodes
    --relax             ignore integrality (solve the LP relaxation)
    --barrier           solve LPs with the interior-point method (+ crossover)
    --pdlp              solve LPs with the first-order PDLP method (+ crossover)
    --no-presolve       do not simplify the model before solving
    --no-concurrent     do not race LP methods in parallel
    --no-symmetry       do not detect and exploit MIP symmetry
    --exact             solve an LP exactly in rational arithmetic
                        (binaries built with the `exact` feature)
    --fixed-mps         read FILE as fixed-format MPS
    --print-solution    print the non-zero variable values
    --check             print constraint and bound violations of the solution
    --verbose           print solver progress to stderr
    -h, --help          print this help
    -V, --version       print the version

OUTPUT:
    status: optimal | infeasible | unbounded | time_limit | node_limit | ...
    objective: ...      (when a solution is available)
    iterations, nodes, time (solve seconds), parse_time

EXIT STATUS:
    0 when the solver finished (whatever the status), 1 on a read or solver
    error, 2 on invalid arguments.
";

/// The value of an option that takes one, or an error message.
fn value<T: std::str::FromStr>(it: &mut std::slice::Iter<String>, flag: &str) -> Result<T, String> {
    let v = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
    v.parse().map_err(|_| format!("invalid value for {flag}: {v}"))
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("feasible: {msg}\nrun `feasible --help` for usage");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut file = None;
    let mut opts = Options::default();
    let mut fixed = false;
    let mut print_solution = false;
    let mut check = false;
    let mut exact = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(ExitCode::SUCCESS);
            }
            "-V" | "--version" => {
                println!("feasible {}", env!("CARGO_PKG_VERSION"));
                return Ok(ExitCode::SUCCESS);
            }
            "--time-limit" => {
                let secs: f64 = value(&mut it, a)?;
                if !(secs >= 0.0 && secs.is_finite()) {
                    return Err(format!("invalid value for --time-limit: {secs}"));
                }
                opts.time_limit = Some(Duration::from_secs_f64(secs));
            }
            "--mip-gap" => opts.mip_gap = value(&mut it, a)?,
            "--node-limit" => opts.node_limit = Some(value(&mut it, a)?),
            "--relax" => opts.relax_integrality = true,
            "--barrier" => {
                opts.method = Method::Barrier;
                opts.concurrent = false;
            }
            "--pdlp" => {
                opts.method = Method::Pdlp;
                opts.concurrent = false;
            }
            "--no-presolve" => opts.presolve = false,
            "--no-concurrent" => opts.concurrent = false,
            "--no-symmetry" => opts.symmetry = false,
            "--threads" => {
                // total thread budget: MIP workers and the threads of one LP
                // solve (PAMI helpers); 1 means fully serial
                let t: usize = value(&mut it, a)?;
                opts.threads = t;
                opts.lp_threads = t;
            }
            "--cutoff" => {
                // objective cutoff (for experiments: e.g. the known optimum)
                opts.cutoff = Some(value(&mut it, a)?);
            }
            "--seed" => {
                // perturbation seed of the dual simplex (iteration-count variance studies)
                opts.lp_seed = value(&mut it, a)?;
            }
            "--fixed-mps" => fixed = true,
            "--verbose" => opts.verbose = true,
            "--print-solution" => print_solution = true,
            "--check" => check = true,
            "--exact" => exact = true,
            f if !f.starts_with("--") => file = Some(f.to_string()),
            other => return Err(format!("unknown option {other}")),
        }
    }
    let Some(file) = file else { return Err("no input file".into()) };

    let t0 = Instant::now();
    let (text, name) = match read_text(&file) {
        Ok(x) => x,
        Err(e) => {
            println!("status: error\nmessage: {e}");
            return Ok(ExitCode::from(1));
        }
    };
    let parsed = if name.to_ascii_lowercase().ends_with(".lp") {
        lp::parse(&text)
    } else {
        mps::parse(&text, if fixed { MpsFormat::Fixed } else { MpsFormat::Free })
    };
    let model = match parsed {
        Ok(m) => m,
        Err(e) => {
            println!("status: error\nmessage: {e}");
            return Ok(ExitCode::from(1));
        }
    };
    let parse_time = t0.elapsed().as_secs_f64();
    if opts.verbose {
        eprintln!(
            "{}: {} rows, {} columns, {} non-zeros, {} integer",
            name,
            model.num_constrs(),
            model.num_vars(),
            model.num_nonzeros(),
            model.vars().filter(|&v| model.is_integer(v)).count()
        );
    }

    if exact {
        return Ok(solve_exact(&model, &opts, parse_time));
    }
    let t1 = Instant::now();
    let outcome = model.solve(&opts);
    let solve_time = t1.elapsed().as_secs_f64();
    let outcome = match outcome {
        Ok(o) => o,
        Err(e) => {
            println!("status: error\nmessage: {e}\ntime: {solve_time:.6}\nparse_time: {parse_time:.6}");
            return Ok(ExitCode::from(1));
        }
    };
    let status = match &outcome {
        Outcome::Optimal(_) => "optimal",
        Outcome::Infeasible => "infeasible",
        Outcome::Unbounded => "unbounded",
        Outcome::Stopped { limit: Limit::Time, .. } => "time_limit",
        Outcome::Stopped { limit: Limit::Iterations, .. } => "iteration_limit",
        Outcome::Stopped { limit: Limit::Nodes, .. } => "node_limit",
    };
    println!("status: {status}");
    if let Some(sol) = outcome.solution() {
        println!("objective: {:.12e}", sol.objective());
        println!("iterations: {}", sol.stats().iterations);
        println!("nodes: {}", sol.stats().nodes);
    }
    println!("time: {solve_time:.6}");
    println!("parse_time: {parse_time:.6}");
    if check && let Some(sol) = outcome.solution() {
        report_violations(&model, sol);
    }
    if print_solution && let Some(sol) = outcome.solution() {
        for v in model.vars() {
            let x = sol[v];
            if x != 0.0 {
                let name = model.var_name(v).map(str::to_string).unwrap_or_else(|| format!("x{}", v.index()));
                println!("{name} {x}");
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

/// `--exact`: exact rational solve (needs the `exact` cargo feature).
#[cfg(feature = "exact")]
fn solve_exact(model: &feasible::Model, opts: &Options, parse_time: f64) -> ExitCode {
    use feasible::ExactOutcome;
    let t1 = Instant::now();
    let outcome = model.solve_exact(opts);
    let solve_time = t1.elapsed().as_secs_f64();
    let stats = match &outcome {
        Ok(ExactOutcome::Optimal(sol)) => {
            println!("status: optimal");
            let obj = sol.objective();
            let digits = |v: &feasible::BigInt| (v.bits() as f64 * std::f64::consts::LOG10_2).ceil() as u64;
            let (nd, dd) = (digits(obj.numer()), digits(obj.denom()));
            if nd + dd > 400 {
                println!("objective_exact: <~{nd}-digit numerator> / <~{dd}-digit denominator>");
            } else {
                println!("objective_exact: {obj}");
            }
            println!("objective: {:.17e}", sol.objective_f64());
            Some(sol.stats().clone())
        }
        Ok(ExactOutcome::Infeasible(cert)) => {
            println!("status: infeasible (exact Farkas certificate)");
            Some(cert.stats().clone())
        }
        Ok(ExactOutcome::Unbounded(cert)) => {
            println!("status: unbounded (exact point and ray)");
            Some(cert.stats().clone())
        }
        Ok(ExactOutcome::Stopped(l)) => {
            println!("status: stopped ({l:?})");
            None
        }
        Err(e) => {
            println!("status: error\nmessage: {e}");
            None
        }
    };
    if let Some(st) = stats {
        println!(
            "exact_rounds: {}\nfloat_solves: {}\nrepairs: {}\nexact_time: {:.6}",
            st.refinement_rounds,
            st.float_solves,
            st.basis_repairs,
            st.exact_time.as_secs_f64()
        );
    }
    println!("time: {solve_time:.6}");
    println!("parse_time: {parse_time:.6}");
    if outcome.is_ok() { ExitCode::SUCCESS } else { ExitCode::from(1) }
}

#[cfg(not(feature = "exact"))]
fn solve_exact(_: &feasible::Model, _: &Options, _: f64) -> ExitCode {
    eprintln!("--exact needs the `exact` feature (cargo run --features exact --bin feasible)");
    ExitCode::from(2)
}

/// Read a file, decompressing `.gz` with the system `gzip`. Returns the text
/// and the file name without the `.gz` suffix.
fn read_text(path: &str) -> Result<(String, String), String> {
    if let Some(stripped) = path.strip_suffix(".gz") {
        let out = Command::new("gzip").args(["-dc", path]).output().map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).into_owned());
        }
        let text = String::from_utf8(out.stdout).map_err(|e| e.to_string())?;
        Ok((text, stripped.to_string()))
    } else {
        let mut s = String::new();
        std::fs::File::open(path).and_then(|mut f| f.read_to_string(&mut s)).map_err(|e| format!("{path}: {e}"))?;
        Ok((s, path.to_string()))
    }
}

/// Print the largest bound and constraint violations (absolute and relative)
/// and, for LP solutions, dual sign violations, all on the unscaled model.
fn report_violations(model: &feasible::Model, sol: &feasible::Solution) {
    let x = sol.values();
    let act = model.eval_activities(x);
    let viol = |v: f64, l: f64, u: f64| (l - v).max(v - u).max(0.0);
    let (mut bv, mut bvr, mut rv, mut rvr) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for v in model.vars() {
        let (l, u) = model.bounds(v);
        let e = viol(sol[v], l, u);
        bv = bv.max(e);
        bvr = bvr.max(e / (1.0 + sol[v].abs()));
    }
    for c in model.constrs() {
        let (l, u) = model.constr_bounds(c);
        let e = viol(act[c.index()], l, u);
        rv = rv.max(e);
        rvr = rvr.max(e / (1.0 + act[c.index()].abs()));
    }
    println!("check_bound_viol: {bv:.3e} (rel {bvr:.3e})");
    println!("check_row_viol: {rv:.3e} (rel {rvr:.3e})");
    if sol.dual(feasible::Constr::from_index(0)).is_some() || model.num_constrs() == 0 {
        // dual: d_j = c_j - sum a_ij y_i must have the right sign at bounds
        let sgn = if model.sense() == feasible::Sense::Minimize { 1.0 } else { -1.0 };
        let mut dv = 0.0f64;
        let mut gap_terms = 0.0f64;
        for v in model.vars() {
            let mut d = model.obj(v);
            for (c, a) in model.column(v) {
                d -= a * sol.dual(c).unwrap();
            }
            let (l, u) = model.bounds(v);
            let xv = sol[v];
            let tol = 1e-7 * (1.0 + xv.abs());
            let at_l = l.is_finite() && (xv - l).abs() <= tol;
            let at_u = u.is_finite() && (xv - u).abs() <= tol;
            let ds = sgn * d;
            let e = match (at_l, at_u) {
                (true, true) => 0.0,
                (true, false) => (-ds).max(0.0),
                (false, true) => ds.max(0.0),
                (false, false) => ds.abs(),
            };
            dv = dv.max(e);
            gap_terms = gap_terms.max((d * xv).abs());
        }
        println!("check_dual_viol: {dv:.3e}");
        if let Some(b) = sol.certified_bound() {
            let gap = (sol.objective() - b).abs() / (1.0 + sol.objective().abs());
            println!("certified_bound: {b:.15e} (relative gap to objective {gap:.2e})");
        }
    }
}
