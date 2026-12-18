//! The `feasible` command: solve, inspect and convert LP/QP/MIP/MIQP model files.
//! Run `feasible --help` for the options (see `HELP` below).

#![forbid(unsafe_code)]

mod mcp;
mod report;

use report::{json_num, outcome_status, unique_constr_names, unique_var_names};
use serde_json::{Map, Value, json};

use std::io::{IsTerminal, Read, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use feasible::io::{MpsFormat, lp, mps};
use feasible::{Interrupt, Method, Model, Options, Outcome, Progress, ProgressEvent};

const HELP: &str = "\
feasible: solve linear, quadratic, and mixed-integer programs

USAGE:
    feasible [solve] FILE [OPTIONS]     solve a model (the default command)
    feasible info FILE                  print the model's size and structure
    feasible iis FILE                   explain an infeasible model: a minimal set
                                        of constraints and bounds that conflict
    feasible convert IN OUT             convert between MPS and LP files (OUT ends
                                        in .lp or .mps)
    feasible verify CERT.vipr           verify a VIPR 1.0 certificate in exact arithmetic
    feasible mcp                        run an MCP (Model Context Protocol) server over stdio;
                                        --read-only hides write_model, --toolsets LIST
                                        shows only solve, diagnose, convert or verify
    feasible completions SHELL          print shell completions (bash, zsh, fish)

FILE is an MPS (free or fixed) or CPLEX LP file, optionally gzip-compressed
(.mps, .lp, .mps.gz, .lp.gz), or `-` to read a model from stdin (format
auto-detected; gzip supported).

SOLVE OPTIONS:
    -t, --time-limit SECS   stop after SECS seconds (0: at the first check) and
                            report the best solution
    -j, --threads N         threads to use (default: all cores; 1 = fully serial)
        --mip-gap GAP       relative MIP gap at which to stop (default 1e-6)
        --node-limit N      stop the MIP search after N nodes
        --pool-limit N      collect up to N distinct feasible MIP solutions
    -o, --output FILE       write the solution to FILE (`name value` lines)
        --start FILE        start a MIP from the solution in FILE (`name value`
                            lines, as written by --output; others are 0)
    -f, --format FORMAT     result format: human, kv or json (default: human on
                            a terminal, kv otherwise)
    -q, --quiet             no progress table
        --relax             ignore integrality (solve the LP relaxation)
        --barrier           solve LPs with the interior-point method (+ crossover)
        --pdlp              solve LPs with the first-order PDLP method (+ crossover)
        --no-presolve       do not simplify the model before solving
        --no-concurrent     do not race LP methods in parallel
        --no-symmetry       do not detect and exploit MIP symmetry
        --exact             solve an LP or MIP exactly in rational arithmetic,
                            reading its numbers as the decimals in FILE
                            (binaries built with the `exact` feature; not
                            with --certificate, --sensitivity or --start)
        --certificate FILE  write a VIPR proof of the result (optimal or
                            infeasible) that `feasible verify` checks
                            (binaries built with the `exact` feature)
        --fixed-mps         read FILE as fixed-format MPS
        --print-solution    print the non-zero variable values
        --sensitivity       print LP objective and RHS stability intervals
        --check             print constraint and bound violations of the solution
        --verbose           print the solver's internal log to stderr
    -h, --help              print this help
    -V, --version           print the version

Ctrl-C stops the solve and reports the best solution found so far; a second
Ctrl-C exits at once.

EXIT STATUS:
    0 when the solver finished (whatever the status), 1 on a read or solver
    error, 2 on invalid arguments.
";

enum CliError {
    /// Invalid command-line arguments (exit code 2).
    Args(String),
    /// Read, write or solver error (exit code 1).
    Runtime(String),
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(CliError::Args(msg)) => {
            let style = Style::stderr();
            eprintln!("{} {msg}\nrun `feasible --help` for usage", style.red("error:"));
            ExitCode::from(2)
        }
        Err(CliError::Runtime(msg)) => {
            let style = Style::stderr();
            eprintln!("{} {msg}", style.red("error:"));
            ExitCode::from(1)
        }
    }
}

/// The value of an option that takes one, or an error message.
fn value<T: std::str::FromStr>(it: &mut std::slice::Iter<String>, flag: &str) -> Result<T, CliError> {
    let v = it.next().ok_or_else(|| CliError::Args(format!("{flag} needs a value")))?;
    v.parse().map_err(|_| CliError::Args(format!("invalid value for {flag}: {v}")))
}

#[derive(Clone, Copy, PartialEq)]
enum Format {
    Human,
    Kv,
    Json,
}

fn run() -> Result<ExitCode, CliError> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("info") => return info(&args[1..]),
        Some("convert") => return convert(&args[1..]),
        Some("iis") => return iis(&args[1..]),
        Some("verify") => return verify_cmd(&args[1..]),
        Some("mcp") => {
            if args[1..].iter().any(|a| a == "-h" || a == "--help") {
                print!("{HELP}");
                return Ok(ExitCode::SUCCESS);
            }
            let scope = mcp::Scope::parse(&args[1..])
                .map_err(|e| CliError::Args(format!("{e}\nusage: feasible mcp [--read-only] [--toolsets LIST]")))?;
            mcp::serve_stdio(scope).map_err(|e| CliError::Runtime(e.to_string()))?;
            return Ok(ExitCode::SUCCESS);
        }
        Some("completions") => return completions(&args[1..]),
        Some("solve") => {
            args.remove(0);
        }
        _ => {}
    }
    let mut file = None;
    let mut opts = Options::default();
    let mut fixed = false;
    let mut print_solution = false;
    let mut sensitivity = false;
    let mut check = false;
    let mut exact = false;
    let mut quiet = false;
    let mut output: Option<String> = None;
    let mut start_file: Option<String> = None;
    let mut certificate: Option<String> = None;
    let mut format = None;
    // the method flag given, if any: two different ones contradict each other
    let mut method_flag: Option<&str> = None;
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
            "-t" | "--time-limit" => {
                let secs: f64 = value(&mut it, a)?;
                let dur = Duration::try_from_secs_f64(secs)
                    .map_err(|_| CliError::Args(format!("invalid value for --time-limit: {secs}")))?;
                opts.time_limit = Some(dur);
            }
            "--mip-gap" => {
                let gap: f64 = value(&mut it, a)?;
                if !(gap >= 0.0 && gap.is_finite()) {
                    return Err(CliError::Args(format!("invalid value for --mip-gap: {gap}")));
                }
                opts.mip_gap = gap;
            }
            "--node-limit" => opts.node_limit = Some(value(&mut it, a)?),
            "--pool-limit" => {
                let k: usize = value(&mut it, a)?;
                if k == 0 {
                    return Err(CliError::Args("--pool-limit must be at least 1".into()));
                }
                opts.pool_limit = k;
            }
            "--relax" => opts.relax_integrality = true,
            "--barrier" | "--pdlp" => {
                if let Some(prev) = method_flag.filter(|&p| p != a.as_str()) {
                    return Err(CliError::Args(format!("{prev} and {a} choose different methods: give one")));
                }
                method_flag = Some(a.as_str());
                opts.method = if a == "--barrier" { Method::Barrier } else { Method::Pdlp };
                opts.concurrent = false;
            }
            "--no-presolve" => opts.presolve = false,
            "--no-concurrent" => opts.concurrent = false,
            "--no-symmetry" => opts.symmetry = false,
            // total thread budget: MIP workers and the threads of one LP
            // solve (PAMI helpers); 1 means fully serial
            "-j" | "--threads" => opts.threads = value(&mut it, a)?,
            // objective cutoff (for experiments: e.g. the known optimum)
            "--cutoff" => {
                let c: f64 = value(&mut it, a)?;
                if !c.is_finite() {
                    return Err(CliError::Args(format!("invalid value for --cutoff: {c}")));
                }
                opts.objective_cutoff = Some(c);
            }
            // perturbation seed of the dual simplex (variance studies)
            "--seed" => opts.seed = value(&mut it, a)?,
            "-o" | "--output" => output = Some(value(&mut it, a)?),
            "--start" => start_file = Some(value(&mut it, a)?),
            "--certificate" => certificate = Some(value(&mut it, a)?),
            "-f" | "--format" => {
                format = Some(match value::<String>(&mut it, a)?.as_str() {
                    "human" => Format::Human,
                    "kv" => Format::Kv,
                    "json" => Format::Json,
                    f => return Err(CliError::Args(format!("unknown format {f} (use human, kv or json)"))),
                })
            }
            "-q" | "--quiet" => quiet = true,
            "--fixed-mps" => fixed = true,
            "--verbose" => opts.verbose = true,
            "--print-solution" => print_solution = true,
            "--sensitivity" => sensitivity = true,
            "--check" => check = true,
            "--exact" => exact = true,
            f if f == "-" || !f.starts_with('-') => {
                if file.is_some() {
                    return Err(CliError::Args(format!("unexpected argument {f} (one model file at a time)")));
                }
                file = Some(f.to_string())
            }
            other => return Err(CliError::Args(format!("unknown option {other}"))),
        }
    }
    let Some(file) = file else { return Err(CliError::Args("no input file".into())) };
    if exact {
        // the exact solve takes none of these; saying so beats dropping them
        let unused =
            [("--certificate", certificate.is_some()), ("--sensitivity", sensitivity), ("--start", start_file.is_some())];
        if let Some((flag, _)) = unused.iter().find(|(_, given)| *given) {
            return Err(CliError::Args(format!("{flag} cannot be used with --exact")));
        }
    }
    let format = format.unwrap_or(if std::io::stdout().is_terminal() { Format::Human } else { Format::Kv });
    let err = Style::stderr();

    let t0 = Instant::now();
    let input = match read_text(&file, fixed)
        .and_then(|(text, fmt)| Input::parse(&text, fmt, exact || certificate.is_some(), opts.relax_integrality))
    {
        Ok(m) => m,
        Err(e) => {
            match format {
                Format::Human => eprintln!("{} {e}", err.red("error:")),
                Format::Kv => println!("status: error\nmessage: {e}"),
                Format::Json => println!("{}", json!({ "status": "error", "message": e })),
            }
            return Ok(ExitCode::from(1));
        }
    };
    let model = input.model();
    let parse_time = t0.elapsed().as_secs_f64();
    if let Some(path) = &start_file {
        opts.mip_start = Some(read_start(model, path).map_err(CliError::Runtime)?);
    }
    let label = display_file(&file);
    let summary = ModelSummary::of(model);
    if opts.verbose {
        eprintln!(
            "{}: {} rows, {} columns, {} non-zeros, {} integer",
            label.strip_suffix(".gz").unwrap_or(label),
            summary.rows,
            summary.cols,
            summary.nnz,
            summary.ints
        );
    }
    // Ctrl-C: stop the solve, keep the best solution
    let stop = Interrupt::new();
    catch_ctrl_c(&stop);
    opts = opts.interrupt(&stop);

    if exact {
        return solve_exact(&input, &opts, parse_time, format, print_solution, check, output.as_deref());
    }

    let human = format == Format::Human;
    if human {
        let out = Style::stdout();
        println!("{} {}", out.bold("feasible"), out.dim(&format!("{} · {label}", env!("CARGO_PKG_VERSION"))));
        println!("  {}", summary.line(&out));
    }

    // live progress table (MIPs, interactive stderr, not with --verbose)
    let table = (!quiet && !opts.verbose && summary.ints > 0 && !opts.relax_integrality && std::io::stderr().is_terminal())
        .then(|| Arc::new(Mutex::new(Table::new())));
    if let Some(t) = &table {
        let t = t.clone();
        opts = opts.on_progress(move |p| t.lock().unwrap().row(p));
    }

    let t1 = Instant::now();
    let outcome = match &certificate {
        Some(path) => solve_certified(&input, &opts, path),
        None => model.solve(&opts),
    };
    let solve_time = t1.elapsed().as_secs_f64();
    if let Some(t) = &table {
        t.lock().unwrap().finish();
    }
    let outcome = match outcome {
        Ok(o) => o,
        Err(e) => {
            match format {
                Format::Human => eprintln!("{} {e}", err.red("solver error:")),
                Format::Kv => println!("status: error\nmessage: {e}\ntime: {solve_time:.6}\nparse_time: {parse_time:.6}"),
                Format::Json => println!("{}", json!({ "status": "error", "message": e.to_string() })),
            }
            return Ok(ExitCode::from(1));
        }
    };
    let sens = if sensitivity {
        match outcome.solution() {
            Some(sol) => match model.sensitivity(sol) {
                Ok(s) => Some(s),
                Err(e) => {
                    match format {
                        Format::Human => eprintln!("{} {e}", err.red("sensitivity error:")),
                        Format::Kv => println!("status: error\nmessage: {e}"),
                        Format::Json => println!("{}", json!({ "status": "error", "message": e.to_string() })),
                    }
                    return Ok(ExitCode::from(1));
                }
            },
            None => None,
        }
    } else {
        None
    };
    let status = outcome_status(&outcome);
    match format {
        Format::Kv => {
            println!("status: {status}");
            if let Some(sol) = outcome.solution() {
                println!("objective: {:.12e}", sol.objective());
                println!("iterations: {}", sol.stats().iterations);
                println!("nodes: {}", sol.stats().nodes);
                if opts.pool_limit > 1 {
                    println!("pool_count: {}", sol.pool().len());
                }
            }
            println!("time: {solve_time:.6}");
            println!("parse_time: {parse_time:.6}");
        }
        Format::Json => print_json(
            model,
            &outcome,
            status,
            solve_time,
            parse_time,
            opts.relax_integrality,
            opts.pool_limit > 1,
            sens.as_ref(),
            check,
            print_solution,
        ),
        Format::Human => {
            print_human(&outcome, status, solve_time, model.has_quadratic() || model.num_quad_constrs() > 0, opts.pool_limit > 1)
        }
    }
    if format != Format::Json {
        if let Some(s) = &sens {
            report_sensitivity(model, s);
        }
        if check && let Some(sol) = outcome.solution() {
            report_violations(model, sol, opts.relax_integrality);
        }
        if print_solution && let Some(sol) = outcome.solution() {
            let vnames = unique_var_names(model);
            for v in model.vars() {
                let x = sol[v];
                if x != 0.0 {
                    println!("{} {x}", vnames[v.index()]);
                }
            }
        }
    }
    if let Some(path) = output {
        match outcome.solution() {
            Some(sol) => {
                write_solution(&path, model, sol, status).map_err(|e| CliError::Runtime(format!("{path}: {e}")))?;
                if human {
                    println!("  {}", Style::stdout().dim(&format!("solution written to {path}")));
                }
            }
            None if human => println!("  {}", Style::stdout().dim("no solution to write")),
            None => {}
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn display_file(file: &str) -> &str {
    if file == "-" { "stdin" } else { file }
}

/// Heuristic to distinguish MPS from CPLEX LP when reading from stdin (where
/// there is no filename extension). MPS section headers (`NAME`, `OBJSENSE`,
/// `ROWS`) always start at column 0; CPLEX LP starts with an objective sense.
fn looks_like_mps(text: &str) -> bool {
    for line in text.lines() {
        if line.starts_with('*') {
            continue;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('\\') {
            continue;
        }
        if line.starts_with(char::is_whitespace) {
            return false;
        }
        let first = trimmed.split_whitespace().next().unwrap_or("");
        return first.eq_ignore_ascii_case("NAME")
            || first.eq_ignore_ascii_case("OBJSENSE")
            || first.eq_ignore_ascii_case("ROWS");
    }
    false
}

enum Input {
    Standard(Model),
    #[cfg(feature = "exact")]
    Decimal(feasible::io::DecimalModel),
}

impl Input {
    fn parse(text: &str, fmt: Option<MpsFormat>, exact: bool, relaxed: bool) -> Result<Self, String> {
        #[cfg(feature = "exact")]
        if exact {
            return feasible::io::DecimalModel::parse(text, fmt, relaxed).map(Self::Decimal).map_err(|e| e.to_string());
        }
        let _ = exact;
        feasible::io::parse_for_solve(text, fmt, relaxed).map(Self::Standard).map_err(|e| e.to_string())
    }
    #[cfg(feature = "exact")]
    fn decimal(&self) -> &feasible::io::DecimalModel {
        let Self::Decimal(d) = self else { unreachable!("exact operations require checked input") };
        d
    }

    fn model(&self) -> &Model {
        match self {
            Self::Standard(m) => m,
            #[cfg(feature = "exact")]
            Self::Decimal(d) => d.as_ref(),
        }
    }
}

fn read_model(file: &str, fixed: bool) -> Result<Model, String> {
    let (text, fmt) = read_text(file, fixed)?;
    parse_standard(&text, fmt).map_err(|e| format!("{file}: {e}"))
}

fn read_text(file: &str, fixed: bool) -> Result<(String, Option<MpsFormat>), String> {
    if file == "-" {
        let mut bytes = Vec::new();
        std::io::stdin().lock().read_to_end(&mut bytes).map_err(|e| format!("stdin: {e}"))?;
        let bytes = if bytes.starts_with(&[0x1f, 0x8b]) {
            feasible::io::decompress_gzip(&bytes).map_err(|e| format!("stdin: {e}"))?
        } else {
            bytes
        };
        let text = String::from_utf8(bytes).map_err(|e| format!("stdin: not UTF-8 text: {e}"))?;
        let fmt = if fixed { Some(MpsFormat::Fixed) } else { looks_like_mps(&text).then_some(MpsFormat::Free) };
        return Ok((text, fmt));
    }
    file_input(file, fixed)
}

fn parse_standard(text: &str, fmt: Option<MpsFormat>) -> Result<Model, String> {
    match fmt {
        Some(f) => mps::parse(text, f),
        None => lp::parse(text),
    }
    .map_err(|e| e.to_string())
}

fn file_input(file: &str, fixed: bool) -> Result<(String, Option<MpsFormat>), String> {
    let path = Path::new(file);
    let text = feasible::io::read_to_string(path).map_err(|e| format!("{file}: {e}"))?;
    let fmt = (!feasible::io::is_lp_path(path)).then_some(if fixed { MpsFormat::Fixed } else { MpsFormat::Free });
    Ok((text, fmt))
}

/// A solution file: `name value` lines (`#` comments and other lines are
/// skipped); unlisted variables are 0.
fn read_start(model: &Model, path: &str) -> Result<Vec<f64>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let name_to_idx: std::collections::HashMap<&str, usize> =
        model.vars().filter_map(|v| model.var_name(v).map(|n| (n, v.index()))).collect();
    let mut x = vec![0.0; model.num_vars()];
    let mut found = 0;
    for (idx, line) in text.lines().enumerate() {
        let mut it = line.split_whitespace();
        if let (Some(name), Some(val_s), None) = (it.next(), it.next(), it.next())
            && let (Some(&j), Ok(v)) = (name_to_idx.get(name), val_s.parse::<f64>())
        {
            if !v.is_finite() {
                return Err(format!("{path}:{}: non-finite value '{val_s}' for '{name}'", idx + 1));
            }
            x[j] = v;
            found += 1;
        }
    }
    if found == 0 {
        return Err(format!("{path}: no `name value` lines for this model's variables"));
    }
    Ok(x)
}

fn var_name(model: &Model, v: feasible::Var) -> String {
    model.var_name(v).map(str::to_string).unwrap_or_else(|| format!("x{}", v.index()))
}

// ----- human output ------------------------------------------------------------

/// ANSI styling, active only on a terminal and without `NO_COLOR`.
struct Style(bool);

impl Style {
    fn stdout() -> Style {
        Style(std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none())
    }
    fn stderr() -> Style {
        Style(std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none())
    }
    fn paint(&self, code: &str, s: &str) -> String {
        if self.0 { format!("\x1b[{code}m{s}\x1b[0m") } else { s.to_string() }
    }
    fn bold(&self, s: &str) -> String {
        self.paint("1", s)
    }
    fn dim(&self, s: &str) -> String {
        self.paint("2", s)
    }
    fn red(&self, s: &str) -> String {
        self.paint("1;31", s)
    }
    fn green(&self, s: &str) -> String {
        self.paint("1;32", s)
    }
    fn yellow(&self, s: &str) -> String {
        self.paint("1;33", s)
    }
}

/// Thousands separators: 1234567 -> "1,234,567".
fn group(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// A duration in the most readable unit: 12ms, 3.42s, 2m05s, 1h02m.
fn human_time(secs: f64) -> String {
    if secs < 1.0 {
        format!("{:.0}ms", secs * 1e3)
    } else if secs < 60.0 {
        format!("{secs:.2}s")
    } else if secs < 3600.0 {
        format!("{}m{:02}s", (secs / 60.0) as u64, secs as u64 % 60)
    } else {
        format!("{}h{:02}m", (secs / 3600.0) as u64, (secs as u64 % 3600) / 60)
    }
}

/// A value with at most `sig` significant digits, trailing zeros dropped.
fn sig_num(v: f64, sig: i32) -> String {
    if v == 0.0 {
        return "0".into();
    }
    let a = v.abs();
    if (1e-4..1e12).contains(&a) {
        let decimals = (sig - 1 - a.log10().floor() as i32).max(0) as usize;
        let s = format!("{v:.decimals$}");
        if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
    } else {
        format!("{v:.*e}", (sig - 1).clamp(0, 6) as usize)
    }
}

/// An objective value as printed in results (12 significant digits).
fn human_num(v: f64) -> String {
    sig_num(v, 12)
}

struct ModelSummary {
    rows: usize,
    cols: usize,
    nnz: usize,
    qnnz: usize,
    qconstrs: usize,
    indicators: usize,
    sos: usize,
    ints: usize,
    bins: usize,
}

impl ModelSummary {
    fn of(m: &Model) -> ModelSummary {
        let ints = m.vars().filter(|&v| m.is_integer(v)).count();
        let bins = m
            .vars()
            .filter(|&v| {
                let (l, u) = m.bounds(v);
                m.is_integer(v) && l >= 0.0 && u <= 1.0
            })
            .count();
        let qnnz = m.hessian_entries().count();
        ModelSummary {
            rows: m.num_constrs(),
            cols: m.num_vars(),
            nnz: m.num_nonzeros(),
            qnnz,
            qconstrs: m.num_quad_constrs(),
            indicators: m.num_indicators(),
            sos: m.num_sos(),
            ints,
            bins,
        }
    }
    fn line(&self, s: &Style) -> String {
        let has_int = self.ints > 0 || self.indicators > 0 || self.sos > 0;
        let kind = match (has_int, self.qnnz > 0, self.qconstrs > 0) {
            (true, _, true) => "MIQCP",
            (false, _, true) => "QCP",
            (true, true, false) => "MIQP",
            (true, false, false) => "MIP",
            (false, true, false) => "QP",
            (false, false, false) => "LP",
        };
        let ints = if self.ints > 0 {
            let general = self.ints - self.bins;
            match (self.bins, general) {
                (b, 0) => format!(" ({} binary)", group(b as u64)),
                (0, g) => format!(" ({} integer)", group(g as u64)),
                (b, g) => format!(" ({} binary, {} integer)", group(b as u64), group(g as u64)),
            }
        } else {
            String::new()
        };
        let mut extra = String::new();
        if self.qnnz > 0 {
            extra.push_str(&format!(" · {} quadratic", group(self.qnnz as u64)));
        }
        if self.qconstrs > 0 {
            extra.push_str(&format!(" · {} quad constrs", group(self.qconstrs as u64)));
        }
        if self.indicators > 0 {
            extra.push_str(&format!(" · {} indicators", group(self.indicators as u64)));
        }
        if self.sos > 0 {
            extra.push_str(&format!(" · {} sos", group(self.sos as u64)));
        }
        format!(
            "{}  {} rows · {} columns{ints} · {} non-zeros{extra}",
            s.bold(kind),
            group(self.rows as u64),
            group(self.cols as u64),
            group(self.nnz as u64)
        )
    }
}

/// The live progress table (on stderr). Solutions found in quick
/// succession are coalesced into one row.
struct Table {
    style: Style,
    rows: usize,
    last_print: Duration,
    pending: Option<Progress>,
}

impl Table {
    fn new() -> Table {
        Table { style: Style::stderr(), rows: 0, last_print: Duration::ZERO, pending: None }
    }

    fn row(&mut self, p: &Progress) {
        const QUIET: Duration = Duration::from_millis(200);
        match p.event {
            ProgressEvent::Solution if p.elapsed < self.last_print + QUIET => self.pending = Some(p.clone()),
            ProgressEvent::Solution => {
                self.pending = None;
                self.print(p);
            }
            _ => match self.pending.take() {
                Some(sol) => self.print(&sol),
                None => self.print(p),
            },
        }
    }

    fn print(&mut self, p: &Progress) {
        self.last_print = p.elapsed;
        let s = &self.style;
        let mut err = std::io::stderr().lock();
        if self.rows.is_multiple_of(25) {
            let _ = writeln!(
                err,
                "\n  {}",
                s.dim(&format!(
                    "{:>9}  {:>11}  {:>9}  {:>8}  {:>18}  {:>18}  {:>8}",
                    "time", "nodes", "open", "its/node", "best solution", "bound", "gap"
                ))
            );
        }
        self.rows += 1;
        let mark = match p.event {
            ProgressEvent::Solution => s.green("*"),
            ProgressEvent::Root => s.dim("r"),
            _ => " ".into(),
        };
        let inc = p.incumbent.map_or("—".into(), |z| sig_num(z, 9));
        let gap = p.gap().map_or("—".into(), |g| format!("{:.2}%", 100.0 * g));
        let bound = if p.bound.is_finite() { sig_num(p.bound, 9) } else { "—".into() };
        let inc = if p.event == ProgressEvent::Solution { s.bold(&format!("{inc:>18}")) } else { format!("{inc:>18}") };
        // simplex iterations per node: high values mean expensive node LPs
        // (throughput), a stalled bound with many open nodes a weak relaxation
        let its = if p.nodes > 0 && p.iterations > 0 { group(p.iterations / p.nodes) } else { "—".into() };
        let _ = writeln!(
            err,
            "{mark} {:>9}  {:>11}  {:>9}  {its:>8}  {inc}  {bound:>18}  {gap:>8}",
            human_time(p.elapsed.as_secs_f64()),
            group(p.nodes),
            group(p.open_nodes as u64)
        );
    }

    fn finish(&mut self) {
        if let Some(sol) = self.pending.take() {
            self.print(&sol);
        }
        if self.rows > 0 {
            eprintln!();
        }
    }
}

fn print_human(outcome: &Outcome, status: &str, solve_time: f64, is_qp: bool, show_pool: bool) {
    let s = Style::stdout();
    let (icon, label) = match outcome {
        Outcome::Optimal(_) => (s.green("✓"), s.green("optimal")),
        Outcome::Infeasible => (s.red("✗"), s.red("infeasible")),
        Outcome::Unbounded => (s.red("✗"), s.red("unbounded")),
        Outcome::Stopped { best: Some(_), .. } => (s.yellow("●"), s.yellow(&status.replace('_', " "))),
        Outcome::Stopped { best: None, .. } => (s.yellow("○"), s.yellow(&status.replace('_', " "))),
    };
    println!();
    match outcome.solution() {
        Some(sol) => {
            println!("  {icon} {label}  {}", s.bold(&human_num(sol.objective())));
            let st = sol.stats();
            let mut facts = vec![human_time(solve_time)];
            if st.nodes > 0 {
                facts.push(format!("{} nodes", group(st.nodes)));
            }
            let it_label = if is_qp { "iterations" } else { "simplex iterations" };
            facts.push(format!("{} {it_label}", group(st.iterations)));
            if show_pool && sol.pool().len() > 1 {
                facts.push(format!("{} pool solutions", group(sol.pool().len() as u64)));
            }
            if !matches!(outcome, Outcome::Optimal(_)) && st.best_bound.is_finite() {
                let z = sol.objective();
                let gap = (z - st.best_bound).abs() / z.abs().max(st.best_bound.abs()).max(1e-10);
                facts.push(format!("bound {} (gap {:.2}%)", sig_num(st.best_bound, 9), 100.0 * gap));
            }
            println!("    {}", s.dim(&facts.join(" · ")));
        }
        None => {
            println!("  {icon} {label}");
            println!("    {}", s.dim(&human_time(solve_time)));
            if matches!(outcome, Outcome::Infeasible) {
                println!("    {}", s.dim("run `feasible iis FILE` to see which constraints conflict"));
            }
        }
    }
}

// ----- json output --------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn print_json(
    model: &Model,
    outcome: &Outcome,
    status: &str,
    solve_time: f64,
    parse_time: f64,
    relax: bool,
    show_pool: bool,
    sens: Option<&feasible::Sensitivity>,
    check: bool,
    print_solution: bool,
) {
    let mut out = Map::new();
    out.insert("status".into(), json!(status));
    if let Some(sol) = outcome.solution() {
        let st = sol.stats();
        out.insert("objective".into(), json_num(sol.objective()));
        out.insert("bound".into(), json_num(st.best_bound));
        out.insert("iterations".into(), json!(st.iterations));
        out.insert("nodes".into(), json!(st.nodes));
        let vnames = (print_solution || show_pool || sens.is_some()).then(|| unique_var_names(model));
        if check {
            let c = model.violations(sol, relax);
            let mut cf = Map::new();
            cf.insert("bound_viol".into(), json_num(c.bound));
            cf.insert("row_viol".into(), json_num(c.constr));
            if let Some(iv) = c.integrality {
                cf.insert("int_viol".into(), json_num(iv));
            }
            if let Some(dv) = c.dual {
                cf.insert("dual_viol".into(), json_num(dv));
            }
            out.insert("check".into(), Value::Object(cf));
        }
        if let Some(s) = sens {
            let vnames = vnames.as_ref().unwrap();
            let cnames = unique_constr_names(model);
            let mut obj_map = Map::new();
            for (j, &(lo, hi)) in s.obj_range.iter().enumerate() {
                obj_map.insert(vnames[j].clone(), json!([json_num(lo), json_num(hi)]));
            }
            let mut rhs_map = Map::new();
            for (i, &(lo, hi)) in s.constr_range.iter().enumerate() {
                rhs_map.insert(cnames[i].clone(), json!([json_num(lo), json_num(hi)]));
            }
            out.insert("sensitivity".into(), json!({ "obj_range": obj_map, "constr_range": rhs_map }));
        }
        if show_pool {
            let vnames = vnames.as_ref().unwrap();
            let pool_json: Vec<Value> = sol
                .pool()
                .iter()
                .map(|(obj, vals)| {
                    let mut entry = Map::new();
                    entry.insert("objective".into(), json_num(*obj));
                    if print_solution {
                        let mut sm = Map::new();
                        for (j, &xv) in vals.iter().enumerate() {
                            if xv != 0.0 {
                                sm.insert(vnames[j].clone(), json_num(xv));
                            }
                        }
                        entry.insert("solution".into(), Value::Object(sm));
                    }
                    Value::Object(entry)
                })
                .collect();
            out.insert("pool".into(), Value::Array(pool_json));
        }
        if print_solution {
            let vnames = vnames.as_ref().unwrap();
            let mut sol_map = Map::new();
            for v in model.vars() {
                if sol[v] != 0.0 {
                    sol_map.insert(vnames[v.index()].clone(), json_num(sol[v]));
                }
            }
            out.insert("solution".into(), Value::Object(sol_map));
        }
    }
    out.insert("time".into(), json!(solve_time));
    out.insert("parse_time".into(), json!(parse_time));
    println!("{}", Value::Object(out));
}

// ----- solution files -------------------------------------------------------------

fn write_solution(path: &str, model: &Model, sol: &feasible::Solution, status: &str) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let vnames = unique_var_names(model);
    writeln!(f, "# feasible {}", env!("CARGO_PKG_VERSION"))?;
    writeln!(f, "# status {status}")?;
    writeln!(f, "# objective {:.17e}", sol.objective())?;
    for v in model.vars() {
        writeln!(f, "{} {:.17e}", vnames[v.index()], sol[v])?;
    }
    f.flush()
}

// ----- other commands -------------------------------------------------------------

fn info(args: &[String]) -> Result<ExitCode, CliError> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{HELP}");
        return Ok(ExitCode::SUCCESS);
    }
    let [file] = args else { return Err(CliError::Args("usage: feasible info FILE".into())) };
    let model = read_model(file, false).map_err(CliError::Runtime)?;
    let s = Style::stdout();
    let sum = ModelSummary::of(&model);
    println!("{} {}", s.bold(model.name().unwrap_or("model")), s.dim(&format!("· {}", display_file(file))));
    println!("  {}", sum.line(&s));
    println!("  {:<12}{}", "objective", format!("{:?}", model.sense()).to_lowercase());
    // row types
    let (mut eq, mut le, mut ge, mut rng, mut free) = (0, 0, 0, 0, 0);
    for c in model.constrs() {
        let (l, u) = model.constr_bounds(c);
        match (l.is_finite(), u.is_finite()) {
            (true, true) if l == u => eq += 1,
            (true, true) => rng += 1,
            (false, true) => le += 1,
            (true, false) => ge += 1,
            (false, false) => free += 1,
        }
    }
    let kinds: Vec<String> = [("=", eq), ("≤", le), ("≥", ge), ("ranged", rng), ("free", free)]
        .iter()
        .filter(|k| k.1 > 0)
        .map(|(k, n)| format!("{} {k}", group(*n as u64)))
        .collect();
    println!("  {:<12}{}", "rows", kinds.join(" · "));
    // coefficient ranges
    let range = |name: &str, vals: &mut dyn Iterator<Item = f64>| {
        let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
        for v in vals {
            let a = v.abs();
            if a > 0.0 && a.is_finite() {
                lo = lo.min(a);
                hi = hi.max(a);
            }
        }
        if hi > 0.0 {
            println!("  {:<12}[{lo:.0e}, {hi:.0e}]", name);
        }
    };
    range("matrix", &mut model.vars().flat_map(|v| model.column(v).map(|(_, a)| a).collect::<Vec<_>>()));
    range("costs", &mut model.vars().map(|v| model.obj(v)));
    range("bounds", &mut model.vars().flat_map(|v| <[f64; 2]>::from(model.bounds(v))));
    range("rhs", &mut model.constrs().flat_map(|c| <[f64; 2]>::from(model.constr_bounds(c))));
    Ok(ExitCode::SUCCESS)
}

fn iis(args: &[String]) -> Result<ExitCode, CliError> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{HELP}");
        return Ok(ExitCode::SUCCESS);
    }
    let (file, secs) = match args {
        [f] => (f, None),
        [f, flag, t] | [flag, t, f] if flag == "-t" || flag == "--time-limit" => {
            let v = t.parse::<f64>().map_err(|_| CliError::Args(format!("invalid value for {flag}: {t}")))?;
            let dur = Duration::try_from_secs_f64(v).map_err(|_| CliError::Args(format!("invalid value for {flag}: {t}")))?;
            (f, Some(dur))
        }
        _ => return Err(CliError::Args("usage: feasible iis FILE [--time-limit SECS]".into())),
    };
    let model = read_model(file, false).map_err(CliError::Runtime)?;
    let s = Style::stdout();
    let mut opts = Options::default();
    if let Some(t) = secs {
        opts = opts.time_limit(t);
    }
    let t0 = Instant::now();
    let iis = model.compute_iis(&opts).map_err(|e| CliError::Runtime(e.to_string()))?;
    let Some(iis) = iis else {
        println!("{} {} is feasible: nothing to explain", s.green("✓"), display_file(file));
        return Ok(ExitCode::SUCCESS);
    };
    println!(
        "{} {}  {}",
        s.red("✗"),
        s.bold(&if iis.members.len() == 1 {
            "infeasible: this constraint cannot hold".to_string()
        } else {
            format!("infeasible: these {} cannot all hold", iis.members.len())
        }),
        s.dim(&format!("({}{})", human_time(t0.elapsed().as_secs_f64()), if iis.minimal { "" } else { ", not proven minimal" }))
    );
    let num = |v: f64| sig_num(v, 9);
    for m in &iis.members {
        match *m {
            feasible::IisMember::Constr(c) => {
                let name = model.constr_name(c).map(str::to_string).unwrap_or_else(|| format!("r{}", c.index()));
                let mut terms = String::new();
                let row: Vec<(feasible::Var, f64)> = model
                    .vars()
                    .filter_map(|v| {
                        let a = model.coef(c, v);
                        (a != 0.0).then_some((v, a))
                    })
                    .collect();
                for (k, (v, a)) in row.iter().enumerate() {
                    let sign = if *a < 0.0 {
                        "- "
                    } else if k > 0 {
                        "+ "
                    } else {
                        ""
                    };
                    let coef = if a.abs() == 1.0 { String::new() } else { format!("{} ", num(a.abs())) };
                    terms.push_str(&format!("{sign}{coef}{} ", var_name(&model, *v)));
                }
                let (l, u) = model.constr_bounds(c);
                let rel = match (l.is_finite(), u.is_finite()) {
                    (true, true) if l == u => format!("= {}", num(l)),
                    (true, true) => format!("in [{}, {}]", num(l), num(u)),
                    (false, true) => format!("<= {}", num(u)),
                    _ => format!(">= {}", num(l)),
                };
                println!("  {:<14} {}{rel}", s.bold(&name), terms);
            }
            feasible::IisMember::Lower(v) => {
                println!("  {:<14} {} >= {}", s.dim("bound"), var_name(&model, v), num(model.bounds(v).0))
            }
            feasible::IisMember::Upper(v) => {
                println!("  {:<14} {} <= {}", s.dim("bound"), var_name(&model, v), num(model.bounds(v).1))
            }
        }
    }
    if model.has_integers() {
        println!("  {}", s.dim("(with the integrality of the integer variables)"));
    }
    Ok(ExitCode::SUCCESS)
}

fn convert(args: &[String]) -> Result<ExitCode, CliError> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{HELP}");
        return Ok(ExitCode::SUCCESS);
    }
    let (input, output, fixed) = match args {
        [i, o] => (i, o, false),
        [i, o, f] | [f, i, o] if f == "--fixed-mps" => (i, o, true),
        _ => return Err(CliError::Args("usage: feasible convert IN OUT  (format from the extensions: .mps, .lp)".into())),
    };
    // the output format comes from the extension; no other is guessed, and output is
    // never compressed
    let ext = Path::new(output).extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
    let lp = match ext.as_deref() {
        Some("lp") => true,
        Some("mps") => false,
        _ => {
            return Err(CliError::Args(format!(
                "{output}: unknown output format (use a .lp or .mps extension; output is not compressed)"
            )));
        }
    };
    let model = read_model(input, fixed).map_err(CliError::Runtime)?;
    let res = if lp { model.write_lp(output) } else { model.write_mps(output, MpsFormat::Free) };
    res.map_err(|e| CliError::Runtime(format!("{output}: {e}")))?;
    let s = Style::stdout();
    println!("{} {} → {output}  {}", s.green("✓"), display_file(input), s.dim(&ModelSummary::of(&model).line(&Style(false))));
    Ok(ExitCode::SUCCESS)
}

fn completions(args: &[String]) -> Result<ExitCode, CliError> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{HELP}");
        return Ok(ExitCode::SUCCESS);
    }
    let [shell] = args else {
        return Err(CliError::Args("usage: feasible completions <bash|zsh|fish>".into()));
    };
    let script = match shell.as_str() {
        "bash" => include_str!("../../../completions/feasible.bash"),
        "zsh" => include_str!("../../../completions/_feasible"),
        "fish" => include_str!("../../../completions/feasible.fish"),
        other => return Err(CliError::Args(format!("unsupported shell {other} (use bash, zsh or fish)"))),
    };
    print!("{script}");
    Ok(ExitCode::SUCCESS)
}

// ----- Ctrl-C ----------------------------------------------------------------------

/// First Ctrl-C triggers `stop` (the solve returns its best solution), a
/// second one exits.
fn catch_ctrl_c(stop: &Interrupt) {
    use std::sync::atomic::{AtomicBool, Ordering};
    let hit = AtomicBool::new(false);
    let stop = stop.clone();
    let _ = ctrlc::set_handler(move || {
        if hit.swap(true, Ordering::SeqCst) {
            std::process::exit(130);
        }
        eprintln!("\ninterrupted: stopping (Ctrl-C again to quit)");
        stop.trigger();
    });
}

/// `--certificate`: solve and write a VIPR certificate.
#[cfg(feature = "exact")]
fn solve_certified(input: &Input, opts: &Options, path: &str) -> Result<Outcome, feasible::Error> {
    // written next to the target and renamed when complete: a proof that
    // stops early (limits, Ctrl-C, errors) leaves no file behind
    let model = input.decimal();
    let partial = format!("{path}.partial");
    let file = std::io::BufWriter::new(std::fs::File::create(&partial)?);
    let (outcome, stats) = match model.write_certificate(opts, file) {
        Ok(r) => r,
        Err(e) => {
            let _ = std::fs::remove_file(&partial);
            return Err(e);
        }
    };
    std::fs::rename(&partial, path)?;
    eprintln!(
        "certificate: {path} ({} derivations, {} nodes, {} exact LPs); check with `feasible verify {path}`",
        stats.derivations, stats.nodes, stats.exact_lps
    );
    Ok(outcome)
}

#[cfg(not(feature = "exact"))]
fn solve_certified(_: &Input, _: &Options, _: &str) -> Result<Outcome, feasible::Error> {
    Err(feasible::Error::Unsupported("--certificate needs the `exact` feature (cargo build --release --features exact)".into()))
}

/// `--exact`: exact rational solve (needs the `exact` cargo feature).
#[cfg(feature = "exact")]
#[allow(clippy::too_many_arguments)]
fn solve_exact(
    input: &Input,
    opts: &Options,
    parse_time: f64,
    format: Format,
    print_solution: bool,
    check: bool,
    output: Option<&str>,
) -> Result<ExitCode, CliError> {
    use feasible::{ExactOutcome, Limit};
    let t1 = Instant::now();
    let model = input.model();
    let outcome = input.decimal().solve_exact(opts);
    let solve_time = t1.elapsed().as_secs_f64();
    if format == Format::Json {
        match &outcome {
            Ok(ExactOutcome::Optimal(sol)) => {
                let mut out = Map::new();
                out.insert("status".into(), json!("optimal"));
                out.insert("objective_exact".into(), json!(sol.objective().to_string()));
                out.insert("objective".into(), json_num(sol.objective_f64()));
                out.insert("exact_rounds".into(), json!(sol.stats().refinement_rounds));
                out.insert("float_solves".into(), json!(sol.stats().float_solves));
                out.insert("repairs".into(), json!(sol.stats().basis_repairs));
                if check {
                    out.insert("check".into(), json!({ "bound_viol": 0.0, "row_viol": 0.0, "dual_viol": 0.0 }));
                }
                if print_solution {
                    let vnames = unique_var_names(model);
                    let mut sol_map = Map::new();
                    for v in model.vars() {
                        let xv = sol.value(v);
                        if xv != feasible::BigRational::from_integer(0.into()) {
                            sol_map.insert(vnames[v.index()].clone(), json!(xv.to_string()));
                        }
                    }
                    out.insert("solution".into(), Value::Object(sol_map));
                }
                out.insert("time".into(), json!(solve_time));
                out.insert("parse_time".into(), json!(parse_time));
                println!("{}", Value::Object(out));
            }
            Ok(ExactOutcome::Infeasible(cert)) => {
                println!(
                    "{}",
                    json!({
                        "status": "infeasible",
                        "exact_rounds": cert.stats().refinement_rounds,
                        "time": solve_time,
                        "parse_time": parse_time,
                    })
                );
            }
            Ok(ExactOutcome::Unbounded(cert)) => {
                println!(
                    "{}",
                    json!({
                        "status": "unbounded",
                        "exact_rounds": cert.stats().refinement_rounds,
                        "time": solve_time,
                        "parse_time": parse_time,
                    })
                );
            }
            Ok(ExactOutcome::Stopped(l)) => {
                let st = match l {
                    Limit::Time => "time_limit",
                    Limit::Iterations => "iteration_limit",
                    Limit::Interrupted => "interrupted",
                    _ => "stopped",
                };
                println!("{}", json!({ "status": st, "time": solve_time, "parse_time": parse_time }));
            }
            Err(e) => {
                println!("{}", json!({ "status": "error", "message": e.to_string() }));
                return Ok(ExitCode::from(1));
            }
        }
    } else {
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
        if let Ok(ExactOutcome::Optimal(sol)) = &outcome {
            if check {
                println!("check_bound_viol: 0.000e0 (rel 0.000e0)");
                println!("check_row_viol: 0.000e0 (rel 0.000e0)");
                println!("check_dual_viol: 0.000e0");
            }
            if print_solution {
                let vnames = unique_var_names(model);
                for v in model.vars() {
                    let xv = sol.value(v);
                    if xv != feasible::BigRational::from_integer(0.into()) {
                        println!("{} {xv}", vnames[v.index()]);
                    }
                }
            }
        }
    }
    if let (Some(path), Ok(ExactOutcome::Optimal(sol))) = (output, &outcome) {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| CliError::Runtime(format!("{path}: {e}")))?);
        let vnames = unique_var_names(model);
        let write_res = (|| -> std::io::Result<()> {
            writeln!(f, "# feasible {}", env!("CARGO_PKG_VERSION"))?;
            writeln!(f, "# status optimal (exact)")?;
            writeln!(f, "# objective {}", sol.objective())?;
            for v in model.vars() {
                writeln!(f, "{} {:.17e}", vnames[v.index()], sol.value_f64(v))?;
            }
            f.flush()
        })();
        write_res.map_err(|e| CliError::Runtime(format!("{path}: {e}")))?;
    }
    Ok(if outcome.is_ok() { ExitCode::SUCCESS } else { ExitCode::from(1) })
}

#[cfg(not(feature = "exact"))]
#[allow(clippy::too_many_arguments)]
fn solve_exact(_: &Input, _: &Options, _: f64, _: Format, _: bool, _: bool, _: Option<&str>) -> Result<ExitCode, CliError> {
    eprintln!("--exact needs the `exact` feature (cargo run --features exact --bin feasible)");
    Ok(ExitCode::from(2))
}

#[cfg(feature = "exact")]
fn verify_cmd(args: &[String]) -> Result<ExitCode, CliError> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{HELP}");
        return Ok(ExitCode::SUCCESS);
    }
    let [file] = args else { return Err(CliError::Args("usage: feasible verify CERT.vipr".into())) };
    let s = Style::stdout();
    let res = if file == "-" {
        let stdin = std::io::stdin();
        feasible::verify_vipr(stdin.lock())
    } else {
        let f = std::fs::File::open(file).map_err(|e| CliError::Runtime(format!("{file}: {e}")))?;
        feasible::verify_vipr(std::io::BufReader::new(f))
    };
    match res {
        Ok(sum) => {
            match sum.claim {
                feasible::ViprClaim::Infeasible => {
                    println!("{} VALID: infeasible ({} derivations)", s.green("✓"), sum.derivations);
                }
                feasible::ViprClaim::Range { lower, upper } => {
                    let lo = lower.map_or_else(|| "-inf".to_string(), |v| v.to_string());
                    let hi = upper.map_or_else(|| "+inf".to_string(), |v| v.to_string());
                    let best = sum.best_objective.map_or_else(|| "none".to_string(), |v| v.to_string());
                    println!(
                        "{} VALID: objective in [{lo}, {hi}], best solution {best} ({} derivations)",
                        s.green("✓"),
                        sum.derivations
                    );
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Err(e) => {
            println!("{} INVALID: {e}", s.red("✗"));
            Ok(ExitCode::from(1))
        }
    }
}

#[cfg(not(feature = "exact"))]
fn verify_cmd(args: &[String]) -> Result<ExitCode, CliError> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{HELP}");
        return Ok(ExitCode::SUCCESS);
    }
    eprintln!("`feasible verify` needs the `exact` feature (cargo run --features exact --bin feasible -- verify CERT.vipr)");
    Ok(ExitCode::from(2))
}

fn report_sensitivity(model: &feasible::Model, sens: &feasible::Sensitivity) {
    let vnames = unique_var_names(model);
    let cnames = unique_constr_names(model);
    let fmt_bound = |v: f64| {
        if v == f64::NEG_INFINITY {
            "-inf".into()
        } else if v == f64::INFINITY {
            "+inf".into()
        } else {
            sig_num(v, 9)
        }
    };
    for (j, &(lo, hi)) in sens.obj_range.iter().enumerate() {
        println!("sens_obj {}: [{}, {}]", vnames[j], fmt_bound(lo), fmt_bound(hi));
    }
    for (i, &(lo, hi)) in sens.constr_range.iter().enumerate() {
        println!("sens_rhs {}: [{}, {}]", cnames[i], fmt_bound(lo), fmt_bound(hi));
    }
}

/// Print the largest bound, integrality, constraint, and dual violations on the unscaled model.
fn report_violations(model: &feasible::Model, sol: &feasible::Solution, relax: bool) {
    let c = model.violations(sol, relax);
    println!("check_bound_viol: {:.3e} (rel {:.3e})", c.bound, c.bound_rel);
    println!("check_row_viol: {:.3e} (rel {:.3e})", c.constr, c.constr_rel);
    if let Some(iv) = c.integrality {
        println!("check_int_viol: {iv:.3e}");
    }
    if let Some(dv) = c.dual {
        println!("check_dual_viol: {dv:.3e}");
        if let Some(b) = sol.certified_bound() {
            let gap = (sol.objective() - b).abs() / (1.0 + sol.objective().abs());
            println!("certified_bound: {b:.15e} (relative gap to objective {gap:.2e})");
        }
    }
}
