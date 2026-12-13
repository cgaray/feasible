//! Model Context Protocol (MCP) stdio server for `feasible`.
//!
//! Speaks JSON-RPC 2.0 over newline-delimited stdin/stdout, exposing
//! LP/QP/MIP/MIQP solving, model inspection, IIS explanation, and LP/MPS
//! format conversion as MCP tools.

use std::io::{self, BufRead, Read, Write};
use std::time::{Duration, Instant};

use feasible::io::{MpsFormat, lp, mps};
use feasible::{IisMember, Method, Model, Options};
use serde_json::{Map, Value, json};

use crate::report::{json_num, outcome_status, unique_constr_names, unique_var_names};

/// Maximum JSON-RPC request line length accepted over stdio (64 MiB).
const MAX_LINE_BYTES: u64 = 64 * 1024 * 1024;

type JsonObj = Map<String, Value>;

/// What [`read_line_capped`] found.
#[derive(Debug, PartialEq)]
enum Line {
    /// The input has ended.
    Eof,
    /// A line of at most the limit, in the buffer.
    Message,
    /// A line longer than the limit, read past and dropped.
    TooLong,
}

/// Read the next line into `buf`, or read past it if it is longer than `max` bytes.
fn read_line_capped(reader: &mut impl BufRead, buf: &mut Vec<u8>, max: u64) -> io::Result<Line> {
    buf.clear();
    let n = reader.by_ref().take(max + 1).read_until(b'\n', buf)?;
    if n == 0 {
        return Ok(Line::Eof);
    }
    if n as u64 > max && !buf.ends_with(b"\n") {
        // the rest of this line and no more: what follows its newline is the next message
        reader.skip_until(b'\n')?;
        return Ok(Line::TooLong);
    }
    Ok(Line::Message)
}

/// Run the MCP server on stdin/stdout until EOF.
pub fn serve_stdio() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut out = stdout.lock();
    let mut buf: Vec<u8> = Vec::new();
    loop {
        match read_line_capped(&mut reader, &mut buf, MAX_LINE_BYTES)? {
            Line::Eof => break,
            Line::Message => {}
            Line::TooLong => {
                let resp = rpc_error(&Value::Null, -32600, "Invalid Request: message exceeds 64 MiB limit");
                out.write_all(resp.as_bytes())?;
                out.write_all(b"\n")?;
                out.flush()?;
                continue;
            }
        }
        let Ok(text) = std::str::from_utf8(&buf) else {
            let resp = rpc_error(&Value::Null, -32700, "Parse error: invalid UTF-8");
            out.write_all(resp.as_bytes())?;
            out.write_all(b"\n")?;
            out.flush()?;
            continue;
        };
        let trimmed = text.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(resp) = handle_message(trimmed) {
            out.write_all(resp.as_bytes())?;
            out.write_all(b"\n")?;
            out.flush()?;
        }
    }
    Ok(())
}

/// Parse a JSON document and round-trip it through the serializer (used by the
/// out-of-crate `parse_mcp` fuzz target without touching files or running solves).
#[allow(dead_code)]
pub fn fuzz_json(input: &str) {
    if let Ok(v) = serde_json::from_str::<Value>(input) {
        let serialized = v.to_string();
        let _ = serde_json::from_str::<Value>(&serialized);
    }
}

/// Process one JSON-RPC 2.0 request/notification line and return the response
/// JSON string (or `None` for notifications).
pub fn handle_message(line: &str) -> Option<String> {
    let msg: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => return Some(rpc_error(&Value::Null, -32700, &format!("Parse error: {e}"))),
    };
    let Some(obj) = msg.as_object() else {
        return Some(rpc_error(&Value::Null, -32600, "Invalid Request: expected JSON object"));
    };
    let id = match obj.get("id") {
        None => None,
        Some(v @ (Value::Null | Value::Number(_) | Value::String(_))) => Some(v.clone()),
        Some(_) => return Some(rpc_error(&Value::Null, -32600, "Invalid Request: invalid id")),
    };
    if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Some(rpc_error(id.as_ref().unwrap_or(&Value::Null), -32600, "Invalid Request: expected jsonrpc '2.0'"));
    }
    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return Some(rpc_error(id.as_ref().unwrap_or(&Value::Null), -32600, "Invalid Request: missing method"));
    };
    let params = obj.get("params");

    // Notifications carry no `id` and expect no reply.
    let id = id?;

    match method {
        "initialize" => {
            const SUPPORTED: &[&str] = &["2024-11-05", "2025-03-26", "2025-06-18"];
            let client_ver = params.and_then(Value::as_object).and_then(|p| p.get("protocolVersion")).and_then(Value::as_str);
            // the client's version if it is one of ours, and our latest if it is not
            let proto_ver = match client_ver {
                Some(v) if SUPPORTED.contains(&v) => v,
                _ => SUPPORTED[SUPPORTED.len() - 1],
            };
            let result = json!({
                "protocolVersion": proto_ver,
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "feasible", "version": env!("CARGO_PKG_VERSION") },
            });
            Some(rpc_result(&id, result))
        }
        "ping" => Some(rpc_result(&id, json!({}))),
        "tools/list" => Some(rpc_result(&id, json!({ "tools": tool_schemas() }))),
        "tools/call" => {
            let Some(p) = params.and_then(Value::as_object) else {
                return Some(rpc_error(&id, -32602, "Invalid params: expected object"));
            };
            let Some(name) = p.get("name").and_then(Value::as_str) else {
                return Some(rpc_error(&id, -32602, "Invalid params: missing tool name"));
            };
            let args = p.get("arguments").and_then(Value::as_object);
            let res = match dispatch_tool(name, args) {
                Ok(payload) => tool_ok(payload),
                Err(msg) => tool_err(&msg),
            };
            Some(rpc_result(&id, res))
        }
        _ => Some(rpc_error(&id, -32601, &format!("Method not found: {method}"))),
    }
}

fn rpc_result(id: &Value, result: Value) -> String {
    json!({ "jsonrpc": "2.0", "id": id, "result": result }).to_string()
}

fn rpc_error(id: &Value, code: i64, message: &str) -> String {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } }).to_string()
}

fn tool_ok(payload: Value) -> Value {
    json!({
        "content": [{ "type": "text", "text": payload.to_string() }],
        "isError": false,
    })
}

fn tool_err(message: &str) -> Value {
    json!({
        "content": [{ "type": "text", "text": message }],
        "isError": true,
    })
}

// ---------------------------------------------------------------------------
// Typed JSON parameter helpers
// ---------------------------------------------------------------------------

fn opt_str<'a>(obj: &'a JsonObj, key: &str) -> Result<Option<&'a str>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.as_str())),
        Some(_) => Err(format!("parameter '{key}' must be a string")),
    }
}

fn opt_f64(obj: &JsonObj, key: &str) -> Result<Option<f64>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n.as_f64().map(Some).ok_or_else(|| format!("invalid number for '{key}'")),
        Some(_) => Err(format!("parameter '{key}' must be a number")),
    }
}

fn opt_bool(obj: &JsonObj, key: &str) -> Result<Option<bool>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("parameter '{key}' must be a boolean")),
    }
}

// ---------------------------------------------------------------------------
// Tool schemas & dispatch
// ---------------------------------------------------------------------------

fn prop(ty: &str, desc: &str) -> Value {
    json!({ "type": ty, "description": desc })
}

fn solve_option_props() -> Vec<(&'static str, Value)> {
    vec![
        ("time_limit", prop("number", "Time limit in seconds (default 30).")),
        ("mip_gap", prop("number", "Relative MIP optimality gap tolerance (default 1e-6).")),
        ("node_limit", prop("integer", "Maximum MIP branch-and-bound nodes.")),
        ("pool_limit", prop("integer", "Maximum distinct feasible MIP solutions to collect (default 1).")),
        ("relax", prop("boolean", "If true, ignore integrality and solve the LP relaxation.")),
        ("exact", prop("boolean", "If true, solve LP or MIP in exact rational arithmetic (`exact` feature).")),
        ("method", prop("string", "LP method: auto, simplex, primal, barrier, or pdlp.")),
        ("threads", prop("integer", "Number of threads (0 = all cores).")),
        ("presolve", prop("boolean", "Enable presolve (default true).")),
    ]
}

fn props_obj(items: Vec<(&'static str, Value)>) -> Value {
    let mut m = Map::new();
    for (k, v) in items {
        m.insert(k.to_string(), v);
    }
    Value::Object(m)
}

fn tool_schemas() -> Value {
    let mut solve_text_props = vec![
        ("model", prop("string", "LP/QP/MIP/MIQP model text in CPLEX LP (default) or MPS format.")),
        ("format", prop("string", "Input format: 'lp' (default), 'mps', or 'fixed_mps'.")),
    ];
    solve_text_props.extend(solve_option_props());

    let mut solve_file_props = vec![
        ("path", prop("string", "Path to an .lp, .mps, .lp.gz, or .mps.gz model file.")),
        ("fixed_mps", prop("boolean", "If true, parse MPS file in fixed-column format.")),
    ];
    solve_file_props.extend(solve_option_props());

    let model_ref_props = vec![
        ("path", prop("string", "Path to a model file (provide either path or model).")),
        ("model", prop("string", "Inline model text (provide either path or model).")),
        ("format", prop("string", "Format for inline model: 'lp' (default), 'mps', or 'fixed_mps'.")),
        ("fixed_mps", prop("boolean", "If true, parse MPS file in fixed-column format.")),
    ];

    let mut iis_props = model_ref_props.clone();
    iis_props.push(("time_limit", prop("number", "Time limit in seconds (default 30).")));

    let convert_props = vec![
        ("model", prop("string", "Inline model text to convert (provide either model or input_path).")),
        ("input_path", prop("string", "Input model file path (provide either model or input_path).")),
        ("input_format", prop("string", "Format for inline model: 'lp' (default), 'mps', or 'fixed_mps'.")),
        ("fixed_mps", prop("boolean", "If true, parse input MPS file in fixed-column format.")),
        ("output_format", prop("string", "Target format: 'lp', 'mps', or 'fixed_mps'.")),
        ("output_path", prop("string", "Optional file path to write converted output; if omitted, returns text.")),
    ];

    let mut sens_props = model_ref_props.clone();
    sens_props.push(("time_limit", prop("number", "Time limit in seconds (default 30).")));

    let verify_props = vec![
        ("path", prop("string", "Path to a VIPR 1.0 certificate file (provide either path or vipr).")),
        ("vipr", prop("string", "Inline VIPR 1.0 certificate text (provide either path or vipr).")),
    ];

    json!([
        {
            "name": "solve_lp_text",
            "description": "Solve a linear, quadratic, conic, or mixed-integer program given inline in CPLEX LP or MPS format.",
            "inputSchema": {
                "type": "object",
                "properties": props_obj(solve_text_props),
                "required": ["model"],
            },
        },
        {
            "name": "solve_file",
            "description": "Solve an LP/QP/QCP/SOCP/MIP/MIQP model file (.lp, .mps, .lp.gz, .mps.gz) on disk.",
            "inputSchema": {
                "type": "object",
                "properties": props_obj(solve_file_props),
                "required": ["path"],
            },
        },
        {
            "name": "model_info",
            "description": "Inspect a model's size, sense, integrality, quadratic/SOCP constraints, indicators, SOS, and row structure.",
            "inputSchema": { "type": "object", "properties": props_obj(model_ref_props) },
        },
        {
            "name": "explain_infeasible",
            "description": "Compute an Irreducible Infeasible Subset (IIS) explaining why a model is infeasible.",
            "inputSchema": { "type": "object", "properties": props_obj(iis_props) },
        },
        {
            "name": "sensitivity_analysis",
            "description": "Solve an LP and compute objective coefficient and constraint RHS basis stability intervals.",
            "inputSchema": { "type": "object", "properties": props_obj(sens_props) },
        },
        {
            "name": "verify_certificate",
            "description": "Verify a VIPR 1.0 proof certificate in exact rational arithmetic.",
            "inputSchema": { "type": "object", "properties": props_obj(verify_props) },
        },
        {
            "name": "convert_model",
            "description": "Convert a model between CPLEX LP and MPS formats.",
            "inputSchema": {
                "type": "object",
                "properties": props_obj(convert_props),
                "required": ["output_format"],
            },
        },
    ])
}

fn dispatch_tool(name: &str, args: Option<&JsonObj>) -> Result<Value, String> {
    let empty = Map::new();
    let args = args.unwrap_or(&empty);
    match name {
        "solve_lp_text" => {
            let text = opt_str(args, "model")?.ok_or("missing required string parameter 'model'")?;
            let fmt = opt_str(args, "format")?.unwrap_or("lp");
            solve_model(text, inline_format(fmt)?, args)
        }
        "solve_file" => {
            let path = opt_str(args, "path")?.ok_or("missing required string parameter 'path'")?;
            let fixed = opt_bool(args, "fixed_mps")?.unwrap_or(false);
            let (text, fmt) = crate::file_input(path, fixed)?;
            solve_model(&text, fmt, args)
        }
        "model_info" => {
            let model = load_model_arg(args)?;
            Ok(inspect_model(&model))
        }
        "explain_infeasible" => {
            let model = load_model_arg(args)?;
            let mut opts = Options::default();
            let tl = opt_f64(args, "time_limit")?.unwrap_or(30.0);
            let dur = Duration::try_from_secs_f64(tl).map_err(|_| format!("invalid time_limit: {tl}"))?;
            opts = opts.time_limit(dur);
            explain_iis(&model, &opts)
        }
        "sensitivity_analysis" => sensitivity_tool(args),
        "verify_certificate" => verify_tool(args),
        "convert_model" => convert_tool(args),
        _ => Err(format!("unknown tool: {name}")),
    }
}

fn inline_format(fmt: &str) -> Result<Option<MpsFormat>, String> {
    match fmt {
        "lp" | "LP" => Ok(None),
        "mps" | "MPS" => Ok(Some(MpsFormat::Free)),
        "fixed_mps" => Ok(Some(MpsFormat::Fixed)),
        _ => Err(format!("unknown format '{fmt}': expected 'lp', 'mps', or 'fixed_mps'")),
    }
}

fn parse_inline(text: &str, fmt: &str) -> Result<Model, String> {
    crate::parse_standard(text, inline_format(fmt)?)
}

fn read_model_file(file: &str, fixed: bool) -> Result<Model, String> {
    let (text, fmt) = crate::file_input(file, fixed)?;
    crate::parse_standard(&text, fmt).map_err(|e| format!("{file}: {e}"))
}

fn load_model_arg(args: &JsonObj) -> Result<Model, String> {
    if let Some(path) = opt_str(args, "path")? {
        let fixed = opt_bool(args, "fixed_mps")?.unwrap_or(false);
        read_model_file(path, fixed)
    } else if let Some(text) = opt_str(args, "model")? {
        let fmt = opt_str(args, "format")?.unwrap_or("lp");
        parse_inline(text, fmt)
    } else {
        Err("provide either 'path' or 'model'".into())
    }
}

fn solve_model(text: &str, fmt: Option<MpsFormat>, args: &JsonObj) -> Result<Value, String> {
    let mut opts = Options::default();
    let tl = opt_f64(args, "time_limit")?.unwrap_or(30.0);
    let dur = Duration::try_from_secs_f64(tl).map_err(|_| format!("invalid time_limit: {tl}"))?;
    opts = opts.time_limit(dur);
    if let Some(gap) = opt_f64(args, "mip_gap")? {
        if !(gap >= 0.0 && gap.is_finite()) {
            return Err(format!("invalid mip_gap: {gap}"));
        }
        opts = opts.mip_gap(gap);
    }
    if let Some(nodes) = opt_f64(args, "node_limit")? {
        if !(nodes >= 0.0 && nodes.is_finite() && nodes.fract() == 0.0 && nodes <= 9_007_199_254_740_992.0) {
            return Err(format!("invalid node_limit: {nodes}"));
        }
        opts = opts.node_limit(nodes as u64);
    }
    if let Some(pool) = opt_f64(args, "pool_limit")? {
        if !(pool >= 1.0 && pool.is_finite() && pool.fract() == 0.0 && pool <= 10_000.0) {
            return Err(format!("invalid pool_limit: {pool}"));
        }
        opts = opts.pool_limit(pool as usize);
    }
    if let Some(relax) = opt_bool(args, "relax")? {
        opts = opts.relax_integrality(relax);
    }
    if let Some(presolve) = opt_bool(args, "presolve")? {
        opts = opts.presolve(presolve);
    }
    if let Some(threads) = opt_f64(args, "threads")? {
        if !(threads >= 0.0 && threads.is_finite() && threads.fract() == 0.0 && threads <= 1024.0) {
            return Err(format!("invalid threads: {threads}"));
        }
        opts = opts.threads(threads as usize);
    }
    if let Some(method) = opt_str(args, "method")? {
        opts = match method {
            "auto" => opts,
            "simplex" => opts.method(Method::Auto).concurrent(false),
            "primal" => opts.method(Method::Primal).concurrent(false),
            "barrier" => opts.method(Method::Barrier).concurrent(false),
            "pdlp" => opts.method(Method::Pdlp).concurrent(false),
            _ => return Err(format!("unknown method '{method}': expected auto, simplex, primal, barrier, or pdlp")),
        };
    }

    let exact = opt_bool(args, "exact")?.unwrap_or(false);
    let input = crate::Input::parse(text, fmt, exact, opts.relax_integrality)?;
    let model = input.model();
    if exact {
        return solve_model_exact(&input, &opts);
    }

    let t0 = Instant::now();
    let outcome = model.solve(&opts).map_err(|e| e.to_string())?;
    let elapsed = t0.elapsed().as_secs_f64();

    let status = outcome_status(&outcome);

    let mut out = Map::new();
    out.insert("status".into(), json!(status));
    out.insert("time_sec".into(), json!(elapsed));

    if let Some(sol) = outcome.solution() {
        out.insert("objective".into(), json_num(sol.objective()));
        let st = sol.stats();
        if st.best_bound.is_finite() {
            out.insert("bound".into(), json_num(st.best_bound));
        }
        out.insert("iterations".into(), json!(st.iterations));
        out.insert("nodes".into(), json!(st.nodes));

        let include_zeros = model.num_vars() <= 50;
        let vnames = unique_var_names(model);
        let mut vals = Map::new();
        for v in model.vars() {
            let val = sol.value(v);
            if include_zeros || val.abs() > 1e-12 {
                vals.insert(vnames[v.index()].clone(), json_num(val));
            }
        }
        out.insert("values".into(), Value::Object(vals));

        if sol.duals().is_some() {
            let cnames = unique_constr_names(model);
            let mut duals = Map::new();
            for c in model.constrs() {
                if let Some(d) = sol.dual(c)
                    && (model.num_constrs() <= 50 || d.abs() > 1e-12)
                {
                    duals.insert(cnames[c.index()].clone(), json_num(d));
                }
            }
            if !duals.is_empty() {
                out.insert("duals".into(), Value::Object(duals));
            }
        }
        if opts.pool_limit > 1 {
            let pool_json: Vec<Value> = sol
                .pool()
                .iter()
                .map(|(obj, xv)| {
                    let mut m = Map::new();
                    for (j, &val) in xv.iter().enumerate() {
                        if include_zeros || val.abs() > 1e-12 {
                            m.insert(vnames[j].clone(), json_num(val));
                        }
                    }
                    json!({ "objective": json_num(*obj), "values": m })
                })
                .collect();
            out.insert("pool".into(), Value::Array(pool_json));
        }
    }

    Ok(Value::Object(out))
}

#[cfg(feature = "exact")]
fn solve_model_exact(input: &crate::Input, opts: &Options) -> Result<Value, String> {
    use feasible::{ExactOutcome, Limit};
    let t0 = Instant::now();
    let model = input.model();
    let outcome = input.decimal().solve_exact(opts).map_err(|e| e.to_string())?;
    let elapsed = t0.elapsed().as_secs_f64();
    match outcome {
        ExactOutcome::Optimal(sol) => {
            let vnames = unique_var_names(model);
            let mut vals = Map::new();
            let zero = feasible::BigRational::from_integer(0.into());
            for v in model.vars() {
                let xv = sol.value(v);
                if model.num_vars() <= 50 || xv != zero {
                    vals.insert(vnames[v.index()].clone(), json!(xv.to_string()));
                }
            }
            Ok(json!({
                "status": "optimal",
                "objective": json_num(sol.objective_f64()),
                "objective_exact": sol.objective().to_string(),
                "values_exact": vals,
                "exact_rounds": sol.stats().refinement_rounds,
                "time_sec": elapsed,
            }))
        }
        ExactOutcome::Infeasible(_) => Ok(json!({ "status": "infeasible", "time_sec": elapsed })),
        ExactOutcome::Unbounded(_) => Ok(json!({ "status": "unbounded", "time_sec": elapsed })),
        ExactOutcome::Stopped(lim) => {
            let st = match lim {
                Limit::Time => "time_limit",
                Limit::Iterations => "iteration_limit",
                Limit::Interrupted => "interrupted",
                _ => "stopped",
            };
            Ok(json!({ "status": st, "time_sec": elapsed }))
        }
    }
}

#[cfg(not(feature = "exact"))]
fn solve_model_exact(_: &crate::Input, _: &Options) -> Result<Value, String> {
    Err("exact solving requires building `feasible` with `--features exact`".into())
}

fn inspect_model(model: &Model) -> Value {
    let mut n_int = 0usize;
    let mut n_bin = 0usize;
    for v in model.vars() {
        if model.is_integer(v) {
            n_int += 1;
            let (l, u) = model.bounds(v);
            if l >= 0.0 && u <= 1.0 {
                n_bin += 1;
            }
        }
    }
    let (mut eq, mut le, mut ge, mut rng, mut free) = (0usize, 0, 0, 0, 0);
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
    json!({
        "name": model.name().unwrap_or("model"),
        "sense": format!("{:?}", model.sense()).to_lowercase(),
        "num_vars": model.num_vars(),
        "num_integer": n_int,
        "num_binary": n_bin,
        "num_constrs": model.num_constrs(),
        "num_nonzeros": model.num_nonzeros(),
        "has_quadratic": model.has_quadratic(),
        "num_quad_nonzeros": model.hessian_entries().count(),
        "num_quad_constrs": model.num_quad_constrs(),
        "num_indicators": model.num_indicators(),
        "num_sos": model.num_sos(),
        "row_types": { "eq": eq, "le": le, "ge": ge, "ranged": rng, "free": free },
    })
}

fn explain_iis(model: &Model, opts: &Options) -> Result<Value, String> {
    let t0 = Instant::now();
    let iis = model.compute_iis(opts).map_err(|e| e.to_string())?;
    let elapsed = t0.elapsed().as_secs_f64();
    let Some(iis) = iis else {
        return Ok(json!({ "infeasible": false, "time_sec": elapsed, "members": [] }));
    };
    let mut members = Vec::with_capacity(iis.members.len());
    for m in &iis.members {
        match *m {
            IisMember::Constr(c) => {
                let name = model.constr_name(c).map(str::to_string).unwrap_or_else(|| format!("r{}", c.index()));
                let (l, u) = model.constr_bounds(c);
                members.push(json!({
                    "kind": "constraint",
                    "name": name,
                    "lb": if l.is_finite() { json!(l) } else { Value::Null },
                    "ub": if u.is_finite() { json!(u) } else { Value::Null },
                }));
            }
            IisMember::Lower(v) => {
                let name = model.var_name(v).map(str::to_string).unwrap_or_else(|| format!("x{}", v.index()));
                members.push(json!({ "kind": "lower_bound", "name": name, "bound": model.bounds(v).0 }));
            }
            IisMember::Upper(v) => {
                let name = model.var_name(v).map(str::to_string).unwrap_or_else(|| format!("x{}", v.index()));
                members.push(json!({ "kind": "upper_bound", "name": name, "bound": model.bounds(v).1 }));
            }
        }
    }
    Ok(json!({
        "infeasible": true,
        "minimal": iis.minimal,
        "time_sec": elapsed,
        "members": members,
    }))
}

fn sensitivity_tool(args: &JsonObj) -> Result<Value, String> {
    let model = load_model_arg(args)?;
    let tl = opt_f64(args, "time_limit")?.unwrap_or(30.0);
    let dur = Duration::try_from_secs_f64(tl).map_err(|_| format!("invalid time_limit: {tl}"))?;
    let opts = Options::default().time_limit(dur).relax_integrality(true);
    let t0 = Instant::now();
    let outcome = model.solve(&opts).map_err(|e| e.to_string())?;
    let elapsed = t0.elapsed().as_secs_f64();
    let status = outcome_status(&outcome);
    let Some(sol) = outcome.solution() else {
        return Ok(json!({ "status": status, "time_sec": elapsed }));
    };
    let sens = model.sensitivity(sol).map_err(|e| e.to_string())?;
    let vnames = unique_var_names(&model);
    let cnames = unique_constr_names(&model);
    let mut obj_range = Map::new();
    for (j, &(lo, hi)) in sens.obj_range.iter().enumerate() {
        obj_range.insert(vnames[j].clone(), json!([json_num(lo), json_num(hi)]));
    }
    let mut constr_range = Map::new();
    for (i, &(lo, hi)) in sens.constr_range.iter().enumerate() {
        constr_range.insert(cnames[i].clone(), json!([json_num(lo), json_num(hi)]));
    }
    Ok(json!({
        "status": status,
        "objective": json_num(sol.objective()),
        "time_sec": elapsed,
        "obj_range": obj_range,
        "constr_range": constr_range,
    }))
}

#[cfg(feature = "exact")]
fn verify_tool(args: &JsonObj) -> Result<Value, String> {
    let res = if let Some(path) = opt_str(args, "path")? {
        let f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
        feasible::verify_vipr(std::io::BufReader::new(f))
    } else if let Some(text) = opt_str(args, "vipr")? {
        feasible::verify_vipr(std::io::Cursor::new(text.as_bytes()))
    } else {
        return Err("provide either 'path' or 'vipr'".into());
    };
    match res {
        Ok(sum) => {
            let claim = match sum.claim {
                feasible::ViprClaim::Infeasible => json!({ "kind": "infeasible" }),
                feasible::ViprClaim::Range { lower, upper } => json!({
                    "kind": "range",
                    "lower": lower.map(|v| v.to_string()),
                    "upper": upper.map(|v| v.to_string()),
                }),
            };
            Ok(json!({
                "valid": true,
                "derivations": sum.derivations,
                "best_objective": sum.best_objective.map(|v| v.to_string()),
                "claim": claim,
            }))
        }
        Err(e) => Ok(json!({ "valid": false, "error": e.to_string() })),
    }
}

#[cfg(not(feature = "exact"))]
fn verify_tool(_: &JsonObj) -> Result<Value, String> {
    Err("certificate verification requires building `feasible` with `--features exact`".into())
}

fn convert_tool(args: &JsonObj) -> Result<Value, String> {
    let model = if let Some(path) = opt_str(args, "input_path")? {
        let fixed = opt_bool(args, "fixed_mps")?.unwrap_or(false);
        read_model_file(path, fixed)?
    } else if let Some(text) = opt_str(args, "model")? {
        let fmt = opt_str(args, "input_format")?.unwrap_or("lp");
        parse_inline(text, fmt)?
    } else {
        return Err("provide either 'model' or 'input_path'".into());
    };
    let out_fmt = opt_str(args, "output_format")?.ok_or("missing required parameter 'output_format'")?;
    let text = match out_fmt {
        "lp" | "LP" => lp::to_string(&model),
        "mps" | "MPS" => mps::to_string(&model, MpsFormat::Free),
        "fixed_mps" => mps::to_string(&model, MpsFormat::Fixed),
        _ => return Err(format!("unknown output_format '{out_fmt}': expected 'lp', 'mps', or 'fixed_mps'")),
    };
    if let Some(out_path) = opt_str(args, "output_path")? {
        std::fs::write(out_path, &text).map_err(|e| format!("{out_path}: {e}"))?;
        Ok(json!({ "written": out_path, "bytes": text.len() }))
    } else {
        Ok(json!({ "format": out_fmt, "model": text }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_roundtrip_and_escapes() {
        let src = r#"{"a":1,"b":-2.5e3,"c":"hi\n\"world\"\u0041","d":[true,false,null]}"#;
        let v: Value = serde_json::from_str(src).unwrap();
        let reparsed: Value = serde_json::from_str(&v.to_string()).unwrap();
        assert_eq!(v, reparsed);
    }

    #[test]
    fn an_oversized_line_takes_nothing_of_the_next_one() {
        // the three lines arrive in one chunk, as they do from a pipe
        let mut input = io::Cursor::new(b"0123456789abcdef\nnext\nlast".to_vec());
        let mut buf = Vec::new();
        assert_eq!(read_line_capped(&mut input, &mut buf, 8).unwrap(), Line::TooLong);
        assert_eq!(read_line_capped(&mut input, &mut buf, 8).unwrap(), Line::Message);
        assert_eq!(buf, b"next\n");
        assert_eq!(read_line_capped(&mut input, &mut buf, 8).unwrap(), Line::Message);
        assert_eq!(buf, b"last");
        assert_eq!(read_line_capped(&mut input, &mut buf, 8).unwrap(), Line::Eof);

        // at the limit exactly, and one byte over with the newline next
        let mut input = io::Cursor::new(b"12345678\n123456789\nok\n".to_vec());
        assert_eq!(read_line_capped(&mut input, &mut buf, 8).unwrap(), Line::Message);
        assert_eq!(buf, b"12345678\n");
        assert_eq!(read_line_capped(&mut input, &mut buf, 8).unwrap(), Line::TooLong);
        assert_eq!(read_line_capped(&mut input, &mut buf, 8).unwrap(), Line::Message);
        assert_eq!(buf, b"ok\n");
    }

    #[test]
    fn initialize_answers_an_unknown_version_with_the_latest() {
        let version = |asked: &str| {
            let req = json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": asked } });
            let resp: Value = serde_json::from_str(&handle_message(&req.to_string()).unwrap()).unwrap();
            resp["result"]["protocolVersion"].as_str().unwrap().to_string()
        };
        assert_eq!(version("2025-03-26"), "2025-03-26");
        assert_eq!(version("2099-01-01"), "2025-06-18");
    }

    #[test]
    fn mcp_initialize_and_solve() {
        let init = handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#)
            .unwrap();
        assert!(init.contains("\"serverInfo\""));
        assert!(handle_message(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none());

        let lp = "Maximize\n obj: 10 x + 6 y + 4 z\nSubject To\n c1: x + y + z <= 100\n c2: 10 x + 4 y + 5 z <= 600\n c3: 2 x + 2 y + 6 z <= 300\nEnd\n";
        let req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": { "name": "solve_lp_text", "arguments": { "model": lp } },
        });
        let resp = handle_message(&req.to_string()).unwrap();
        assert!(resp.contains("optimal"), "unexpected response: {resp}");
        assert!(resp.contains("733.333333"), "unexpected objective: {resp}");
    }

    #[cfg(feature = "exact")]
    #[test]
    fn exact_input_survives_mcp() {
        let text = "Maximize\n obj: x\nSubject To\n c: 0.99999999999999999 >= x\nGenerals\n x\nEnd\n";
        let args = json!({"exact":true});
        let result = solve_model(text, None, args.as_object().unwrap()).unwrap();
        assert_eq!(result["objective_exact"], "0");
    }

    #[test]
    fn json_rejects_excessive_nesting() {
        let deep = "[".repeat(256) + &"]".repeat(256);
        assert!(serde_json::from_str::<Value>(&deep).is_err());
    }

    #[test]
    fn mcp_rejects_invalid_limits() {
        let lp = "Minimize\n x\nSubject To\n c1: x >= 1\n c2: x <= 0\nEnd\n";
        let req = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": { "name": "explain_infeasible", "arguments": { "model": lp, "time_limit": -1.0 } },
        });
        let resp = handle_message(&req.to_string()).unwrap();
        assert!(resp.contains("\"isError\":true"), "expected error: {resp}");
        assert!(resp.contains("invalid time_limit"), "expected time_limit error: {resp}");

        let req2 = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": { "name": "solve_lp_text", "arguments": { "model": lp, "node_limit": 1.5 } },
        });
        let resp2 = handle_message(&req2.to_string()).unwrap();
        assert!(resp2.contains("\"isError\":true"), "expected error: {resp2}");
        assert!(resp2.contains("invalid node_limit"), "expected node_limit error: {resp2}");

        // Sensitivity analysis & MIP solution pool over MCP
        let sens_lp = "Maximize\n obj: 3 x + 2 y\nSubject To\n c1: x + y <= 4\n c2: 2 x + y <= 6\nEnd\n";
        let req3 = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": { "name": "sensitivity_analysis", "arguments": { "model": sens_lp } },
        });
        let resp3 = handle_message(&req3.to_string()).unwrap();
        let outer3: Value = serde_json::from_str(&resp3).unwrap();
        let inner3: Value = serde_json::from_str(outer3["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(inner3["obj_range"]["x"], json!([2.0, 4.0]));
        assert_eq!(inner3["obj_range"]["y"], json!([1.5, 3.0]));
        assert_eq!(inner3["constr_range"]["c1"], json!([3.0, 6.0]));
        assert_eq!(inner3["constr_range"]["c2"], json!([4.0, 8.0]));

        let pool_lp = "Maximize\n obj: x + y\nSubject To\n c1: x + y <= 1\nBinary\n x y\nEnd\n";
        let req4 = json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": { "name": "solve_lp_text", "arguments": { "model": pool_lp, "pool_limit": 3 } },
        });
        let resp4 = handle_message(&req4.to_string()).unwrap();
        let outer4: Value = serde_json::from_str(&resp4).unwrap();
        let inner4: Value = serde_json::from_str(outer4["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(inner4["pool"].as_array().unwrap().len() >= 2, "expected >=2 pool solutions: {inner4}");
    }
}
