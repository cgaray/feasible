//! Model Context Protocol (MCP) stdio server for `feasible`.
//!
//! Speaks JSON-RPC 2.0 over newline-delimited stdin/stdout, exposing
//! LP/QP/MIP/MIQP solving, model inspection, IIS explanation, and LP/MPS
//! format conversion as MCP tools.

use std::io::{self, BufRead, Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use feasible::io::{MpsFormat, lp, mps};
use feasible::{IisMember, Limit, Method, Model, Options, Outcome};
use serde_json::{Map, Value, json};

/// Maximum JSON-RPC request line length accepted over stdio (64 MiB).
const MAX_LINE_BYTES: u64 = 64 * 1024 * 1024;

type JsonObj = Map<String, Value>;

/// Run the MCP server on stdin/stdout until EOF.
pub fn serve_stdio() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut out = stdout.lock();
    let mut buf: Vec<u8> = Vec::new();
    loop {
        buf.clear();
        let n = (&mut reader).take(MAX_LINE_BYTES + 1).read_until(b'\n', &mut buf)?;
        if n == 0 {
            break;
        }
        if n as u64 > MAX_LINE_BYTES && !buf.ends_with(b"\n") {
            let mut chunk = [0u8; 8192];
            loop {
                let r = reader.read(&mut chunk)?;
                if r == 0 || chunk[..r].contains(&b'\n') {
                    break;
                }
            }
            let resp = rpc_error(&Value::Null, -32600, "Invalid Request: message exceeds 64 MiB limit");
            out.write_all(resp.as_bytes())?;
            out.write_all(b"\n")?;
            out.flush()?;
            continue;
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
            let proto_ver = match client_ver {
                Some(v) if SUPPORTED.contains(&v) => v,
                _ => "2024-11-05",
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
        ("relax", prop("boolean", "If true, ignore integrality and solve the LP relaxation.")),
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

    json!([
        {
            "name": "solve_lp_text",
            "description": "Solve a linear, quadratic, or mixed-integer program given inline in CPLEX LP or MPS format.",
            "inputSchema": {
                "type": "object",
                "properties": props_obj(solve_text_props),
                "required": ["model"],
            },
        },
        {
            "name": "solve_file",
            "description": "Solve an LP/QP/MIP/MIQP model file (.lp, .mps, .lp.gz, .mps.gz) on disk.",
            "inputSchema": {
                "type": "object",
                "properties": props_obj(solve_file_props),
                "required": ["path"],
            },
        },
        {
            "name": "model_info",
            "description": "Inspect a model's size, sense, integrality, quadratic terms, and row structure.",
            "inputSchema": { "type": "object", "properties": props_obj(model_ref_props) },
        },
        {
            "name": "explain_infeasible",
            "description": "Compute an Irreducible Infeasible Subset (IIS) explaining why a model is infeasible.",
            "inputSchema": { "type": "object", "properties": props_obj(iis_props) },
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
            let model = parse_inline(text, fmt)?;
            solve_model(&model, args)
        }
        "solve_file" => {
            let path = opt_str(args, "path")?.ok_or("missing required string parameter 'path'")?;
            let fixed = opt_bool(args, "fixed_mps")?.unwrap_or(false);
            let model = read_model_file(path, fixed)?;
            solve_model(&model, args)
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
        "convert_model" => convert_tool(args),
        _ => Err(format!("unknown tool: {name}")),
    }
}

fn parse_inline(text: &str, fmt: &str) -> Result<Model, String> {
    match fmt {
        "lp" | "LP" => lp::parse(text).map_err(|e| format!("LP parse error: {e}")),
        "mps" | "MPS" => mps::parse(text, MpsFormat::Free).map_err(|e| format!("MPS parse error: {e}")),
        "fixed_mps" => mps::parse(text, MpsFormat::Fixed).map_err(|e| format!("MPS parse error: {e}")),
        _ => Err(format!("unknown format '{fmt}': expected 'lp', 'mps', or 'fixed_mps'")),
    }
}

fn read_model_file(file: &str, fixed: bool) -> Result<Model, String> {
    let path = Path::new(file);
    let text = feasible::io::read_to_string(path).map_err(|e| format!("{file}: {e}"))?;
    let parsed = if feasible::io::is_lp_path(path) {
        lp::parse(&text)
    } else {
        mps::parse(&text, if fixed { MpsFormat::Fixed } else { MpsFormat::Free })
    };
    parsed.map_err(|e| format!("{file}: {e}"))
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

fn solve_model(model: &Model, args: &JsonObj) -> Result<Value, String> {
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

    let t0 = Instant::now();
    let outcome = model.solve(&opts).map_err(|e| e.to_string())?;
    let elapsed = t0.elapsed().as_secs_f64();

    let status = match &outcome {
        Outcome::Optimal(_) => "optimal",
        Outcome::Infeasible => "infeasible",
        Outcome::Unbounded => "unbounded",
        Outcome::Stopped { limit: Limit::Time, .. } => "time_limit",
        Outcome::Stopped { limit: Limit::Nodes, .. } => "node_limit",
        Outcome::Stopped { limit: Limit::Iterations, .. } => "iteration_limit",
        Outcome::Stopped { limit: Limit::Interrupted, .. } => "interrupted",
        Outcome::Stopped { .. } => "stopped",
    };

    let mut out = Map::new();
    out.insert("status".into(), json!(status));
    out.insert("time_sec".into(), json!(elapsed));

    if let Some(sol) = outcome.solution() {
        out.insert("objective".into(), json!(sol.objective()));
        let st = sol.stats();
        if st.best_bound.is_finite() {
            out.insert("bound".into(), json!(st.best_bound));
        }
        out.insert("iterations".into(), json!(st.iterations));
        out.insert("nodes".into(), json!(st.nodes));

        let include_zeros = model.num_vars() <= 50;
        let mut used_vnames = std::collections::HashSet::with_capacity(model.num_vars());
        for v in model.vars() {
            if let Some(n) = model.var_name(v) {
                used_vnames.insert(n.to_string());
            }
        }
        let mut next_v = 0usize;
        let mut vals = Map::new();
        for v in model.vars() {
            let val = sol.value(v);
            if include_zeros || val.abs() > 1e-12 {
                let name = if let Some(n) = model.var_name(v) {
                    n.to_string()
                } else {
                    let mut cand = format!("x{}", v.index());
                    while !used_vnames.insert(cand.clone()) {
                        cand = format!("_x{next_v}");
                        next_v += 1;
                    }
                    cand
                };
                vals.insert(name, json!(val));
            }
        }
        out.insert("values".into(), Value::Object(vals));

        if sol.duals().is_some() {
            let mut used_cnames = std::collections::HashSet::with_capacity(model.num_constrs());
            for c in model.constrs() {
                if let Some(n) = model.constr_name(c) {
                    used_cnames.insert(n.to_string());
                }
            }
            let mut next_c = 0usize;
            let mut duals = Map::new();
            for c in model.constrs() {
                if let Some(d) = sol.dual(c)
                    && (model.num_constrs() <= 50 || d.abs() > 1e-12)
                {
                    let name = if let Some(n) = model.constr_name(c) {
                        n.to_string()
                    } else {
                        let mut cand = format!("c{}", c.index());
                        while !used_cnames.insert(cand.clone()) {
                            cand = format!("_c{next_c}");
                            next_c += 1;
                        }
                        cand
                    };
                    duals.insert(name, json!(d));
                }
            }
            if !duals.is_empty() {
                out.insert("duals".into(), Value::Object(duals));
            }
        }
    }

    Ok(Value::Object(out))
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
    }
}
