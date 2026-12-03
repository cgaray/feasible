//! Model Context Protocol (MCP) stdio server for `feasible`.
//!
//! Speaks JSON-RPC 2.0 over newline-delimited stdin/stdout with zero extra
//! dependencies, exposing LP/QP/MIP/MIQP solving, model inspection, IIS
//! explanation, and LP/MPS format conversion as MCP tools.

use std::io::{self, BufRead, Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use feasible::io::{MpsFormat, lp, mps};
use feasible::{IisMember, Limit, Method, Model, Options, Outcome};

/// Maximum JSON-RPC request line length accepted over stdio (64 MiB).
const MAX_LINE_BYTES: u64 = 64 * 1024 * 1024;

/// Run the MCP server on stdin/stdout until EOF.
pub fn serve_stdio() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut out = stdout.lock();
    let mut buf = String::new();
    loop {
        buf.clear();
        let n = (&mut reader).take(MAX_LINE_BYTES + 1).read_line(&mut buf)?;
        if n == 0 {
            break;
        }
        if n as u64 > MAX_LINE_BYTES && !buf.ends_with('\n') {
            // Drain the rest of the oversized line and return a JSON-RPC error.
            let mut discard = Vec::new();
            let _ = reader.read_until(b'\n', &mut discard);
            let resp = rpc_error(&Json::Null, -32600, "Invalid Request: message exceeds 64 MiB limit");
            out.write_all(resp.as_bytes())?;
            out.write_all(b"\n")?;
            out.flush()?;
            continue;
        }
        let trimmed = buf.trim();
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
    if let Ok(v) = Json::parse(input) {
        let serialized = v.to_string();
        let _ = Json::parse(&serialized);
    }
}

/// Process one JSON-RPC 2.0 request/notification line and return the response
/// JSON string (or `None` for notifications).
pub fn handle_message(line: &str) -> Option<String> {
    let msg = match Json::parse(line) {
        Ok(v) => v,
        Err(e) => return Some(rpc_error(&Json::Null, -32700, &format!("Parse error: {e}"))),
    };
    let Some(obj) = msg.as_obj() else {
        return Some(rpc_error(&Json::Null, -32600, "Invalid Request: expected JSON object"));
    };
    let id = obj.get("id").cloned();
    let Some(method) = obj.get("method").and_then(Json::as_str) else {
        return id.as_ref().map(|i| rpc_error(i, -32600, "Invalid Request: missing method"));
    };
    let params = obj.get("params");

    // Notifications carry no `id` and expect no reply.
    let id = id?;

    match method {
        "initialize" => {
            let client_ver = params
                .and_then(Json::as_obj)
                .and_then(|p| p.get("protocolVersion"))
                .and_then(Json::as_str)
                .unwrap_or("2024-11-05");
            let result = Json::obj([
                ("protocolVersion", Json::str(client_ver)),
                ("capabilities", Json::obj([("tools", Json::obj([]))])),
                ("serverInfo", Json::obj([("name", Json::str("feasible")), ("version", Json::str(env!("CARGO_PKG_VERSION")))])),
            ]);
            Some(rpc_result(&id, result))
        }
        "ping" => Some(rpc_result(&id, Json::obj([]))),
        "tools/list" => Some(rpc_result(&id, Json::obj([("tools", tool_schemas())]))),
        "tools/call" => {
            let Some(p) = params.and_then(Json::as_obj) else {
                return Some(rpc_error(&id, -32602, "Invalid params: expected object"));
            };
            let Some(name) = p.get("name").and_then(Json::as_str) else {
                return Some(rpc_error(&id, -32602, "Invalid params: missing tool name"));
            };
            let args = p.get("arguments").and_then(Json::as_obj);
            let res = match dispatch_tool(name, args) {
                Ok(payload) => tool_ok(payload),
                Err(msg) => tool_err(&msg),
            };
            Some(rpc_result(&id, res))
        }
        _ => Some(rpc_error(&id, -32601, &format!("Method not found: {method}"))),
    }
}

fn rpc_result(id: &Json, result: Json) -> String {
    Json::obj([("jsonrpc", Json::str("2.0")), ("id", id.clone()), ("result", result)]).to_string()
}

fn rpc_error(id: &Json, code: i64, message: &str) -> String {
    Json::obj([
        ("jsonrpc", Json::str("2.0")),
        ("id", id.clone()),
        ("error", Json::obj([("code", Json::Num(code as f64)), ("message", Json::str(message))])),
    ])
    .to_string()
}

fn tool_ok(payload: Json) -> Json {
    Json::obj([
        ("content", Json::Arr(vec![Json::obj([("type", Json::str("text")), ("text", Json::str(&payload.to_string()))])])),
        ("isError", Json::Bool(false)),
    ])
}

fn tool_err(message: &str) -> Json {
    Json::obj([
        ("content", Json::Arr(vec![Json::obj([("type", Json::str("text")), ("text", Json::str(message))])])),
        ("isError", Json::Bool(true)),
    ])
}

// ---------------------------------------------------------------------------
// Tool schemas & dispatch
// ---------------------------------------------------------------------------

fn prop(ty: &str, desc: &str) -> Json {
    Json::obj([("type", Json::str(ty)), ("description", Json::str(desc))])
}

fn solve_option_props() -> Vec<(&'static str, Json)> {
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

fn tool_schemas() -> Json {
    let mut solve_text_props = vec![
        ("model", prop("string", "LP or MIP model text in CPLEX LP format (default) or MPS format.")),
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

    Json::Arr(vec![
        Json::obj([
            ("name", Json::str("solve_lp_text")),
            ("description", Json::str("Solve a linear or mixed-integer program given inline in CPLEX LP or MPS format.")),
            (
                "inputSchema",
                Json::obj([
                    ("type", Json::str("object")),
                    ("properties", Json::obj(solve_text_props)),
                    ("required", Json::Arr(vec![Json::str("model")])),
                ]),
            ),
        ]),
        Json::obj([
            ("name", Json::str("solve_file")),
            ("description", Json::str("Solve an LP or MIP model file (.lp, .mps, .lp.gz, .mps.gz) on disk.")),
            (
                "inputSchema",
                Json::obj([
                    ("type", Json::str("object")),
                    ("properties", Json::obj(solve_file_props)),
                    ("required", Json::Arr(vec![Json::str("path")])),
                ]),
            ),
        ]),
        Json::obj([
            ("name", Json::str("model_info")),
            ("description", Json::str("Inspect an LP/MIP model's size, sense, integrality, and row structure.")),
            ("inputSchema", Json::obj([("type", Json::str("object")), ("properties", Json::obj(model_ref_props))])),
        ]),
        Json::obj([
            ("name", Json::str("explain_infeasible")),
            ("description", Json::str("Compute an Irreducible Infeasible Subset (IIS) explaining why a model is infeasible.")),
            ("inputSchema", Json::obj([("type", Json::str("object")), ("properties", Json::obj(iis_props))])),
        ]),
        Json::obj([
            ("name", Json::str("convert_model")),
            ("description", Json::str("Convert an LP/MIP model between CPLEX LP and MPS formats.")),
            (
                "inputSchema",
                Json::obj([
                    ("type", Json::str("object")),
                    ("properties", Json::obj(convert_props)),
                    ("required", Json::Arr(vec![Json::str("output_format")])),
                ]),
            ),
        ]),
    ])
}

fn dispatch_tool(name: &str, args: Option<JsonObj<'_>>) -> Result<Json, String> {
    let args = args.unwrap_or(JsonObj(&[]));
    match name {
        "solve_lp_text" => {
            let text = args.get_str("model").ok_or("missing required string parameter 'model'")?;
            let fmt = args.get_str("format").unwrap_or("lp");
            let model = parse_inline(text, fmt)?;
            solve_model(&model, args)
        }
        "solve_file" => {
            let path = args.get_str("path").ok_or("missing required string parameter 'path'")?;
            let fixed = args.opt_bool("fixed_mps")?.unwrap_or(false);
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
            let tl = args.opt_f64("time_limit")?.unwrap_or(30.0);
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

fn load_model_arg(args: JsonObj<'_>) -> Result<Model, String> {
    if let Some(path) = args.opt_str("path")? {
        let fixed = args.opt_bool("fixed_mps")?.unwrap_or(false);
        read_model_file(path, fixed)
    } else if let Some(text) = args.opt_str("model")? {
        let fmt = args.opt_str("format")?.unwrap_or("lp");
        parse_inline(text, fmt)
    } else {
        Err("provide either 'path' or 'model'".into())
    }
}

fn solve_model(model: &Model, args: JsonObj<'_>) -> Result<Json, String> {
    let mut opts = Options::default();
    let tl = args.opt_f64("time_limit")?.unwrap_or(30.0);
    let dur = Duration::try_from_secs_f64(tl).map_err(|_| format!("invalid time_limit: {tl}"))?;
    opts = opts.time_limit(dur);
    if let Some(gap) = args.opt_f64("mip_gap")? {
        if !(gap >= 0.0 && gap.is_finite()) {
            return Err(format!("invalid mip_gap: {gap}"));
        }
        opts = opts.mip_gap(gap);
    }
    if let Some(nodes) = args.opt_f64("node_limit")? {
        if !(nodes >= 0.0 && nodes.is_finite() && nodes.fract() == 0.0 && nodes <= 9_007_199_254_740_992.0) {
            return Err(format!("invalid node_limit: {nodes}"));
        }
        opts = opts.node_limit(nodes as u64);
    }
    if let Some(relax) = args.opt_bool("relax")? {
        opts = opts.relax_integrality(relax);
    }
    if let Some(presolve) = args.opt_bool("presolve")? {
        opts = opts.presolve(presolve);
    }
    if let Some(threads) = args.opt_f64("threads")? {
        if !(threads >= 0.0 && threads.is_finite() && threads.fract() == 0.0 && threads <= 1024.0) {
            return Err(format!("invalid threads: {threads}"));
        }
        opts = opts.threads(threads as usize);
    }
    if let Some(method) = args.opt_str("method")? {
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

    let mut fields = vec![("status", Json::str(status)), ("time_sec", Json::Num(elapsed))];

    if let Some(sol) = outcome.solution() {
        fields.push(("objective", Json::Num(sol.objective())));
        let st = sol.stats();
        if st.best_bound.is_finite() {
            fields.push(("bound", Json::Num(st.best_bound)));
        }
        fields.push(("iterations", Json::Num(st.iterations as f64)));
        fields.push(("nodes", Json::Num(st.nodes as f64)));

        // Return all variable values for small models, or non-zeros for large models.
        let include_zeros = model.num_vars() <= 50;
        let mut vals = Vec::new();
        for v in model.vars() {
            let val = sol.value(v);
            if include_zeros || val.abs() > 1e-12 {
                let name = model.var_name(v).map(str::to_string).unwrap_or_else(|| format!("x{}", v.index()));
                vals.push((name, Json::Num(val)));
            }
        }
        fields.push(("values", Json::Obj(vals)));

        if !model.has_integers() || opts.relax_integrality {
            let mut duals = Vec::new();
            for c in model.constrs() {
                if let Some(d) = sol.dual(c)
                    && (model.num_constrs() <= 50 || d.abs() > 1e-12)
                {
                    let name = model.constr_name(c).map(str::to_string).unwrap_or_else(|| format!("c{}", c.index()));
                    duals.push((name, Json::Num(d)));
                }
            }
            if !duals.is_empty() {
                fields.push(("duals", Json::Obj(duals)));
            }
        }
    }

    Ok(Json::obj(fields))
}

fn inspect_model(model: &Model) -> Json {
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
    Json::obj([
        ("name", Json::str(model.name().unwrap_or("model"))),
        ("sense", Json::str(&format!("{:?}", model.sense()).to_lowercase())),
        ("num_vars", Json::Num(model.num_vars() as f64)),
        ("num_integer", Json::Num(n_int as f64)),
        ("num_binary", Json::Num(n_bin as f64)),
        ("num_constrs", Json::Num(model.num_constrs() as f64)),
        ("num_nonzeros", Json::Num(model.num_nonzeros() as f64)),
        ("has_quadratic", Json::Bool(model.has_quadratic())),
        ("num_quad_nonzeros", Json::Num(model.hessian_entries().count() as f64)),
        (
            "row_types",
            Json::obj([
                ("eq", Json::Num(eq as f64)),
                ("le", Json::Num(le as f64)),
                ("ge", Json::Num(ge as f64)),
                ("ranged", Json::Num(rng as f64)),
                ("free", Json::Num(free as f64)),
            ]),
        ),
    ])
}

fn explain_iis(model: &Model, opts: &Options) -> Result<Json, String> {
    let t0 = Instant::now();
    let iis = model.compute_iis(opts).map_err(|e| e.to_string())?;
    let elapsed = t0.elapsed().as_secs_f64();
    let Some(iis) = iis else {
        return Ok(Json::obj([
            ("infeasible", Json::Bool(false)),
            ("time_sec", Json::Num(elapsed)),
            ("members", Json::Arr(Vec::new())),
        ]));
    };
    let mut members = Vec::with_capacity(iis.members.len());
    for m in &iis.members {
        match *m {
            IisMember::Constr(c) => {
                let name = model.constr_name(c).map(str::to_string).unwrap_or_else(|| format!("r{}", c.index()));
                let (l, u) = model.constr_bounds(c);
                members.push(Json::obj([
                    ("kind", Json::str("constraint")),
                    ("name", Json::str(&name)),
                    ("lb", if l.is_finite() { Json::Num(l) } else { Json::Null }),
                    ("ub", if u.is_finite() { Json::Num(u) } else { Json::Null }),
                ]));
            }
            IisMember::Lower(v) => {
                let name = model.var_name(v).map(str::to_string).unwrap_or_else(|| format!("x{}", v.index()));
                members.push(Json::obj([
                    ("kind", Json::str("lower_bound")),
                    ("name", Json::str(&name)),
                    ("bound", Json::Num(model.bounds(v).0)),
                ]));
            }
            IisMember::Upper(v) => {
                let name = model.var_name(v).map(str::to_string).unwrap_or_else(|| format!("x{}", v.index()));
                members.push(Json::obj([
                    ("kind", Json::str("upper_bound")),
                    ("name", Json::str(&name)),
                    ("bound", Json::Num(model.bounds(v).1)),
                ]));
            }
        }
    }
    Ok(Json::obj([
        ("infeasible", Json::Bool(true)),
        ("minimal", Json::Bool(iis.minimal)),
        ("time_sec", Json::Num(elapsed)),
        ("members", Json::Arr(members)),
    ]))
}

fn convert_tool(args: JsonObj<'_>) -> Result<Json, String> {
    let model = if let Some(path) = args.opt_str("input_path")? {
        let fixed = args.opt_bool("fixed_mps")?.unwrap_or(false);
        read_model_file(path, fixed)?
    } else if let Some(text) = args.opt_str("model")? {
        let fmt = args.opt_str("input_format")?.unwrap_or("lp");
        parse_inline(text, fmt)?
    } else {
        return Err("provide either 'model' or 'input_path'".into());
    };
    let out_fmt = args.opt_str("output_format")?.ok_or("missing required parameter 'output_format'")?;
    let text = match out_fmt {
        "lp" | "LP" => lp::to_string(&model),
        "mps" | "MPS" => mps::to_string(&model, MpsFormat::Free),
        "fixed_mps" => mps::to_string(&model, MpsFormat::Fixed),
        _ => return Err(format!("unknown output_format '{out_fmt}': expected 'lp', 'mps', or 'fixed_mps'")),
    };
    if let Some(out_path) = args.opt_str("output_path")? {
        std::fs::write(out_path, &text).map_err(|e| format!("{out_path}: {e}"))?;
        Ok(Json::obj([("written", Json::str(out_path)), ("bytes", Json::Num(text.len() as f64))]))
    } else {
        Ok(Json::obj([("format", Json::str(out_fmt)), ("model", Json::str(&text))]))
    }
}

// ---------------------------------------------------------------------------
// Minimal RFC-8259 JSON value, parser, and serializer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

#[derive(Clone, Copy)]
struct JsonObj<'a>(&'a [(String, Json)]);

impl<'a> JsonObj<'a> {
    fn get(&self, key: &str) -> Option<&'a Json> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    fn get_str(&self, key: &str) -> Option<&'a str> {
        self.get(key).and_then(Json::as_str)
    }
    fn opt_str(&self, key: &str) -> Result<Option<&'a str>, String> {
        match self.get(key) {
            None | Some(Json::Null) => Ok(None),
            Some(Json::Str(s)) => Ok(Some(s.as_str())),
            Some(_) => Err(format!("parameter '{key}' must be a string")),
        }
    }
    fn opt_f64(&self, key: &str) -> Result<Option<f64>, String> {
        match self.get(key) {
            None | Some(Json::Null) => Ok(None),
            Some(Json::Num(n)) => Ok(Some(*n)),
            Some(_) => Err(format!("parameter '{key}' must be a number")),
        }
    }
    fn opt_bool(&self, key: &str) -> Result<Option<bool>, String> {
        match self.get(key) {
            None | Some(Json::Null) => Ok(None),
            Some(Json::Bool(b)) => Ok(Some(*b)),
            Some(_) => Err(format!("parameter '{key}' must be a boolean")),
        }
    }
}

impl Json {
    fn str(s: &str) -> Json {
        Json::Str(s.to_string())
    }
    fn obj<I>(it: I) -> Json
    where
        I: IntoIterator<Item = (&'static str, Json)>,
    {
        Json::Obj(it.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_obj(&self) -> Option<JsonObj<'_>> {
        match self {
            Json::Obj(pairs) => Some(JsonObj(pairs)),
            _ => None,
        }
    }
    fn parse(s: &str) -> Result<Json, String> {
        let mut p = Parser { s: s.as_bytes(), i: 0, depth: 0 };
        let v = p.value()?;
        p.skip_ws();
        if p.i != p.s.len() {
            return Err(format!("trailing characters at byte {}", p.i));
        }
        Ok(v)
    }
    fn write_to(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(true) => out.push_str("true"),
            Json::Bool(false) => out.push_str("false"),
            Json::Num(n) => {
                if !n.is_finite() {
                    out.push_str("null");
                } else if n.fract() == 0.0 && n.abs() < 9e15 {
                    out.push_str(&format!("{}", *n as i64));
                } else {
                    out.push_str(&format!("{n}"));
                }
            }
            Json::Str(s) => write_escaped_str(s, out),
            Json::Arr(items) => {
                out.push('[');
                for (k, v) in items.iter().enumerate() {
                    if k > 0 {
                        out.push(',');
                    }
                    v.write_to(out);
                }
                out.push(']');
            }
            Json::Obj(pairs) => {
                out.push('{');
                for (k, (key, val)) in pairs.iter().enumerate() {
                    if k > 0 {
                        out.push(',');
                    }
                    write_escaped_str(key, out);
                    out.push(':');
                    val.write_to(out);
                }
                out.push('}');
            }
        }
    }
}

impl std::fmt::Display for Json {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = String::new();
        self.write_to(&mut s);
        f.write_str(&s)
    }
}

fn write_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

const MAX_JSON_DEPTH: usize = 128;

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    depth: usize,
}

impl Parser<'_> {
    fn skip_ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }
    fn value(&mut self) -> Result<Json, String> {
        self.skip_ws();
        match self.peek().ok_or("unexpected end of input")? {
            b'n' => self.lit(b"null", Json::Null),
            b't' => self.lit(b"true", Json::Bool(true)),
            b'f' => self.lit(b"false", Json::Bool(false)),
            b'"' => self.string().map(Json::Str),
            b'[' => self.array(),
            b'{' => self.object(),
            b'-' | b'0'..=b'9' => self.number(),
            c => Err(format!("unexpected byte '{}' at {}", c as char, self.i)),
        }
    }
    fn lit(&mut self, expected: &[u8], val: Json) -> Result<Json, String> {
        if self.s[self.i..].starts_with(expected) {
            self.i += expected.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at byte {}", self.i))
        }
    }
    fn string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at byte {}", self.i));
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.s.len() {
            let b = self.s[self.i];
            self.i += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self.s.get(self.i).ok_or("unterminated escape")?;
                    self.i += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if !self.s[self.i..].starts_with(b"\\u") {
                                    return Err("missing low surrogate".into());
                                }
                                self.i += 2;
                                let low = self.hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid low surrogate".into());
                                }
                                let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                out.push(char::from_u32(cp).ok_or("invalid unicode scalar")?);
                            } else {
                                out.push(char::from_u32(code as u32).ok_or("invalid unicode scalar")?);
                            }
                        }
                        c => return Err(format!("invalid escape '\\{}'", c as char)),
                    }
                }
                b if b < 0x20 => return Err("unescaped control character in string".into()),
                b if b < 0x80 => out.push(b as char),
                b => {
                    // Decode one multibyte UTF-8 scalar in O(1) time.
                    let width = if b < 0xE0 {
                        2
                    } else if b < 0xF0 {
                        3
                    } else {
                        4
                    };
                    let start = self.i - 1;
                    let end = start + width;
                    if end > self.s.len() {
                        return Err("invalid utf-8".into());
                    }
                    let ch =
                        std::str::from_utf8(&self.s[start..end]).ok().and_then(|s| s.chars().next()).ok_or("invalid utf-8")?;
                    out.push(ch);
                    self.i = end;
                }
            }
        }
        Err("unterminated string".into())
    }
    fn hex4(&mut self) -> Result<u16, String> {
        if self.i + 4 > self.s.len() {
            return Err("truncated \\u escape".into());
        }
        let s = std::str::from_utf8(&self.s[self.i..self.i + 4]).map_err(|_| "invalid hex")?;
        self.i += 4;
        u16::from_str_radix(s, 16).map_err(|_| format!("invalid hex '{s}'"))
    }
    fn number(&mut self) -> Result<Json, String> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        let s = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| "invalid number")?;
        let n: f64 = s.parse().map_err(|_| format!("invalid number '{s}'"))?;
        Ok(Json::Num(n))
    }
    fn array(&mut self) -> Result<Json, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".into());
        }
        self.depth += 1;
        self.i += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            self.depth -= 1;
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    self.depth -= 1;
                    return Ok(Json::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at byte {}", self.i)),
            }
        }
    }
    fn object(&mut self) -> Result<Json, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".into());
        }
        self.depth += 1;
        self.i += 1;
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            self.depth -= 1;
            return Ok(Json::Obj(pairs));
        }
        loop {
            self.skip_ws();
            let k = self.string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at byte {}", self.i));
            }
            self.i += 1;
            let v = self.value()?;
            pairs.push((k, v));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    self.depth -= 1;
                    return Ok(Json::Obj(pairs));
                }
                _ => return Err(format!("expected ',' or '}}' at byte {}", self.i)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_roundtrip_and_escapes() {
        let src = r#"{"a":1,"b":-2.5e3,"c":"hi\n\"world\"\u0041","d":[true,false,null]}"#;
        let v = Json::parse(src).unwrap();
        let reparsed = Json::parse(&v.to_string()).unwrap();
        assert_eq!(v, reparsed);
    }

    #[test]
    fn mcp_initialize_and_solve() {
        let init = handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#)
            .unwrap();
        assert!(init.contains("\"serverInfo\""));
        assert!(handle_message(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none());

        let lp = "Maximize\n obj: 10 x + 6 y + 4 z\nSubject To\n c1: x + y + z <= 100\n c2: 10 x + 4 y + 5 z <= 600\n c3: 2 x + 2 y + 6 z <= 300\nEnd\n";
        let req = Json::obj([
            ("jsonrpc", Json::str("2.0")),
            ("id", Json::Num(2.0)),
            ("method", Json::str("tools/call")),
            ("params", Json::obj([("name", Json::str("solve_lp_text")), ("arguments", Json::obj([("model", Json::str(lp))]))])),
        ]);
        let resp = handle_message(&req.to_string()).unwrap();
        assert!(resp.contains("optimal"), "unexpected response: {resp}");
        assert!(resp.contains("733.333333"), "unexpected objective: {resp}");
    }

    #[test]
    fn json_rejects_excessive_nesting() {
        let deep = "[".repeat(MAX_JSON_DEPTH + 1) + &"]".repeat(MAX_JSON_DEPTH + 1);
        assert!(Json::parse(&deep).is_err());
        let ok = "[".repeat(MAX_JSON_DEPTH) + &"]".repeat(MAX_JSON_DEPTH);
        assert!(Json::parse(&ok).is_ok());
    }

    #[test]
    fn mcp_rejects_invalid_limits() {
        let lp = "Minimize\n x\nSubject To\n c1: x >= 1\n c2: x <= 0\nEnd\n";
        let req = Json::obj([
            ("jsonrpc", Json::str("2.0")),
            ("id", Json::Num(3.0)),
            ("method", Json::str("tools/call")),
            (
                "params",
                Json::obj([
                    ("name", Json::str("explain_infeasible")),
                    ("arguments", Json::obj([("model", Json::str(lp)), ("time_limit", Json::Num(-1.0))])),
                ]),
            ),
        ]);
        let resp = handle_message(&req.to_string()).unwrap();
        assert!(resp.contains("\"isError\":true"), "expected error: {resp}");
        assert!(resp.contains("invalid time_limit"), "expected time_limit error: {resp}");

        let req2 = Json::obj([
            ("jsonrpc", Json::str("2.0")),
            ("id", Json::Num(4.0)),
            ("method", Json::str("tools/call")),
            (
                "params",
                Json::obj([
                    ("name", Json::str("solve_lp_text")),
                    ("arguments", Json::obj([("model", Json::str(lp)), ("node_limit", Json::Num(1.5))])),
                ]),
            ),
        ]);
        let resp2 = handle_message(&req2.to_string()).unwrap();
        assert!(resp2.contains("\"isError\":true"), "expected error: {resp2}");
        assert!(resp2.contains("invalid node_limit"), "expected node_limit error: {resp2}");
    }
}
