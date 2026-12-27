//! Model Context Protocol (MCP) stdio server for `feasible`.
//!
//! Speaks JSON-RPC 2.0 over newline-delimited stdin/stdout, exposing
//! LP/QP/MIP/MIQP solving, model inspection, IIS explanation, and LP/MPS
//! format conversion as MCP tools.

use std::io::{self, BufRead, Read, Write};
use std::path::Path;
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

/// Run the MCP server on stdin/stdout until EOF, showing the tools `scope` allows.
pub fn serve_stdio(scope: Scope) -> io::Result<()> {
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
                let resp = rpc_error(&Value::Null, -32600, "Invalid Request: line exceeds 64 MiB");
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
        if let Some(resp) = handle_scoped(scope, trimmed) {
            out.write_all(resp.as_bytes())?;
            out.write_all(b"\n")?;
            out.flush()?;
        }
    }
    Ok(())
}

#[path = "rpc.rs"]
mod rpc;
use rpc::rpc_error;

/// Answer one JSON-RPC message with every tool shown.
#[cfg(test)]
pub fn handle_message(line: &str) -> Option<String> {
    handle_scoped(Scope::default(), line)
}

fn handle_scoped(scope: Scope, line: &str) -> Option<String> {
    rpc::handle(line, |id, method, params| dispatch(scope, id, method, params))
}

fn dispatch(scope: Scope, id: Value, method: &str, params: Option<&Value>) -> Option<String> {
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
                "instructions": instructions(scope),
            });
            Some(rpc_result(&id, result))
        }
        "ping" => Some(rpc_result(&id, json!({}))),
        "tools/list" => {
            let tools: Vec<Value> = TOOLS.iter().filter(|t| scope.allows(t)).map(tool_schema).collect();
            Some(rpc_result(&id, json!({ "tools": tools })))
        }
        "tools/call" => {
            let Some(p) = params.and_then(Value::as_object) else {
                return Some(rpc_error(&id, -32602, "Invalid params: expected object"));
            };
            let Some(name) = p.get("name").and_then(Value::as_str) else {
                return Some(rpc_error(&id, -32602, "Invalid params: missing tool name"));
            };
            let args = match p.get("arguments") {
                None | Some(Value::Null) => Map::new(),
                Some(Value::Object(a)) => a.clone(),
                Some(_) => return Some(rpc_error(&id, -32602, "Invalid params: arguments must be an object")),
            };
            let (name, args) = legacy(name, &args).unwrap_or((name, args));
            let Some(tool) = TOOLS.iter().find(|t| t.name == name && scope.allows(t)) else {
                return Some(rpc_error(&id, -32602, &format!("Unknown tool: {name}")));
            };
            Some(rpc_result(&id, call_tool(scope, tool, &args)))
        }
        _ => Some(rpc_error(&id, -32601, &format!("Method not found: {method}"))),
    }
}

fn rpc_result(id: &Value, result: Value) -> String {
    json!({ "jsonrpc": "2.0", "id": id, "result": result }).to_string()
}

fn tool_result(text: String, is_error: bool) -> Value {
    json!({ "content": [{ "type": "text", "text": text }], "isError": is_error })
}

/// Check `args` against the tool's schema, then run it; nothing is read or
/// solved until every argument is known and well typed.
fn call_tool(scope: Scope, tool: &Tool, args: &JsonObj) -> Value {
    let can_write = TOOLS.iter().any(|t| t.name == "write_model" && scope.allows(t));
    // It used to write a file when given this. It is listed as read-only, so a client may run it
    // without asking the user.
    if tool.name == "convert_model" && args.contains_key("output_path") {
        let mut msg = String::from("convert_model returns the model as text and does not take 'output_path'");
        if can_write {
            msg.push_str("; use write_model to write a file");
        }
        return tool_result(msg, true);
    }
    let props = props_obj((tool.props)());
    let run = validate(&props, tool.required, args).and_then(|()| (tool.run)(args));
    match run {
        Ok(payload) => {
            let text = payload.to_string();
            if text.len() <= MAX_RESPONSE_BYTES {
                return tool_result(text, false);
            }
            let mut msg = format!(
                "the result is {} KiB, over the {} KiB limit for returned text",
                text.len().div_ceil(1024),
                MAX_RESPONSE_BYTES / 1024
            );
            if tool.name == "convert_model" && can_write {
                msg.push_str("; write it to a file with write_model instead");
            }
            tool_result(msg, true)
        }
        Err(msg) => tool_result(msg, true),
    }
}

// ---------------------------------------------------------------------------
// Scope: which tools a server shows
// ---------------------------------------------------------------------------

/// A group of tools that `--toolsets` turns on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Set {
    Solve,
    Diagnose,
    Convert,
    Verify,
}

impl Set {
    /// The toolsets this build has, by name.
    fn available() -> Vec<(&'static str, Set)> {
        let mut sets = vec![("solve", Set::Solve), ("diagnose", Set::Diagnose), ("convert", Set::Convert)];
        if cfg!(feature = "exact") {
            sets.push(("verify", Set::Verify));
        }
        sets
    }

    fn bit(self) -> u8 {
        1 << self as u8
    }
}

/// The tools one server shows: `feasible mcp [--read-only] [--toolsets LIST]`.
/// Hidden tools are left out of `tools/list` and the instructions, and calls to
/// them are refused.
#[derive(Clone, Copy, Debug)]
pub struct Scope {
    read_only: bool,
    sets: u8,
}

impl Default for Scope {
    fn default() -> Self {
        Scope { read_only: false, sets: Set::available().iter().fold(0, |m, (_, s)| m | s.bit()) }
    }
}

impl Scope {
    /// Read the options that follow `feasible mcp`.
    pub fn parse(args: &[String]) -> Result<Scope, String> {
        let mut scope = Scope::default();
        let mut it = args.iter();
        while let Some(arg) = it.next() {
            if arg == "--read-only" {
                scope.read_only = true;
                continue;
            }
            let list = if arg == "--toolsets" {
                it.next().ok_or("--toolsets needs a list, such as --toolsets solve,diagnose")?.as_str()
            } else if let Some(list) = arg.strip_prefix("--toolsets=") {
                list
            } else {
                return Err(format!("unknown option '{arg}' for feasible mcp"));
            };
            let sets = Set::available();
            scope.sets = 0;
            for name in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let Some((_, set)) = sets.iter().find(|(n, _)| *n == name) else {
                    let names: Vec<&str> = sets.iter().map(|(n, _)| *n).collect();
                    return Err(format!("unknown toolset '{name}': expected {}", names.join(", ")));
                };
                scope.sets |= set.bit();
            }
            if scope.sets == 0 {
                return Err("--toolsets names no toolset".into());
            }
        }
        Ok(scope)
    }

    fn allows(&self, tool: &Tool) -> bool {
        self.sets & tool.set.bit() != 0
            && !(self.read_only && tool.writes)
            && (tool.set != Set::Verify || cfg!(feature = "exact"))
    }
}

/// Server instructions naming only the tools `scope` shows.
fn instructions(scope: Scope) -> String {
    let mut text = String::from("feasible solves and inspects optimization models.");
    let shown: Vec<&Tool> = TOOLS.iter().filter(|t| scope.allows(t)).collect();
    if shown.iter().any(|t| t.set != Set::Verify) {
        text.push_str(
            " Give a model as text in `model` (CPLEX LP unless `format` says otherwise) or as a file in `path` \
             (format from its extension).",
        );
    }
    let hints: Vec<&str> = shown.iter().map(|t| t.hint).collect();
    text.push_str(" Use ");
    text.push_str(&hints.join("; "));
    text.push('.');
    text
}

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

/// The largest result text a call returns.
const MAX_RESPONSE_BYTES: usize = 64 * 1024;
/// The most named entries in one result map or list.
const MAX_ENTRIES: usize = 500;
/// The most pool solutions in one result.
const MAX_POOL: usize = 10;

const FORMATS: &[&str] = &["lp", "mps", "fixed_mps"];

struct Tool {
    name: &'static str,
    set: Set,
    /// Changes something outside the server (a file).
    writes: bool,
    description: &'static str,
    /// When to use it, for the server instructions.
    hint: &'static str,
    props: fn() -> Vec<(&'static str, Value)>,
    required: &'static [&'static str],
    run: fn(&JsonObj) -> Result<Value, String>,
}

static TOOLS: &[Tool] = &[
    Tool {
        name: "solve_model",
        set: Set::Solve,
        writes: false,
        description: "Solve an LP, QP, conic or mixed-integer model and return the status, objective, variable values and \
                      duals. Time limit 30 s unless set. Use analyze_sensitivity for ranging.",
        hint: "solve_model to optimize a model",
        props: solve_props,
        required: &[],
        run: run_solve,
    },
    Tool {
        name: "analyze_sensitivity",
        set: Set::Solve,
        writes: false,
        description: "Solve the LP relaxation and return the ranges of each objective coefficient and right-hand side over \
                      which the optimal basis stays optimal.",
        hint: "analyze_sensitivity for LP objective and right-hand-side ranges",
        props: limited_model_props,
        required: &[],
        run: run_sensitivity,
    },
    Tool {
        name: "inspect_model",
        set: Set::Diagnose,
        writes: false,
        description: "Report a model's size and structure (variables, integers, rows by type, quadratic parts, SOS, \
                      indicators) without solving it.",
        hint: "inspect_model to see a model's size before solving",
        props: model_props,
        required: &[],
        run: run_inspect,
    },
    Tool {
        name: "explain_infeasibility",
        set: Set::Diagnose,
        writes: false,
        description: "Find an irreducible set of constraints and bounds that cannot all hold (an IIS), to explain why a \
                      model is infeasible.",
        hint: "explain_infeasibility when a model is infeasible",
        props: limited_model_props,
        required: &[],
        run: run_iis,
    },
    Tool {
        name: "convert_model",
        set: Set::Convert,
        writes: false,
        description: "Translate a model to CPLEX LP, free MPS or fixed MPS and return the text. Results over 64 KiB are \
                      refused.",
        hint: "convert_model to translate a model between LP and MPS",
        props: convert_props,
        required: &["output_format"],
        run: run_convert,
    },
    Tool {
        name: "write_model",
        set: Set::Convert,
        writes: true,
        description: "Write a model to a file as CPLEX LP, free MPS or fixed MPS, replacing any file at that path.",
        hint: "write_model to save a model to a file",
        props: write_props,
        required: &["output_format", "output_path"],
        run: run_write,
    },
    Tool {
        name: "verify_certificate",
        set: Set::Verify,
        writes: false,
        description: "Check a VIPR 1.0 MIP proof certificate in exact rational arithmetic and report whether it is valid \
                      and what it proves.",
        hint: "verify_certificate to check a VIPR proof certificate",
        props: verify_props,
        required: &[],
        run: run_verify,
    },
];

/// Old tool names, still accepted but no longer listed, as the tool and
/// arguments they now stand for.
fn legacy<'a>(name: &'a str, args: &JsonObj) -> Option<(&'a str, JsonObj)> {
    let legacy_convert = args.keys().any(|k| matches!(k.as_str(), "input_path" | "input_format" | "fixed_mps"));
    let new = match name {
        "solve_lp_text" | "solve_file" => "solve_model",
        "model_info" => "inspect_model",
        "explain_infeasible" => "explain_infeasibility",
        "sensitivity_analysis" => "analyze_sensitivity",
        "convert_model" if legacy_convert => "convert_model",
        _ => return None,
    };
    let mut args = args.clone();
    if let Some(path) = args.remove("input_path") {
        args.insert("path".into(), path);
    }
    if let Some(format) = args.remove("input_format") {
        args.insert("format".into(), format);
    }
    // a format used to apply to inline text only, and `fixed_mps` to files only
    if args.contains_key("path") {
        args.remove("format");
    }
    if args.remove("fixed_mps") == Some(Value::Bool(true)) && args.contains_key("path") {
        args.insert("format".into(), json!("fixed_mps"));
    }
    Some((new, args))
}

// ---------------------------------------------------------------------------
// Schemas
// ---------------------------------------------------------------------------

fn prop(ty: &str, desc: &str) -> Value {
    json!({ "type": ty, "description": desc })
}

fn choice(desc: &str, options: &[&str]) -> Value {
    json!({ "type": "string", "enum": options, "description": desc })
}

fn number(desc: &str, min: f64) -> Value {
    json!({ "type": "number", "minimum": min, "description": desc })
}

fn integer(desc: &str, min: u64, max: u64) -> Value {
    json!({ "type": "integer", "minimum": min, "maximum": max, "description": desc })
}

fn model_props() -> Vec<(&'static str, Value)> {
    vec![
        ("model", prop("string", "Model text. Give this or path.")),
        ("path", prop("string", "Model file: .lp or .mps, optionally .gz. Give this or model.")),
        ("format", choice("Model format. Default: lp for model text, from the extension for path.", FORMATS)),
    ]
}

fn time_limit_prop() -> (&'static str, Value) {
    ("time_limit", number("Seconds before stopping (default 30).", 0.0))
}

fn limited_model_props() -> Vec<(&'static str, Value)> {
    let mut props = model_props();
    props.push(time_limit_prop());
    props
}

fn solve_props() -> Vec<(&'static str, Value)> {
    let mut props = limited_model_props();
    props.extend([
        ("mip_gap", number("Relative MIP gap to stop at (default 1e-6).", 0.0)),
        ("node_limit", integer("Most branch-and-bound nodes.", 0, 1 << 53)),
        ("pool_limit", integer("Distinct MIP solutions to collect (default 1).", 1, 10_000)),
        ("relax", prop("boolean", "Ignore integrality and solve the relaxation.")),
        ("method", choice("LP algorithm (default auto).", &["auto", "simplex", "primal", "barrier", "pdlp"])),
        ("threads", integer("Threads; 0 uses every core.", 0, 1024)),
        ("presolve", prop("boolean", "Simplify the model before solving (default true).")),
    ]);
    if cfg!(feature = "exact") {
        props.push(("exact", prop("boolean", "Solve in exact rational arithmetic; values come back as fractions.")));
    }
    props
}

fn convert_props() -> Vec<(&'static str, Value)> {
    let mut props = model_props();
    props.push(("output_format", choice("Format to produce.", FORMATS)));
    props
}

fn write_props() -> Vec<(&'static str, Value)> {
    let mut props = convert_props();
    props.push(("output_path", prop("string", "File to write; replaced if it exists.")));
    props
}

fn verify_props() -> Vec<(&'static str, Value)> {
    vec![
        ("vipr", prop("string", "Certificate text. Give this or path.")),
        ("path", prop("string", "Certificate file. Give this or vipr.")),
    ]
}

fn props_obj(items: Vec<(&'static str, Value)>) -> JsonObj {
    items.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

fn tool_schema(tool: &Tool) -> Value {
    let mut schema = json!({
        "type": "object",
        "properties": props_obj((tool.props)()),
        "additionalProperties": false,
    });
    if !tool.required.is_empty() {
        schema["required"] = json!(tool.required);
    }
    json!({
        "name": tool.name,
        "description": tool.description,
        "inputSchema": schema,
        "annotations": {
            "readOnlyHint": !tool.writes,
            "destructiveHint": tool.writes,
            "idempotentHint": true,
            "openWorldHint": false,
        },
    })
}

/// Refuse unknown keys, wrong types, values outside an enum or range, and
/// missing required keys.
fn validate(props: &JsonObj, required: &[&str], args: &JsonObj) -> Result<(), String> {
    for (key, val) in args {
        let Some(spec) = props.get(key) else {
            let known: Vec<&str> = props.keys().map(String::as_str).collect();
            return Err(format!("unknown parameter '{key}': expected one of {}", known.join(", ")));
        };
        if val.is_null() {
            continue;
        }
        let (ok, want) = match spec["type"].as_str().unwrap_or_default() {
            "boolean" => (val.is_boolean(), "true or false"),
            "number" => (val.is_number(), "a number"),
            "integer" => (val.as_f64().is_some_and(|x| x.fract() == 0.0), "a whole number"),
            _ => (val.is_string(), "a string"),
        };
        if !ok {
            return Err(format!("invalid {key}: must be {want}"));
        }
        if let Some(options) = spec.get("enum").and_then(Value::as_array)
            && !options.contains(val)
        {
            let names: Vec<&str> = options.iter().filter_map(Value::as_str).collect();
            return Err(format!("invalid {key}: {val} is not one of {}", names.join(", ")));
        }
        if let Some(x) = val.as_f64() {
            if let Some(min) = spec.get("minimum").and_then(Value::as_f64)
                && x < min
            {
                return Err(format!("invalid {key}: {val} is below {min}"));
            }
            if let Some(max) = spec.get("maximum").and_then(Value::as_f64)
                && x > max
            {
                return Err(format!("invalid {key}: {val} is above {max}"));
            }
        }
    }
    for key in required {
        if args.get(*key).is_none_or(Value::is_null) {
            return Err(format!("missing required parameter '{key}'"));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Typed parameter helpers (arguments are validated before these run)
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

fn time_limit(args: &JsonObj) -> Result<Duration, String> {
    let tl = opt_f64(args, "time_limit")?.unwrap_or(30.0);
    Duration::try_from_secs_f64(tl).map_err(|_| format!("invalid time_limit: {tl}"))
}

fn named_format(name: &str) -> Result<Option<MpsFormat>, String> {
    match name {
        "lp" => Ok(None),
        "mps" => Ok(Some(MpsFormat::Free)),
        "fixed_mps" => Ok(Some(MpsFormat::Fixed)),
        _ => Err(format!("unknown format '{name}': expected lp, mps, or fixed_mps")),
    }
}

/// The model text from `model` or `path`, and the format to read it in.
fn model_input(args: &JsonObj) -> Result<(String, Option<MpsFormat>), String> {
    let format = opt_str(args, "format")?;
    match (opt_str(args, "model")?, opt_str(args, "path")?) {
        (Some(_), Some(_)) => Err("give either 'model' or 'path', not both".into()),
        (None, None) => Err("give the model as 'model' text or a file 'path'".into()),
        (Some(text), None) => Ok((text.to_string(), named_format(format.unwrap_or("lp"))?)),
        (None, Some(path)) => {
            let text = feasible::io::read_to_string(Path::new(path)).map_err(|e| format!("{path}: {e}"))?;
            let fmt = match format {
                Some(name) => named_format(name)?,
                None => (!feasible::io::is_lp_path(Path::new(path))).then_some(MpsFormat::Free),
            };
            Ok((text, fmt))
        }
    }
}

fn load_model(args: &JsonObj) -> Result<Model, String> {
    let (text, fmt) = model_input(args)?;
    crate::parse_standard(&text, fmt).map_err(|e| match opt_str(args, "path") {
        Ok(Some(path)) => format!("{path}: {e}"),
        _ => e,
    })
}

// ---------------------------------------------------------------------------
// Result size
// ---------------------------------------------------------------------------

/// Notes which result maps and lists were cut, and from how many entries.
#[derive(Default)]
struct Cuts(JsonObj);

impl Cuts {
    /// A name-to-value map of at most [`MAX_ENTRIES`] entries, keeping the
    /// heaviest by `weight` (and the earliest among equals) when it must cut.
    fn map(&mut self, key: &str, mut items: Vec<(String, Value, f64)>) -> Value {
        if items.len() > MAX_ENTRIES {
            self.0.insert(key.into(), json!({ "shown": MAX_ENTRIES, "total": items.len() }));
            items.sort_by(|a, b| b.2.total_cmp(&a.2));
            items.truncate(MAX_ENTRIES);
        }
        Value::Object(items.into_iter().map(|(name, val, _)| (name, val)).collect())
    }

    fn list(&mut self, key: &str, mut items: Vec<Value>, max: usize) -> Value {
        if items.len() > max {
            self.0.insert(key.into(), json!({ "shown": max, "total": items.len() }));
            items.truncate(max);
        }
        Value::Array(items)
    }

    fn finish(self, out: &mut JsonObj) {
        if !self.0.is_empty() {
            out.insert("truncated".into(), Value::Object(self.0));
        }
    }
}

/// Named values, largest magnitude first if the map must be cut.
fn weighted(names: &[String], values: impl Iterator<Item = (usize, f64)>) -> Vec<(String, Value, f64)> {
    values.map(|(j, v)| (names[j].clone(), json_num(v), v.abs())).collect()
}

// ---------------------------------------------------------------------------
// Tool bodies
// ---------------------------------------------------------------------------

fn run_solve(args: &JsonObj) -> Result<Value, String> {
    let (text, fmt) = model_input(args)?;
    solve_model(&text, fmt, args)
}

fn run_inspect(args: &JsonObj) -> Result<Value, String> {
    Ok(inspect_model(&load_model(args)?))
}

fn run_iis(args: &JsonObj) -> Result<Value, String> {
    let model = load_model(args)?;
    let opts = Options::default().time_limit(time_limit(args)?);
    explain_iis(&model, &opts)
}

/// The model in `output_format`, and that format's name.
fn converted(args: &JsonObj) -> Result<(String, &str), String> {
    let model = load_model(args)?;
    let out_fmt = opt_str(args, "output_format")?.ok_or("missing required parameter 'output_format'")?;
    let text = match named_format(out_fmt)? {
        None => lp::to_string(&model),
        Some(fmt) => mps::to_string(&model, fmt),
    };
    Ok((text, out_fmt))
}

fn run_convert(args: &JsonObj) -> Result<Value, String> {
    let (text, fmt) = converted(args)?;
    Ok(json!({ "format": fmt, "model": text }))
}

fn run_write(args: &JsonObj) -> Result<Value, String> {
    let out_path = opt_str(args, "output_path")?.ok_or("missing required parameter 'output_path'")?;
    let (text, _) = converted(args)?;
    std::fs::write(out_path, &text).map_err(|e| format!("{out_path}: {e}"))?;
    Ok(json!({ "written": out_path, "bytes": text.len() }))
}

fn solve_model(text: &str, fmt: Option<MpsFormat>, args: &JsonObj) -> Result<Value, String> {
    let mut opts = Options::default().time_limit(time_limit(args)?);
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

    let mut out = Map::new();
    out.insert("status".into(), json!(outcome_status(&outcome)));
    out.insert("time_sec".into(), json!(elapsed));

    if let Some(sol) = outcome.solution() {
        let mut cuts = Cuts::default();
        out.insert("objective".into(), json_num(sol.objective()));
        let st = sol.stats();
        if st.best_bound.is_finite() {
            out.insert("bound".into(), json_num(st.best_bound));
        }
        out.insert("iterations".into(), json!(st.iterations));
        out.insert("nodes".into(), json!(st.nodes));

        // every value for a small model, and only the nonzeros for a large one
        let keep = |n: usize, v: f64| n <= 50 || v.abs() > 1e-12;
        let vnames = unique_var_names(model);
        let values =
            weighted(&vnames, model.vars().map(|v| (v.index(), sol.value(v))).filter(|&(_, x)| keep(model.num_vars(), x)));
        out.insert("values".into(), cuts.map("values", values));

        if sol.duals().is_some() {
            let cnames = unique_constr_names(model);
            let duals = weighted(
                &cnames,
                model.constrs().filter_map(|c| Some((c.index(), sol.dual(c)?))).filter(|&(_, d)| keep(model.num_constrs(), d)),
            );
            if !duals.is_empty() {
                out.insert("duals".into(), cuts.map("duals", duals));
            }
        }
        if opts.pool_limit > 1 {
            let mut pool_cuts = Cuts::default();
            let pool: Vec<Value> = sol
                .pool()
                .iter()
                .take(MAX_POOL)
                .map(|(obj, xv)| {
                    let vals = weighted(&vnames, xv.iter().copied().enumerate().filter(|&(_, x)| keep(xv.len(), x)));
                    json!({ "objective": json_num(*obj), "values": pool_cuts.map("pool_values", vals) })
                })
                .collect();
            let total = sol.pool().len();
            if total > MAX_POOL {
                cuts.0.insert("pool".into(), json!({ "shown": MAX_POOL, "total": total }));
            }
            // a cut in any pool solution's values is noted once
            if let Some(cut) = pool_cuts.0.remove("pool_values") {
                cuts.0.insert("pool_values".into(), cut);
            }
            out.insert("pool".into(), Value::Array(pool));
        }
        cuts.finish(&mut out);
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
            let zero = feasible::BigRational::from_integer(0.into());
            let mut cuts = Cuts::default();
            let vals: Vec<(String, Value, f64)> = model
                .vars()
                .map(|v| (v, sol.value(v)))
                .filter(|(_, xv)| model.num_vars() <= 50 || *xv != zero)
                .map(|(v, xv)| (vnames[v.index()].clone(), json!(xv.to_string()), 0.0))
                .collect();
            let mut out = json!({
                "status": "optimal",
                "objective": json_num(sol.objective_f64()),
                "objective_exact": sol.objective().to_string(),
                "values_exact": cuts.map("values_exact", vals),
                "exact_rounds": sol.stats().refinement_rounds,
                "time_sec": elapsed,
            });
            if let Value::Object(out) = &mut out {
                cuts.finish(out);
            }
            Ok(out)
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
                let mut member = json!({ "kind": "constraint", "name": name });
                if l.is_finite() {
                    member["lb"] = json!(l);
                }
                if u.is_finite() {
                    member["ub"] = json!(u);
                }
                members.push(member);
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
    let mut cuts = Cuts::default();
    let mut out = Map::new();
    out.insert("infeasible".into(), json!(true));
    out.insert("minimal".into(), json!(iis.minimal));
    out.insert("time_sec".into(), json!(elapsed));
    out.insert("members".into(), cuts.list("members", members, MAX_ENTRIES));
    cuts.finish(&mut out);
    Ok(Value::Object(out))
}

fn run_sensitivity(args: &JsonObj) -> Result<Value, String> {
    let model = load_model(args)?;
    let opts = Options::default().time_limit(time_limit(args)?).relax_integrality(true);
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
    // ranges in model order: the earliest entries are kept when a map is cut
    let ranges = |names: &[String], ranges: &[(f64, f64)]| -> Vec<(String, Value, f64)> {
        ranges.iter().enumerate().map(|(j, &(lo, hi))| (names[j].clone(), json!([json_num(lo), json_num(hi)]), 0.0)).collect()
    };
    let mut cuts = Cuts::default();
    let mut out = Map::new();
    out.insert("status".into(), json!(status));
    out.insert("objective".into(), json_num(sol.objective()));
    out.insert("time_sec".into(), json!(elapsed));
    out.insert("obj_range".into(), cuts.map("obj_range", ranges(&vnames, &sens.obj_range)));
    out.insert("constr_range".into(), cuts.map("constr_range", ranges(&cnames, &sens.constr_range)));
    cuts.finish(&mut out);
    Ok(Value::Object(out))
}

#[cfg(feature = "exact")]
fn run_verify(args: &JsonObj) -> Result<Value, String> {
    let res = match (opt_str(args, "vipr")?, opt_str(args, "path")?) {
        (Some(_), Some(_)) => return Err("give either 'vipr' or 'path', not both".into()),
        (None, None) => return Err("give the certificate as 'vipr' text or a file 'path'".into()),
        (Some(text), None) => feasible::verify_vipr(std::io::Cursor::new(text.as_bytes())),
        (None, Some(path)) => {
            let f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
            feasible::verify_vipr(std::io::BufReader::new(f))
        }
    };
    match res {
        Ok(sum) => {
            let claim = match sum.claim {
                feasible::ViprClaim::Infeasible => json!({ "kind": "infeasible" }),
                feasible::ViprClaim::Range { lower, upper } => {
                    let mut claim = json!({ "kind": "range" });
                    if let Some(lower) = lower {
                        claim["lower"] = json!(lower.to_string());
                    }
                    if let Some(upper) = upper {
                        claim["upper"] = json!(upper.to_string());
                    }
                    claim
                }
            };
            let mut out = json!({ "valid": true, "derivations": sum.derivations, "claim": claim });
            if let Some(best) = sum.best_objective {
                out["best_objective"] = json!(best.to_string());
            }
            Ok(out)
        }
        Err(e) => Ok(json!({ "valid": false, "error": e.to_string() })),
    }
}

/// Never shown: the verify toolset exists only with the `exact` feature.
#[cfg(not(feature = "exact"))]
fn run_verify(_: &JsonObj) -> Result<Value, String> {
    Err("certificate verification requires building `feasible` with `--features exact`".into())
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
