//! End-to-end stdio tests for `feasible mcp`.
//!
//! The tool list is read from the server, so a tool added without a test here
//! fails [`every_listed_tool_works_in_every_scope`].

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde_json::{Value, json};

const BIN: &str = env!("CARGO_BIN_EXE_feasible");
const EXACT: bool = cfg!(feature = "exact");

const MIP: &str = "Maximize\n obj: 5 x + 8 y\nSubject To\n c1: x + y <= 6\n c2: 5 x + 9 y <= 45\nGenerals\n x y\nEnd\n";
const LP: &str = "Maximize\n obj: 3 x + 2 y\nSubject To\n c1: x + y <= 4\n c2: 2 x + y <= 6\nEnd\n";
const INFEASIBLE: &str = "Minimize\n obj: x\nSubject To\n c1: x >= 5\n c2: x <= 2\nEnd\n";
const BINARY: &str = "Minimize\n obj: x + 2 y\nSubject To\n r1: x + y >= 1\nBinary\n x\nEnd\n";

/// Every tool the server may show: its toolset and whether it writes.
const TOOLS: &[(&str, &str, bool)] = &[
    ("solve_model", "solve", false),
    ("analyze_sensitivity", "solve", false),
    ("inspect_model", "diagnose", false),
    ("explain_infeasibility", "diagnose", false),
    ("convert_model", "convert", false),
    ("write_model", "convert", true),
    ("verify_certificate", "verify", false),
];

struct Server {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl Server {
    fn start(args: &[&str]) -> Server {
        let mut child = Command::new(BIN)
            .arg("mcp")
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("failed to spawn feasible mcp");
        let stdin = child.stdin.take();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let mut server = Server { child, stdin, stdout, next_id: 1 };
        let init = server.request("initialize", json!({ "protocolVersion": "2025-06-18" }));
        assert_eq!(init["result"]["serverInfo"]["name"], "feasible", "{init}");
        server.send_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#);
        server
    }

    fn send_line(&mut self, line: &str) {
        let stdin = self.stdin.as_mut().unwrap();
        writeln!(stdin, "{line}").unwrap();
        stdin.flush().unwrap();
    }

    fn read_reply(&mut self) -> Value {
        let mut line = String::new();
        self.stdout.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap_or_else(|e| panic!("bad reply {line:?}: {e}"))
    }

    fn raw(&mut self, line: &str) -> Value {
        self.send_line(line);
        self.read_reply()
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        let reply = self.raw(&json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }).to_string());
        assert_eq!(reply["id"], id, "{reply}");
        reply
    }

    fn instructions(&mut self) -> String {
        let init = self.request("initialize", json!({ "protocolVersion": "2025-06-18" }));
        init["result"]["instructions"].as_str().unwrap().to_string()
    }

    fn tools(&mut self) -> Vec<Value> {
        let reply = self.request("tools/list", json!({}));
        reply["result"]["tools"].as_array().unwrap().clone()
    }

    /// The JSON-RPC reply to a tool call.
    fn call_raw(&mut self, name: &str, args: Value) -> Value {
        self.request("tools/call", json!({ "name": name, "arguments": args }))
    }

    /// A tool call's result: its parsed JSON on success, or its error text.
    fn call(&mut self, name: &str, args: Value) -> Result<Value, String> {
        let reply = self.call_raw(name, args);
        let result = &reply["result"];
        let text = result["content"][0]["text"].as_str().unwrap_or_else(|| panic!("no result: {reply}"));
        if result["isError"] == true {
            Err(text.to_string())
        } else {
            Ok(serde_json::from_str(text).unwrap_or_else(|e| panic!("bad payload {text}: {e}")))
        }
    }

    fn ok(&mut self, name: &str, args: Value) -> Value {
        self.call(name, args.clone()).unwrap_or_else(|e| panic!("{name}({args}) failed: {e}"))
    }

    fn err(&mut self, name: &str, args: Value) -> String {
        match self.call(name, args.clone()) {
            Ok(v) => panic!("{name}({args}) should fail, got {v}"),
            Err(e) => e,
        }
    }

    fn finish(mut self) {
        drop(self.stdin.take());
        let status = self.child.wait().unwrap();
        assert!(status.success(), "feasible mcp exited with {status}");
    }
}

/// A fresh directory for one test's files.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("feasible-mcp-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write(dir: &Path, name: &str, text: &str) -> String {
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path.to_str().unwrap().to_string()
}

/// A VIPR certificate for `MIP`, written by `feasible --certificate`.
fn certificate(dir: &Path) -> String {
    let model = write(dir, "cert.lp", MIP);
    let cert = dir.join("cert.vipr");
    let out = Command::new(BIN).arg(&model).arg("--certificate").arg(&cert).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    cert.to_str().unwrap().to_string()
}

/// Run one tool end to end. Every tool the server lists must have a case here.
fn exercise(server: &mut Server, tool: &str, dir: &Path) {
    match tool {
        "solve_model" => {
            let mip = server.ok("solve_model", json!({ "model": MIP }));
            assert_eq!(mip["status"], "optimal", "{mip}");
            assert_eq!(mip["objective"], 40.0, "{mip}");

            // a file, its format taken from the extension, with every option
            let path = write(dir, "solve.lp", MIP);
            let args = json!({
                "path": path, "time_limit": 10, "mip_gap": 0, "node_limit": 1000, "pool_limit": 3,
                "relax": false, "method": "simplex", "threads": 1, "presolve": false,
            });
            let file = server.ok("solve_model", args);
            assert_eq!(file["objective"], 40.0, "{file}");
            assert!(file["pool"].as_array().unwrap().len() >= 2, "{file}");

            let relaxed = server.ok("solve_model", json!({ "model": LP, "method": "barrier" }));
            assert!(relaxed["duals"]["c1"].is_number(), "{relaxed}");

            if EXACT {
                let exact = server.ok("solve_model", json!({ "model": MIP, "exact": true }));
                assert_eq!(exact["objective_exact"], "40", "{exact}");
            }
        }
        "analyze_sensitivity" => {
            let sens = server.ok("analyze_sensitivity", json!({ "model": LP, "time_limit": 10 }));
            assert_eq!(sens["obj_range"]["x"], json!([2.0, 4.0]), "{sens}");
            assert_eq!(sens["constr_range"]["c2"], json!([4.0, 8.0]), "{sens}");
        }
        "inspect_model" => {
            let info = server.ok("inspect_model", json!({ "model": BINARY }));
            assert_eq!((info["num_vars"].as_u64(), info["num_binary"].as_u64()), (Some(2), Some(1)), "{info}");

            // MPS by extension, and a format given for a file
            let lp = write(dir, "info.lp", BINARY);
            let mps = dir.join("info.mps");
            let out = Command::new(BIN).arg("convert").arg(&lp).arg(&mps).output().unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            let info = server.ok("inspect_model", json!({ "path": mps }));
            assert_eq!(info["num_vars"], 2, "{info}");
            let odd = write(dir, "info.txt", &std::fs::read_to_string(&mps).unwrap());
            let info = server.ok("inspect_model", json!({ "path": odd, "format": "mps" }));
            assert_eq!(info["num_constrs"], 1, "{info}");
        }
        "explain_infeasibility" => {
            let iis = server.ok("explain_infeasibility", json!({ "model": INFEASIBLE, "time_limit": 10 }));
            assert_eq!(iis["infeasible"], true, "{iis}");
            let names: Vec<&str> = iis["members"].as_array().unwrap().iter().filter_map(|m| m["name"].as_str()).collect();
            assert!(names.contains(&"c1") && names.contains(&"c2"), "{iis}");
            // a one-sided row has no null bound for its missing side
            assert!(
                iis["members"].as_array().unwrap().iter().all(|m| !m.as_object().unwrap().values().any(Value::is_null)),
                "{iis}"
            );

            let feasible = server.ok("explain_infeasibility", json!({ "model": LP }));
            assert_eq!(feasible["infeasible"], false, "{feasible}");
        }
        "convert_model" => {
            for (format, marker) in [("mps", "ROWS"), ("fixed_mps", "COLUMNS"), ("lp", "Subject To")] {
                let out = server.ok("convert_model", json!({ "model": LP, "output_format": format }));
                assert!(out["model"].as_str().unwrap().contains(marker), "{format}: {out}");
            }
        }
        "write_model" => {
            let out = dir.join("written.mps");
            let res =
                server.ok("write_model", json!({ "model": LP, "output_format": "mps", "output_path": out.to_str().unwrap() }));
            assert_eq!(res["bytes"].as_u64().unwrap() as usize, std::fs::read(&out).unwrap().len(), "{res}");
            // read back by extension, and replaced on a second write
            let back = server.ok("convert_model", json!({ "path": out, "output_format": "lp" }));
            assert!(back["model"].as_str().unwrap().contains("c2"), "{back}");
            server.ok("write_model", json!({ "model": MIP, "output_format": "lp", "output_path": out }));
            assert!(std::fs::read_to_string(&out).unwrap().contains("Generals"), "not replaced");
        }
        "verify_certificate" => {
            let cert = certificate(dir);
            let by_path = server.ok("verify_certificate", json!({ "path": cert }));
            assert_eq!(by_path["valid"], true, "{by_path}");
            let text = std::fs::read_to_string(&cert).unwrap();
            let inline = server.ok("verify_certificate", json!({ "vipr": text }));
            assert_eq!(inline["valid"], true, "{inline}");
            let bad = server.ok("verify_certificate", json!({ "vipr": "not a certificate" }));
            assert_eq!(bad["valid"], false, "{bad}");
        }
        other => panic!("tool {other} is listed but has no end-to-end test in tests/mcp.rs"),
    }
}

/// The tools a server started with `args` should show.
fn expected(read_only: bool, sets: &[&str]) -> Vec<&'static str> {
    TOOLS
        .iter()
        .filter(|(_, set, writes)| (EXACT || *set != "verify") && sets.contains(set) && !(read_only && *writes))
        .map(|(name, _, _)| *name)
        .collect()
}

#[test]
fn every_listed_tool_works_in_every_scope() {
    let all = ["solve", "diagnose", "convert", "verify"];
    let mut scopes: Vec<(Vec<&str>, bool, Vec<&str>)> = vec![
        (vec![], false, all.to_vec()),
        (vec!["--read-only"], true, all.to_vec()),
        (vec!["--toolsets", "solve"], false, vec!["solve"]),
        (vec!["--toolsets=diagnose"], false, vec!["diagnose"]),
        (vec!["--toolsets", "convert"], false, vec!["convert"]),
        (vec!["--read-only", "--toolsets", "convert,diagnose"], true, vec!["convert", "diagnose"]),
    ];
    if EXACT {
        scopes.push((vec!["--toolsets", "verify"], false, vec!["verify"]));
    }
    let dir = scratch("scopes");
    for (args, read_only, sets) in scopes {
        let mut server = Server::start(&args);
        let listed: Vec<String> = server.tools().iter().map(|t| t["name"].as_str().unwrap().to_string()).collect();
        assert_eq!(listed, expected(read_only, &sets), "tools for {args:?}");

        let instructions = server.instructions();
        for (name, _, _) in TOOLS {
            let shown = listed.iter().any(|l| l == name);
            assert_eq!(instructions.contains(name), shown, "{args:?}: instructions and {name}: {instructions}");
            if !shown {
                let reply = server.call_raw(name, json!({}));
                assert_eq!(reply["error"]["code"], -32602, "{args:?}: hidden {name} answered {reply}");
            }
        }
        for name in &listed {
            exercise(&mut server, name, &dir);
        }
        server.finish();
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn schemas_are_strict_flat_and_annotated() {
    let mut server = Server::start(&[]);
    for tool in server.tools() {
        let name = tool["name"].as_str().unwrap();
        let schema = &tool["inputSchema"];
        assert_eq!(schema["type"], "object", "{name}");
        assert_eq!(schema["additionalProperties"], false, "{name}");
        for union in ["anyOf", "oneOf", "allOf"] {
            assert!(schema.get(union).is_none(), "{name} has a root {union}");
        }
        let props = schema["properties"].as_object().unwrap();
        for req in schema["required"].as_array().into_iter().flatten() {
            assert!(props.contains_key(req.as_str().unwrap()), "{name} requires unknown {req}");
        }
        let desc = tool["description"].as_str().unwrap();
        assert!(desc.len() <= 250, "{name} description is {} chars", desc.len());

        let ann = &tool["annotations"];
        let writes = TOOLS.iter().find(|t| t.0 == name).unwrap_or_else(|| panic!("unknown tool {name}")).2;
        assert_eq!(ann["readOnlyHint"], !writes, "{name}");
        assert_eq!(ann["destructiveHint"], writes, "{name}");
        assert_eq!(ann["openWorldHint"], false, "{name}");
        assert!(ann["idempotentHint"].is_boolean(), "{name}");
    }
    server.finish();
}

#[test]
fn bad_arguments_fail_before_any_file_is_touched() {
    let dir = scratch("unknown");
    let missing = dir.join("no-such-model.lp");
    let missing = missing.to_str().unwrap();
    let mut server = Server::start(&[]);
    for tool in server.tools() {
        let name = tool["name"].as_str().unwrap();
        let out = dir.join(format!("{name}.out"));
        // every required argument, a file that does not exist, and one unknown key
        let mut args = json!({ "path": missing, "bogus": true });
        for req in tool["inputSchema"]["required"].as_array().into_iter().flatten() {
            let req = req.as_str().unwrap();
            args[req] = match req {
                "output_format" => json!("lp"),
                "output_path" => json!(out.to_str().unwrap()),
                other => panic!("{name}: no filler for required {other}"),
            };
        }
        let err = server.err(name, args.clone());
        assert!(err.contains("unknown parameter 'bogus'"), "{name}: {err}");

        // a wrong type or a value out of range is caught just as early
        args.as_object_mut().unwrap().remove("bogus");
        args["path"] = json!(42);
        let err = server.err(name, args);
        assert!(err.contains("invalid path: must be a string"), "{name}: {err}");
        assert!(!out.exists(), "{name} wrote {out:?}");
    }

    let err = server.err("solve_model", json!({ "path": missing, "node_limit": 1.5 }));
    assert!(err.contains("invalid node_limit"), "{err}");
    let err = server.err("explain_infeasibility", json!({ "path": missing, "time_limit": -1 }));
    assert!(err.contains("invalid time_limit"), "{err}");
    let err = server.err("solve_model", json!({ "path": missing, "method": "magic" }));
    assert!(err.contains("not one of auto, simplex"), "{err}");
    let err = server.err("write_model", json!({ "model": LP, "output_format": "lp" }));
    assert!(err.contains("missing required parameter 'output_path'"), "{err}");
    let err = server.err("inspect_model", json!({ "model": LP, "path": missing }));
    assert!(err.contains("not both"), "{err}");
    let err = server.err("inspect_model", json!({}));
    assert!(err.contains("'model' text or a file 'path'"), "{err}");
    if !EXACT {
        let err = server.err("solve_model", json!({ "model": LP, "exact": true }));
        assert!(err.contains("unknown parameter 'exact'"), "{err}");
    }
    let reply = server.request("tools/call", json!({ "name": "inspect_model", "arguments": [LP] }));
    assert_eq!(reply["error"]["code"], -32602, "{reply}");
    server.finish();
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn large_results_are_cut_to_a_bounded_size() {
    let n = 5000;
    let terms: Vec<String> = (0..n).map(|i| format!("x{i}")).collect();
    let rows: String = (0..n).map(|i| format!(" c{i}: x{i} >= {}\n", 1 + i % 7)).collect();
    let wide = format!("Minimize\n obj: {}\nSubject To\n{rows}End\n", terms.join(" + "));

    let mut server = Server::start(&[]);
    let sol = server.ok("solve_model", json!({ "model": wide }));
    assert_eq!(sol["values"].as_object().unwrap().len(), 500);
    assert_eq!(sol["truncated"]["values"], json!({ "shown": 500, "total": n }), "{}", sol["truncated"]);
    // the largest values are the ones kept
    assert!(sol["values"].as_object().unwrap().values().all(|v| v == 7.0));

    let sens = server.ok("analyze_sensitivity", json!({ "model": wide }));
    assert_eq!(sens["truncated"]["obj_range"]["total"], n);
    assert!(sens["obj_range"].get("x0").is_some(), "model order is kept for ranges");

    let err = server.err("convert_model", json!({ "model": wide, "output_format": "mps" }));
    assert!(err.contains("limit for returned text") && err.contains("write_model"), "{err}");
    server.finish();

    let mut read_only = Server::start(&["--read-only"]);
    let err = read_only.err("convert_model", json!({ "model": wide, "output_format": "mps" }));
    assert!(!err.contains("write_model"), "read-only error names a hidden tool: {err}");
    read_only.finish();
}

#[test]
fn old_tool_names_still_work_unlisted() {
    let dir = scratch("legacy");
    let mut server = Server::start(&[]);
    let names: Vec<Value> = server.tools().iter().map(|t| t["name"].clone()).collect();
    for old in ["solve_lp_text", "solve_file", "model_info", "explain_infeasible", "sensitivity_analysis"] {
        assert!(!names.contains(&json!(old)), "{old} is listed");
    }

    let mip = server.ok("solve_lp_text", json!({ "model": MIP, "format": "lp" }));
    assert_eq!(mip["objective"], 40.0);
    let path = write(&dir, "legacy.lp", MIP);
    let file = server.ok("solve_file", json!({ "path": path, "fixed_mps": false }));
    assert_eq!(file["objective"], 40.0);
    let info = server.ok("model_info", json!({ "model": BINARY }));
    assert_eq!(info["num_binary"], 1);
    let iis = server.ok("explain_infeasible", json!({ "model": INFEASIBLE }));
    assert_eq!(iis["infeasible"], true);
    let sens = server.ok("sensitivity_analysis", json!({ "path": path, "format": "mps" }));
    assert_eq!(sens["status"], "optimal", "a format used to be ignored for files: {sens}");

    let conv = server.ok("convert_model", json!({ "model": LP, "input_format": "lp", "output_format": "mps" }));
    assert!(conv["model"].as_str().unwrap().contains("ROWS"));
    let conv = server.ok("convert_model", json!({ "input_path": path, "output_format": "mps" }));
    assert!(conv["model"].as_str().unwrap().contains("ROWS"));
    server.finish();
    std::fs::remove_dir_all(dir).unwrap();
}

/// `convert_model` is listed with `readOnlyHint`, so a client may run it without asking the user.
/// It used to write a file when given `output_path`.
#[test]
fn convert_model_does_not_write_files() {
    let dir = scratch("convert-writes");
    let path = write(&dir, "in.lp", LP);
    let out = write(&dir, "out.mps", "keep");
    for (flags, can_write) in [(&[][..], true), (&["--read-only"][..], false)] {
        let mut server = Server::start(flags);
        for source in ["path", "input_path"] {
            let err = server.err("convert_model", json!({ source: path, "output_format": "mps", "output_path": out }));
            assert!(err.contains("'output_path'"), "{err}");
            assert_eq!(err.contains("write_model"), can_write, "{err}");
        }
        server.finish();
    }
    assert_eq!(std::fs::read_to_string(&out).unwrap(), "keep");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn bad_mcp_options_are_refused() {
    for args in [&["--toolsets", "nope"][..], &["--toolsets"], &["--toolsets="], &["--writable"]] {
        let out = Command::new(BIN).arg("mcp").args(args).stdin(Stdio::null()).output().unwrap();
        assert!(!out.status.success(), "{args:?} was accepted");
    }
    if !EXACT {
        let out = Command::new(BIN).args(["mcp", "--toolsets", "verify"]).stdin(Stdio::null()).output().unwrap();
        assert!(!out.status.success(), "verify accepted without the exact feature");
    }
}

#[test]
fn protocol_negotiation_utf8_and_validation() {
    let mut server = Server::start(&[]);
    let init = server.request("initialize", json!({ "protocolVersion": "2025-03-26" }));
    assert_eq!(init["result"]["protocolVersion"], "2025-03-26", "{init}");

    let utf8 =
        server.ok("solve_model", json!({ "model": "\\ café naïve — Ω\nMinimize\n obj: x\nSubject To\n c1: x >= 3\nEnd\n" }));
    assert_eq!(utf8["objective"], 3.0, "{utf8}");

    let bad = server.raw(r#"{"jsonrpc":"1.0","id":9,"method":"ping"}"#);
    assert_eq!(bad["error"]["code"], -32600, "{bad}");
    server.finish();
}
