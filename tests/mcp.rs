//! End-to-end stdio tests for `feasible mcp`.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

#[test]
fn mcp_stdio_roundtrip() {
    let bin = env!("CARGO_BIN_EXE_feasible");
    let mut child = Command::new(bin)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn feasible mcp");

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    let send = |stdin: &mut std::process::ChildStdin, stdout: &mut BufReader<std::process::ChildStdout>, msg: &str| -> String {
        writeln!(stdin, "{msg}").unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        line
    };

    // 1. initialize + notification
    let init = send(
        &mut stdin,
        &mut stdout,
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#,
    );
    assert!(init.contains(r#""name":"feasible""#), "bad init: {init}");
    writeln!(stdin, r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#).unwrap();
    stdin.flush().unwrap();

    // 2. tools/list
    let tools = send(&mut stdin, &mut stdout, r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#);
    for t in ["solve_lp_text", "solve_file", "model_info", "explain_infeasible", "convert_model"] {
        assert!(tools.contains(t), "missing tool {t} in {tools}");
    }

    // 3. solve MIP inline
    let mip = r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"solve_lp_text","arguments":{"model":"Maximize\n obj: 5 x + 8 y\nSubject To\n c1: x + y <= 6\n c2: 5 x + 9 y <= 45\nGenerals\n x y\nEnd\n"}}}"#;
    let resp = send(&mut stdin, &mut stdout, mip);
    assert!(resp.contains(r#"\"status\":\"optimal\""#), "bad mip resp: {resp}");
    assert!(resp.contains(r#"\"objective\":40"#), "bad mip obj: {resp}");

    // 4. explain_infeasible (IIS)
    let inf = r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"explain_infeasible","arguments":{"model":"Minimize\n obj: x\nSubject To\n c1: x >= 5\n c2: x <= 2\nEnd\n"}}}"#;
    let resp = send(&mut stdin, &mut stdout, inf);
    assert!(resp.contains(r#"\"infeasible\":true"#), "bad iis resp: {resp}");
    assert!(resp.contains("c1") && resp.contains("c2"), "missing IIS members: {resp}");

    // 5. model_info + convert_model
    let info = r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"model_info","arguments":{"model":"Minimize\n obj: x + 2 y\nSubject To\n r1: x + y >= 1\nBinary\n x\nEnd\n"}}}"#;
    let resp = send(&mut stdin, &mut stdout, info);
    assert!(resp.contains(r#"\"num_vars\":2"#) && resp.contains(r#"\"num_binary\":1"#), "bad info: {resp}");

    let conv = r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"convert_model","arguments":{"model":"Minimize\n obj: x + 2 y\nSubject To\n r1: x + y >= 1\nEnd\n","output_format":"mps"}}}"#;
    let resp = send(&mut stdin, &mut stdout, conv);
    assert!(resp.contains("ROWS") && resp.contains("COLUMNS"), "bad convert: {resp}");

    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success(), "feasible mcp exited with {status}");
}
