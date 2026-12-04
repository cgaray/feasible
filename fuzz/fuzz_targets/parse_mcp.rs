#![no_main]

#[path = "../../src/bin/feasible/report.rs"]
#[allow(dead_code)]
mod report;

#[path = "../../src/bin/feasible/mcp.rs"]
#[allow(dead_code)]
mod mcp;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(text) = std::str::from_utf8(data) {
        mcp::fuzz_json(text);
    }
});
