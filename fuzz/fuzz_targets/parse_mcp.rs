#![no_main]

#[path = "../../src/bin/feasible/rpc.rs"]
mod rpc;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &str| {
    // Validate requests without executing tools or accessing files.
    if let Some(error) = rpc::handle(data, |_, _, _| None) {
        serde_json::from_str::<serde_json::Value>(&error).unwrap();
    }
});
