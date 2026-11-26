#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(text) = std::str::from_utf8(data)
        && let Ok(model) = feasible::io::lp::parse(text)
    {
        let _ = feasible::io::lp::to_string(&model);
    }
});
