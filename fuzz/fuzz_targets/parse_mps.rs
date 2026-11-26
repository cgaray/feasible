#![no_main]

use feasible::io::MpsFormat;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(text) = std::str::from_utf8(data) {
        if let Ok(model) = feasible::io::mps::parse(text, MpsFormat::Free) {
            let _ = feasible::io::mps::to_string(&model, MpsFormat::Free);
        }
        if let Ok(model) = feasible::io::mps::parse(text, MpsFormat::Fixed) {
            let _ = feasible::io::mps::to_string(&model, MpsFormat::Fixed);
        }
    }
});
