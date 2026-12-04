//! Minimal zero-dependency WebAssembly entrypoint for the `feasible` browser
//! playground. Exposes JSON-in / JSON-out `dispatch` plus `decompress_gz` so
//! the static site runs entirely client-side inside a Web Worker with no
//! `wasm-bindgen` or bundler required.

use std::cell::UnsafeCell;
use std::ptr;

use feasible::io::{MpsFormat, lp, mps};
use feasible::{ExactOutcome, IisMember, Limit, Method, Model, Options, Outcome, ViprClaim};
use serde_json::{Map, Value, json};

/// Dedicated 8-byte `[out_ptr: u32, out_len: u32]` return header in WASM linear
/// memory, avoiding signed 64-bit `BigInt` bit-packing across the JS boundary.
struct ResultSlot(UnsafeCell<[u32; 2]>);
unsafe impl Sync for ResultSlot {}
static RESULT_SLOT: ResultSlot = ResultSlot(UnsafeCell::new([0, 0]));

#[unsafe(no_mangle)]
pub extern "C" fn result_ptr() -> *const u32 {
    RESULT_SLOT.0.get().cast::<u32>()
}

#[unsafe(no_mangle)]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let mut buf = vec![0u8; len].into_boxed_slice();
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// # Safety
/// `ptr` must have been returned by `alloc(len)` (or stored in `RESULT_SLOT` by
/// `dispatch` / `decompress_gz`) and not previously freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        let slice = ptr::slice_from_raw_parts_mut(ptr, len);
        let _ = unsafe { Box::from_raw(slice) };
    }
}

fn write_json_result(val: Value) {
    let boxed = val.to_string().into_bytes().into_boxed_slice();
    let len = boxed.len() as u32;
    let ptr = if len == 0 { 0 } else { (Box::into_raw(boxed) as *mut u8) as u32 };
    unsafe {
        *RESULT_SLOT.0.get() = [ptr, len];
    }
}

/// # Safety
/// `(ptr, len)` must point to a valid byte buffer in WASM linear memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn decompress_gz(ptr: *const u8, len: usize) {
    let bytes = if ptr.is_null() || len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(ptr, len) } };
    let out = match feasible::io::decompress_gzip(bytes) {
        Ok(raw) => match String::from_utf8(raw) {
            Ok(text) => json!({ "ok": true, "text": text }),
            Err(e) => json!({ "ok": false, "error": format!("decompressed file is not UTF-8: {e}") }),
        },
        Err(e) => json!({ "ok": false, "error": e.to_string() }),
    };
    write_json_result(out);
}

/// # Safety
/// `(ptr, len)` must point to a valid UTF-8 JSON request in WASM linear memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dispatch(ptr: *const u8, len: usize) {
    let bytes = if ptr.is_null() || len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(ptr, len) } };
    let res = match std::str::from_utf8(bytes) {
        Ok(s) => handle_request(s),
        Err(e) => Err(format!("invalid UTF-8 request: {e}")),
    };
    match res {
        Ok(mut payload) => {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("ok".into(), Value::Bool(true));
            }
            write_json_result(payload);
        }
        Err(msg) => write_json_result(json!({ "ok": false, "error": msg })),
    }
}

fn handle_request(raw: &str) -> Result<Value, String> {
    let req: Value = serde_json::from_str(raw).map_err(|e| format!("invalid JSON: {e}"))?;
    let obj = req.as_object().ok_or("expected JSON object")?;
    let action = obj.get("action").and_then(Value::as_str).ok_or("missing 'action'")?;
    match action {
        "version" => Ok(json!({ "version": env!("CARGO_PKG_VERSION") })),
        "info" => {
            let (model, detected) = parse_model_from_req(obj)?;
            Ok(json!({ "detected_format": detected, "info": inspect_model(&model) }))
        }
        "solve" => solve_action(obj),
        "sensitivity" => sensitivity_action(obj),
        "exact" => exact_action(obj),
        "iis" => iis_action(obj),
        "convert" => convert_action(obj),
        "verify" => verify_action(obj),
        other => Err(format!("unknown action '{other}'")),
    }
}

fn looks_like_mps(text: &str) -> bool {
    for line in text.lines() {
        if line.starts_with('*') {
            continue;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('\\') {
            continue;
        }
        if line.starts_with(char::is_whitespace) {
            return false;
        }
        let first = trimmed.split_whitespace().next().unwrap_or("");
        return first.eq_ignore_ascii_case("NAME")
            || first.eq_ignore_ascii_case("OBJSENSE")
            || first.eq_ignore_ascii_case("ROWS");
    }
    false
}

fn parse_model_from_req(obj: &Map<String, Value>) -> Result<(Model, &'static str), String> {
    let text = obj.get("model").and_then(Value::as_str).ok_or("missing 'model' string")?;
    let fmt = obj.get("format").and_then(Value::as_str).unwrap_or("auto");
    match fmt {
        "auto" => {
            if looks_like_mps(text) {
                mps::parse(text, MpsFormat::Free).map(|m| (m, "mps")).map_err(|e| e.to_string())
            } else {
                lp::parse(text).map(|m| (m, "lp")).map_err(|e| e.to_string())
            }
        }
        "lp" => lp::parse(text).map(|m| (m, "lp")).map_err(|e| e.to_string()),
        "mps" => mps::parse(text, MpsFormat::Free).map(|m| (m, "mps")).map_err(|e| e.to_string()),
        "fixed_mps" => mps::parse(text, MpsFormat::Fixed).map(|m| (m, "fixed_mps")).map_err(|e| e.to_string()),
        other => Err(format!("unknown format '{other}'")),
    }
}

fn json_num(v: f64) -> Value {
    if v.is_finite() { json!(v) } else { Value::Null }
}

fn var_name(model: &Model, v: feasible::Var) -> String {
    model.var_name(v).map(str::to_string).unwrap_or_else(|| format!("x{}", v.index()))
}

fn constr_name(model: &Model, c: feasible::Constr) -> String {
    model.constr_name(c).map(str::to_string).unwrap_or_else(|| format!("c{}", c.index()))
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
    let qnnz = model.hessian_entries().count();
    let n_qconstrs = model.num_quad_constrs();
    let n_ind = model.num_indicators();
    let n_sos = model.num_sos();
    let has_mip_struct = n_int > 0 || n_ind > 0 || n_sos > 0;
    let kind = match (has_mip_struct, n_qconstrs > 0, qnnz > 0) {
        (true, true, _) => "MIQCP",
        (false, true, _) => "QCP",
        (true, false, true) => "MIQP",
        (false, false, true) => "QP",
        (true, false, false) => "MIP",
        (false, false, false) => "LP",
    };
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
    let range = |vals: Vec<f64>| -> Value {
        let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
        for v in vals {
            let a = v.abs();
            if a > 0.0 && a.is_finite() {
                lo = lo.min(a);
                hi = hi.max(a);
            }
        }
        if hi > 0.0 { json!([lo, hi]) } else { Value::Null }
    };
    let matrix_vals: Vec<f64> = model.vars().flat_map(|v| model.column(v).map(|(_, a)| a).collect::<Vec<_>>()).collect();
    let cost_vals: Vec<f64> = model.vars().map(|v| model.obj(v)).collect();
    let bound_vals: Vec<f64> = model.vars().flat_map(|v| <[f64; 2]>::from(model.bounds(v))).collect();
    let rhs_vals: Vec<f64> = model.constrs().flat_map(|c| <[f64; 2]>::from(model.constr_bounds(c))).collect();

    json!({
        "name": model.name().unwrap_or("model"),
        "kind": kind,
        "sense": format!("{:?}", model.sense()).to_lowercase(),
        "num_vars": model.num_vars(),
        "num_integer": n_int,
        "num_binary": n_bin,
        "num_constrs": model.num_constrs(),
        "num_nonzeros": model.num_nonzeros(),
        "has_quadratic": qnnz > 0 || n_qconstrs > 0,
        "num_quad_nonzeros": qnnz,
        "num_quad_constrs": n_qconstrs,
        "num_indicators": n_ind,
        "num_sos": n_sos,
        "row_types": { "eq": eq, "le": le, "ge": ge, "ranged": rng, "free": free },
        "ranges": {
            "matrix": range(matrix_vals),
            "costs": range(cost_vals),
            "bounds": range(bound_vals),
            "rhs": range(rhs_vals),
        }
    })
}

fn build_options(obj: &Map<String, Value>) -> Result<Options, String> {
    let mut opts = Options::default().threads(1);
    if let Some(relax) = obj.get("relax").and_then(Value::as_bool) {
        opts = opts.relax_integrality(relax);
    }
    if let Some(presolve) = obj.get("presolve").and_then(Value::as_bool) {
        opts = opts.presolve(presolve);
    }
    if let Some(gap) = obj.get("mip_gap").and_then(Value::as_f64) {
        if !(gap >= 0.0 && gap.is_finite()) {
            return Err(format!("invalid mip_gap: {gap}"));
        }
        opts = opts.mip_gap(gap);
    }
    if let Some(nodes) = obj.get("node_limit").and_then(Value::as_u64) {
        opts = opts.node_limit(nodes);
    }
    if let Some(pool) = obj.get("pool_limit").and_then(Value::as_u64) {
        opts = opts.pool_limit(pool as usize);
    }
    if let Some(method) = obj.get("method").and_then(Value::as_str) {
        opts = match method {
            "auto" => opts,
            "simplex" => opts.method(Method::Auto).concurrent(false),
            "barrier" => opts.method(Method::Barrier).concurrent(false),
            "primal" => opts.method(Method::Primal).concurrent(false),
            "pdlp" => opts.method(Method::Pdlp).concurrent(false),
            other => return Err(format!("unknown method '{other}'")),
        };
    }
    Ok(opts)
}

fn format_sensitivity(model: &Model, sens: &feasible::Sensitivity) -> Value {
    let mut obj_ranges = Vec::with_capacity(model.num_vars());
    for v in model.vars() {
        let (down, up) = sens.var_obj_range(v);
        obj_ranges.push(json!({
            "name": var_name(model, v),
            "obj": json_num(model.obj(v)),
            "down": json_num(down),
            "up": json_num(up),
        }));
    }
    let mut constr_ranges = Vec::with_capacity(model.num_constrs());
    for c in model.constrs() {
        let (down, up) = sens.constr_rhs_range(c);
        constr_ranges.push(json!({
            "name": constr_name(model, c),
            "down": json_num(down),
            "up": json_num(up),
        }));
    }
    json!({
        "obj_ranges": obj_ranges,
        "constr_ranges": constr_ranges,
    })
}

fn solve_action(obj: &Map<String, Value>) -> Result<Value, String> {
    let (model, detected) = parse_model_from_req(obj)?;
    let info = inspect_model(&model);
    let mut opts = build_options(obj)?;
    let want_cert = obj.get("certificate").and_then(Value::as_bool).unwrap_or(false);
    let want_sens = obj.get("sensitivity").and_then(Value::as_bool).unwrap_or(false);
    if want_sens && matches!(opts.method, Method::Auto) {
        opts = opts.concurrent(false);
    }

    let (outcome, cert_payload) = if want_cert {
        let mut buf = Vec::new();
        let (o, stats) = model.write_certificate(&opts, &mut buf).map_err(|e| e.to_string())?;
        let text = String::from_utf8(buf).unwrap_or_default();
        (
            o,
            Some(json!({
                "text": text,
                "derivations": stats.derivations,
                "nodes": stats.nodes,
                "exact_lps": stats.exact_lps,
            })),
        )
    } else {
        (model.solve(&opts).map_err(|e| e.to_string())?, None)
    };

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
    out.insert("detected_format".into(), json!(detected));
    out.insert("info".into(), info);
    out.insert("status".into(), json!(status));
    if let Some(cert) = cert_payload {
        out.insert("certificate".into(), cert);
    }

    if let Some(sol) = outcome.solution() {
        let st = sol.stats();
        out.insert("objective".into(), json_num(sol.objective()));
        out.insert("bound".into(), json_num(st.best_bound));
        if let Some(cb) = sol.certified_bound() {
            out.insert("certified_bound".into(), json_num(cb));
        }
        out.insert("iterations".into(), json!(st.iterations));
        out.insert("nodes".into(), json!(st.nodes));

        let v = model.violations(sol, opts.relax_integrality);
        let mut vobj = Map::new();
        vobj.insert("bound".into(), json_num(v.bound));
        vobj.insert("constraint".into(), json_num(v.constr));
        if let Some(iv) = v.integrality {
            vobj.insert("integrality".into(), json_num(iv));
        }
        if let Some(dv) = v.dual {
            vobj.insert("dual".into(), json_num(dv));
        }
        out.insert("violations".into(), Value::Object(vobj));

        let mut vars = Vec::with_capacity(model.num_vars());
        for v in model.vars() {
            let (lb, ub) = model.bounds(v);
            let kind = if model.is_integer(v) { if lb >= 0.0 && ub <= 1.0 { "binary" } else { "integer" } } else { "continuous" };
            vars.push(json!({
                "name": var_name(&model, v),
                "value": json_num(sol.value(v)),
                "kind": kind,
                "lb": json_num(lb),
                "ub": json_num(ub),
                "reduced_cost": sol.reduced_cost(v).map(json_num).unwrap_or(Value::Null),
            }));
        }
        out.insert("variables".into(), Value::Array(vars));

        if !model.has_integers() || opts.relax_integrality {
            let mut duals = Vec::new();
            for c in model.constrs() {
                if let Some(d) = sol.dual(c) {
                    duals.push(json!({
                        "name": constr_name(&model, c),
                        "dual": json_num(d),
                    }));
                }
            }
            if !duals.is_empty() {
                out.insert("duals".into(), Value::Array(duals));
            }
        }

        if want_sens
            && matches!(outcome, Outcome::Optimal(_))
            && let Ok(sens) = model.sensitivity(sol)
        {
            out.insert("sensitivity".into(), format_sensitivity(&model, &sens));
        }

        if sol.pool().len() > 1 {
            let pool: Vec<Value> = sol
                .pool()
                .iter()
                .map(|(obj, values)| {
                    let vals: Vec<Value> = values.iter().copied().map(json_num).collect();
                    json!({
                        "objective": json_num(*obj),
                        "values": vals,
                    })
                })
                .collect();
            out.insert("pool".into(), Value::Array(pool));
        }
    }

    Ok(Value::Object(out))
}

fn sensitivity_action(obj: &Map<String, Value>) -> Result<Value, String> {
    let (model, detected) = parse_model_from_req(obj)?;
    let info = inspect_model(&model);
    let opts = build_options(obj)?.method(Method::Auto).concurrent(false);
    let outcome = model.solve(&opts).map_err(|e| e.to_string())?;
    let Outcome::Optimal(sol) = outcome else {
        return Err("sensitivity analysis requires an optimal LP solution".into());
    };
    let sens = model.sensitivity(&sol).map_err(|e| e.to_string())?;
    Ok(json!({
        "detected_format": detected,
        "info": info,
        "objective": json_num(sol.objective()),
        "sensitivity": format_sensitivity(&model, &sens),
    }))
}

fn verify_action(obj: &Map<String, Value>) -> Result<Value, String> {
    let text = obj.get("vipr").and_then(Value::as_str).ok_or("missing 'vipr' string")?;
    let summary = feasible::verify_vipr(std::io::Cursor::new(text.as_bytes())).map_err(|e| e.to_string())?;
    let (infeasible, lower_bound, upper_bound) = match summary.claim {
        ViprClaim::Infeasible => (true, None, None),
        ViprClaim::Range { lower, upper } => (false, lower.map(|v| v.to_string()), upper.map(|v| v.to_string())),
    };
    Ok(json!({
        "version": summary.version,
        "infeasible": infeasible,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "best_objective": summary.best_objective.map(|v| v.to_string()),
        "derivations": summary.derivations,
    }))
}

fn exact_action(obj: &Map<String, Value>) -> Result<Value, String> {
    let (model, detected) = parse_model_from_req(obj)?;
    let info = inspect_model(&model);
    let opts = build_options(obj)?;
    let outcome = model.solve_exact(&opts).map_err(|e| e.to_string())?;

    let mut out = Map::new();
    out.insert("detected_format".into(), json!(detected));
    out.insert("info".into(), info);
    match outcome {
        ExactOutcome::Optimal(sol) => {
            out.insert("status".into(), json!("optimal"));
            out.insert("objective_exact".into(), json!(sol.objective().to_string()));
            out.insert("objective".into(), json_num(sol.objective_f64()));
            let st = sol.stats();
            out.insert(
                "exact_stats".into(),
                json!({
                    "refinement_rounds": st.refinement_rounds,
                    "float_solves": st.float_solves,
                    "basis_repairs": st.basis_repairs,
                }),
            );
            let mut vars = Vec::with_capacity(model.num_vars());
            for v in model.vars() {
                let exact_v = sol.value(v);
                let approx = sol.value_f64(v);
                let (lb, ub) = model.bounds(v);
                let kind =
                    if model.is_integer(v) { if lb >= 0.0 && ub <= 1.0 { "binary" } else { "integer" } } else { "continuous" };
                vars.push(json!({
                    "name": var_name(&model, v),
                    "value_exact": exact_v.to_string(),
                    "value": json_num(approx),
                    "kind": kind,
                    "lb": json_num(lb),
                    "ub": json_num(ub),
                    "reduced_cost": Value::Null,
                }));
            }
            out.insert("variables".into(), Value::Array(vars));
        }
        ExactOutcome::Infeasible(cert) => {
            out.insert("status".into(), json!("infeasible"));
            out.insert("certificate_note".into(), json!("Verified exact Farkas infeasibility certificate"));
            let st = cert.stats();
            out.insert(
                "exact_stats".into(),
                json!({
                    "refinement_rounds": st.refinement_rounds,
                    "float_solves": st.float_solves,
                    "basis_repairs": st.basis_repairs,
                }),
            );
        }
        ExactOutcome::Unbounded(cert) => {
            out.insert("status".into(), json!("unbounded"));
            out.insert("certificate_note".into(), json!("Verified exact feasible point and improving ray"));
            let st = cert.stats();
            out.insert(
                "exact_stats".into(),
                json!({
                    "refinement_rounds": st.refinement_rounds,
                    "float_solves": st.float_solves,
                    "basis_repairs": st.basis_repairs,
                }),
            );
        }
        ExactOutcome::Stopped(limit) => {
            out.insert("status".into(), json!(format!("stopped ({limit:?})")));
        }
    }
    Ok(Value::Object(out))
}

fn format_iis_constr(model: &Model, c: feasible::Constr) -> String {
    let mut terms = String::new();
    let row: Vec<(feasible::Var, f64)> = model
        .vars()
        .filter_map(|v| {
            let a = model.coef(c, v);
            (a != 0.0).then_some((v, a))
        })
        .collect();
    for (k, (v, a)) in row.iter().enumerate() {
        let sign = if *a < 0.0 {
            "- "
        } else if k > 0 {
            "+ "
        } else {
            ""
        };
        let coef = if (a.abs() - 1.0).abs() == 0.0 { String::new() } else { format!("{} ", a.abs()) };
        terms.push_str(&format!("{sign}{coef}{} ", var_name(model, *v)));
    }
    let (l, u) = model.constr_bounds(c);
    let rel = match (l.is_finite(), u.is_finite()) {
        (true, true) if l == u => format!("= {l}"),
        (true, true) => format!("in [{l}, {u}]"),
        (false, true) => format!("<= {u}"),
        _ => format!(">= {l}"),
    };
    format!("{terms}{rel}")
}

fn iis_action(obj: &Map<String, Value>) -> Result<Value, String> {
    let (model, detected) = parse_model_from_req(obj)?;
    let info = inspect_model(&model);
    let relax = obj.get("relax").and_then(Value::as_bool).unwrap_or(false);
    let opts = Options::default().threads(1).relax_integrality(relax);
    let iis = model.compute_iis(&opts).map_err(|e| e.to_string())?;
    let Some(iis) = iis else {
        return Ok(json!({
            "detected_format": detected,
            "info": info,
            "infeasible": false,
            "minimal": true,
            "members": [],
        }));
    };
    let mut members = Vec::with_capacity(iis.members.len());
    for m in &iis.members {
        match *m {
            IisMember::Constr(c) => members.push(json!({
                "kind": "constraint",
                "name": constr_name(&model, c),
                "expr": format_iis_constr(&model, c),
            })),
            IisMember::Lower(v) => members.push(json!({
                "kind": "lower_bound",
                "name": var_name(&model, v),
                "expr": format!("{} >= {}", var_name(&model, v), model.bounds(v).0),
            })),
            IisMember::Upper(v) => members.push(json!({
                "kind": "upper_bound",
                "name": var_name(&model, v),
                "expr": format!("{} <= {}", var_name(&model, v), model.bounds(v).1),
            })),
        }
    }
    Ok(json!({
        "detected_format": detected,
        "info": info,
        "infeasible": true,
        "minimal": iis.minimal,
        "has_integers": model.has_integers() && !relax,
        "members": members,
    }))
}

fn convert_action(obj: &Map<String, Value>) -> Result<Value, String> {
    let (model, detected) = parse_model_from_req(obj)?;
    let target = obj.get("output_format").and_then(Value::as_str).unwrap_or(if detected == "lp" { "mps" } else { "lp" });
    let text = match target {
        "lp" => lp::to_string(&model),
        "mps" => mps::to_string(&model, MpsFormat::Free),
        "fixed_mps" => mps::to_string(&model, MpsFormat::Fixed),
        other => return Err(format!("unknown output_format '{other}'")),
    };
    Ok(json!({
        "detected_format": detected,
        "output_format": target,
        "info": inspect_model(&model),
        "text": text,
    }))
}
