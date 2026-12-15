//! Observe the real master through the existing MipSolver boundary. No
//! production instrumentation or scheduler-dependent timeouts are needed.

use super::{Interrupt, LazyCutCallback, Limit, Options, Outcome, Sense, solve_miqp};
use crate::Model;
use crate::solution::MasterKind;
use serde_json::{Value, json};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

const EPS: f64 = 1e-6;

fn discrete(v: f64) -> i64 {
    assert!((v - v.round()).abs() <= EPS, "not a discrete observation: {v}");
    v.round() as i64
}

fn bound(v: f64) -> &'static str {
    assert!(v <= 3.0 + EPS, "lower bound {v} exceeds the enumerated optimum");
    if v >= 3.0 - EPS { "Closed" } else { "Open" }
}

fn record(stop: bool) -> Vec<Value> {
    // The continuous QP minimizes at 1.1. Integer costs are 6, 3, 5.
    let mut model = Model::new(Sense::Minimize);
    let x = model.add_int_var(0.0..=2.0, -5.5);
    model.add_quad_term(x, x, 2.5);
    model.set_obj_offset(6.0);
    let interrupt = Interrupt::new();
    let opts = Options::default().threads(1).mip_gap(0.0).interrupt(&interrupt);
    let events = Arc::new(Mutex::new(Vec::new()));
    let solve_master = |master: &crate::problem::Problem, options: &Options| {
        let mut options = options.clone();
        let cutoff = discrete(options.objective_cutoff.expect("root incumbent"));
        events.lock().unwrap().push(json!({"state":{"phase":"Search","best":cutoff}}));
        let cb = options.internal.master.lazy_callback().unwrap().clone();
        let log = Arc::clone(&events);
        let objective = master.clone();
        options.internal.master = MasterKind::LazyOuterApprox(LazyCutCallback(Arc::new(move |point, integer| {
            let result = (cb.0)(point, integer);
            // A valid epigraph cut must preserve every true integer completion.
            for (terms, rhs) in &result.cuts {
                for x in [0.0, 1.0, 2.0] {
                    let exact = [x, 2.5 * x * x];
                    let lhs: f64 = terms.iter().map(|&(j, a)| a * exact[j]).sum();
                    assert!(lhs + EPS >= *rhs, "cut excludes x={x}");
                }
            }
            let cut = !result.cuts.is_empty();
            let event = if integer {
                let polished = result.polished.as_ref().expect("feasible integer completion");
                let x = discrete(point[0]);
                assert_eq!(discrete(polished[0]), x);
                let cost = discrete(objective.eval_objective(polished));
                let below = objective.eval_objective(point) < cost as f64 - EPS;
                json!({"action":"Candidate","params":[x,cost,below,cut,result.leaf_resolved]})
            } else {
                json!({"action":"Fractional","params":[result.polished.is_some(),result.leaf_resolved,cut]})
            };
            log.lock().unwrap().push(event);
            result
        })));
        if stop {
            interrupt.trigger();
        }
        let outcome = crate::solve::solve_problem(master, &options)?;
        let phase = match &outcome {
            Outcome::Infeasible => "Cutoff",
            Outcome::Stopped { limit: Limit::Interrupted, .. } => "Interrupted",
            other => panic!("unexpected master outcome: {other:?}"),
        };
        let lower = f64::from_bits(options.internal.best_bound_out.unwrap().load(Ordering::SeqCst));
        events.lock().unwrap().push(json!({"action":"Master","state":{"phase":phase,"bound":bound(lower)}}));
        Ok(outcome)
    };
    let outcome = solve_miqp(&model.prob, &opts, &solve_master).unwrap();
    let phase = match &outcome {
        Outcome::Optimal(_) => "Optimal",
        Outcome::Stopped { limit: Limit::Interrupted, .. } => "Stopped",
        other => panic!("unexpected MIQP outcome: {other:?}"),
    };
    assert_eq!(phase, if stop { "Stopped" } else { "Optimal" });
    let sol = outcome.solution().unwrap();
    let cost = discrete(sol.objective());
    let x = discrete(sol.values()[0]);
    assert_eq!((x, cost), (1, 3));
    let mut trace = events.lock().unwrap().clone();
    assert!(!trace.is_empty(), "solve bypassed the lazy master");
    trace.push(json!({"action":"Publish","params":[x,cost],"state":{"phase":phase,"bound":bound(sol.stats().best_bound)}}));
    trace
}

fn conform(dir: &Path, name: &str, trace: &[Value], matched: usize) {
    let path = dir.join(format!("{name}.json"));
    std::fs::write(&path, serde_json::to_vec_pretty(trace).unwrap()).unwrap();
    let output = Command::new("everystate")
        .args(["conform", "-json", "-trace"])
        .arg(path)
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("specs/LazyOaBnBTrace.tla"))
        .output()
        .expect("install everystate to check OA traces");
    std::fs::write(dir.join(format!("{name}.result.json")), &output.stdout).unwrap();
    let result: Value = serde_json::from_slice(&output.stdout).expect("expected a conformance result");
    let valid = matched == trace.len();
    assert_eq!(result["status"], if valid { "conforms" } else { "mismatch" }, "{result}");
    assert_eq!(output.status.success(), valid, "{result}");
    assert_eq!(result["matched"], matched, "{result}");
    assert_eq!(result["ignored"], 0);
}

#[test]
fn lazy_oa_trace_conforms_to_tla_spec() {
    let optimal = record(false);
    let mut interrupted = record(true);
    let candidate = optimal
        .iter()
        .position(|e| e["action"] == "Candidate" && e["params"][2] == true)
        .expect("fixture must reach an underestimated integer candidate");
    if std::env::var_os("FEASIBLE_REQUIRE_EVERYSTATE").is_none()
        && let Err(e) = Command::new("everystate").arg("--help").output()
        && e.kind() == std::io::ErrorKind::NotFound
    {
        eprintln!("install everystate to check the recorded traces");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/verification/lazy-oa");
    std::fs::create_dir_all(&dir).unwrap();
    conform(&dir, "optimal", &optimal, optimal.len());
    conform(&dir, "interrupted", &interrupted, interrupted.len());
    interrupted.last_mut().unwrap()["state"]["phase"] = json!("Optimal");
    conform(&dir, "false-optimal", &interrupted, interrupted.len() - 1);
    let mut wrong_cost = optimal.clone();
    // Substitute another feasible assignment's objective for the polished one.
    wrong_cost[candidate]["params"][1] = if optimal[candidate]["params"][1] == 3 { json!(5) } else { json!(3) };
    conform(&dir, "wrong-cost", &wrong_cost, candidate);
    let mut missing = optimal;
    missing[candidate]["params"][3] = json!(false);
    conform(&dir, "missing-cut", &missing, candidate);
}
