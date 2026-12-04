//! Shared JSON formatting, disambiguated naming, and status mapping for the
//! `feasible` CLI and MCP stdio server.

use std::collections::HashSet;

use feasible::{Limit, Model, Outcome};
use serde_json::{Value, json};

pub fn json_num(v: f64) -> Value {
    if v.is_finite() { json!(v) } else { Value::Null }
}

pub fn outcome_status(outcome: &Outcome) -> &'static str {
    match outcome {
        Outcome::Optimal(_) => "optimal",
        Outcome::Infeasible => "infeasible",
        Outcome::Unbounded => "unbounded",
        Outcome::Stopped { limit: Limit::Time, .. } => "time_limit",
        Outcome::Stopped { limit: Limit::Nodes, .. } => "node_limit",
        Outcome::Stopped { limit: Limit::Iterations, .. } => "iteration_limit",
        Outcome::Stopped { limit: Limit::Interrupted, .. } => "interrupted",
        Outcome::Stopped { .. } => "stopped",
    }
}

pub fn unique_var_names(model: &Model) -> Vec<String> {
    let mut used = HashSet::with_capacity(model.num_vars());
    for v in model.vars() {
        if let Some(n) = model.var_name(v) {
            used.insert(n.to_string());
        }
    }
    let mut next = 0usize;
    model
        .vars()
        .map(|v| {
            if let Some(n) = model.var_name(v) {
                n.to_string()
            } else {
                let mut cand = format!("x{}", v.index());
                while !used.insert(cand.clone()) {
                    cand = format!("_x{next}");
                    next += 1;
                }
                cand
            }
        })
        .collect()
}

pub fn unique_constr_names(model: &Model) -> Vec<String> {
    let mut used = HashSet::with_capacity(model.num_constrs());
    for c in model.constrs() {
        if let Some(n) = model.constr_name(c) {
            used.insert(n.to_string());
        }
    }
    let mut next = 0usize;
    model
        .constrs()
        .map(|c| {
            if let Some(n) = model.constr_name(c) {
                n.to_string()
            } else {
                let mut cand = format!("c{}", c.index());
                while !used.insert(cand.clone()) {
                    cand = format!("_c{next}");
                    next += 1;
                }
                cand
            }
        })
        .collect()
}
