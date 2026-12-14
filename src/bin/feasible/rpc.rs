//! Validate JSON-RPC messages before allowing any tool to run.
use serde_json::{Value, json};

pub fn handle(line: &str, dispatch: impl FnOnce(Value, &str, Option<&Value>) -> Option<String>) -> Option<String> {
    let msg: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => return Some(rpc_error(&Value::Null, -32700, &format!("Parse error: {e}"))),
    };
    let Some(obj) = msg.as_object() else {
        return Some(rpc_error(&Value::Null, -32600, "Invalid Request: expected JSON object"));
    };
    let id = match obj.get("id") {
        None => None,
        Some(v @ (Value::Null | Value::Number(_) | Value::String(_))) => Some(v.clone()),
        Some(_) => return Some(rpc_error(&Value::Null, -32600, "Invalid Request: invalid id")),
    };
    if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Some(rpc_error(id.as_ref().unwrap_or(&Value::Null), -32600, "Invalid Request: expected jsonrpc '2.0'"));
    }
    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return Some(rpc_error(id.as_ref().unwrap_or(&Value::Null), -32600, "Invalid Request: missing method"));
    };
    let params = obj.get("params");

    // Notifications carry no `id` and expect no reply.
    let id = id?;

    dispatch(id, method, params)
}

pub fn rpc_error(id: &Value, code: i64, message: &str) -> String {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } }).to_string()
}
