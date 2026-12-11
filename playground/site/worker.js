// Web Worker hosting the pure-Rust `feasible` WebAssembly module.
// Runs all parsing, solving, IIS, exact rational arithmetic, and VIPR proof
// generation off the main UI thread so the page stays responsive and solves
// can be cancelled instantly by terminating and respawning the worker.

const encoder = new TextEncoder();
const decoder = new TextDecoder();

let wasm = null;

async function init() {
  const url = new URL('./feasible_wasm.wasm', self.location.href);
  let instance;
  try {
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Failed to fetch feasible_wasm.wasm (HTTP ${res.status})`);
    }
    if (WebAssembly.instantiateStreaming) {
      try {
        ({ instance } = await WebAssembly.instantiateStreaming(res.clone(), {}));
      } catch (_) {
        const bytes = await res.arrayBuffer();
        ({ instance } = await WebAssembly.instantiate(bytes, {}));
      }
    } else {
      const bytes = await res.arrayBuffer();
      ({ instance } = await WebAssembly.instantiate(bytes, {}));
    }
  } catch (err) {
    self.postMessage({ type: 'error', error: String(err) });
    return;
  }

  wasm = instance.exports;
  const ver = callExport('dispatch', encoder.encode(JSON.stringify({ action: 'version' })));
  self.postMessage({ type: 'ready', version: ver.version || '0.5.1' });
}

function callExport(fnName, inputBytes) {
  if (!wasm) {
    throw new Error('WASM module not initialized');
  }
  const inLen = inputBytes.length;
  const inPtr = inLen > 0 ? wasm.alloc(inLen) >>> 0 : 0;
  if (inLen > 0) {
    new Uint8Array(wasm.memory.buffer, inPtr, inLen).set(inputBytes);
  }
  try {
    wasm[fnName](inPtr, inLen);
  } finally {
    if (inLen > 0) {
      wasm.dealloc(inPtr, inLen);
    }
  }
  const slotPtr = wasm.result_ptr() >>> 0;
  const [outPtr, outLen] = new Uint32Array(wasm.memory.buffer, slotPtr, 2);
  let copy;
  try {
    copy = new Uint8Array(wasm.memory.buffer, outPtr, outLen).slice();
  } finally {
    if (outLen > 0) {
      wasm.dealloc(outPtr, outLen);
    }
  }
  return JSON.parse(decoder.decode(copy));
}

self.onmessage = (event) => {
  const { id, type, payload } = event.data;
  try {
    const t0 = performance.now();
    let result;
    if (type === 'decompress_gz') {
      result = callExport('decompress_gz', new Uint8Array(payload));
    } else {
      const bytes = encoder.encode(JSON.stringify(payload));
      result = callExport('dispatch', bytes);
    }
    const elapsed_ms = performance.now() - t0;
    self.postMessage({ type: 'result', id, result, elapsed_ms });
  } catch (err) {
    self.postMessage({ type: 'result', id, result: { ok: false, error: String(err) }, elapsed_ms: 0 });
  }
};

init();
