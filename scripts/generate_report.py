#!/usr/bin/env python3
"""Generate reproducible Verification & Benchmark report (report.html + report.json)
for feasible's GitHub Pages site.

Stdlib-only Python 3.10+. Every figure comes directly from CI tool outputs:
- TLA+ model checking logs (`everystate -workers auto specs/*.tla`)
- Kani bounded model checking log (`cargo kani --features exact --lib --output-format terse`)
- Upstream `viprchk` independent VIPR 1.0 certificate checks
- `cargo test --release --features exact` test summary
- `bench/run.py --strict` CSV files (Netlib / Maros-Meszaros / MIPLIB / holdout)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import html
import json
import os
import re
import statistics
import subprocess
from pathlib import Path
from typing import Any


def run_cmd(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except (OSError, subprocess.CalledProcessError, UnicodeError):
        return ""


ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def parse_tla_logs(tla_dir: str | None) -> list[dict[str, Any]]:
    if not tla_dir or not os.path.isdir(tla_dir):
        return []
    results = []
    for path in sorted(Path(tla_dir).glob("*.log")):
        text = strip_ansi(path.read_text(encoding="utf-8", errors="replace"))
        spec = path.stem
        ok = "Model checking completed. No error has been found." in text
        m_states = re.search(
            r"([\d,]+)\s+states generated,\s+([\d,]+)\s+distinct states found", text
        )
        states_gen = int(m_states.group(1).replace(",", "")) if m_states else None
        states_dist = int(m_states.group(2).replace(",", "")) if m_states else None
        m_depth = re.search(r"depth of the complete state graph search is\s+(\d+)", text)
        depth = int(m_depth.group(1)) if m_depth else None
        results.append(
            {
                "spec": f"specs/{spec}.tla",
                "status": "PASS" if ok else "FAIL",
                "states_generated": states_gen,
                "distinct_states": states_dist,
                "depth": depth,
            }
        )
    return results


def parse_kani_log(kani_log: str | None) -> dict[str, Any] | None:
    if not kani_log or not os.path.isfile(kani_log):
        return None
    text = strip_ansi(Path(kani_log).read_text(encoding="utf-8", errors="replace"))
    harnesses: list[dict[str, Any]] = []
    blocks = re.split(r"Checking harness\s+", text)
    for block in blocks[1:]:
        m_name = re.match(r"([^\s.]+(?:::[^\s.]+)*)", block)
        if not m_name:
            continue
        name = m_name.group(1)
        m_status = re.search(r"VERIFICATION:-\s*(SUCCESSFUL|FAILED)", block)
        status = "PASS" if (m_status and m_status.group(1) == "SUCCESSFUL") else "FAIL"
        m_checks = re.search(r"\*\*\s*(\d+)\s+of\s+(\d+)\s+failed", block)
        failed = int(m_checks.group(1)) if m_checks else None
        total = int(m_checks.group(2)) if m_checks else None
        m_time = re.search(r"Verification Time:\s*([0-9.]+)s", block)
        secs = float(m_time.group(1)) if m_time else None
        harnesses.append(
            {
                "harness": name,
                "status": status,
                "failed_checks": failed,
                "total_checks": total,
                "seconds": secs,
            }
        )
    passed = sum(1 for h in harnesses if h["status"] == "PASS")
    return {
        "total": len(harnesses),
        "passed": passed,
        "failed": len(harnesses) - passed,
        "harnesses": harnesses,
    }


def parse_viprchk_log(viprchk_log: str | None) -> dict[str, Any] | None:
    if not viprchk_log or not os.path.isfile(viprchk_log):
        return None
    text = Path(viprchk_log).read_text(encoding="utf-8", errors="replace")
    entries: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Expected format written by CI step: "PASS <name> <detail>" or "FAIL <name> <detail>"
        m = re.match(r"^(PASS|FAIL)\s+(\S+)(?:\s+(.*))?$", line)
        if m:
            raw_detail = (m.group(3) or "").strip()
            m_sum = re.search(
                r"((?:Successfully verified optimal value range \[[^\]]+\]|Infeasibility verified)\..*)",
                raw_detail,
            )
            detail = m_sum.group(1) if m_sum else raw_detail
            entries.append(
                {
                    "status": m.group(1),
                    "instance": m.group(2),
                    "detail": detail,
                }
            )
    passed = sum(1 for e in entries if e["status"] == "PASS")
    return {
        "total": len(entries),
        "passed": passed,
        "failed": len(entries) - passed,
        "entries": entries,
    }


def parse_test_log(test_log: str | None) -> dict[str, Any] | None:
    if not test_log or not os.path.isfile(test_log):
        return None
    text = Path(test_log).read_text(encoding="utf-8", errors="replace")
    passed = 0
    failed = 0
    ignored = 0
    suites = 0
    for m in re.finditer(
        r"test result:\s+(?:ok|FAILED)\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored",
        text,
    ):
        suites += 1
        passed += int(m.group(1))
        failed += int(m.group(2))
        ignored += int(m.group(3))
    tla_traces_passed = len(
        re.findall(r"test\s+\S*trace_conforms_to_tla_spec\s+\.\.\.\s+ok", text)
    )
    return {
        "suites": suites,
        "passed": passed,
        "failed": failed,
        "ignored": ignored,
        "tla_trace_tests_passed": tla_traces_passed,
    }


def parse_bench_csvs(patterns: list[str]) -> list[dict[str, Any]]:
    paths: list[Path] = []
    for pat in patterns:
        matched = sorted(glob.glob(pat))
        if matched:
            paths.extend(Path(p) for p in matched)
        elif os.path.isfile(pat):
            paths.append(Path(pat))

    sets: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for path in paths:
        rp = path.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        # Group by solver (usually "ours", or multiple if comparison CSV)
        by_solver: dict[str, list[dict[str, str]]] = {}
        for r in rows:
            by_solver.setdefault(r.get("solver", "ours"), []).append(r)

        set_name = path.stem.removeprefix("ci-")
        solver_summaries = []
        for solver, srows in sorted(by_solver.items()):
            total = len(srows)
            solved = sum(
                1
                for r in srows
                if r.get("status", "").lower() in {"optimal", "infeasible", "unbounded"}
            )
            timeouts = sum(
                1
                for r in srows
                if "timeout" in r.get("status", "").lower()
                or "limit" in r.get("status", "").lower()
            )
            wrong = sum(1 for r in srows if r.get("check", "").upper() == "WRONG")
            errors = sum(
                1
                for r in srows
                if r.get("status", "").lower() in {"error", "crash", "numerical"}
            )
            rel_errs = []
            for r in srows:
                try:
                    if r.get("rel_err"):
                        rel_errs.append(float(r["rel_err"]))
                except ValueError:
                    pass
            walls = []
            for r in srows:
                try:
                    if r.get("wall_time"):
                        walls.append(float(r["wall_time"]))
                except ValueError:
                    pass
            solver_summaries.append(
                {
                    "solver": solver,
                    "total": total,
                    "solved": solved,
                    "timeouts": timeouts,
                    "wrong": wrong,
                    "errors": errors,
                    "max_rel_err": max(rel_errs) if rel_errs else None,
                    "median_wall_s": statistics.median(walls) if walls else None,
                    "total_wall_s": sum(walls) if walls else None,
                }
            )
        sets.append(
            {
                "set": set_name,
                "file": path.name,
                "timestamp": rows[0].get("timestamp", ""),
                "time_limit_s": rows[0].get("time_limit", ""),
                "solvers": solver_summaries,
                "rows": [
                    {
                        "instance": r.get("instance", ""),
                        "type": r.get("type", ""),
                        "solver": r.get("solver", ""),
                        "status": r.get("status", ""),
                        "check": r.get("check", ""),
                        "rel_err": r.get("rel_err", ""),
                        "wall_time": r.get("wall_time", ""),
                    }
                    for r in rows
                ],
            }
        )
    return sets


def esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def status_text(text: str, kind: str) -> str:
    return f'<span class="st-{kind}">{esc(text)}</span>'


def fmt_int(n: int | None) -> str:
    return "-" if n is None else f"{n:,}"


def fmt_sci(v: float | None) -> str:
    return "-" if v is None else f"{v:.2e}"


def fmt_sec(v: float | None) -> str:
    return "-" if v is None else f"{v:.2f}s"


def render_html(report: dict[str, Any]) -> str:
    meta = report["metadata"]
    tla = report["tla"]
    kani = report["kani"]
    viprchk = report["viprchk"]
    tests = report["tests"]
    benches = report["benchmarks"]

    tla_pass = sum(1 for x in tla if x["status"] == "PASS")
    tla_ok = bool(tla) and tla_pass == len(tla)
    total_bench_wrong = sum(
        s["wrong"] for b in benches for s in b["solvers"] if s["solver"] == "ours"
    )
    total_bench_insts = sum(
        s["total"] for b in benches for s in b["solvers"] if s["solver"] == "ours"
    )

    # Compact summary table (plain rows, no KPI cards or status pills)
    summary_rows = [
        "<tr><td>Unsafe code</td><td>"
        + status_text("0 blocks", "ok")
        + "</td><td><code>#![forbid(unsafe_code)]</code> in library and CLI</td></tr>"
    ]
    if tla:
        tla_states = sum((x["distinct_states"] or 0) for x in tla)
        summary_rows.append(
            f"<tr><td>TLA+ model checking</td>"
            f"<td>{status_text(f'{tla_pass}/{len(tla)} PASS', 'ok' if tla_ok else 'err')}</td>"
            f"<td>{tla_states:,} distinct states checked by <code>everystate</code></td></tr>"
        )
    if kani:
        k_ok = kani["failed"] == 0 and kani["total"] > 0
        k_lbl = f"{kani['passed']}/{kani['total']} PASS"
        summary_rows.append(
            f"<tr><td>Kani bounded proofs</td>"
            f"<td>{status_text(k_lbl, 'ok' if k_ok else 'err')}</td>"
            f"<td>CBMC harnesses via <code>cargo kani --features exact --lib</code></td></tr>"
        )
    if viprchk:
        v_ok = viprchk["failed"] == 0 and viprchk["total"] > 0
        v_lbl = f"{viprchk['passed']}/{viprchk['total']} PASS"
        summary_rows.append(
            f"<tr><td>Upstream VIPR checker</td>"
            f"<td>{status_text(v_lbl, 'ok' if v_ok else 'err')}</td>"
            f"<td>External C++ <code>viprchk</code> on emitted VIPR 1.0 proofs</td></tr>"
        )
    if tests:
        t_ok = tests["failed"] == 0 and tests["passed"] > 0
        t_lbl = f"{tests['passed']:,} passed, {tests['failed']} failed"
        summary_rows.append(
            f"<tr><td>Test suite</td>"
            f"<td>{status_text(t_lbl, 'ok' if t_ok else 'err')}</td>"
            f"<td>Includes {tests['tla_trace_tests_passed']} TLA+ trace conformance tests</td></tr>"
        )
    if benches:
        b_ok = total_bench_wrong == 0
        summary_rows.append(
            f"<tr><td>Benchmark correctness</td>"
            f"<td>{status_text(f'{total_bench_wrong} wrong', 'ok' if b_ok else 'err')}</td>"
            f"<td>{total_bench_insts:,} instances across {len(benches)} sets (<code>bench/run.py --strict</code>)</td></tr>"
        )

    # Section 1: TLA+
    if tla:
        tla_rows = "\n".join(
            f"<tr><td><code>{esc(x['spec'])}</code></td>"
            f"<td>{status_text(x['status'], 'ok' if x['status'] == 'PASS' else 'err')}</td>"
            f"<td class='num'>{fmt_int(x['states_generated'])}</td>"
            f"<td class='num'>{fmt_int(x['distinct_states'])}</td>"
            f"<td class='num'>{fmt_int(x['depth'])}</td></tr>"
            for x in tla
        )
        tla_section = f"""
        <section class="sec">
          <h2>TLA+ specifications (<code>everystate</code>)</h2>
          <p class="desc">State-space checks for parallel branch-and-bound, concurrent LP racing, MIQP outer approximation, and exact rational refinement.</p>
          <table>
            <thead><tr><th>Specification</th><th>Status</th><th class="num">States</th><th class="num">Distinct</th><th class="num">Depth</th></tr></thead>
            <tbody>{tla_rows}</tbody>
          </table>
        </section>"""
    else:
        tla_section = ""

    # Section 2: Kani
    if kani and kani["harnesses"]:
        kani_rows = "\n".join(
            f"<tr><td><code>{esc(h['harness'])}</code></td>"
            f"<td>{status_text(h['status'], 'ok' if h['status'] == 'PASS' else 'err')}</td>"
            f"<td class='num'>{fmt_int(h['failed_checks'])} / {fmt_int(h['total_checks'])}</td>"
            f"<td class='num'>{fmt_sec(h['seconds'])}</td></tr>"
            for h in kani["harnesses"]
        )
        kani_section = f"""
        <section class="sec">
          <h2>Kani proofs (<code>cargo kani</code>)</h2>
          <p class="desc">Bounded model checking of modular arithmetic, sparse LU solves, and CSC-to-CSR transposition.</p>
          <table>
            <thead><tr><th>Harness</th><th>Status</th><th class="num">Failed / Total Checks</th><th class="num">Time</th></tr></thead>
            <tbody>{kani_rows}</tbody>
          </table>
        </section>"""
    else:
        kani_section = ""

    # Section 3: Upstream viprchk
    if viprchk and viprchk["entries"]:
        v_rows = "\n".join(
            f"<tr><td><code>{esc(e['instance'])}</code></td>"
            f"<td>{status_text(e['status'], 'ok' if e['status'] == 'PASS' else 'err')}</td>"
            f"<td>{esc(e['detail'])}</td></tr>"
            for e in viprchk["entries"]
        )
        vipr_section = f"""
        <section class="sec">
          <h2>External VIPR 1.0 verification (<code>viprchk</code>)</h2>
          <p class="desc">Certificates written by <code>feasible solve --certificate</code> and checked by the upstream C++ <a href="https://github.com/ambros-gleixner/VIPR" target="_blank" rel="noopener"><code>viprchk</code></a> verifier (Cheung, Gleixner &amp; Steffy, IPCO 2017).</p>
          <table>
            <thead><tr><th>Instance</th><th>Status</th><th>Output</th></tr></thead>
            <tbody>{v_rows}</tbody>
          </table>
        </section>"""
    else:
        vipr_section = ""

    # Section 4: Benchmarks
    if benches:
        b_blocks = []
        for b in benches:
            s_rows = "\n".join(
                f"<tr><td><code>{esc(s['solver'])}</code></td>"
                f"<td class='num'>{s['total']}</td>"
                f"<td class='num'>{s['solved']}</td>"
                f"<td class='num'>{s['timeouts']}</td>"
                f"<td class='num'>{status_text(str(s['wrong']), 'ok' if s['wrong'] == 0 else 'err')}</td>"
                f"<td class='num'>{s['errors']}</td>"
                f"<td class='num'>{fmt_sci(s['max_rel_err'])}</td>"
                f"<td class='num'>{fmt_sec(s['median_wall_s'])}</td>"
                f"<td class='num'>{fmt_sec(s['total_wall_s'])}</td></tr>"
                for s in b["solvers"]
            )
            inst_rows = "\n".join(
                f"<tr><td><code>{esc(r['instance'])}</code></td>"
                f"<td>{esc(r['type'])}</td>"
                f"<td><code>{esc(r['solver'])}</code></td>"
                f"<td>{esc(r['status'])}</td>"
                f"<td>{status_text(r['check'] or '-', 'ok' if r['check'] == 'OK' else ('err' if r['check'] == 'WRONG' else 'warn'))}</td>"
                f"<td class='num'>{esc(r['rel_err'] or '-')}</td>"
                f"<td class='num'>{esc(r['wall_time'])}s</td></tr>"
                for r in b["rows"]
            )
            b_blocks.append(
                f"""<div class="bench-block">
                  <h3><code>{esc(b['set'])}</code> <span class="muted">({esc(b['file'])}, limit {esc(b['time_limit_s'] or '-')}s)</span></h3>
                  <table>
                    <thead><tr><th>Solver</th><th class="num">Total</th><th class="num">Solved</th><th class="num">Timeout</th><th class="num">Wrong</th><th class="num">Errors</th><th class="num">Max Rel Err</th><th class="num">Median</th><th class="num">Total Time</th></tr></thead>
                    <tbody>{s_rows}</tbody>
                  </table>
                  <details>
                    <summary>Per-instance results ({len(b['rows'])} rows)</summary>
                    <table>
                      <thead><tr><th>Instance</th><th>Type</th><th>Solver</th><th>Status</th><th>Check</th><th class="num">Rel Err</th><th class="num">Wall</th></tr></thead>
                      <tbody>{inst_rows}</tbody>
                    </table>
                  </details>
                </div>"""
            )
        bench_section = f"""
        <section class="sec">
          <h2>Benchmarks</h2>
          <p class="desc">Parsed from <code>bench/run.py --strict</code> CSVs. Solved instances are checked against known reference optima.</p>
          {''.join(b_blocks)}
        </section>"""
    else:
        bench_section = """
        <section class="sec">
          <h2>Benchmarks</h2>
          <p class="desc">No benchmark CSV artifacts were attached to this build. Run the <code>Benchmarks</code> workflow to include Netlib LP, Maros-Meszaros QP, and MIPLIB 2017 tables.</p>
        </section>"""

    sha = meta.get("git_sha") or "local"
    short_sha = sha[:12]
    sha_link = (
        f'<a href="https://github.com/cgaray/feasible/commit/{esc(sha)}" target="_blank" rel="noopener"><code>{esc(short_sha)}</code></a>'
        if len(sha) >= 7 and sha != "local"
        else f"<code>{esc(short_sha)}</code>"
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>feasible: Verification &amp; Benchmark Report</title>
  <meta name="description" content="CI-generated formal verification, external VIPR certificate checks, and benchmark results for feasible." />
  <link rel="stylesheet" href="style.css" />
  <style>
    .report-main {{ max-width: 980px; width: 100%; margin: 0 auto; padding: 28px 20px 56px; }}
    .report-head {{ padding-bottom: 16px; border-bottom: 1px solid var(--border); }}
    .report-head h1 {{ margin: 0 0 6px; font-size: 21px; font-weight: 600; }}
    .meta-line {{ color: var(--muted); font-size: 13px; display: flex; flex-wrap: wrap; gap: 16px; }}
    .sec {{ margin-top: 28px; padding-top: 20px; border-top: 1px solid var(--border); }}
    .sec:first-of-type {{ margin-top: 20px; padding-top: 0; border-top: none; }}
    .sec h2 {{ margin: 0 0 6px; font-size: 16px; font-weight: 600; }}
    .sec h3 {{ margin: 16px 0 8px; font-size: 14px; font-weight: 600; }}
    .sec .desc {{ margin: 0 0 12px; color: var(--muted); font-size: 13px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }}
    th {{ font-weight: 600; color: var(--muted); border-bottom-width: 2px; }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .st-ok {{ color: var(--ok-fg); font-weight: 600; }}
    .st-err {{ color: var(--err-fg); font-weight: 600; }}
    .st-warn {{ color: var(--warn-fg); font-weight: 600; }}
    .muted {{ color: var(--muted); font-weight: 400; font-size: 12px; }}
    details {{ margin-top: 8px; }}
    summary {{ cursor: pointer; color: var(--accent); font-size: 12px; padding: 4px 0; }}
    pre.repro {{ background: var(--surface-2); border: 1px solid var(--border); border-radius: 4px; padding: 12px; overflow-x: auto; font-family: var(--mono); font-size: 12px; margin: 8px 0 0; }}
    .bench-block + .bench-block {{ margin-top: 20px; }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <a class="logo" href="index.html" style="text-decoration:none;color:inherit;">feasible</a>
      <span class="subtitle">Verification &amp; benchmark report</span>
    </div>
    <nav class="links">
      <a href="index.html">Playground</a>
      <a href="report.json">report.json</a>
      <a href="https://github.com/cgaray/feasible" target="_blank" rel="noopener">GitHub</a>
      <a href="https://docs.rs/feasible" target="_blank" rel="noopener">docs.rs</a>
      <button id="theme-toggle" class="icon-btn" title="Toggle light/dark theme" aria-label="Toggle theme">◐</button>
    </nav>
  </header>

  <main class="report-main">
    <div class="report-head">
      <h1>Verification &amp; Benchmark Report</h1>
      <div class="meta-line">
        <span>Commit: {sha_link}</span>
        <span>Generated: <code>{esc(meta['generated_at'])}</code></span>
        <span>Toolchain: <code>{esc(meta.get('rustc_version') or 'unknown')}</code></span>
      </div>
    </div>

    <section class="sec">
      <h2>Summary</h2>
      <table>
        <thead><tr><th>Check</th><th>Result</th><th>Details</th></tr></thead>
        <tbody>{''.join(summary_rows)}</tbody>
      </table>
    </section>

    {tla_section}
    {kani_section}
    {vipr_section}
    {bench_section}

    <section class="sec">
      <h2>Reproduce locally</h2>
      <p class="desc">Commands used to generate the data on this page:</p>
      <pre class="repro"># TLA+ model checking and trace conformance
everystate -workers auto specs/ParallelBnB.tla
everystate -workers auto specs/ConcurrentLP.tla
everystate -workers auto specs/LazyOaBnB.tla
everystate -workers auto specs/LazyOaBnBTrace.tla
everystate -workers auto specs/ExactRefine.tla
everystate -workers auto specs/ExactRefineTrace.tla
cargo test --release --features exact

# Kani bounded model checking
cargo kani --features exact --lib --output-format terse

# Benchmark correctness (--strict fails on any wrong optimum or status)
python3 -I bench/fetch.py --lp-large --qp --mip
python3 -I bench/run.py --solvers ours --set lp-large --strict</pre>
    </section>
  </main>

  <script>
    (function () {{
      const root = document.documentElement;
      const saved = localStorage.getItem('feasible-theme');
      if (saved === 'dark' || (!saved && matchMedia('(prefers-color-scheme: dark)').matches)) {{
        root.dataset.theme = 'dark';
      }}
      document.getElementById('theme-toggle').addEventListener('click', () => {{
        root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
        localStorage.setItem('feasible-theme', root.dataset.theme);
      }});
    }})();
  </script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate feasible verification & benchmark report")
    ap.add_argument("--out-dir", required=True, help="Output directory for report.html and report.json")
    ap.add_argument("--tla-dir", help="Directory containing everystate *.log files")
    ap.add_argument("--kani-log", help="Path to cargo kani terse output log")
    ap.add_argument("--viprchk-log", help="Path to upstream viprchk results log")
    ap.add_argument("--test-log", help="Path to cargo test output log")
    ap.add_argument("--bench-csv", action="append", default=[], help="Benchmark CSV file or glob (repeatable)")
    ap.add_argument("--git-sha", default="", help="Git commit SHA")
    ap.add_argument("--rustc-version", default="", help="rustc --version string")
    args = ap.parse_args()

    git_sha = args.git_sha or os.environ.get("GITHUB_SHA") or run_cmd(["git", "rev-parse", "HEAD"])
    rustc_ver = args.rustc_version or run_cmd(["rustc", "--version"])

    report = {
        "metadata": {
            "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_sha": git_sha,
            "rustc_version": rustc_ver,
        },
        "tla": parse_tla_logs(args.tla_dir),
        "kani": parse_kani_log(args.kani_log),
        "viprchk": parse_viprchk_log(args.viprchk_log),
        "tests": parse_test_log(args.test_log),
        "benchmarks": parse_bench_csvs(args.bench_csv),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "report.html").write_text(render_html(report), encoding="utf-8")
    print(f"Wrote {out_dir / 'report.html'} and {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
