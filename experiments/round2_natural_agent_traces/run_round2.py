#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from plot_round2 import make_figures
from replay_policies import run_replay_suite
from trace_runtime_round2 import ROOT, derive_csvs, environment_record, run_workloads


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def write_report() -> None:
    summary = json.loads((ROOT / "summary_round2.json").read_text())
    figs = json.loads((ROOT / "figure_report_round2.json").read_text())
    replay = __import__("pandas").read_csv(ROOT / "wafer_replay_results_round2.csv")
    comp = replay[replay.grid.eq("16x16")]
    base_lat = comp[comp.policy.eq("Session-local")].task_latency_ms.mean()
    base_tr = comp[comp.policy.eq("Session-local")].hop_weighted_kv_traffic_bytes.mean()
    full = comp[comp.policy.eq("WaferAgent-full")]
    learned = comp[comp.policy.eq("WaferAgent-role-learned")]
    shuffled = comp[comp.policy.eq("WaferAgent-role-shuffled")]
    tool_types = summary.get("hot_state_tool_types", [])
    fan_verdict = "supported" if summary.get("natural_fanout_events", 0) >= 30 else "partial"
    gap_verdict = "supported" if summary.get("hot_state_tool_gaps", 0) >= 50 and len(tool_types) >= 3 else "partial"
    role_delta = 1.0
    if not learned.empty and not shuffled.empty:
        role_delta = learned.hop_weighted_kv_traffic_bytes.mean() / shuffled.hop_weighted_kv_traffic_bytes.mean()
    role_verdict = "supported" if role_delta < 0.95 else "weak/partial"
    text = [
        "# Round2 Natural Agent Trace Analysis",
        "",
        "## Data scale",
        "",
        f"- Sessions: {summary['sessions']} total, {summary['natural_sessions']} natural, {summary['controlled_sessions']} controlled.",
        f"- LLM calls: {summary['llm_calls']} ({summary['llm_errors']} timeout/error calls retained).",
        f"- Tool calls: {summary['tool_calls']}.",
        f"- Fan-out events: {summary['fanout_events']} total, {summary['natural_fanout_events']} natural, {summary['controlled_fanout_events']} controlled.",
        f"- Hot-state tool gaps: {summary['hot_state_tool_gaps']} across {', '.join(tool_types)}.",
        f"- Failed/incomplete sessions retained: {summary['failed_sessions']}.",
        "",
        "## Hypothesis verdicts",
        "",
        f"- Shared-prefix fan-out: **{fan_verdict}**. Natural fan-out events = {summary['natural_fanout_events']}; controlled sweep covers degree 1/2/4/8.",
        f"- Tool-gap migration: **{gap_verdict}**. Hot-state gaps = {summary['hot_state_tool_gaps']}; hot tool types = {len(tool_types)}.",
        f"- Role-aware placement: **{role_verdict}**. Learned/shuffled hop-traffic ratio = {role_delta:.3f}; transition entropy = {summary['role_entropy']:.3f}.",
        f"- End-to-end replay: WaferAgent-full normalized latency = {full.task_latency_ms.mean() / base_lat:.3f}; normalized hop traffic = {full.hop_weighted_kv_traffic_bytes.mean() / base_tr:.3f}.",
        "",
        "## Natural vs controlled",
        "",
        "Natural sessions come from the self-written dynamic runtime over Terminal-Bench and local repo-repair/debug tasks. Controlled fan-out sessions are labeled separately and only used for stress/sensitivity claims.",
        "",
        "## Replay status",
        "",
        "The wafer replay is analytical, not a real wafer kernel. Round2 moves policy constants into `config_round2.yaml` and reports raw replay outputs plus sensitivity over link bandwidth, SRAM, and role prediction accuracy.",
        "",
        "## Limitations",
        "",
        "- No mini-SWE-agent/SWE-agent/Aider/OpenHands installation was available in the environment; the runtime is self-written and benchmark coverage is Terminal-Bench plus local repo tasks.",
        "- The shared SGLang server can return timeout/error calls under load; those calls are retained and not replaced.",
        "- `first_token_time` is unavailable because the robust call path uses non-streaming curl with a hard timeout.",
        "- Role graph evidence still depends on the dynamic runtime's role vocabulary; learned-vs-fixed-vs-shuffled controls are included but not a proof of generality.",
        "- Wafer parameters are calibrated only analytically; real fabric counters and kernel-level validation remain future work.",
        "",
        "## Figures",
        "",
    ]
    for name, meta in figs.items():
        text.append(f"- {name}: source `{Path(meta['source_csv']).name}`; {meta.get('limitations', '')}")
    text += [
        "",
        "## Next steps",
        "",
        "- Connect the same logger to mini-SWE-agent or SWE-agent when available.",
        "- Add server-side prefix-cache counters and per-link replay calibration.",
        "- Run larger natural tasks with streaming TTFT capture when model serving is isolated.",
    ]
    (ROOT / "analysis_report_round2.md").write_text("\n".join(text) + "\n")


def write_readme() -> None:
    (ROOT / "README.md").write_text(
        """# Round2 Natural Agent Traces

This directory contains the second-round trace and wafer replay artifact.

Run:

```bash
./run_all_round2.sh
```

Main outputs:

- `raw_traces_round2.jsonl`
- `sessions_round2.csv`
- `llm_calls_round2.csv`
- `tool_calls_round2.csv`
- `prompt_blocks_round2.csv`
- `fanout_events_round2.csv`
- `tool_gap_events_round2.csv`
- `role_transitions_round2.csv`
- `kv_reuse_edges_round2.csv`
- `critical_path_edges_round2.csv`
- `wafer_replay_results_round2.csv`
- `sensitivity_results_round2.csv`
- `figures_round2/`
- `figure_report_round2.json`
- `analysis_report_round2.md`

The workload mixes natural dynamic-agent sessions and labeled controlled fan-out sweeps. Controlled rows are not used as natural main-result evidence.
"""
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_round2.yaml")
    parser.add_argument("--skip-workload", action="store_true")
    parser.add_argument("--only-derive", action="store_true")
    args = parser.parse_args()
    cfg = load_config(ROOT / args.config)
    write_readme()
    environment_record(cfg)
    if not args.skip_workload and not args.only_derive:
        run_workloads(cfg)
    summary = derive_csvs(cfg)
    print(json.dumps(summary, indent=2)[:4000])
    if not args.only_derive:
        run_replay_suite(cfg)
        make_figures()
        write_report()


if __name__ == "__main__":
    main()
