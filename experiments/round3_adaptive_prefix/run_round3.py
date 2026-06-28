#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from plot_round3 import make_figures, normalized_ablation, normalized_policy_table
from replay_policies_round3 import run_round3_replay


ROOT = Path(__file__).resolve().parent


def load_config() -> dict[str, Any]:
    return yaml.safe_load((ROOT / "config_round3.yaml").read_text())


def _main_filter(df: pd.DataFrame) -> pd.DataFrame:
    mode = df["admission_mode"].fillna("none").astype(str)
    return df[(mode.eq("none")) | (mode.eq("balanced"))].copy()


def _policy_row(comp: pd.DataFrame, policy: str) -> dict[str, Any]:
    row = comp[comp["policy"].eq(policy)]
    return row.iloc[0].to_dict() if not row.empty else {}


def _mode_table(natural: pd.DataFrame) -> list[dict[str, Any]]:
    baseline = natural[natural["policy"].eq("Session-local")]
    base_lat = baseline["task_latency_ms"].mean()
    base_tr = baseline["hop_weighted_kv_traffic_bytes"].mean()
    rows = []
    d = natural[natural["policy"].eq("WaferAgent-full-adaptive")]
    for mode, g in d.groupby("admission_mode"):
        rows.append(
            {
                "admission_mode": mode,
                "norm_latency": g["task_latency_ms"].mean() / base_lat,
                "norm_traffic": g["hop_weighted_kv_traffic_bytes"].mean() / base_tr,
                "sram_pressure": g["sram_pressure"].mean(),
                "accepted_replicas": g["accepted_replicas"].mean(),
                "no_copy_edges": g["no_copy_edges"].mean(),
            }
        )
    return sorted(rows, key=lambda x: ["conservative", "balanced", "aggressive"].index(x["admission_mode"]))


def _admission_stats(natural: pd.DataFrame) -> dict[str, Any]:
    d = natural[(natural["policy"].eq("WaferAgent-full-adaptive")) & (natural["admission_mode"].eq("balanced"))]
    if d.empty:
        return {}
    keys = [
        "prefix_candidates",
        "accepted_edges",
        "accepted_replicas",
        "no_copy_edges",
        "one_replica_edges",
        "two_replica_edges",
        "four_replica_edges",
        "rejected_due_sram",
        "rejected_due_hotspot",
        "rejected_due_low_fanout_reuse",
        "rejected_due_cost",
    ]
    return {k: float(d[k].mean()) for k in keys if k in d}


def write_summary_and_report(cfg: dict[str, Any]) -> dict[str, Any]:
    sessions = pd.read_csv(ROOT / "sessions.csv")
    llm = pd.read_csv(ROOT / "llm_calls.csv")
    tools = pd.read_csv(ROOT / "tool_calls.csv")
    fan = pd.read_csv(ROOT / "fanout_events.csv")
    gaps = pd.read_csv(ROOT / "tool_gap_events.csv")
    natural_sessions = sessions[~sessions["controlled"].astype(bool)].copy()
    natural_ids = set(natural_sessions["session_id"].astype(str))
    natural_llm = llm[llm["session_id"].astype(str).isin(natural_ids)]
    natural_tools = tools[tools["session_id"].astype(str).isin(natural_ids)]
    natural_fan = fan[fan["session_id"].astype(str).isin(natural_ids)]
    natural_gaps = gaps[gaps["session_id"].astype(str).isin(natural_ids)]

    natural = pd.read_csv(ROOT / "wafer_replay_natural.csv")
    all_rows = pd.read_csv(ROOT / "wafer_replay_all.csv")
    abl_adaptive = pd.read_csv(ROOT / "ablation_adaptive.csv")
    abl_old = pd.read_csv(ROOT / "ablation_old_prefix.csv")

    policies = [
        "Session-local",
        "WaferAgent-toolgap",
        "WaferAgent-role-learned",
        "WaferAgent-toolgap-role",
        "WaferAgent-full-old",
        "WaferAgent-full-adaptive",
    ]
    comp = normalized_policy_table(natural, policies)
    all_comp = normalized_policy_table(all_rows, policies)
    adaptive_norm = normalized_ablation(abl_adaptive)
    old_norm = normalized_ablation(abl_old)
    full_old = _policy_row(comp, "WaferAgent-full-old")
    full_adaptive = _policy_row(comp, "WaferAgent-full-adaptive")
    toolgap_role = _policy_row(comp, "WaferAgent-toolgap-role")
    full_old_all = _policy_row(all_comp, "WaferAgent-full-old")
    admission = _admission_stats(natural)
    modes = _mode_table(natural)

    summary = {
        "round": "round3_adaptive_prefix",
        "model": cfg["model"],
        "model_calls_in_round3": 0,
        "input_trace": "round2 frozen CSV copies",
        "natural_sessions": int(len(natural_sessions)),
        "controlled_sessions": int(sessions["controlled"].astype(bool).sum()),
        "natural_llm_calls": int(len(natural_llm)),
        "natural_tool_calls": int(len(natural_tools)),
        "natural_fanout_events": int(len(natural_fan)),
        "natural_hot_state_tool_gaps": int((natural_gaps["hot_state_bytes"] > 0).sum()),
        "main_default": {
            "grid": cfg["wafer"]["main_grid_size"],
            "region_sram_gb": cfg["wafer"]["main_region_sram_gb"],
            "link_bandwidth_GBps": cfg["wafer"]["main_link_bandwidth_GBps"],
            "role_prediction_accuracy": cfg["wafer"]["main_role_prediction_accuracy"],
            "admission_mode": cfg["prefix_admission"]["prefix_admission_mode"],
        },
        "natural_policy_core": {
            "full_old": full_old,
            "full_adaptive": full_adaptive,
            "toolgap_role": toolgap_role,
        },
        "all_scope_full_old": full_old_all,
        "admission_modes": modes,
        "admission_stats_balanced_full_adaptive": admission,
        "adaptive_ablation": adaptive_norm.to_dict("records"),
        "old_prefix_ablation": old_norm.to_dict("records"),
    }
    (ROOT / "summary_round3.json").write_text(json.dumps(summary, indent=2) + "\n")

    def fmt(v: Any, digits: int = 3) -> str:
        try:
            return f"{float(v):.{digits}f}"
        except (TypeError, ValueError):
            return "n/a"

    reasons = (
        f"prefix candidates={fmt(admission.get('prefix_candidates'), 1)}, "
        f"accepted replicas={fmt(admission.get('accepted_replicas'), 1)}, "
        f"SRAM rejects={fmt(admission.get('rejected_due_sram'), 1)}, "
        f"hotspot rejects={fmt(admission.get('rejected_due_hotspot'), 1)}, "
        f"low-fanout/reuse rejects={fmt(admission.get('rejected_due_low_fanout_reuse'), 1)}, "
        f"cost rejects={fmt(admission.get('rejected_due_cost'), 1)}"
    )
    mode_lines = "\n".join(
        f"- {m['admission_mode']}: latency={fmt(m['norm_latency'])}, traffic={fmt(m['norm_traffic'])}, "
        f"SRAM={fmt(m['sram_pressure'])}, accepted_replicas={fmt(m['accepted_replicas'], 1)}"
        for m in modes
    )
    report = f"""# Round3 Adaptive Prefix Admission

## Setup

- Model serving recorded from Round2: `{cfg['model']['name']}` at `{cfg['model']['endpoints'][0]}`.
- Model path: `{cfg['model']['model_path']}`.
- Round3 did not call the model again (`model_calls_in_round3 = 0`); it replays frozen Round2 trace CSV copies.
- Main replay scope is natural-only. Controlled fan-out rows are used only for stress/sanity Figure R3-5.

## Natural-only data scale

- Natural sessions: {len(natural_sessions)}.
- Natural LLM calls: {len(natural_llm)}.
- Natural tool calls: {len(natural_tools)}.
- Natural fan-out events: {len(natural_fan)}.
- Natural hot-state tool gaps: {(natural_gaps['hot_state_bytes'] > 0).sum()}.

## Why old full can hurt

Round2's issue was aggressive prefix replication. In this natural-only replay, the old full policy has normalized latency={fmt(full_old.get('norm_latency_mean'))}, traffic={fmt(full_old.get('norm_traffic_mean'))}, and SRAM pressure={fmt(full_old.get('sram_mean'))}. On the all-scope replay that includes controlled fan-out stress rows, old full has latency={fmt(full_old_all.get('norm_latency_mean'))} and traffic={fmt(full_old_all.get('norm_traffic_mean'))}. The mechanism is the same: old prefix replication adds copy traffic and SRAM pressure without enough admission control.

## Did adaptive prefix fix it?

Full-adaptive with balanced admission has normalized latency={fmt(full_adaptive.get('norm_latency_mean'))}, normalized traffic={fmt(full_adaptive.get('norm_traffic_mean'))}, max-link={fmt(full_adaptive.get('norm_link_mean'))}, and SRAM pressure={fmt(full_adaptive.get('sram_mean'))}. Full-adaptive is therefore {'better than Session-local on latency' if float(full_adaptive.get('norm_latency_mean', 9)) < 1 else 'not better than Session-local on latency'} and {'better than old full on traffic' if float(full_adaptive.get('norm_traffic_mean', 9)) < float(full_old.get('norm_traffic_mean', 9)) else 'not better than old full on traffic'}.

Toolgap-role without prefix is a strong control: normalized latency={fmt(toolgap_role.get('norm_latency_mean'))}, traffic={fmt(toolgap_role.get('norm_traffic_mean'))}, and SRAM pressure={fmt(toolgap_role.get('sram_mean'))}. If Full-adaptive is not clearly better, the trace/replay currently supports tool-gap plus learned role placement more strongly than prefix replication.

Full-adaptive still has higher hop-weighted traffic than Session-local. The breakdown indicates that learned-role placement reduces SRAM footprint and tool-gap hiding keeps latency below baseline, but role offsets can increase hop distance relative to session-local placement. Adaptive prefix admission prevents the old replication explosion rather than creating a traffic win by itself: balanced admission accepts {fmt(admission.get('accepted_replicas'), 1)} one-replica copies and rejects {fmt(admission.get('rejected_due_low_fanout_reuse'), 1)} candidates for low fan-out/reuse.

## Admission decisions

Balanced Full-adaptive mean over seeds: {reasons}.

Admission mode sweep:

{mode_lines}

## Figures

- Figure R3-1: old-prefix negative motivation and balanced admission breakdown.
- Figure R3-2: natural-only policy comparison.
- Figure R3-3: adaptive prefix sensitivity over replicas, SRAM threshold, and admission mode.
- Figure R3-4: incremental adaptive ablation with old-prefix negative path.
- Figure R3-5: natural vs controlled sanity only; not used as a main claim.

## Limitations

- Replay is still analytical wafer replay, not a real wafer kernel or hardware counter trace.
- Main trace comes from the self-written dynamic runtime inherited from Round2.
- The supplemental mini-SWE-agent/SWE-bench trajectory is not yet integrated into the main replay.
- No streaming first-token time is available.
- There are no real prefix-cache hit counters from SGLang; shared-prefix reuse remains trace-derived.
"""
    (ROOT / "analysis_report_round3.md").write_text(report)
    return summary


def main() -> int:
    cfg = load_config()
    run_round3_replay(cfg)
    make_figures()
    summary = write_summary_and_report(cfg)
    print(json.dumps(summary, indent=2)[:5000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
