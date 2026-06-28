from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from wafer_model import WaferConfig, clamp, dist, path_links, role_offsets


ROOT = Path(__file__).resolve().parent

POLICIES = [
    "Random",
    "Load-balance-only",
    "Session-local",
    "Prefix-cache-only",
    "Single-home",
    "Replicate-all",
    "WaferAgent-prefix",
    "WaferAgent-toolgap",
    "WaferAgent-role-learned",
    "WaferAgent-role-fixed",
    "WaferAgent-role-shuffled",
    "WaferAgent-full",
    "Oracle",
]

ABLATION_STEPS = [
    ("Baseline", {"prefix": False, "toolgap": False, "role": "session", "phase": False}),
    ("+prefix", {"prefix": True, "toolgap": False, "role": "session", "phase": False}),
    ("+tool-gap", {"prefix": True, "toolgap": True, "role": "session", "phase": False}),
    ("+role", {"prefix": True, "toolgap": True, "role": "learned", "phase": False}),
    ("Full", {"prefix": True, "toolgap": True, "role": "learned", "phase": True}),
]


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    llm = pd.read_csv(ROOT / "llm_calls_round2.csv")
    kv = pd.read_csv(ROOT / "kv_reuse_edges_round2.csv")
    gap = pd.read_csv(ROOT / "tool_gap_events_round2.csv")
    fan = pd.read_csv(ROOT / "fanout_events_round2.csv")
    role = pd.read_csv(ROOT / "role_transitions_round2.csv")
    return llm, kv, gap, fan, role


def session_origin(session_id: str, grid: int, rng: random.Random) -> tuple[int, int]:
    return (rng.randrange(grid), rng.randrange(grid))


def learned_role_offsets(role_df: pd.DataFrame) -> dict[str, tuple[int, int]]:
    base = role_offsets()
    if role_df.empty:
        return base
    roles = sorted(set(role_df["role_i"].dropna()) | set(role_df["role_j"].dropna()))
    # Greedy one-hop placement around planner by descending carried bytes.
    slots = [(0, 0), (0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]
    scores = Counter()
    for _, r in role_df.iterrows():
        scores[str(r["role_i"])] += float(r.get("role_pair_carried_bytes", 0))
        scores[str(r["role_j"])] += float(r.get("role_pair_carried_bytes", 0))
    ordered = [r for r, _ in scores.most_common()] + [r for r in roles if r not in scores]
    return {role: slots[i % len(slots)] for i, role in enumerate(ordered)}


def assign_regions(
    llm: pd.DataFrame,
    role_df: pd.DataFrame,
    wc: WaferConfig,
    policy: str,
    seed: int,
    role_accuracy: float | None = None,
) -> dict[str, tuple[int, int]]:
    rng = random.Random(seed)
    origins: dict[str, tuple[int, int]] = {}
    regions: dict[str, tuple[int, int]] = {}
    loads: Counter[tuple[int, int]] = Counter()
    learned = learned_role_offsets(role_df)
    fixed = role_offsets()
    shuffled = dict(learned)
    vals = list(shuffled.values())
    rng.shuffle(vals)
    shuffled = {r: vals[i % len(vals)] for i, r in enumerate(shuffled.keys())}
    acc = wc.role_prediction_accuracy if role_accuracy is None else role_accuracy
    rr_iter = 0

    for _, row in llm.sort_values("start_time").iterrows():
        sid = str(row["session_id"])
        origins.setdefault(sid, session_origin(sid, wc.grid_n, rng))
        origin = origins[sid]
        node = str(row["node_id"])
        role = str(row.get("role"))
        parents = json.loads(row.get("parent_node_ids", "[]"))
        parent_region = regions.get(parents[0]) if parents else origin
        if policy == "Random":
            region = (rng.randrange(wc.grid_n), rng.randrange(wc.grid_n))
        elif policy == "Load-balance-only":
            region = (rr_iter % wc.grid_n, (rr_iter // wc.grid_n) % wc.grid_n)
            rr_iter += 1
        elif policy in {"Session-local", "Prefix-cache-only", "Single-home", "Replicate-all", "WaferAgent-prefix", "WaferAgent-toolgap"}:
            offsets = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)]
            dx, dy = offsets[(loads[origin] + len(parents)) % len(offsets)]
            region = clamp((origin[0] + dx, origin[1] + dy), wc.grid_n)
        elif policy in {"WaferAgent-role-fixed"}:
            dx, dy = fixed.get(role, (0, 0))
            region = clamp((origin[0] + dx, origin[1] + dy), wc.grid_n)
        elif policy in {"WaferAgent-role-shuffled"}:
            dx, dy = shuffled.get(role, (0, 0))
            region = clamp((origin[0] + dx, origin[1] + dy), wc.grid_n)
        elif policy in {"WaferAgent-role-learned", "WaferAgent-full"}:
            if rng.random() <= acc:
                dx, dy = learned.get(role, (0, 0))
                region = clamp((origin[0] + dx, origin[1] + dy), wc.grid_n)
            else:
                region = parent_region
        elif policy == "Oracle":
            region = parent_region
        else:
            region = origin
        regions[node] = region
        loads[region] += int(row.get("kv_bytes_estimated", 0))
    return regions


def policy_features(policy: str) -> dict[str, Any]:
    return {
        "prefix": policy in {"Prefix-cache-only", "WaferAgent-prefix", "WaferAgent-full"},
        "toolgap": policy in {"WaferAgent-toolgap", "WaferAgent-full"},
        "role": "learned" if policy in {"WaferAgent-role-learned", "WaferAgent-full"} else ("fixed" if policy == "WaferAgent-role-fixed" else "session"),
        "phase": policy == "WaferAgent-full",
        "replicate_all": policy == "Replicate-all",
        "single_home": policy == "Single-home",
        "oracle": policy == "Oracle",
    }


def replay(
    llm: pd.DataFrame,
    kv: pd.DataFrame,
    gaps: pd.DataFrame,
    fan: pd.DataFrame,
    role_df: pd.DataFrame,
    wc: WaferConfig,
    policy: str,
    seed: int,
    features: dict[str, Any] | None = None,
    role_accuracy: float | None = None,
) -> dict[str, Any]:
    features = features or policy_features(policy)
    placement_policy = policy
    if features.get("role") == "learned":
        placement_policy = "WaferAgent-full"
    elif features.get("role") == "fixed":
        placement_policy = "WaferAgent-role-fixed"
    elif policy.startswith("Ablation"):
        placement_policy = "Session-local"
    regions = assign_regions(llm, role_df, wc, placement_policy, seed, role_accuracy)
    fan_by_parent = {}
    if not fan.empty:
        for _, r in fan.iterrows():
            fan_by_parent[str(r["parent_node_id"])] = max(fan_by_parent.get(str(r["parent_node_id"]), 1), int(r["fanout_degree"]))
    gap_by_next = {}
    if not gaps.empty:
        for _, g in gaps.iterrows():
            gap_by_next[str(g.get("next_llm_node_id"))] = float(g.get("tool_gap_ms", 0))

    compute_ms = 0.0
    for _, r in llm.iterrows():
        compute_ms += float(r.get("input_tokens", 0)) / wc.prefill_tokens_per_ms
        compute_ms += float(r.get("output_tokens", 0)) / wc.decode_tokens_per_ms
    traffic = 0.0
    movement_ms = 0.0
    hidden_ms = 0.0
    sram = Counter()
    link_bytes = Counter()
    for _, r in llm.iterrows():
        sram[regions[str(r["node_id"])]] += int(float(r.get("kv_bytes_estimated", 0)))
    for _, e in kv.iterrows():
        p = str(e["parent_node_id"])
        c = str(e["child_node_id"])
        if p not in regions or c not in regions:
            continue
        d = max(0, dist(regions[p], regions[c]))
        if features.get("oracle"):
            d = min(d, 1)
        bytes_ = float(e.get("kv_bytes", 0))
        fanout = fan_by_parent.get(p, 1)
        copies = 1
        if features.get("single_home"):
            copies = fanout
        elif features.get("replicate_all"):
            copies = max(1, fanout - 1)
        elif features.get("prefix") and fanout > 1:
            remote_read_cost = bytes_ * d * fanout
            copy_cost = bytes_ * d * min(fanout - 1, 2) * wc.replication_cost_factor
            copies = copy_cost / max(bytes_ * max(d, 1), 1) if copy_cost < remote_read_cost else fanout
        edge_traffic = bytes_ * max(d, 1) * copies
        traffic += edge_traffic
        move_ms = edge_traffic / max(wc.link_bandwidth_bytes_per_ms, 1)
        if features.get("toolgap"):
            hidden_ms += min(move_ms, gap_by_next.get(c, 0.0))
        movement_ms += move_ms * wc.remote_stall_factor
        for link in path_links(regions[p], regions[c]):
            link_bytes[link] += edge_traffic / max(d, 1)
        if features.get("replicate_all") or (features.get("prefix") and fanout > 1):
            sram[regions[c]] += int(bytes_ * min(max(copies, 1), 2))
    max_sram = max(sram.values()) if sram else 0
    sram_pressure = max_sram / max(wc.region_sram_bytes, 1)
    max_link = max(link_bytes.values()) if link_bytes else 0
    raw_latency = compute_ms + max(0.0, movement_ms - hidden_ms * wc.migration_cost_factor)
    hotspot_penalty = wc.hotspot_penalty * max_link / max(wc.link_bandwidth_bytes_per_ms * max(raw_latency, 1), 1)
    sram_penalty = wc.sram_pressure_penalty * max(0.0, sram_pressure - 1.0)
    task_latency = raw_latency * (1.0 + hotspot_penalty + sram_penalty)
    max_link_util = max_link / max(wc.link_bandwidth_bytes_per_ms * max(task_latency, 1), 1)
    return {
        "policy": policy,
        "grid": f"{wc.grid_n}x{wc.grid_n}",
        "grid_n": wc.grid_n,
        "seed": seed,
        "region_sram_gb": wc.region_sram_gb,
        "link_bandwidth_GBps": wc.link_bandwidth_GBps,
        "role_prediction_accuracy": role_accuracy if role_accuracy is not None else wc.role_prediction_accuracy,
        "compute_ms": compute_ms,
        "movement_ms": movement_ms,
        "hidden_migration_ms": hidden_ms,
        "task_latency_ms": task_latency,
        "hop_weighted_kv_traffic_bytes": traffic,
        "max_link_utilization": max_link_util,
        "sram_pressure": sram_pressure,
        "max_region_sram_bytes": max_sram,
    }


def run_replay_suite(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    llm, kv, gaps, fan, role_df = load_inputs()
    wafer = config["wafer"]
    seeds = wafer.get("seeds", [0, 1, 2, 3, 4])
    rows = []
    for grid in wafer.get("grid_size", [16]):
        wc = WaferConfig.from_dict(wafer, grid_n=int(grid))
        for policy in POLICIES:
            for seed in seeds:
                rows.append(replay(llm, kv, gaps, fan, role_df, wc, policy, int(seed)))
    replay_df = pd.DataFrame(rows)
    replay_df.to_csv(ROOT / "wafer_replay_results_round2.csv", index=False)

    sens_rows = []
    for bw in wafer.get("link_bandwidth_GBps", [256]):
        wc = WaferConfig.from_dict({**wafer, "link_bandwidth_GBps": bw}, grid_n=16)
        for policy in ["Session-local", "WaferAgent-full"]:
            for seed in seeds:
                r = replay(llm, kv, gaps, fan, role_df, wc, policy, int(seed))
                r["sensitivity_axis"] = "link_bandwidth_GBps"
                r["sensitivity_value"] = bw
                sens_rows.append(r)
    for sram in wafer.get("region_sram_gb", [8]):
        wc = WaferConfig.from_dict({**wafer, "region_sram_gb": sram}, grid_n=16)
        for policy in ["Session-local", "WaferAgent-full"]:
            for seed in seeds:
                r = replay(llm, kv, gaps, fan, role_df, wc, policy, int(seed))
                r["sensitivity_axis"] = "region_sram_gb"
                r["sensitivity_value"] = sram
                sens_rows.append(r)
    for acc in wafer.get("role_prediction_accuracy", [0.9]):
        wc = WaferConfig.from_dict({**wafer, "role_prediction_accuracy": acc}, grid_n=16)
        for policy in ["Session-local", "WaferAgent-full", "WaferAgent-role-learned"]:
            for seed in seeds:
                r = replay(llm, kv, gaps, fan, role_df, wc, policy, int(seed), role_accuracy=float(acc))
                r["sensitivity_axis"] = "role_prediction_accuracy"
                r["sensitivity_value"] = acc
                sens_rows.append(r)
    for label, features in ABLATION_STEPS:
        wc = WaferConfig.from_dict(wafer, grid_n=16)
        for seed in seeds:
            r = replay(llm, kv, gaps, fan, role_df, wc, f"Ablation-{label}", int(seed), features=features)
            r["sensitivity_axis"] = "incremental_ablation"
            r["sensitivity_value"] = label
            sens_rows.append(r)
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(ROOT / "sensitivity_results_round2.csv", index=False)
    return replay_df, sens_df
