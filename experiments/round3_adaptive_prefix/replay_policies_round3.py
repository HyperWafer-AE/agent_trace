from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from wafer_model_round3 import WaferConfig, clamp, dist, path_links, role_offsets


ROOT = Path(__file__).resolve().parent

MAIN_POLICIES = [
    "Random",
    "Load-balance-only",
    "Session-local",
    "Prefix-cache-only",
    "Single-home",
    "Replicate-all",
    "WaferAgent-prefix-old",
    "WaferAgent-prefix-adaptive",
    "WaferAgent-toolgap",
    "WaferAgent-role-learned",
    "WaferAgent-toolgap-role",
    "WaferAgent-full-old",
    "WaferAgent-full-adaptive",
    "Oracle",
]


@dataclass(frozen=True)
class AdmissionConfig:
    mode: str = "balanced"
    max_prefix_replicas: int = 1
    min_fanout_for_replication: int = 3
    sram_admission_threshold: float = 0.8
    hotspot_admission_threshold: float = 0.75
    expected_reuse_mode: str = "critical_path_weighted"
    benefit_multiplier: float = 1.05
    copy_cost_multiplier: float = 1.0
    hotspot_multiplier: float = 1.0

    @classmethod
    def from_config(cls, cfg: dict[str, Any], **overrides: Any) -> "AdmissionConfig":
        adm = cfg.get("prefix_admission", {})
        mode = str(overrides.get("mode", adm.get("prefix_admission_mode", "balanced")))
        mode_cfg = adm.get("modes", {}).get(mode, {})

        def val(name: str, default: Any) -> Any:
            if name in overrides:
                return overrides[name]
            if name in mode_cfg:
                return mode_cfg[name]
            key = f"default_{name}"
            if key in adm:
                return adm[key]
            raw = adm.get(name, default)
            return raw[0] if isinstance(raw, list) else raw

        return cls(
            mode=mode,
            max_prefix_replicas=int(val("max_prefix_replicas", 1)),
            min_fanout_for_replication=int(val("min_fanout_for_replication", 3)),
            sram_admission_threshold=float(val("sram_admission_threshold", 0.8)),
            hotspot_admission_threshold=float(val("hotspot_admission_threshold", 0.75)),
            expected_reuse_mode=str(val("expected_reuse_mode", "critical_path_weighted")),
            benefit_multiplier=float(mode_cfg.get("benefit_multiplier", 1.05)),
            copy_cost_multiplier=float(mode_cfg.get("copy_cost_multiplier", 1.0)),
            hotspot_multiplier=float(mode_cfg.get("hotspot_multiplier", 1.0)),
        )


def _read_json_list(text: Any) -> list[str]:
    if isinstance(text, list):
        return [str(x) for x in text]
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return []
    try:
        value = json.loads(str(text))
        return [str(x) for x in value] if isinstance(value, list) else []
    except json.JSONDecodeError:
        return []


def _bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.lower().isin({"true", "1", "yes"})


def load_inputs(scope: str = "natural") -> dict[str, pd.DataFrame]:
    sessions = pd.read_csv(ROOT / "sessions.csv")
    controlled = _bool_series(sessions["controlled"])
    if scope == "natural":
        session_ids = set(sessions.loc[~controlled, "session_id"].astype(str))
    elif scope == "controlled":
        session_ids = set(sessions.loc[controlled, "session_id"].astype(str))
    elif scope == "all":
        session_ids = set(sessions["session_id"].astype(str))
    else:
        raise ValueError(f"unknown scope: {scope}")

    def scoped(name: str) -> pd.DataFrame:
        df = pd.read_csv(ROOT / name)
        if "session_id" in df.columns:
            df = df[df["session_id"].astype(str).isin(session_ids)].copy()
        return df

    return {
        "sessions": sessions[sessions["session_id"].astype(str).isin(session_ids)].copy(),
        "llm": scoped("llm_calls.csv"),
        "tools": scoped("tool_calls.csv"),
        "fan": scoped("fanout_events.csv"),
        "gaps": scoped("tool_gap_events.csv"),
        "kv": scoped("kv_reuse_edges.csv"),
        "critical": scoped("critical_path_edges.csv"),
        "role": scoped("role_transitions.csv"),
    }


def learned_role_offsets(kv: pd.DataFrame) -> dict[str, tuple[int, int]]:
    base = role_offsets()
    if kv.empty:
        return base
    roles = sorted(set(kv["parent_role"].dropna().astype(str)) | set(kv["child_role"].dropna().astype(str)))
    scores: Counter[str] = Counter()
    for _, row in kv.iterrows():
        b = float(row.get("kv_bytes", 0))
        scores[str(row.get("parent_role"))] += b
        scores[str(row.get("child_role"))] += b
    slots = [(0, 0), (0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]
    ordered = [r for r, _ in scores.most_common()] + [r for r in roles if r not in scores]
    return {role: slots[i % len(slots)] for i, role in enumerate(ordered)}


def recompute_role_transitions(kv: pd.DataFrame) -> pd.DataFrame:
    if kv.empty:
        return pd.DataFrame(columns=["role_i", "role_j", "transition_count", "transition_prob", "transition_entropy", "rank", "topk_cumulative_mass", "role_pair_carried_bytes", "edge_weight"])
    rows = []
    grouped = kv.groupby(["parent_role", "child_role"], dropna=False)
    total = max(1, len(kv))
    entropy = 0.0
    counts = []
    for (src, dst), g in grouped:
        prob = len(g) / total
        entropy -= prob * math.log2(prob) if prob > 0 else 0.0
        counts.append((str(src), str(dst), len(g), prob, int(g["kv_bytes"].sum())))
    counts.sort(key=lambda x: (x[2], x[4]), reverse=True)
    cumulative = 0.0
    for rank, (src, dst, count, prob, carried) in enumerate(counts, start=1):
        cumulative += prob
        rows.append(
            {
                "role_i": src,
                "role_j": dst,
                "transition_count": count,
                "transition_prob": prob,
                "transition_entropy": entropy,
                "rank": rank,
                "topk_cumulative_mass": cumulative,
                "role_pair_carried_bytes": carried,
                "edge_weight": carried * count,
            }
        )
    return pd.DataFrame(rows)


def session_origin(session_id: str, grid: int, rng: random.Random) -> tuple[int, int]:
    return (rng.randrange(grid), rng.randrange(grid))


def assign_regions(
    llm: pd.DataFrame,
    kv: pd.DataFrame,
    wc: WaferConfig,
    placement: str,
    seed: int,
    role_accuracy: float,
) -> dict[str, tuple[int, int]]:
    rng = random.Random(seed)
    origins: dict[str, tuple[int, int]] = {}
    regions: dict[str, tuple[int, int]] = {}
    loads: Counter[tuple[int, int]] = Counter()
    learned = learned_role_offsets(kv)
    fixed = role_offsets()
    shuffled = dict(learned)
    vals = list(shuffled.values())
    rng.shuffle(vals)
    shuffled = {role: vals[i % len(vals)] for i, role in enumerate(shuffled)}
    rr_iter = 0

    for _, row in llm.sort_values(["start_time", "node_id"]).iterrows():
        sid = str(row["session_id"])
        origins.setdefault(sid, session_origin(sid, wc.grid_n, rng))
        origin = origins[sid]
        node = str(row["node_id"])
        role = str(row.get("role", "unknown"))
        parents = _read_json_list(row.get("parent_node_ids", "[]"))
        parent_region = regions.get(parents[0], origin) if parents else origin
        if placement == "random":
            region = (rng.randrange(wc.grid_n), rng.randrange(wc.grid_n))
        elif placement == "load_balance":
            region = (rr_iter % wc.grid_n, (rr_iter // wc.grid_n) % wc.grid_n)
            rr_iter += 1
        elif placement == "role_fixed":
            dx, dy = fixed.get(role, (0, 0))
            region = clamp((origin[0] + dx, origin[1] + dy), wc.grid_n)
        elif placement == "role_shuffled":
            dx, dy = shuffled.get(role, (0, 0))
            region = clamp((origin[0] + dx, origin[1] + dy), wc.grid_n)
        elif placement == "role_learned":
            if rng.random() <= role_accuracy:
                dx, dy = learned.get(role, (0, 0))
                region = clamp((origin[0] + dx, origin[1] + dy), wc.grid_n)
            else:
                region = parent_region
        elif placement == "oracle":
            region = parent_region
        else:
            offsets = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)]
            dx, dy = offsets[(loads[origin] + len(parents)) % len(offsets)]
            region = clamp((origin[0] + dx, origin[1] + dy), wc.grid_n)
        regions[node] = region
        loads[region] += 1
    return regions


def policy_features(policy: str) -> dict[str, Any]:
    if policy == "Random":
        return {"placement": "random"}
    if policy == "Load-balance-only":
        return {"placement": "load_balance"}
    if policy == "Oracle":
        return {"placement": "oracle", "oracle": True, "toolgap": True}
    features: dict[str, Any] = {"placement": "session"}
    if policy in {"WaferAgent-role-learned", "WaferAgent-toolgap-role", "WaferAgent-full-old", "WaferAgent-full-adaptive"}:
        features["placement"] = "role_learned"
    if policy in {"WaferAgent-toolgap", "WaferAgent-toolgap-role", "WaferAgent-full-old", "WaferAgent-full-adaptive"}:
        features["toolgap"] = True
    if policy in {"Prefix-cache-only", "WaferAgent-prefix-old", "WaferAgent-full-old"}:
        features["prefix_old"] = True
    if policy in {"WaferAgent-prefix-adaptive", "WaferAgent-full-adaptive"}:
        features["prefix_adaptive"] = True
    if policy == "Single-home":
        features["single_home"] = True
    if policy == "Replicate-all":
        features["replicate_all"] = True
    return features


def _fanout_maps(fan: pd.DataFrame, kv: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
    fan_by_parent: dict[str, int] = defaultdict(lambda: 1)
    kind_by_parent: dict[str, str] = {}
    if not fan.empty:
        for _, row in fan.iterrows():
            p = str(row["parent_node_id"])
            fan_by_parent[p] = max(int(fan_by_parent[p]), int(row.get("fanout_degree", 1)))
            kind_by_parent[p] = str(row.get("fanout_kind", "unknown"))
    child_counts = kv.groupby("parent_node_id")["child_node_id"].nunique().to_dict() if not kv.empty else {}
    for p, c in child_counts.items():
        fan_by_parent[str(p)] = max(int(fan_by_parent[str(p)]), int(c))
    return dict(fan_by_parent), {p: int(v) for p, v in child_counts.items()}


def _expected_reuse(fanout: int, is_critical: bool, mode: str) -> float:
    if mode == "oracle":
        return max(1.0, float(fanout) * (1.75 if is_critical else 1.0))
    if mode == "critical_path_weighted":
        return max(1.0, float(fanout) * (1.25 if is_critical else 0.75))
    return max(1.0, float(fanout))


def _empty_admission_stats() -> Counter[str]:
    return Counter(
        {
            "prefix_candidates": 0,
            "accepted_edges": 0,
            "accepted_replicas": 0,
            "no_copy_edges": 0,
            "one_replica_edges": 0,
            "two_replica_edges": 0,
            "four_replica_edges": 0,
            "rejected_due_sram": 0,
            "rejected_due_hotspot": 0,
            "rejected_due_low_fanout_reuse": 0,
            "rejected_due_cost": 0,
        }
    )


def _admit_prefix(
    *,
    bytes_: float,
    distance: int,
    fanout: int,
    is_critical: bool,
    source: tuple[int, int],
    target: tuple[int, int],
    wc: WaferConfig,
    ac: AdmissionConfig,
    sram: Counter[tuple[int, int]],
    link_bytes: Counter[tuple[tuple[int, int], tuple[int, int]]],
    base_compute_ms: float,
    stats: Counter[str],
) -> tuple[int, str]:
    stats["prefix_candidates"] += 1
    if distance <= 0 or fanout < ac.min_fanout_for_replication or ac.max_prefix_replicas <= 0:
        stats["rejected_due_low_fanout_reuse"] += 1
        stats["no_copy_edges"] += 1
        return 0, "low_fanout_reuse"

    expected_reuse = _expected_reuse(fanout, is_critical, ac.expected_reuse_mode)
    if expected_reuse <= 1.0:
        stats["rejected_due_low_fanout_reuse"] += 1
        stats["no_copy_edges"] += 1
        return 0, "low_fanout_reuse"

    replica_count = min(ac.max_prefix_replicas, max(1, fanout - 1))
    projected_sram = sram[target] + bytes_ * replica_count
    projected_sram_ratio = projected_sram / max(wc.region_sram_bytes, 1.0)
    if projected_sram_ratio > ac.sram_admission_threshold:
        stats["rejected_due_sram"] += 1
        stats["no_copy_edges"] += 1
        return 0, "sram"

    copy_traffic = bytes_ * distance * replica_count * wc.replication_cost_factor
    projected_max_link = 0.0
    links = path_links(source, target)
    per_link = copy_traffic / max(distance, 1)
    for link in links:
        projected_max_link = max(projected_max_link, link_bytes[link] + per_link)
    link_capacity = wc.link_bandwidth_bytes_per_ms * max(base_compute_ms, 1.0)
    projected_hotspot = projected_max_link / max(link_capacity, 1.0)
    if projected_hotspot > ac.hotspot_admission_threshold:
        stats["rejected_due_hotspot"] += 1
        stats["no_copy_edges"] += 1
        return 0, "hotspot"

    remote_read_cost = bytes_ * distance * fanout * expected_reuse
    copy_cost = copy_traffic * ac.copy_cost_multiplier
    sram_over = max(0.0, projected_sram_ratio - 1.0)
    sram_penalty = sram_over * wc.sram_pressure_penalty * wc.region_sram_bytes
    hotspot_penalty = projected_hotspot * wc.hotspot_penalty * bytes_ * ac.hotspot_multiplier
    threshold = (copy_cost + sram_penalty + hotspot_penalty) * ac.benefit_multiplier
    if remote_read_cost > threshold:
        stats["accepted_edges"] += 1
        stats["accepted_replicas"] += replica_count
        if replica_count <= 1:
            stats["one_replica_edges"] += 1
        elif replica_count == 2:
            stats["two_replica_edges"] += 1
        else:
            stats["four_replica_edges"] += 1
        return replica_count, "accepted"

    stats["rejected_due_cost"] += 1
    stats["no_copy_edges"] += 1
    return 0, "cost"


def replay(
    inputs: dict[str, pd.DataFrame],
    wc: WaferConfig,
    policy: str,
    seed: int,
    admission: AdmissionConfig | None = None,
    role_accuracy: float | None = None,
    ablation_features: dict[str, Any] | None = None,
    scope: str = "natural",
) -> dict[str, Any]:
    llm = inputs["llm"].copy()
    kv = inputs["kv"].copy()
    gaps = inputs["gaps"].copy()
    fan = inputs["fan"].copy()
    features = dict(ablation_features or policy_features(policy))
    ac = admission or AdmissionConfig()
    acc = float(role_accuracy if role_accuracy is not None else wc.role_prediction_accuracy)
    regions = assign_regions(llm, kv, wc, str(features.get("placement", "session")), seed, acc)

    fan_by_parent, child_count_by_parent = _fanout_maps(fan, kv)
    gap_by_next = {}
    for _, row in gaps.iterrows():
        gap_by_next[str(row.get("next_llm_node_id"))] = float(row.get("tool_gap_ms", 0.0))

    compute_ms = 0.0
    for _, row in llm.iterrows():
        compute_ms += float(row.get("input_tokens", 0)) / wc.prefill_tokens_per_ms
        compute_ms += float(row.get("output_tokens", 0)) / wc.decode_tokens_per_ms

    sram: Counter[tuple[int, int]] = Counter()
    for _, row in llm.iterrows():
        node = str(row["node_id"])
        if node in regions:
            sram[regions[node]] += int(float(row.get("kv_bytes_estimated", 0)))

    link_bytes: Counter[tuple[tuple[int, int], tuple[int, int]]] = Counter()
    stats = _empty_admission_stats()
    traffic = 0.0
    movement_ms = 0.0
    hidden_ms = 0.0

    for _, edge in kv.iterrows():
        parent = str(edge["parent_node_id"])
        child = str(edge["child_node_id"])
        if parent not in regions or child not in regions:
            continue
        source = regions[parent]
        target = regions[child]
        d = dist(source, target)
        if features.get("oracle"):
            d = min(d, 1)
        bytes_ = float(edge.get("kv_bytes", 0))
        fanout = max(1, fan_by_parent.get(parent, child_count_by_parent.get(parent, 1)))
        is_critical = bool(edge.get("is_on_critical_path", False))
        replicas = 0
        decision = "no_prefix"

        if features.get("single_home"):
            edge_traffic = bytes_ * d * fanout
        elif features.get("replicate_all"):
            replicas = max(1, fanout - 1)
            edge_traffic = bytes_ * d * replicas * wc.replication_cost_factor
            sram[target] += int(bytes_ * replicas)
        elif features.get("prefix_old") and fanout > 1:
            replicas = min(max(1, fanout - 1), 2)
            edge_traffic = bytes_ * d * replicas * wc.replication_cost_factor
            sram[target] += int(bytes_ * replicas)
        elif features.get("prefix_adaptive") and fanout > 1:
            replicas, decision = _admit_prefix(
                bytes_=bytes_,
                distance=d,
                fanout=fanout,
                is_critical=is_critical,
                source=source,
                target=target,
                wc=wc,
                ac=ac,
                sram=sram,
                link_bytes=link_bytes,
                base_compute_ms=compute_ms,
                stats=stats,
            )
            if replicas > 0:
                edge_traffic = bytes_ * d * replicas * wc.replication_cost_factor
                sram[target] += int(bytes_ * replicas)
            else:
                edge_traffic = bytes_ * d
        else:
            edge_traffic = bytes_ * d

        traffic += edge_traffic
        move_ms = edge_traffic / max(wc.link_bandwidth_bytes_per_ms, 1.0)
        if features.get("toolgap"):
            hidden_ms += min(move_ms, gap_by_next.get(child, 0.0))
        movement_ms += move_ms * wc.remote_stall_factor
        if d > 0:
            per_link = edge_traffic / d
            for link in path_links(source, target):
                link_bytes[link] += per_link

    max_sram = max(sram.values()) if sram else 0.0
    sram_pressure = max_sram / max(wc.region_sram_bytes, 1.0)
    max_link = max(link_bytes.values()) if link_bytes else 0.0
    raw_latency = compute_ms + max(0.0, movement_ms - hidden_ms * wc.migration_cost_factor)
    hotspot_penalty = wc.hotspot_penalty * max_link / max(wc.link_bandwidth_bytes_per_ms * max(raw_latency, 1.0), 1.0)
    sram_penalty = wc.sram_pressure_penalty * max(0.0, sram_pressure - 1.0)
    task_latency = raw_latency * (1.0 + hotspot_penalty + sram_penalty)
    max_link_util = max_link / max(wc.link_bandwidth_bytes_per_ms * max(task_latency, 1.0), 1.0)

    row = {
        "scope": scope,
        "policy": policy,
        "admission_mode": ac.mode if features.get("prefix_adaptive") else "none",
        "max_prefix_replicas": ac.max_prefix_replicas if features.get("prefix_adaptive") else 0,
        "min_fanout_for_replication": ac.min_fanout_for_replication if features.get("prefix_adaptive") else 0,
        "sram_admission_threshold": ac.sram_admission_threshold if features.get("prefix_adaptive") else 0.0,
        "hotspot_admission_threshold": ac.hotspot_admission_threshold if features.get("prefix_adaptive") else 0.0,
        "expected_reuse_mode": ac.expected_reuse_mode if features.get("prefix_adaptive") else "none",
        "grid": f"{wc.grid_n}x{wc.grid_n}",
        "grid_n": wc.grid_n,
        "seed": seed,
        "region_sram_gb": wc.region_sram_gb,
        "link_bandwidth_GBps": wc.link_bandwidth_GBps,
        "role_prediction_accuracy": acc,
        "compute_ms": compute_ms,
        "movement_ms": movement_ms,
        "hidden_migration_ms": hidden_ms,
        "task_latency_ms": task_latency,
        "hop_weighted_kv_traffic_bytes": traffic,
        "max_link_utilization": max_link_util,
        "sram_pressure": sram_pressure,
        "max_region_sram_bytes": max_sram,
    }
    for key, value in stats.items():
        row[key] = int(value)
    return row


def _main_wc(cfg: dict[str, Any]) -> WaferConfig:
    return WaferConfig.from_config(
        cfg,
        grid_n=int(cfg["wafer"].get("main_grid_size", 16)),
        region_sram_gb=float(cfg["wafer"].get("main_region_sram_gb", 16)),
        link_bandwidth_GBps=float(cfg["wafer"].get("main_link_bandwidth_GBps", 512)),
        role_prediction_accuracy=float(cfg["wafer"].get("main_role_prediction_accuracy", 0.75)),
    )


def _seeds(cfg: dict[str, Any]) -> list[int]:
    return [int(x) for x in cfg.get("wafer", {}).get("seeds", [0, 1, 2, 3, 4])]


def run_policy_table(cfg: dict[str, Any], scope: str) -> pd.DataFrame:
    inputs = load_inputs(scope)
    wc = _main_wc(cfg)
    seeds = _seeds(cfg)
    rows: list[dict[str, Any]] = []
    for policy in MAIN_POLICIES:
        modes = ["conservative", "balanced", "aggressive"] if "adaptive" in policy else ["none"]
        for mode in modes:
            ac = AdmissionConfig.from_config(cfg, mode=mode)
            for seed in seeds:
                rows.append(replay(inputs, wc, policy, seed, admission=ac, scope=scope))
    return pd.DataFrame(rows)


def ablation_tables(cfg: dict[str, Any], scope: str = "natural") -> tuple[pd.DataFrame, pd.DataFrame]:
    inputs = load_inputs(scope)
    wc = _main_wc(cfg)
    seeds = _seeds(cfg)
    ac = AdmissionConfig.from_config(cfg, mode="balanced")
    adaptive = [
        ("Baseline", {"placement": "session"}),
        ("+adaptive-prefix", {"placement": "session", "prefix_adaptive": True}),
        ("+tool-gap", {"placement": "session", "prefix_adaptive": True, "toolgap": True}),
        ("+learned-role", {"placement": "role_learned", "prefix_adaptive": True, "toolgap": True}),
        ("Full-adaptive", {"placement": "role_learned", "prefix_adaptive": True, "toolgap": True}),
    ]
    old = [
        ("Baseline", {"placement": "session"}),
        ("+old-prefix", {"placement": "session", "prefix_old": True}),
        ("+tool-gap", {"placement": "session", "prefix_old": True, "toolgap": True}),
        ("+learned-role", {"placement": "role_learned", "prefix_old": True, "toolgap": True}),
        ("Full-old", {"placement": "role_learned", "prefix_old": True, "toolgap": True}),
    ]

    def run(rowspec: list[tuple[str, dict[str, Any]]], path_name: str) -> pd.DataFrame:
        rows = []
        for step, features in rowspec:
            for seed in seeds:
                r = replay(inputs, wc, f"Ablation-{step}", seed, admission=ac, ablation_features=features, scope=scope)
                r["ablation_path"] = path_name
                r["step"] = step
                rows.append(r)
        return pd.DataFrame(rows)

    return run(adaptive, "adaptive"), run(old, "old_prefix")


def sensitivity_tables(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    inputs = load_inputs("natural")
    seeds = _seeds(cfg)
    adm_cfg = cfg.get("prefix_admission", {})
    wafer = cfg.get("wafer", {})
    adaptive_rows: list[dict[str, Any]] = []
    toolgap_role_rows: list[dict[str, Any]] = []

    for mode in ["conservative", "balanced", "aggressive"]:
        ac = AdmissionConfig.from_config(cfg, mode=mode)
        wc = _main_wc(cfg)
        for policy in ["WaferAgent-prefix-adaptive", "WaferAgent-full-adaptive"]:
            for seed in seeds:
                r = replay(inputs, wc, policy, seed, admission=ac, scope="natural")
                r["sensitivity_axis"] = "admission_mode"
                r["sensitivity_value"] = mode
                adaptive_rows.append(r)

    for max_rep in adm_cfg.get("max_prefix_replicas", [0, 1, 2, 4]):
        ac = AdmissionConfig.from_config(cfg, mode="balanced", max_prefix_replicas=max_rep)
        wc = _main_wc(cfg)
        for seed in seeds:
            r = replay(inputs, wc, "WaferAgent-full-adaptive", seed, admission=ac, scope="natural")
            r["sensitivity_axis"] = "max_prefix_replicas"
            r["sensitivity_value"] = max_rep
            adaptive_rows.append(r)

    for threshold in adm_cfg.get("sram_admission_threshold", [0.6, 0.8, 1.0]):
        ac = AdmissionConfig.from_config(cfg, mode="balanced", sram_admission_threshold=threshold)
        wc = _main_wc(cfg)
        for seed in seeds:
            r = replay(inputs, wc, "WaferAgent-full-adaptive", seed, admission=ac, scope="natural")
            r["sensitivity_axis"] = "sram_admission_threshold"
            r["sensitivity_value"] = threshold
            adaptive_rows.append(r)

    for bw in wafer.get("link_bandwidth_GBps", [64, 128, 256, 512]):
        wc = WaferConfig.from_config(cfg, link_bandwidth_GBps=bw)
        ac = AdmissionConfig.from_config(cfg, mode="balanced")
        for policy in ["Session-local", "WaferAgent-full-old", "WaferAgent-full-adaptive"]:
            for seed in seeds:
                r = replay(inputs, wc, policy, seed, admission=ac, scope="natural")
                r["sensitivity_axis"] = "link_bandwidth_GBps"
                r["sensitivity_value"] = bw
                adaptive_rows.append(r)

    for sram in wafer.get("region_sram_gb", [4, 8, 16]):
        wc = WaferConfig.from_config(cfg, region_sram_gb=sram)
        ac = AdmissionConfig.from_config(cfg, mode="balanced")
        for policy in ["Session-local", "WaferAgent-full-old", "WaferAgent-full-adaptive"]:
            for seed in seeds:
                r = replay(inputs, wc, policy, seed, admission=ac, scope="natural")
                r["sensitivity_axis"] = "region_sram_gb"
                r["sensitivity_value"] = sram
                adaptive_rows.append(r)

    for acc in wafer.get("role_prediction_accuracy", [0.25, 0.5, 0.75, 0.9, 1.0]):
        wc = WaferConfig.from_config(cfg, role_prediction_accuracy=acc)
        ac = AdmissionConfig.from_config(cfg, mode="balanced")
        for policy in ["Session-local", "WaferAgent-toolgap", "WaferAgent-role-learned", "WaferAgent-toolgap-role", "WaferAgent-full-adaptive"]:
            for seed in seeds:
                r = replay(inputs, wc, policy, seed, admission=ac, role_accuracy=float(acc), scope="natural")
                r["sensitivity_axis"] = "role_prediction_accuracy"
                r["sensitivity_value"] = acc
                toolgap_role_rows.append(r)

    return pd.DataFrame(adaptive_rows), pd.DataFrame(toolgap_role_rows)


def run_round3_replay(cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    natural = run_policy_table(cfg, "natural")
    all_rows = run_policy_table(cfg, "all")
    adaptive_abl, old_abl = ablation_tables(cfg, "natural")
    sens_adaptive, sens_toolgap_role = sensitivity_tables(cfg)
    role_natural = recompute_role_transitions(load_inputs("natural")["kv"])

    natural.to_csv(ROOT / "wafer_replay_natural.csv", index=False)
    all_rows.to_csv(ROOT / "wafer_replay_all.csv", index=False)
    adaptive_abl.to_csv(ROOT / "ablation_adaptive.csv", index=False)
    old_abl.to_csv(ROOT / "ablation_old_prefix.csv", index=False)
    sens_adaptive.to_csv(ROOT / "sensitivity_adaptive_prefix.csv", index=False)
    sens_toolgap_role.to_csv(ROOT / "sensitivity_toolgap_role.csv", index=False)
    role_natural.to_csv(ROOT / "role_transitions_natural_recomputed.csv", index=False)
    admission = pd.concat(
        [
            natural[natural["policy"].str.contains("adaptive", regex=False)],
            sens_adaptive[sens_adaptive["policy"].str.contains("adaptive", regex=False)],
        ],
        ignore_index=True,
    )
    admission.to_csv(ROOT / "admission_decisions.csv", index=False)
    return {
        "natural": natural,
        "all": all_rows,
        "ablation_adaptive": adaptive_abl,
        "ablation_old": old_abl,
        "sensitivity_adaptive": sens_adaptive,
        "sensitivity_toolgap_role": sens_toolgap_role,
        "role_natural": role_natural,
        "admission": admission,
    }
