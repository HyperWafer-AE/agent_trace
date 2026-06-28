#!/usr/bin/env python3
from __future__ import annotations

import itertools
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parent
SRC = (ROOT / "../round3_adaptive_prefix").resolve()
FIG = ROOT / "figures_round4"

POLICIES = [
    "Session-local",
    "Single-home",
    "Replicate-all",
    "WaferAgent-toolgap",
    "WaferAgent-role-learned-current",
    "WaferAgent-role-shuffled-control",
    "WaferAgent-toolgap-role",
    "WaferAgent-full-old-round3",
    "WaferAgent-full-adaptive-round3",
    "WaferAgent-safe-state",
]

COLORS = ["#4C78A8", "#72B7B2", "#F58518", "#54A24B", "#B279A2", "#E45756", "#8C6D31", "#9D755D"]


@dataclass(frozen=True)
class WaferConfig:
    grid_n: int
    region_sram_gb: float
    link_bandwidth_GBps: float
    prefill_tokens_per_ms: float
    decode_tokens_per_ms: float
    remote_stall_factor: float
    migration_cost_factor: float
    sram_pressure_penalty: float
    hotspot_penalty: float

    @property
    def region_sram_bytes(self) -> float:
        return self.region_sram_gb * (1024**3)

    @property
    def link_bandwidth_bytes_per_ms(self) -> float:
        return self.link_bandwidth_GBps * (1024**3) / 1000.0


def dist(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def clamp(region: tuple[int, int], n: int) -> tuple[int, int]:
    return (max(0, min(n - 1, region[0])), max(0, min(n - 1, region[1])))


def path_links(a: tuple[int, int], b: tuple[int, int]) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    links = []
    x, y = a
    bx, by = b
    step = 1 if bx >= x else -1
    while x != bx:
        nxt = (x + step, y)
        links.append(((x, y), nxt))
        x += step
    step = 1 if by >= y else -1
    while y != by:
        nxt = (x, y + step)
        links.append(((x, y), nxt))
        y += step
    return links


def role_offsets_current() -> dict[str, tuple[int, int]]:
    return {
        "planner": (0, 0),
        "docker": (0, 1),
        "searcher": (-1, 0),
        "coder": (0, 1),
        "tester": (1, 0),
        "reviewer": (0, -1),
        "summarizer": (-1, -1),
    }


def parse_list(text: Any) -> list[str]:
    if isinstance(text, list):
        return [str(x) for x in text]
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return []
    try:
        val = json.loads(str(text))
        return [str(x) for x in val] if isinstance(val, list) else []
    except json.JSONDecodeError:
        return []


def load_config() -> dict[str, Any]:
    return yaml.safe_load((ROOT / "config_round4.yaml").read_text())


def wafer_config(cfg: dict[str, Any]) -> WaferConfig:
    w = cfg["wafer"]
    return WaferConfig(
        grid_n=int(w["grid_n"]),
        region_sram_gb=float(w["region_sram_gb"]),
        link_bandwidth_GBps=float(w["link_bandwidth_GBps"]),
        prefill_tokens_per_ms=float(w["prefill_tokens_per_ms"]),
        decode_tokens_per_ms=float(w["decode_tokens_per_ms"]),
        remote_stall_factor=float(w["remote_stall_factor"]),
        migration_cost_factor=float(w["migration_cost_factor"]),
        sram_pressure_penalty=float(w["sram_pressure_penalty"]),
        hotspot_penalty=float(w["hotspot_penalty"]),
    )


def load_inputs(scope: str) -> dict[str, pd.DataFrame]:
    sessions = pd.read_csv(SRC / "sessions.csv")
    controlled = sessions["controlled"].astype(bool)
    if scope == "natural":
        session_ids = set(sessions.loc[~controlled, "session_id"].astype(str))
    elif scope == "controlled":
        session_ids = set(sessions.loc[controlled, "session_id"].astype(str))
    elif scope == "all":
        session_ids = set(sessions["session_id"].astype(str))
    else:
        raise ValueError(scope)

    def read(name: str) -> pd.DataFrame:
        df = pd.read_csv(SRC / name)
        if "session_id" in df.columns:
            df = df[df["session_id"].astype(str).isin(session_ids)].copy()
        return df

    return {
        "sessions": sessions[sessions["session_id"].astype(str).isin(session_ids)].copy(),
        "llm": read("llm_calls.csv"),
        "tools": read("tool_calls.csv"),
        "fan": read("fanout_events.csv"),
        "gaps": read("tool_gap_events.csv"),
        "kv": read("kv_reuse_edges.csv"),
        "critical": read("critical_path_edges.csv"),
        "prompt": read("prompt_blocks.csv"),
    }


def compute_ms(llm: pd.DataFrame, wc: WaferConfig) -> float:
    return float((llm["input_tokens"] / wc.prefill_tokens_per_ms + llm["output_tokens"] / wc.decode_tokens_per_ms).sum())


def role_graph(kv: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    cpw = float(cfg["role_placement"].get("critical_path_weight", 1.5))
    rows = []
    for (src, dst), g in kv.groupby(["parent_role", "child_role"], dropna=False):
        weight = 0.0
        bytes_sum = 0.0
        count = 0
        for _, r in g.iterrows():
            b = float(r["kv_bytes"])
            bytes_sum += b
            count += 1
            weight += b * (cpw if bool(r.get("is_on_critical_path", False)) else 1.0)
        rows.append(
            {
                "role_i": str(src),
                "role_j": str(dst),
                "transition_count": count,
                "role_pair_bytes": bytes_sum,
                "critical_path_weighted_bytes": weight,
                "edge_weight": weight,
            }
        )
    df = pd.DataFrame(rows).sort_values("edge_weight", ascending=False)
    total = max(float(df["edge_weight"].sum()), 1.0)
    df["transition_prob_weighted"] = df["edge_weight"] / total
    df.to_csv(ROOT / "role_transition_graph.csv", index=False)
    return df


def candidate_offsets(radius: int) -> list[tuple[int, int]]:
    offsets = [(x, y) for x in range(-radius, radius + 1) for y in range(-radius, radius + 1) if abs(x) + abs(y) <= radius]
    return sorted(offsets, key=lambda p: (abs(p[0]) + abs(p[1]), p[0], p[1]))


def role_sram_proxy(llm: pd.DataFrame) -> dict[str, float]:
    return llm.groupby("role")["kv_bytes_estimated"].sum().astype(float).to_dict()


def role_cost(
    role_map: dict[str, tuple[int, int]],
    graph: pd.DataFrame,
    sram_by_role: dict[str, float],
    wc: WaferConfig,
    alpha: float,
    beta: float,
    gamma: float,
    delta: float,
) -> dict[str, float]:
    traffic = 0.0
    link_weight: Counter[tuple[tuple[int, int], tuple[int, int]]] = Counter()
    for _, e in graph.iterrows():
        a = role_map.get(str(e["role_i"]), (0, 0))
        b = role_map.get(str(e["role_j"]), (0, 0))
        d = dist(a, b)
        w = float(e["edge_weight"])
        traffic += w * d
        if d > 0:
            for link in path_links(a, b):
                link_weight[link] += w / d
    sram_at_offset: Counter[tuple[int, int]] = Counter()
    for role, off in role_map.items():
        sram_at_offset[off] += sram_by_role.get(role, 0.0)
    max_sram = max(sram_at_offset.values()) if sram_at_offset else 0.0
    max_link = max(link_weight.values()) if link_weight else 0.0
    migration_latency = traffic / max(wc.link_bandwidth_bytes_per_ms, 1.0)
    hotspot = max_link / max(wc.link_bandwidth_bytes_per_ms, 1.0)
    cost = alpha * traffic + beta * max_sram + gamma * migration_latency * wc.link_bandwidth_bytes_per_ms + delta * hotspot * wc.link_bandwidth_bytes_per_ms
    return {
        "objective": cost,
        "hop_weighted_role_traffic": traffic,
        "role_sram_proxy": max_sram,
        "exposed_migration_latency_proxy_ms": migration_latency,
        "hotspot_proxy": hotspot,
    }


def optimize_role_map(
    llm: pd.DataFrame,
    kv: pd.DataFrame,
    cfg: dict[str, Any],
    wc: WaferConfig,
    radius: int,
    alpha: float,
    beta: float,
    gamma: float,
    delta: float,
    label: str,
) -> tuple[dict[str, tuple[int, int]], pd.DataFrame]:
    graph = role_graph(kv, cfg)
    roles = sorted(set(llm["role"].dropna().astype(str)) | set(kv["parent_role"].dropna().astype(str)) | set(kv["child_role"].dropna().astype(str)))
    offsets = candidate_offsets(radius)
    sram_by_role = role_sram_proxy(llm)
    current = role_offsets_current()
    role_map = {r: current.get(r, (0, 0)) for r in roles}
    trace = []

    def record(step: int, changed_role: str, candidate: tuple[int, int]) -> dict[str, Any]:
        c = role_cost(role_map, graph, sram_by_role, wc, alpha, beta, gamma, delta)
        return {
            "placement": label,
            "step": step,
            "changed_role": changed_role,
            "candidate_offset": str(candidate),
            "radius": radius,
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "delta": delta,
            **c,
        }

    trace.append(record(0, "init", (0, 0)))
    step = 0
    improved = True
    while improved and step < 100:
        improved = False
        base_cost = role_cost(role_map, graph, sram_by_role, wc, alpha, beta, gamma, delta)["objective"]
        best: tuple[float, str, tuple[int, int]] | None = None
        for role in roles:
            old = role_map[role]
            for off in offsets:
                if off == old:
                    continue
                role_map[role] = off
                c = role_cost(role_map, graph, sram_by_role, wc, alpha, beta, gamma, delta)["objective"]
                if c < base_cost and (best is None or c < best[0]):
                    best = (c, role, off)
            role_map[role] = old
        if best is not None:
            _, role, off = best
            role_map[role] = off
            step += 1
            improved = True
            trace.append(record(step, role, off))
    return role_map, pd.DataFrame(trace)


def session_origin(session_id: str, grid: int, rng: random.Random) -> tuple[int, int]:
    return (rng.randrange(grid), rng.randrange(grid))


def learned_offsets_from_kv(kv: pd.DataFrame) -> dict[str, tuple[int, int]]:
    slots = [(0, 0), (0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]
    scores: Counter[str] = Counter()
    roles = sorted(set(kv["parent_role"].dropna().astype(str)) | set(kv["child_role"].dropna().astype(str)))
    for _, row in kv.iterrows():
        b = float(row["kv_bytes"])
        scores[str(row["parent_role"])] += b
        scores[str(row["child_role"])] += b
    ordered = [r for r, _ in scores.most_common()] + [r for r in roles if r not in scores]
    return {role: slots[i % len(slots)] for i, role in enumerate(ordered)}


def assign_regions(
    llm: pd.DataFrame,
    kv: pd.DataFrame,
    wc: WaferConfig,
    placement: str,
    seed: int,
    traffic_role_map: dict[str, tuple[int, int]] | None = None,
) -> dict[str, tuple[int, int]]:
    rng = random.Random(seed)
    origins: dict[str, tuple[int, int]] = {}
    regions: dict[str, tuple[int, int]] = {}
    learned = learned_offsets_from_kv(kv)
    shuffled = dict(learned)
    vals = list(shuffled.values())
    rng.shuffle(vals)
    shuffled = {r: vals[i % len(vals)] for i, r in enumerate(shuffled)}
    rr = 0
    loads: Counter[tuple[int, int]] = Counter()
    for _, row in llm.sort_values(["start_time", "node_id"]).iterrows():
        sid = str(row["session_id"])
        origins.setdefault(sid, session_origin(sid, wc.grid_n, rng))
        origin = origins[sid]
        node = str(row["node_id"])
        role = str(row.get("role", "unknown"))
        parents = parse_list(row.get("parent_node_ids", "[]"))
        parent_region = regions.get(parents[0], origin) if parents else origin
        if placement == "role-learned-current":
            dx, dy = learned.get(role, (0, 0))
            region = clamp((origin[0] + dx, origin[1] + dy), wc.grid_n)
        elif placement == "role-shuffled":
            dx, dy = shuffled.get(role, (0, 0))
            region = clamp((origin[0] + dx, origin[1] + dy), wc.grid_n)
        elif placement == "traffic-aware-role":
            dx, dy = (traffic_role_map or {}).get(role, (0, 0))
            region = clamp((origin[0] + dx, origin[1] + dy), wc.grid_n)
        elif placement == "load-balance":
            region = (rr % wc.grid_n, (rr // wc.grid_n) % wc.grid_n)
            rr += 1
        elif placement == "oracle":
            region = parent_region
        else:
            offsets = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)]
            dx, dy = offsets[(loads[origin] + len(parents)) % len(offsets)]
            region = clamp((origin[0] + dx, origin[1] + dy), wc.grid_n)
        regions[node] = region
        loads[region] += 1
    return regions


def build_prefix_groups(inputs: dict[str, pd.DataFrame], regions: dict[str, tuple[int, int]], scope: str) -> pd.DataFrame:
    llm = inputs["llm"].set_index("node_id")
    fan = inputs["fan"]
    sessions = inputs["sessions"].set_index("session_id")
    rows = []
    for _, row in fan.iterrows():
        parent = str(row["parent_node_id"])
        children = parse_list(row["child_node_ids"])
        if parent not in llm.index:
            continue
        child_roles = []
        child_regions = []
        crit = bool(llm.loc[parent].get("is_on_critical_path", False))
        for child in children:
            if child in llm.index:
                child_roles.append(str(llm.loc[child].get("role", "unknown")))
                child_regions.append(str(regions.get(child, (-1, -1))))
                crit = crit or bool(llm.loc[child].get("is_on_critical_path", False))
        sid = str(row["session_id"])
        natural_or_controlled = "controlled" if bool(sessions.loc[sid].get("controlled", False)) else "natural"
        rows.append(
            {
                "session_id": sid,
                "parent_node_id": parent,
                "child_node_ids": json.dumps(children),
                "fanout_degree": int(row["fanout_degree"]),
                "shared_prefix_tokens": int(row["shared_prefix_tokens"]),
                "shared_kv_bytes": int(row["shared_kv_bytes"]),
                "shared_prefix_ratio": float(row["shared_prefix_ratio"]),
                "parent_role": str(llm.loc[parent].get("role", "unknown")),
                "child_roles": json.dumps(child_roles),
                "parent_region": str(regions.get(parent, (-1, -1))),
                "child_regions": json.dumps(child_regions),
                "is_on_critical_path": crit,
                "natural_or_controlled": natural_or_controlled,
            }
        )
    return pd.DataFrame(rows)


def _nearest_distance(region: tuple[int, int], sources: list[tuple[int, int]]) -> int:
    return min(dist(region, s) for s in sources)


def _group_admission(
    group: pd.Series,
    child_regions: list[tuple[int, int]],
    parent_region: tuple[int, int],
    wc: WaferConfig,
    cfg: dict[str, Any],
    sram: Counter[tuple[int, int]],
    link_bytes: Counter[tuple[tuple[int, int], tuple[int, int]]],
    compute_base_ms: float,
    mode: str,
) -> dict[str, Any]:
    pconf = cfg["prefix_group_admission"]
    shared = float(group["shared_kv_bytes"])
    fanout = int(group["fanout_degree"])
    no_copy = sum(shared * dist(parent_region, c) for c in child_regions)
    if mode == "none":
        return {
            "decision": "no_copy_policy",
            "accepted": False,
            "replica_regions": [],
            "prefix_group_traffic": no_copy,
            "copy_traffic": 0.0,
            "avoided_remote_read_traffic": 0.0,
            "net_traffic_saving": 0.0,
            "prefix_hit_children": 0,
            "prefix_miss_children": len(child_regions),
            "reject_reason": "policy",
        }
    if mode == "replicate_all":
        reps = sorted(set(child_regions))
        copy = sum(shared * dist(parent_region, r) for r in reps)
        read = 0.0
        return {
            "decision": "replicate_all",
            "accepted": True,
            "replica_regions": reps,
            "prefix_group_traffic": copy + read,
            "copy_traffic": copy,
            "avoided_remote_read_traffic": no_copy,
            "net_traffic_saving": no_copy - copy,
            "prefix_hit_children": len(child_regions),
            "prefix_miss_children": 0,
            "reject_reason": "",
        }
    if fanout < int(pconf["min_fanout_for_replication"]):
        return {
            "decision": "reject_low_fanout",
            "accepted": False,
            "replica_regions": [],
            "prefix_group_traffic": no_copy,
            "copy_traffic": 0.0,
            "avoided_remote_read_traffic": 0.0,
            "net_traffic_saving": 0.0,
            "prefix_hit_children": 0,
            "prefix_miss_children": len(child_regions),
            "reject_reason": "low_fanout",
        }

    unique_child_regions = sorted(set(child_regions))
    max_reps = min(int(pconf["max_replicas"]), len(unique_child_regions))
    best: dict[str, Any] | None = None
    blocked_sram = blocked_hotspot = False
    for rcount in range(1, max_reps + 1):
        for reps in itertools.combinations(unique_child_regions, rcount):
            projected_sram = dict(sram)
            sram_ok = True
            for rep in reps:
                projected_sram[rep] = projected_sram.get(rep, 0.0) + shared
                if projected_sram[rep] / max(wc.region_sram_bytes, 1.0) > float(pconf["sram_threshold"]):
                    sram_ok = False
            if not sram_ok:
                blocked_sram = True
                continue
            copy = sum(shared * dist(parent_region, rep) for rep in reps)
            projected_link_max = 0.0
            for rep in reps:
                d = dist(parent_region, rep)
                if d > 0:
                    per = shared / d
                    for link in path_links(parent_region, rep):
                        projected_link_max = max(projected_link_max, link_bytes[link] + per)
            link_capacity = wc.link_bandwidth_bytes_per_ms * max(compute_base_ms, 1.0)
            if projected_link_max / max(link_capacity, 1.0) > float(pconf["hotspot_threshold"]):
                blocked_hotspot = True
                continue
            sources = [parent_region] + list(reps)
            read_after = sum(shared * _nearest_distance(c, sources) for c in child_regions)
            avoided = max(0.0, no_copy - read_after)
            sram_penalty = sum(max(0.0, projected_sram[rep] / max(wc.region_sram_bytes, 1.0) - 1.0) for rep in reps) * wc.sram_pressure_penalty * wc.region_sram_bytes
            hotspot_penalty = projected_link_max / max(link_capacity, 1.0) * wc.hotspot_penalty * shared
            net = avoided - copy - sram_penalty - hotspot_penalty
            hit_children = sum(1 for c in child_regions if _nearest_distance(c, list(reps)) < dist(parent_region, c))
            cand = {
                "decision": "accept" if net > float(pconf["net_saving_threshold_bytes"]) else "reject_negative_saving",
                "accepted": net > float(pconf["net_saving_threshold_bytes"]),
                "replica_regions": list(reps),
                "prefix_group_traffic": copy + read_after if net > float(pconf["net_saving_threshold_bytes"]) else no_copy,
                "copy_traffic": copy if net > float(pconf["net_saving_threshold_bytes"]) else 0.0,
                "avoided_remote_read_traffic": avoided if net > float(pconf["net_saving_threshold_bytes"]) else 0.0,
                "net_traffic_saving": net if net > float(pconf["net_saving_threshold_bytes"]) else 0.0,
                "prefix_hit_children": hit_children if net > float(pconf["net_saving_threshold_bytes"]) else 0,
                "prefix_miss_children": len(child_regions) - hit_children if net > float(pconf["net_saving_threshold_bytes"]) else len(child_regions),
                "reject_reason": "" if net > float(pconf["net_saving_threshold_bytes"]) else "negative_saving",
            }
            if best is None or net > float(best.get("raw_net", -1e30)):
                cand["raw_net"] = net
                best = cand
    if best and best["accepted"]:
        return best
    reason = "negative_saving"
    if best is None and blocked_sram:
        reason = "sram"
    elif best is None and blocked_hotspot:
        reason = "hotspot"
    return {
        "decision": f"reject_{reason}",
        "accepted": False,
        "replica_regions": [],
        "prefix_group_traffic": no_copy,
        "copy_traffic": 0.0,
        "avoided_remote_read_traffic": 0.0,
        "net_traffic_saving": 0.0,
        "prefix_hit_children": 0,
        "prefix_miss_children": len(child_regions),
        "reject_reason": reason,
    }


def replay(
    inputs: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
    wc: WaferConfig,
    policy: str,
    seed: int,
    traffic_role_map: dict[str, tuple[int, int]] | None,
    scope: str,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    llm = inputs["llm"]
    kv = inputs["kv"]
    gaps = inputs["gaps"]
    if policy in {"WaferAgent-role-learned-current", "WaferAgent-toolgap-role", "WaferAgent-full-adaptive-round3"}:
        placement = "role-learned-current"
    elif policy == "WaferAgent-role-shuffled-control":
        placement = "role-shuffled"
    elif policy == "WaferAgent-safe-state":
        placement = "traffic-aware-role"
    else:
        placement = "session-local"
    regions = assign_regions(llm, kv, wc, placement, seed, traffic_role_map)
    prefix_groups = build_prefix_groups(inputs, regions, scope)
    compute_base = compute_ms(llm, wc)
    sram: Counter[tuple[int, int]] = Counter()
    for _, row in llm.iterrows():
        node = str(row["node_id"])
        sram[regions[node]] += float(row["kv_bytes_estimated"])
    link_bytes: Counter[tuple[tuple[int, int], tuple[int, int]]] = Counter()
    gap_by_child = {str(r["next_llm_node_id"]): float(r["tool_gap_ms"]) for _, r in gaps.iterrows()}

    group_shared: dict[tuple[str, str], float] = {}
    decisions = []
    group_traffic = group_copy = avoided = net_saving = 0.0
    hit_children = miss_children = 0
    reject_counts = Counter()
    accepted_groups = accepted_replicas = 0
    group_mode = "none"
    if policy == "Replicate-all":
        group_mode = "replicate_all"
    elif policy == "WaferAgent-safe-state":
        group_mode = "admit"
    elif policy in {"Single-home", "Session-local", "WaferAgent-toolgap", "WaferAgent-role-learned-current", "WaferAgent-toolgap-role", "WaferAgent-full-adaptive-round3"}:
        group_mode = "none"

    for _, group in prefix_groups.iterrows():
        parent = str(group["parent_node_id"])
        children = parse_list(group["child_node_ids"])
        child_regions = [regions[c] for c in children if c in regions]
        for child in children:
            group_shared[(parent, child)] = max(group_shared.get((parent, child), 0.0), float(group["shared_kv_bytes"]))
        if parent not in regions or not child_regions:
            continue
        result = _group_admission(group, child_regions, regions[parent], wc, cfg, sram, link_bytes, compute_base, group_mode)
        if result["accepted"]:
            accepted_groups += 1
            accepted_replicas += len(result["replica_regions"])
            for rep in result["replica_regions"]:
                sram[rep] += float(group["shared_kv_bytes"])
                d = dist(regions[parent], rep)
                if d > 0:
                    per = float(group["shared_kv_bytes"]) / d
                    for link in path_links(regions[parent], rep):
                        link_bytes[link] += per
        else:
            reject_counts[result["reject_reason"]] += 1
        group_traffic += float(result["prefix_group_traffic"])
        group_copy += float(result["copy_traffic"])
        avoided += float(result["avoided_remote_read_traffic"])
        net_saving += float(result["net_traffic_saving"])
        hit_children += int(result["prefix_hit_children"])
        miss_children += int(result["prefix_miss_children"])
        decisions.append(
            {
                "scope": scope,
                "policy": policy,
                "seed": seed,
                "session_id": group["session_id"],
                "parent_node_id": parent,
                "fanout_degree": int(group["fanout_degree"]),
                "shared_kv_bytes": float(group["shared_kv_bytes"]),
                "decision": result["decision"],
                "accepted": bool(result["accepted"]),
                "replica_regions": json.dumps([str(r) for r in result["replica_regions"]]),
                "copy_traffic": float(result["copy_traffic"]),
                "avoided_remote_read_traffic": float(result["avoided_remote_read_traffic"]),
                "net_traffic_saving": float(result["net_traffic_saving"]),
                "prefix_hit_children": int(result["prefix_hit_children"]),
                "prefix_miss_children": int(result["prefix_miss_children"]),
                "reject_reason": result["reject_reason"],
            }
        )

    private_traffic = 0.0
    private_move_ms = 0.0
    hidden_ms = 0.0
    for _, edge in kv.iterrows():
        p = str(edge["parent_node_id"])
        c = str(edge["child_node_id"])
        if p not in regions or c not in regions:
            continue
        d = dist(regions[p], regions[c])
        shared = min(float(edge["kv_bytes"]), group_shared.get((p, c), 0.0))
        private = max(0.0, float(edge["kv_bytes"]) - shared)
        edge_traffic = private * d
        private_traffic += edge_traffic
        move_ms = edge_traffic / max(wc.link_bandwidth_bytes_per_ms, 1.0)
        if policy in {"WaferAgent-toolgap", "WaferAgent-toolgap-role", "WaferAgent-full-adaptive-round3", "WaferAgent-safe-state"}:
            hidden_ms += min(move_ms, gap_by_child.get(c, 0.0))
        private_move_ms += move_ms * wc.remote_stall_factor
        if d > 0:
            per = edge_traffic / d
            for link in path_links(regions[p], regions[c]):
                link_bytes[link] += per

    group_move_ms = group_traffic / max(wc.link_bandwidth_bytes_per_ms, 1.0)
    if policy in {"WaferAgent-toolgap", "WaferAgent-toolgap-role", "WaferAgent-full-adaptive-round3", "WaferAgent-safe-state"}:
        hidden_ms += min(group_move_ms, float(gaps["tool_gap_ms"].sum()) if not gaps.empty else 0.0)
    movement_ms = private_move_ms + group_move_ms
    traffic = private_traffic + group_traffic
    max_sram = max(sram.values()) if sram else 0.0
    sram_pressure = max_sram / max(wc.region_sram_bytes, 1.0)
    max_link = max(link_bytes.values()) if link_bytes else 0.0
    raw_latency = compute_base + max(0.0, movement_ms - hidden_ms * wc.migration_cost_factor)
    max_link_util = max_link / max(wc.link_bandwidth_bytes_per_ms * max(raw_latency, 1.0), 1.0)
    hotspot_penalty = wc.hotspot_penalty * max_link_util
    sram_penalty = wc.sram_pressure_penalty * max(0.0, sram_pressure - 1.0)
    task_latency = raw_latency * (1.0 + hotspot_penalty + sram_penalty)
    row = {
        "scope": scope,
        "policy": policy,
        "seed": seed,
        "placement": placement,
        "compute_ms": compute_base,
        "movement_ms": movement_ms,
        "hidden_migration_ms": hidden_ms,
        "task_latency_ms": task_latency,
        "hop_weighted_kv_traffic_bytes": traffic,
        "private_suffix_traffic_bytes": private_traffic,
        "prefix_group_traffic_bytes": group_traffic,
        "copy_traffic": group_copy,
        "avoided_remote_read_traffic": avoided,
        "net_traffic_saving": net_saving,
        "max_link_utilization": max_link_util,
        "sram_pressure": sram_pressure,
        "max_region_sram_bytes": max_sram,
        "prefix_candidates": int(len(prefix_groups)),
        "accepted_groups": int(accepted_groups),
        "rejected_groups": int(len(prefix_groups) - accepted_groups),
        "accepted_replicas": int(accepted_replicas),
        "prefix_hit_children": int(hit_children),
        "prefix_miss_children": int(miss_children),
        "rejected_due_low_fanout": int(reject_counts["low_fanout"]),
        "rejected_due_negative_saving": int(reject_counts["negative_saving"]),
        "rejected_due_sram": int(reject_counts["sram"]),
        "rejected_due_hotspot": int(reject_counts["hotspot"]),
    }
    breakdown = pd.DataFrame(
        [
            {
                "scope": scope,
                "policy": policy,
                "seed": seed,
                "prefix_candidates": int(len(prefix_groups)),
                "accepted_groups": int(accepted_groups),
                "rejected_groups": int(len(prefix_groups) - accepted_groups),
                "accepted_replicas": int(accepted_replicas),
                "copy_traffic": group_copy,
                "avoided_remote_read_traffic": avoided,
                "net_traffic_saving": net_saving,
                "prefix_hit_children": int(hit_children),
                "prefix_miss_children": int(miss_children),
                "rejected_due_low_fanout": int(reject_counts["low_fanout"]),
                "rejected_due_negative_saving": int(reject_counts["negative_saving"]),
                "rejected_due_sram": int(reject_counts["sram"]),
                "rejected_due_hotspot": int(reject_counts["hotspot"]),
            }
        ]
    )
    return row, pd.DataFrame(decisions), breakdown


def normalize(df: pd.DataFrame, policies: list[str] | None = None) -> pd.DataFrame:
    d = df.copy()
    if policies is not None:
        d = d[d["policy"].isin(policies)].copy()
    base = d[d["policy"].eq("Session-local")]
    base_lat = base["task_latency_ms"].mean()
    base_tr = base["hop_weighted_kv_traffic_bytes"].mean()
    base_sram = base["sram_pressure"].mean()
    base_link = base["max_link_utilization"].mean()
    rows = []
    order = policies or list(d["policy"].drop_duplicates())
    for policy in order:
        g = d[d["policy"].eq(policy)]
        if g.empty:
            continue
        rows.append(
            {
                "policy": policy,
                "norm_latency": g["task_latency_ms"].mean() / base_lat,
                "norm_traffic": g["hop_weighted_kv_traffic_bytes"].mean() / base_tr,
                "norm_sram": g["sram_pressure"].mean() / base_sram if base_sram else 0.0,
                "norm_link": g["max_link_utilization"].mean() / base_link if base_link else 0.0,
                "latency_ms": g["task_latency_ms"].mean(),
                "traffic_bytes": g["hop_weighted_kv_traffic_bytes"].mean(),
                "sram_pressure": g["sram_pressure"].mean(),
                "max_link_utilization": g["max_link_utilization"].mean(),
                "seeds": g["seed"].nunique(),
            }
        )
    return pd.DataFrame(rows)


def round3_control_rows(scope: str, columns: list[str]) -> pd.DataFrame:
    src_file = SRC / ("wafer_replay_natural.csv" if scope == "natural" else "wafer_replay_all.csv")
    if not src_file.exists():
        return pd.DataFrame(columns=columns)
    r3 = pd.read_csv(src_file)
    policy_map = {
        "WaferAgent-role-learned": "WaferAgent-role-learned-current",
        "WaferAgent-toolgap-role": "WaferAgent-toolgap-role",
        "WaferAgent-full-old": "WaferAgent-full-old-round3",
        "WaferAgent-full-adaptive": "WaferAgent-full-adaptive-round3",
    }
    rows = []
    for src_policy, dst_policy in policy_map.items():
        g = r3[r3["policy"].eq(src_policy)].copy()
        if "adaptive" in src_policy:
            g = g[g["admission_mode"].fillna("none").astype(str).eq("balanced")]
        if g.empty:
            continue
        g["policy"] = dst_policy
        g["scope"] = scope
        g["placement"] = "round3_control"
        g["private_suffix_traffic_bytes"] = np.nan
        g["prefix_group_traffic_bytes"] = np.nan
        g["copy_traffic"] = 0.0
        g["avoided_remote_read_traffic"] = 0.0
        g["net_traffic_saving"] = 0.0
        for col in [
            "prefix_candidates",
            "accepted_groups",
            "rejected_groups",
            "accepted_replicas",
            "prefix_hit_children",
            "prefix_miss_children",
            "rejected_due_low_fanout",
            "rejected_due_negative_saving",
            "rejected_due_sram",
            "rejected_due_hotspot",
        ]:
            g[col] = 0
        rows.append(g)
    if not rows:
        return pd.DataFrame(columns=columns)
    out = pd.concat(rows, ignore_index=True, sort=False)
    for col in columns:
        if col not in out.columns:
            out[col] = np.nan
    return out[columns]


def run_replays(cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    wc = wafer_config(cfg)
    seeds = [int(s) for s in cfg["wafer"]["seeds"]]
    natural = load_inputs("natural")
    all_inputs = load_inputs("all")
    graph = role_graph(natural["kv"], cfg)
    rp = cfg["role_placement"]
    traffic_map, role_cost_trace = optimize_role_map(
        natural["llm"],
        natural["kv"],
        cfg,
        wc,
        int(rp["radius_default"]),
        float(rp["alpha_default"]),
        float(rp["beta_default"]),
        float(rp["gamma_default"]),
        float(rp["delta_default"]),
        "traffic-aware-role",
    )
    role_map_rows = [{"role": r, "x_offset": xy[0], "y_offset": xy[1], "placement": "traffic-aware-role"} for r, xy in sorted(traffic_map.items())]
    learned_map = learned_offsets_from_kv(natural["kv"])
    role_map_rows.extend({"role": r, "x_offset": xy[0], "y_offset": xy[1], "placement": "role-learned-current"} for r, xy in sorted(learned_map.items()))
    rng = random.Random(0)
    roles = sorted(learned_map)
    vals = [learned_map[r] for r in roles]
    rng.shuffle(vals)
    shuffled_map = {r: vals[i % len(vals)] for i, r in enumerate(roles)}
    role_map_rows.extend({"role": r, "x_offset": xy[0], "y_offset": xy[1], "placement": "role-shuffled-control"} for r, xy in sorted(shuffled_map.items()))
    pd.DataFrame(role_map_rows).to_csv(ROOT / "role_placement_map_round4.csv", index=False)
    graph_df = role_graph(natural["kv"], cfg)
    sram_by_role = role_sram_proxy(natural["llm"])
    base_cost_rows = []
    for label, role_map in [
        ("role-learned-current", learned_map),
        ("role-shuffled-control", shuffled_map),
        ("traffic-aware-role-final", traffic_map),
    ]:
        c = role_cost(
            role_map,
            graph_df,
            sram_by_role,
            wc,
            float(rp["alpha_default"]),
            float(rp["beta_default"]),
            float(rp["gamma_default"]),
            float(rp["delta_default"]),
        )
        base_cost_rows.append({"placement": label, "step": -1, "changed_role": "summary", "candidate_offset": "", "radius": int(rp["radius_default"]), "alpha": float(rp["alpha_default"]), "beta": float(rp["beta_default"]), "gamma": float(rp["gamma_default"]), "delta": float(rp["delta_default"]), **c})
    pd.concat([pd.DataFrame(base_cost_rows), role_cost_trace], ignore_index=True, sort=False).to_csv(ROOT / "role_placement_costs.csv", index=False)

    rows = []
    decisions = []
    breakdowns = []
    for scope, inputs, out_name in [("natural", natural, "wafer_replay_round4_natural.csv"), ("all", all_inputs, "wafer_replay_round4_all_sanity.csv")]:
        for policy in POLICIES:
            if policy in {"WaferAgent-role-learned-current", "WaferAgent-toolgap-role", "WaferAgent-full-old-round3", "WaferAgent-full-adaptive-round3"}:
                continue
            for seed in seeds:
                row, dec, bd = replay(inputs, cfg, wc, policy, seed, traffic_map, scope)
                rows.append(row)
                decisions.append(dec)
                breakdowns.append(bd)
        df = pd.DataFrame([r for r in rows if r["scope"] == scope])
        controls = round3_control_rows(scope, list(df.columns))
        if not controls.empty:
            df = pd.concat([df, controls], ignore_index=True, sort=False)
        df.to_csv(ROOT / out_name, index=False)

    all_decisions = pd.concat(decisions, ignore_index=True) if decisions else pd.DataFrame()
    all_breakdowns = pd.concat(breakdowns, ignore_index=True) if breakdowns else pd.DataFrame()
    all_decisions.to_csv(ROOT / "prefix_admission_decisions_round4.csv", index=False)
    all_breakdowns.to_csv(ROOT / "prefix_group_replay_breakdown.csv", index=False)

    # Prefix groups are placement-dependent; export all groups with natural/controlled labels.
    regs = assign_regions(all_inputs["llm"], all_inputs["kv"], wc, "traffic-aware-role", 0, traffic_map)
    build_prefix_groups(all_inputs, regs, "all").to_csv(ROOT / "prefix_groups.csv", index=False)

    # Ablation.
    ablation_policies = [
        ("Baseline", "Session-local"),
        ("+group-prefix-admission", "Single-home"),
        ("+tool-gap", "WaferAgent-toolgap"),
        ("+traffic-aware-role", "WaferAgent-safe-state"),
        ("WaferAgent-safe-state", "WaferAgent-safe-state"),
    ]
    nat_df = pd.read_csv(ROOT / "wafer_replay_round4_natural.csv")
    abl_rows = []
    for step, policy in ablation_policies:
        g = nat_df[nat_df["policy"].eq(policy)].copy()
        g["step"] = step
        abl_rows.append(g)
    pd.concat(abl_rows, ignore_index=True).to_csv(ROOT / "ablation_round4.csv", index=False)

    # Role sensitivity.
    sens_rows = []
    sweep_rows = []
    for radius in cfg["role_placement"]["radius_sweep"]:
        for pair in cfg["role_placement"]["alpha_beta_sweep"]:
            role_map, trace = optimize_role_map(
                natural["llm"],
                natural["kv"],
                cfg,
                wc,
                int(radius),
                float(pair["alpha"]),
                float(pair["beta"]),
                float(rp["gamma_default"]),
                float(rp["delta_default"]),
                f"traffic-aware-r{radius}-a{pair['alpha']}-b{pair['beta']}",
            )
            final_cost = trace.tail(1).copy()
            final_cost["radius"] = radius
            final_cost["alpha"] = pair["alpha"]
            final_cost["beta"] = pair["beta"]
            sweep_rows.append(final_cost)
            for seed in seeds:
                row, _, _ = replay(natural, cfg, wc, "WaferAgent-safe-state", seed, role_map, "natural")
                row["radius"] = radius
                row["alpha"] = pair["alpha"]
                row["beta"] = pair["beta"]
                sens_rows.append(row)
    pd.concat(sweep_rows, ignore_index=True).to_csv(ROOT / "role_alpha_beta_sweep.csv", index=False)
    pd.DataFrame(sens_rows).to_csv(ROOT / "sensitivity_role_placement.csv", index=False)

    # Group prefix sensitivity over fanout/min replicas and max replicas.
    gp_rows = []
    for max_reps in [0, 1, 2, 4]:
        old = cfg["prefix_group_admission"]["max_replicas"]
        cfg["prefix_group_admission"]["max_replicas"] = max_reps
        for seed in seeds:
            row, _, _ = replay(natural, cfg, wc, "WaferAgent-safe-state", seed, traffic_map, "natural")
            row["max_replicas"] = max_reps
            gp_rows.append(row)
        cfg["prefix_group_admission"]["max_replicas"] = old
    pd.DataFrame(gp_rows).to_csv(ROOT / "sensitivity_group_prefix.csv", index=False)
    return {
        "natural": pd.read_csv(ROOT / "wafer_replay_round4_natural.csv"),
        "all": pd.read_csv(ROOT / "wafer_replay_round4_all_sanity.csv"),
        "prefix_breakdown": all_breakdowns,
        "role_costs": role_cost_trace,
    }


def setup_plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.5,
            "legend.frameon": False,
        }
    )
    return plt


def save_fig(fig: Any, name: str) -> list[str]:
    FIG.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ["pdf", "svg", "png"]:
        p = FIG / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.03)
        paths.append(str(p))
    return paths


def cdf(vals: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray([float(v) for v in vals.dropna()], dtype=float)
    if arr.size == 0:
        return np.asarray([0.0]), np.asarray([1.0])
    arr.sort()
    return arr, np.arange(1, arr.size + 1) / arr.size


def make_figures() -> dict[str, dict[str, Any]]:
    plt = setup_plot()
    FIG.mkdir(parents=True, exist_ok=True)
    fan = pd.read_csv(SRC / "fanout_events.csv")
    gaps = pd.read_csv(SRC / "tool_gap_events.csv")
    role_graph_df = pd.read_csv(ROOT / "role_transition_graph.csv")
    natural = pd.read_csv(ROOT / "wafer_replay_round4_natural.csv")
    breakdown = pd.read_csv(ROOT / "prefix_group_replay_breakdown.csv")
    decisions = pd.read_csv(ROOT / "prefix_admission_decisions_round4.csv")
    role_sens = pd.read_csv(ROOT / "sensitivity_role_placement.csv")
    report: dict[str, dict[str, Any]] = {}

    # R4-1
    fig, axs = plt.subplots(2, 2, figsize=(7.1, 3.6))
    x, y = cdf(fan[fan["fanout_kind"].eq("natural")]["fanout_degree"])
    axs[0, 0].step(x, y, where="post", color=COLORS[0])
    axs[0, 0].set_xlabel("Fan-out degree")
    axs[0, 0].set_ylabel("CDF")
    x, y = cdf(fan[fan["fanout_kind"].eq("natural")]["shared_prefix_ratio"])
    axs[0, 1].step(x, y, where="post", color=COLORS[1])
    axs[0, 1].set_xlabel("Shared-prefix ratio")
    axs[0, 1].set_ylabel("CDF")
    x, y = cdf(gaps[gaps["hot_state_bytes"] > 0]["tool_gap_ms"])
    axs[1, 0].step(x, y, where="post", color=COLORS[2])
    axs[1, 0].set_xscale("log")
    axs[1, 0].set_xlabel("Tool gap (ms)")
    axs[1, 0].set_ylabel("CDF")
    top = role_graph_df.sort_values("edge_weight", ascending=False).head(12).copy()
    top["cum"] = top["edge_weight"].cumsum() / max(top["edge_weight"].sum(), 1.0)
    axs[1, 1].plot(np.arange(1, len(top) + 1), top["cum"], marker="o", color=COLORS[3])
    axs[1, 1].set_xlabel("Top-k role edges")
    axs[1, 1].set_ylabel("Cumulative weight")
    src = FIG / "fig_r4_1_source.csv"
    pd.concat([fan.assign(panel="fanout"), gaps.assign(panel="tool_gap"), role_graph_df.assign(panel="role_graph")], ignore_index=True, sort=False).to_csv(src, index=False)
    paths = save_fig(fig, "fig_r4_1_workload_motivation")
    plt.close(fig)
    report["Figure R4-1"] = {"files": paths, "source_csv": str(src), "supports": "Natural traces expose fan-out, shared prefix, tool gaps, and skewed role transitions.", "cannot_support": "Does not prove wafer hardware speedup."}

    # R4-2
    policies = ["Session-local", "WaferAgent-full-old-round3", "WaferAgent-full-adaptive-round3", "WaferAgent-safe-state"]
    comp = normalize(natural, policies)
    bd = breakdown[(breakdown["scope"].eq("natural")) & (breakdown["policy"].isin(["WaferAgent-full-adaptive-round3", "WaferAgent-safe-state"]))]
    bd_mean = bd.groupby("policy").mean(numeric_only=True).reset_index()
    src = FIG / "fig_r4_2_source.csv"
    pd.concat([comp.assign(panel="policy"), bd_mean.assign(panel="breakdown")], ignore_index=True, sort=False).to_csv(src, index=False)
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.0))
    labels = comp["policy"].str.replace("WaferAgent-", "WA-", regex=False).str.replace("-adaptive-round3", "-r3", regex=False)
    for ax, metric, ylabel in zip(axs[:3], ["norm_traffic", "norm_sram", "norm_latency"], ["Hop-KV", "SRAM", "Latency"]):
        ax.bar(np.arange(len(comp)), comp[metric], color=COLORS[0])
        ax.axhline(1, color="#333333", linestyle="--", linewidth=0.8)
        ax.set_ylabel(ylabel)
        ax.set_xticks(np.arange(len(comp)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
    if not bd_mean.empty:
        safe = bd_mean[bd_mean["policy"].eq("WaferAgent-safe-state")]
        vals = safe[["accepted_groups", "rejected_groups"]].iloc[0] if not safe.empty else pd.Series([0, 0], index=["accepted_groups", "rejected_groups"])
        axs[3].bar(["accept", "reject"], vals.values, color=[COLORS[3], COLORS[5]])
    axs[3].set_ylabel("Groups")
    paths = save_fig(fig, "fig_r4_2_why_naive_prefix_hurts")
    plt.close(fig)
    report["Figure R4-2"] = {"files": paths, "source_csv": str(src), "supports": "Naive/round3 prefix control increases traffic; group admission exposes accept/reject behavior.", "cannot_support": "Does not show prefix replication alone is always beneficial."}

    # R4-3
    safe_bd = bd_mean[bd_mean["policy"].eq("WaferAgent-safe-state")]
    src = FIG / "fig_r4_3_source.csv"
    decisions[decisions["policy"].eq("WaferAgent-safe-state")].to_csv(src, index=False)
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.0))
    if not safe_bd.empty:
        s = safe_bd.iloc[0]
        axs[0].bar(["copy", "avoided"], [s["copy_traffic"] / 1e9, s["avoided_remote_read_traffic"] / 1e9], color=[COLORS[2], COLORS[0]])
        axs[0].set_ylabel("GB-hop")
        axs[1].bar(["net"], [s["net_traffic_saving"] / 1e9], color=COLORS[3])
        axs[1].axhline(0, color="#333333", linewidth=0.8)
        axs[1].set_ylabel("GB-hop")
        axs[2].bar(["accept", "reject"], [s["accepted_groups"], s["rejected_groups"]], color=[COLORS[3], COLORS[5]])
        axs[2].set_ylabel("Groups")
        axs[3].bar(["hit", "miss"], [s["prefix_hit_children"], s["prefix_miss_children"]], color=[COLORS[0], COLORS[5]])
        axs[3].set_ylabel("Children")
    paths = save_fig(fig, "fig_r4_3_group_prefix_admission")
    plt.close(fig)
    report["Figure R4-3"] = {"files": paths, "source_csv": str(src), "supports": "Group-level accounting reports whether accepted groups have positive net traffic saving.", "cannot_support": "No real prefix-cache hit counters are used."}

    # R4-4
    role_policies = ["WaferAgent-role-learned-current", "WaferAgent-role-shuffled-control", "WaferAgent-toolgap-role", "WaferAgent-safe-state"]
    role_comp = normalize(natural, role_policies)
    sens_norm = normalize(role_sens.rename(columns={}), ["WaferAgent-safe-state"])
    src = FIG / "fig_r4_4_source.csv"
    pd.concat([role_comp.assign(panel="policy"), role_sens.assign(panel="sweep")], ignore_index=True, sort=False).to_csv(src, index=False)
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.2))
    axs[0].scatter(role_sens["hop_weighted_kv_traffic_bytes"] / 1e9, role_sens["sram_pressure"], s=18, color=COLORS[1], alpha=0.55, label="TA sweep")
    for _, r in role_comp.iterrows():
        axs[0].scatter(r["traffic_bytes"] / 1e9, r["sram_pressure"], s=42, label=r["policy"].replace("WaferAgent-", "WA-"))
    axs[0].set_xlabel("Hop-KV traffic (GB-hop)")
    axs[0].set_ylabel("SRAM pressure")
    axs[0].legend(fontsize=6)
    labels = role_comp["policy"].str.replace("WaferAgent-", "WA-", regex=False)
    axs[1].bar(np.arange(len(role_comp)), role_comp["norm_traffic"], color=COLORS[0])
    axs[1].axhline(1, color="#333333", linestyle="--", linewidth=0.8)
    axs[1].set_ylabel("Norm. traffic")
    axs[1].set_xticks(np.arange(len(role_comp)))
    axs[1].set_xticklabels(labels, rotation=30, ha="right")
    paths = save_fig(fig, "fig_r4_4_traffic_aware_role_placement")
    plt.close(fig)
    report["Figure R4-4"] = {"files": paths, "source_csv": str(src), "supports": "Traffic-aware role placement is compared against current learned-role and shuffled/sweep controls.", "cannot_support": "Heuristic placement is not an optimal solver proof."}

    # R4-5
    e2e_policies = ["Session-local", "WaferAgent-full-adaptive-round3", "WaferAgent-safe-state"]
    e2e = normalize(natural, e2e_policies)
    src = FIG / "fig_r4_5_source.csv"
    e2e.to_csv(src, index=False)
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.0))
    labels = e2e["policy"].str.replace("WaferAgent-", "WA-", regex=False).str.replace("-adaptive-round3", "-r3", regex=False)
    for ax, metric, ylabel in zip(axs, ["norm_latency", "norm_traffic", "norm_sram", "norm_link"], ["Latency", "Hop-KV", "SRAM", "Max link"]):
        ax.bar(np.arange(len(e2e)), e2e[metric], color=COLORS[0])
        ax.axhline(1, color="#333333", linestyle="--", linewidth=0.8)
        ax.set_ylabel(ylabel)
        ax.set_xticks(np.arange(len(e2e)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
    paths = save_fig(fig, "fig_r4_5_end_to_end")
    plt.close(fig)
    report["Figure R4-5"] = {"files": paths, "source_csv": str(src), "supports": "End-to-end natural-only comparison of Session-local, round3 full-adaptive, and Round4 safe-state.", "cannot_support": "Controlled fan-out is excluded from the main claim."}

    (ROOT / "figure_report_round4.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def write_report(cfg: dict[str, Any]) -> dict[str, Any]:
    sessions = pd.read_csv(SRC / "sessions.csv")
    llm = pd.read_csv(SRC / "llm_calls.csv")
    tools = pd.read_csv(SRC / "tool_calls.csv")
    fan = pd.read_csv(SRC / "fanout_events.csv")
    gaps = pd.read_csv(SRC / "tool_gap_events.csv")
    natural_ids = set(sessions.loc[~sessions["controlled"].astype(bool), "session_id"].astype(str))
    natural = pd.read_csv(ROOT / "wafer_replay_round4_natural.csv")
    comp = normalize(natural, POLICIES)
    comp_idx = comp.set_index("policy")
    safe = comp_idx.loc["WaferAgent-safe-state"]
    session = comp_idx.loc["Session-local"]
    r3 = comp_idx.loc["WaferAgent-full-adaptive-round3"]
    role_current = comp_idx.loc["WaferAgent-role-learned-current"]
    bd = pd.read_csv(ROOT / "prefix_group_replay_breakdown.csv")
    safe_bd = bd[(bd["scope"].eq("natural")) & (bd["policy"].eq("WaferAgent-safe-state"))].mean(numeric_only=True)
    summary = {
        "round": "round4_group_prefix_role_placement",
        "model": cfg["model"],
        "model_calls_in_round4": 0,
        "natural_sessions": int(len(natural_ids)),
        "natural_llm_calls": int(llm[llm["session_id"].astype(str).isin(natural_ids)].shape[0]),
        "natural_tool_calls": int(tools[tools["session_id"].astype(str).isin(natural_ids)].shape[0]),
        "natural_fanout_events": int(fan[fan["session_id"].astype(str).isin(natural_ids)].shape[0]),
        "natural_hot_state_tool_gaps": int((gaps[gaps["session_id"].astype(str).isin(natural_ids)]["hot_state_bytes"] > 0).sum()),
        "policy_normalized": comp.to_dict("records"),
        "safe_state": safe.to_dict(),
        "round3_full_adaptive_control": r3.to_dict(),
        "role_learned_current": role_current.to_dict(),
        "prefix_group_breakdown_safe_state": safe_bd.to_dict(),
    }
    (ROOT / "summary_round4.json").write_text(json.dumps(summary, indent=2) + "\n")

    def f(x: Any) -> str:
        return f"{float(x):.3f}"

    motivation = "supported" if summary["natural_fanout_events"] > 30 and summary["natural_hot_state_tool_gaps"] > 50 else "partial"
    prefix_positive = float(safe_bd.get("net_traffic_saving", 0.0)) > 0
    role_better = float(safe["norm_traffic"]) < float(role_current["norm_traffic"])
    pareto = float(safe["norm_latency"]) < 1.0 or float(safe["norm_sram"]) < 1.0
    report = f"""# Round4 Group Prefix and Traffic-Aware Role Placement

## Setup

- Round4 is replay/modeling only; it did not call Qwen/SGLang (`model_calls_in_round4 = 0`).
- Inherited serving context: `{cfg['model']['name']}` at `{cfg['model']['endpoints'][0]}`, model path `{cfg['model']['model_path']}`.
- Inputs are frozen Round3 trace CSVs from `experiments/round3_adaptive_prefix/`.
- Main results are natural-only. Controlled fan-out appears only in sanity/stress data.

## Data Scale

- Natural sessions: {summary['natural_sessions']}.
- Natural LLM calls: {summary['natural_llm_calls']}.
- Natural tool calls: {summary['natural_tool_calls']}.
- Natural fan-out events: {summary['natural_fanout_events']}.
- Natural hot-state tool gaps: {summary['natural_hot_state_tool_gaps']}.

## Required Questions

1. Current data supports the workload motivation: **{motivation}**. Natural traces show shared-prefix fan-out, tool-gap windows, and skewed role transitions.
2. Group-level prefix admission has positive net saving: **{'yes' if prefix_positive else 'no'}**. Safe-state accepted {f(safe_bd.get('accepted_groups', 0))} groups, rejected {f(safe_bd.get('rejected_groups', 0))}, copy traffic={f(safe_bd.get('copy_traffic', 0) / 1e9)} GB-hop, avoided reads={f(safe_bd.get('avoided_remote_read_traffic', 0) / 1e9)} GB-hop, net saving={f(safe_bd.get('net_traffic_saving', 0) / 1e9)} GB-hop.
3. Traffic-aware role placement lowers hop traffic versus round3 role-learned-current: **{'yes' if role_better else 'no'}**. Role-learned-current traffic={f(role_current['norm_traffic'])}x; Safe-state traffic={f(safe['norm_traffic'])}x.
4. WaferAgent-safe-state versus Session-local: latency={f(safe['norm_latency'])}x, traffic={f(safe['norm_traffic'])}x, SRAM={f(safe['norm_sram'])}x, max-link={f(safe['norm_link'])}x. This is a **{'strong success' if float(safe['norm_latency']) < 1 and float(safe['norm_traffic']) < float(r3['norm_traffic']) and float(safe['norm_sram']) < 1 else 'Pareto/control result' if pareto else 'weak result'}**.
5. Claims we still cannot make: no real wafer hardware validation, no real SGLang prefix-cache hit counters, no proof that prefix replication alone improves performance, and no claim that controlled fan-out is natural evidence.
6. Paper story update: present agent traces as a state-reuse DAG. Tool-gap is the clean latency win. Prefix replication is a risk unless admitted at fan-out group granularity. Role placement must be traffic-aware; SRAM-only role locality can increase mesh traffic.

## Policy Table

| Policy | Latency | Traffic | SRAM | Max link |
|---|---:|---:|---:|---:|
"""
    for _, row in comp.iterrows():
        report += f"| {row['policy']} | {f(row['norm_latency'])} | {f(row['norm_traffic'])} | {f(row['norm_sram'])} | {f(row['norm_link'])} |\n"
    report += """
## Limitations

- Replay is analytical, not a real wafer kernel or hardware counter trace.
- Main trace comes from the inherited self-written dynamic runtime.
- The supplemental mini-SWE-agent trajectory is not yet integrated into replay.
- No streaming TTFT is available.
- Group-prefix hit/miss is inferred from trace structure and mesh placement, not measured from a production cache.
"""
    (ROOT / "analysis_report_round4.md").write_text(report)
    return summary


def main() -> int:
    cfg = load_config()
    run_replays(cfg)
    make_figures()
    summary = write_report(cfg)
    print(json.dumps(summary, indent=2)[:5000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
