from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures_round3"


COLORS = ["#4C78A8", "#72B7B2", "#F58518", "#54A24B", "#B279A2", "#E45756", "#8C6D31", "#9D755D"]


def setup():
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


def save(fig: Any, name: str) -> list[str]:
    FIG.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ["pdf", "svg", "png"]:
        path = FIG / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
        paths.append(str(path))
    return paths


def cdf(vals: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray([float(v) for v in vals if np.isfinite(float(v))], dtype=float)
    if arr.size == 0:
        return np.asarray([0.0]), np.asarray([1.0])
    arr.sort()
    return arr, np.arange(1, arr.size + 1) / arr.size


def _main_rows(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    mode = d["admission_mode"].fillna("none").astype(str)
    return d[(mode.eq("none")) | (mode.eq("balanced"))].copy()


def normalized_policy_table(df: pd.DataFrame, policies: list[str]) -> pd.DataFrame:
    d = _main_rows(df)
    d = d[d["policy"].isin(policies)].copy()
    baseline = d[d["policy"].eq("Session-local")]
    base_lat = baseline["task_latency_ms"].mean()
    base_tr = baseline["hop_weighted_kv_traffic_bytes"].mean()
    base_link = baseline["max_link_utilization"].mean()
    base_sram = baseline["sram_pressure"].mean()
    rows = []
    for policy in policies:
        g = d[d["policy"].eq(policy)]
        if g.empty:
            continue
        rows.append(
            {
                "policy": policy,
                "norm_latency_mean": g["task_latency_ms"].mean() / base_lat,
                "norm_latency_std": g["task_latency_ms"].std(ddof=0) / base_lat,
                "norm_traffic_mean": g["hop_weighted_kv_traffic_bytes"].mean() / base_tr,
                "norm_link_mean": g["max_link_utilization"].mean() / base_link if base_link else 0.0,
                "norm_sram_mean": g["sram_pressure"].mean() / base_sram if base_sram else 0.0,
                "latency_p95": g["task_latency_ms"].quantile(0.95),
                "traffic_mean": g["hop_weighted_kv_traffic_bytes"].mean(),
                "link_mean": g["max_link_utilization"].mean(),
                "sram_mean": g["sram_pressure"].mean(),
                "seeds": g["seed"].nunique(),
            }
        )
    return pd.DataFrame(rows)


def normalized_ablation(df: pd.DataFrame) -> pd.DataFrame:
    base = df[df["step"].eq("Baseline")]
    base_lat = base["task_latency_ms"].mean()
    base_tr = base["hop_weighted_kv_traffic_bytes"].mean()
    rows = []
    for step, g in df.groupby("step", sort=False):
        rows.append(
            {
                "step": step,
                "ablation_path": str(g["ablation_path"].iloc[0]),
                "norm_latency": g["task_latency_ms"].mean() / base_lat,
                "norm_traffic": g["hop_weighted_kv_traffic_bytes"].mean() / base_tr,
                "sram_pressure": g["sram_pressure"].mean(),
                "max_link_utilization": g["max_link_utilization"].mean(),
            }
        )
    return pd.DataFrame(rows)


def _admission_mode_summary(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["policy"].eq("WaferAgent-full-adaptive")].copy()
    rows = []
    for mode, g in d.groupby("admission_mode"):
        rows.append(
            {
                "admission_mode": mode,
                "prefix_candidates": g["prefix_candidates"].mean(),
                "accepted_replicas": g["accepted_replicas"].mean(),
                "accepted_edges": g["accepted_edges"].mean(),
                "no_copy_edges": g["no_copy_edges"].mean(),
                "one_replica_edges": g["one_replica_edges"].mean(),
                "two_replica_edges": g["two_replica_edges"].mean(),
                "four_replica_edges": g["four_replica_edges"].mean(),
                "rejected_due_sram": g["rejected_due_sram"].mean(),
                "rejected_due_hotspot": g["rejected_due_hotspot"].mean(),
                "rejected_due_low_fanout_reuse": g["rejected_due_low_fanout_reuse"].mean(),
                "rejected_due_cost": g["rejected_due_cost"].mean(),
            }
        )
    return pd.DataFrame(rows)


def make_figures() -> dict[str, dict[str, Any]]:
    plt = setup()
    FIG.mkdir(parents=True, exist_ok=True)
    natural = pd.read_csv(ROOT / "wafer_replay_natural.csv")
    all_replay = pd.read_csv(ROOT / "wafer_replay_all.csv")
    abl_adaptive = pd.read_csv(ROOT / "ablation_adaptive.csv")
    abl_old = pd.read_csv(ROOT / "ablation_old_prefix.csv")
    sens_adaptive = pd.read_csv(ROOT / "sensitivity_adaptive_prefix.csv")
    sens_toolgap_role = pd.read_csv(ROOT / "sensitivity_toolgap_role.csv")
    fan = pd.read_csv(ROOT / "fanout_events.csv")
    report: dict[str, dict[str, Any]] = {}

    # R3-1: negative motivation and admission breakdown.
    old_norm = normalized_ablation(abl_old)
    adaptive_norm = normalized_ablation(abl_adaptive)
    policy_comp = normalized_policy_table(
        natural,
        ["Session-local", "WaferAgent-prefix-old", "WaferAgent-prefix-adaptive", "WaferAgent-full-old", "WaferAgent-full-adaptive"],
    )
    admission = _admission_mode_summary(natural)
    src = FIG / "fig_r3_1_source.csv"
    pd.concat(
        [
            old_norm.assign(panel="old_ablation"),
            adaptive_norm.assign(panel="adaptive_ablation"),
            policy_comp.assign(panel="policy_compare"),
            admission.assign(panel="admission"),
        ],
        ignore_index=True,
        sort=False,
    ).to_csv(src, index=False)
    fig, axs = plt.subplots(2, 2, figsize=(7.1, 3.7))
    ax = axs[0, 0]
    x_old = np.arange(len(old_norm))
    ax.plot(x_old, old_norm["norm_latency"], marker="o", color=COLORS[5], label="Latency")
    ax.plot(x_old, old_norm["norm_traffic"], marker="s", color=COLORS[2], label="Traffic")
    ax.axhline(1, color="#333333", linestyle="--", linewidth=0.8)
    ax.set_xticks(x_old)
    ax.set_xticklabels(old_norm["step"], rotation=24, ha="right")
    ax.set_ylabel("Normalized")
    ax.set_title("(a) Old-prefix path")
    ax.legend()
    ax = axs[0, 1]
    comp_labels = policy_comp["policy"].str.replace("WaferAgent-", "WA-", regex=False).str.replace("Session-local", "Session", regex=False)
    ax.bar(np.arange(len(policy_comp)), policy_comp["norm_sram_mean"], color=COLORS[1])
    ax.axhline(1, color="#333333", linestyle="--", linewidth=0.8)
    ax.set_xticks(np.arange(len(policy_comp)))
    ax.set_xticklabels(comp_labels, rotation=30, ha="right")
    ax.set_ylabel("Norm. SRAM")
    ax.set_title("(b) SRAM pressure")
    ax = axs[1, 0]
    ax.bar(np.arange(len(policy_comp)), policy_comp["norm_traffic_mean"], color=COLORS[0])
    ax.axhline(1, color="#333333", linestyle="--", linewidth=0.8)
    ax.set_xticks(np.arange(len(policy_comp)))
    ax.set_xticklabels(comp_labels, rotation=30, ha="right")
    ax.set_ylabel("Norm. hop-KV")
    ax.set_title("(c) Traffic")
    ax = axs[1, 1]
    if not admission.empty:
        balanced = admission[admission["admission_mode"].eq("balanced")]
        if balanced.empty:
            balanced = admission.head(1)
        vals = balanced[["no_copy_edges", "one_replica_edges", "two_replica_edges", "four_replica_edges"]].iloc[0]
        ax.bar(["no copy", "1 repl.", "2 repl.", "4 repl."], vals.values, color=[COLORS[3], COLORS[0], COLORS[2], COLORS[5]])
    ax.set_ylabel("Edges")
    ax.set_title("(d) Admission decisions")
    fig.tight_layout(w_pad=0.6, h_pad=0.4)
    paths = save(fig, "fig_r3_1_negative_motivation")
    plt.close(fig)
    report["Figure R3-1"] = {
        "files": paths,
        "source_csv": str(src),
        "core_values": {
            "old_prefix_norm_latency": float(old_norm[old_norm["step"].eq("+old-prefix")]["norm_latency"].mean()),
            "adaptive_prefix_norm_latency": float(adaptive_norm[adaptive_norm["step"].eq("+adaptive-prefix")]["norm_latency"].mean()),
        },
        "limitations": "Shows natural-only analytical replay; old-prefix is kept as a negative control.",
    }

    # R3-2: natural-only policy comparison.
    policies = [
        "Session-local",
        "Single-home",
        "Replicate-all",
        "WaferAgent-toolgap",
        "WaferAgent-role-learned",
        "WaferAgent-toolgap-role",
        "WaferAgent-full-old",
        "WaferAgent-full-adaptive",
    ]
    comp = normalized_policy_table(natural, policies)
    src = FIG / "fig_r3_2_source.csv"
    comp.to_csv(src, index=False)
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.05))
    labels = comp["policy"].str.replace("WaferAgent-", "WA-", regex=False).str.replace("Session-local", "Session", regex=False)
    for ax, metric, ylabel in zip(
        axs,
        ["norm_latency_mean", "norm_traffic_mean", "norm_link_mean", "norm_sram_mean"],
        ["Latency", "Hop-KV", "Max link", "SRAM"],
    ):
        ax.bar(np.arange(len(comp)), comp[metric], color=COLORS[0])
        ax.axhline(1, color="#333333", linestyle="--", linewidth=0.8)
        ax.set_ylabel(ylabel)
        ax.set_xticks(np.arange(len(comp)))
        ax.set_xticklabels(labels, rotation=55, ha="right")
    fig.tight_layout(w_pad=0.45)
    paths = save(fig, "fig_r3_2_natural_policy_comparison")
    plt.close(fig)
    report["Figure R3-2"] = {
        "files": paths,
        "source_csv": str(src),
        "core_values": comp.to_dict("records"),
        "limitations": "Natural sessions only; adaptive policies use balanced admission.",
    }

    # R3-3: adaptive prefix sensitivity.
    sens = sens_adaptive[sens_adaptive["policy"].eq("WaferAgent-full-adaptive")].copy()
    base_mode = natural["admission_mode"].fillna("none").astype(str)
    base = natural[(natural["policy"].eq("Session-local")) & (base_mode.eq("none"))]
    base_lat = base["task_latency_ms"].mean()
    base_tr = base["hop_weighted_kv_traffic_bytes"].mean()
    rows = []
    for axis in ["max_prefix_replicas", "sram_admission_threshold", "admission_mode"]:
        d = sens[sens["sensitivity_axis"].eq(axis)]
        for val, g in d.groupby("sensitivity_value"):
            rows.append(
                {
                    "axis": axis,
                    "value": val,
                    "norm_latency": g["task_latency_ms"].mean() / base_lat,
                    "norm_traffic": g["hop_weighted_kv_traffic_bytes"].mean() / base_tr,
                    "sram_pressure": g["sram_pressure"].mean(),
                    "accepted_replicas": g["accepted_replicas"].mean(),
                }
            )
    sens_src = pd.DataFrame(rows)
    src = FIG / "fig_r3_3_source.csv"
    sens_src.to_csv(src, index=False)
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.0))
    for ax, axis, xlabel in zip(axs[:2], ["max_prefix_replicas", "sram_admission_threshold"], ["Max replicas", "SRAM threshold"]):
        d = sens_src[sens_src["axis"].eq(axis)].sort_values("value")
        ax.plot(d["value"], d["norm_latency"], marker="o", color=COLORS[0], label="Latency")
        ax.plot(d["value"], d["norm_traffic"], marker="s", color=COLORS[1], label="Traffic")
        ax.plot(d["value"], d["sram_pressure"], marker="^", color=COLORS[2], label="SRAM")
        ax.axhline(1, color="#333333", linestyle="--", linewidth=0.8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Normalized / pressure")
    d = sens_src[sens_src["axis"].eq("admission_mode")]
    order = ["conservative", "balanced", "aggressive"]
    d = d.set_index("value").loc[[x for x in order if x in set(d["value"])]].reset_index()
    axs[2].bar(np.arange(len(d)), d["accepted_replicas"], color=COLORS[3])
    axs[2].set_xticks(np.arange(len(d)))
    axs[2].set_xticklabels(d["value"], rotation=25, ha="right")
    axs[2].set_ylabel("Accepted replicas")
    axs[2].set_xlabel("Admission mode")
    axs[0].legend()
    fig.tight_layout(w_pad=0.6)
    paths = save(fig, "fig_r3_3_adaptive_prefix_sensitivity")
    plt.close(fig)
    report["Figure R3-3"] = {
        "files": paths,
        "source_csv": str(src),
        "core_values": sens_src.to_dict("records"),
        "limitations": "Sensitivity uses natural-only traces and analytical replay parameters.",
    }

    # R3-4: incremental ablation with old path overlay.
    adapt = normalized_ablation(abl_adaptive)
    old = normalized_ablation(abl_old)
    src = FIG / "fig_r3_4_source.csv"
    pd.concat([adapt.assign(path="adaptive"), old.assign(path="old")], ignore_index=True).to_csv(src, index=False)
    fig, ax = plt.subplots(1, 1, figsize=(3.45, 2.35))
    xa = np.arange(len(adapt))
    xo = np.arange(len(old))
    ax.plot(xa, adapt["norm_latency"], marker="o", color=COLORS[0], label="Adaptive latency")
    ax.plot(xa, adapt["norm_traffic"], marker="s", color=COLORS[1], label="Adaptive traffic")
    ax.plot(xo, old["norm_latency"], marker="o", linestyle="--", color="#999999", label="Old latency")
    ax.plot(xo, old["norm_traffic"], marker="s", linestyle="--", color="#BBBBBB", label="Old traffic")
    ax.axhline(1, color="#333333", linestyle="--", linewidth=0.8)
    ax.set_xticks(xa)
    ax.set_xticklabels(adapt["step"], rotation=25, ha="right")
    ax.set_ylabel("Normalized")
    ax.legend(ncols=1)
    fig.tight_layout()
    paths = save(fig, "fig_r3_4_incremental_ablation")
    plt.close(fig)
    report["Figure R3-4"] = {
        "files": paths,
        "source_csv": str(src),
        "core_values": {"adaptive": adapt.to_dict("records"), "old": old.to_dict("records")},
        "limitations": "Full-adaptive currently equals +learned-role because no phase-isolation mechanism is implemented.",
    }

    # R3-5: natural vs controlled sanity.
    nat_fan = fan[fan["fanout_kind"].eq("natural")].copy()
    ctrl_fan = fan[fan["fanout_kind"].eq("controlled")].copy()
    ctrl = (
        ctrl_fan.groupby("fanout_degree")
        .agg(shared_kv_bytes=("shared_kv_bytes", "mean"), replication_waste_bytes=("replication_waste_bytes", "mean"))
        .reset_index()
    )
    if not ctrl.empty:
        ctrl["old_copy_bytes_proxy"] = ctrl["shared_kv_bytes"] * (ctrl["fanout_degree"] - 1).clip(lower=0)
        ctrl["adaptive_copy_bytes_cap_proxy"] = ctrl["shared_kv_bytes"] * np.minimum(1, (ctrl["fanout_degree"] - 1).clip(lower=0))
        ctrl["old_sram_pressure_proxy"] = ctrl["old_copy_bytes_proxy"] / (16 * 1024**3)
        ctrl["adaptive_sram_pressure_proxy"] = ctrl["adaptive_copy_bytes_cap_proxy"] / (16 * 1024**3)
    x_nat, y_nat = cdf(nat_fan["fanout_degree"])
    x_ctrl, y_ctrl = cdf(ctrl_fan["fanout_degree"])
    src = FIG / "fig_r3_5_source.csv"
    pd.concat([nat_fan.assign(panel="natural_fanout"), ctrl_fan.assign(panel="controlled_fanout"), ctrl.assign(panel="controlled_proxy")], ignore_index=True, sort=False).to_csv(src, index=False)
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.0))
    axs[0].step(x_nat, y_nat, where="post", color=COLORS[0], label="natural")
    axs[0].step(x_ctrl, y_ctrl, where="post", color=COLORS[2], label="controlled")
    axs[0].set_xlabel("Fan-out degree")
    axs[0].set_ylabel("CDF")
    axs[0].legend()
    if not ctrl.empty:
        axs[1].plot(ctrl["fanout_degree"], ctrl["replication_waste_bytes"] / 1e9, marker="o", color=COLORS[2])
        axs[1].set_xlabel("Controlled fan-out")
        axs[1].set_ylabel("Waste GB")
        axs[2].plot(ctrl["fanout_degree"], ctrl["old_copy_bytes_proxy"] / 1e9, marker="o", color=COLORS[5], label="old")
        axs[2].plot(ctrl["fanout_degree"], ctrl["adaptive_copy_bytes_cap_proxy"] / 1e9, marker="s", color=COLORS[0], label="adaptive cap")
        axs[2].set_xlabel("Fan-out")
        axs[2].set_ylabel("Copy GB proxy")
        axs[2].legend()
        axs[3].plot(ctrl["fanout_degree"], ctrl["old_sram_pressure_proxy"], marker="o", color=COLORS[5], label="old")
        axs[3].plot(ctrl["fanout_degree"], ctrl["adaptive_sram_pressure_proxy"], marker="s", color=COLORS[0], label="adaptive cap")
        axs[3].set_xlabel("Fan-out")
        axs[3].set_ylabel("SRAM pressure proxy")
    fig.tight_layout(w_pad=0.6)
    paths = save(fig, "fig_r3_5_natural_vs_controlled_sanity")
    plt.close(fig)
    report["Figure R3-5"] = {
        "files": paths,
        "source_csv": str(src),
        "core_values": {"natural_fanout_events": int(len(nat_fan)), "controlled_fanout_events": int(len(ctrl_fan))},
        "limitations": "Controlled sweep is a sanity/stress proxy only and is not used for main claims.",
    }

    (ROOT / "figure_report_round3.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(make_figures(), indent=2)[:4000])
