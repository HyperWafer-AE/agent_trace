from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures_round2"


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


def save(fig, name: str) -> list[str]:
    FIG.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ["pdf", "svg", "png"]:
        p = FIG / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.03)
        paths.append(str(p))
    return paths


def cdf(vals):
    a = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    if len(a) == 0:
        return np.asarray([0.0]), np.asarray([1.0])
    a.sort()
    return a, np.arange(1, len(a) + 1) / len(a)


def norm_policy(df: pd.DataFrame, baseline: str = "Session-local") -> pd.DataFrame:
    d = df[df["grid"].eq("16x16") & ~df["policy"].str.startswith("Ablation")].copy()
    base = d[d.policy.eq(baseline)].groupby("seed").mean(numeric_only=True)
    rows = []
    for policy, g in d.groupby("policy"):
        rows.append(
            {
                "policy": policy,
                "norm_latency_mean": g["task_latency_ms"].mean() / d[d.policy.eq(baseline)]["task_latency_ms"].mean(),
                "norm_latency_std": g["task_latency_ms"].std(ddof=0) / d[d.policy.eq(baseline)]["task_latency_ms"].mean(),
                "norm_traffic_mean": g["hop_weighted_kv_traffic_bytes"].mean() / d[d.policy.eq(baseline)]["hop_weighted_kv_traffic_bytes"].mean(),
                "norm_link_mean": g["max_link_utilization"].mean() / d[d.policy.eq(baseline)]["max_link_utilization"].mean(),
                "norm_sram_mean": g["sram_pressure"].mean() / d[d.policy.eq(baseline)]["sram_pressure"].mean(),
                "latency_p95": g["task_latency_ms"].quantile(0.95),
                "traffic_mean": g["hop_weighted_kv_traffic_bytes"].mean(),
                "link_mean": g["max_link_utilization"].mean(),
                "sram_mean": g["sram_pressure"].mean(),
                "seeds": g["seed"].nunique(),
            }
        )
    return pd.DataFrame(rows)


def make_figures() -> dict[str, dict]:
    plt = setup()
    FIG.mkdir(parents=True, exist_ok=True)
    colors = ["#4C78A8", "#72B7B2", "#F58518", "#54A24B", "#B279A2", "#E45756", "#8C6D31"]
    fan = pd.read_csv(ROOT / "fanout_events_round2.csv")
    gaps = pd.read_csv(ROOT / "tool_gap_events_round2.csv")
    role = pd.read_csv(ROOT / "role_transitions_round2.csv")
    replay = pd.read_csv(ROOT / "wafer_replay_results_round2.csv")
    sens = pd.read_csv(ROOT / "sensitivity_results_round2.csv")
    report: dict[str, dict] = {}

    # R2-1
    fig, axs = plt.subplots(2, 2, figsize=(7.1, 4.1))
    ax = axs[0, 0]
    for kind, color in [("natural", colors[0]), ("controlled", colors[2])]:
        x, y = cdf(fan[fan.fanout_kind.eq(kind)]["fanout_degree"])
        ax.step(x, y, where="post", label=kind, color=color, linewidth=1.7)
    ax.set_xlabel("Fan-out degree")
    ax.set_ylabel("CDF")
    ax.legend()
    ax.set_title("(a) Natural vs controlled fan-out")
    ax = axs[0, 1]
    x, y = cdf(fan["shared_prefix_ratio"])
    ax.step(x, y, where="post", color=colors[1], linewidth=1.7)
    ax.set_xlabel("Shared prefix ratio")
    ax.set_ylabel("CDF")
    ax.set_title("(b) Shared prefix")
    ax = axs[1, 0]
    hot = gaps[gaps.hot_state_bytes > 0].replace([np.inf, -np.inf], np.nan).dropna(subset=["gap_to_migration_ratio"])
    for i, (tt, g) in enumerate(hot.groupby("tool_type")):
        x, y = cdf(g["gap_to_migration_ratio"])
        ax.step(x, y, where="post", label=tt, color=colors[i % len(colors)], linewidth=1.2)
    ax.axvline(1.0, color="#333333", linestyle="--", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Tool gap / migration time")
    ax.set_ylabel("CDF")
    ax.set_title("(c) Tool-gap coverability")
    ax.legend(ncols=2)
    ax = axs[1, 1]
    d = role.sort_values("rank").head(12)
    ax.plot(d["rank"], d["topk_cumulative_mass"], marker="o", color=colors[3], linewidth=1.5, markersize=3)
    ax.set_xlabel("Top-k role edges")
    ax.set_ylabel("Cumulative mass")
    ax.set_ylim(0, 1.02)
    ax.set_title("(d) Role-transition skew")
    fig.tight_layout()
    src = FIG / "fig_r2_1_source.csv"
    pd.concat([fan.assign(panel="fanout"), hot.assign(panel="tool_gap"), role.assign(panel="role")], ignore_index=True, sort=False).to_csv(src, index=False)
    paths = save(fig, "fig_r2_1_natural_workload")
    plt.close(fig)
    report["Figure R2-1"] = {"files": paths, "source_csv": str(src), "core_values": {"natural_fanout_events": int((fan.fanout_kind == "natural").sum()), "hot_tool_types": sorted(hot.tool_type.unique().tolist())}, "limitations": "Natural role branching comes from the dynamic runtime; controlled sweep is labeled separately."}

    # R2-2
    ctrl = fan[fan.fanout_kind.eq("controlled")].copy()
    sweep = ctrl.groupby("fanout_degree").agg(replication_waste_bytes=("replication_waste_bytes", "mean"), shared_kv_bytes=("shared_kv_bytes", "mean")).reset_index()
    repl_ctrl = replay[replay.policy.isin(["Session-local", "WaferAgent-prefix", "Replicate-all"])].groupby("policy").mean(numeric_only=True)
    src = FIG / "fig_r2_2_source.csv"
    sweep.to_csv(src, index=False)
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 1.9))
    axs[0].plot(sweep.fanout_degree, sweep.replication_waste_bytes / 1e9, marker="o", color=colors[0])
    axs[0].set_xlabel("Fan-out")
    axs[0].set_ylabel("Waste GB")
    axs[0].set_title("(a) Replication waste")
    axs[1].plot(sweep.fanout_degree, sweep.shared_kv_bytes * sweep.fanout_degree / 1e9, marker="o", color=colors[1])
    axs[1].set_xlabel("Fan-out")
    axs[1].set_ylabel("Hop-KV proxy GB")
    axs[1].set_title("(b) Traffic proxy")
    axs[2].plot(sweep.fanout_degree, sweep.shared_kv_bytes * sweep.fanout_degree / (8 * 1024**3), marker="o", color=colors[2])
    axs[2].set_xlabel("Fan-out")
    axs[2].set_ylabel("SRAM pressure")
    axs[2].set_title("(c) SRAM proxy")
    axs[3].plot(sweep.fanout_degree, sweep.fanout_degree / sweep.fanout_degree.min(), marker="o", color=colors[3])
    axs[3].set_xlabel("Fan-out")
    axs[3].set_ylabel("Latency proxy")
    axs[3].set_title("(d) Latency proxy")
    fig.tight_layout(w_pad=0.8)
    paths = save(fig, "fig_r2_2_shared_prefix_sweep")
    plt.close(fig)
    report["Figure R2-2"] = {"files": paths, "source_csv": str(src), "core_values": {"degrees": sweep.fanout_degree.tolist()}, "limitations": "Panel b-d use trace-derived controlled fan-out proxies plus replay source data."}

    # R2-3
    hot_stats = hot.groupby("tool_type").agg(coverable=("coverable", "mean"), hidden=("hidden_migration_ratio", "mean"), gap_ms=("tool_gap_ms", "median"), mig_ms=("estimated_migration_time_ms", "median")).reset_index()
    bw = sens[sens.sensitivity_axis.eq("link_bandwidth_GBps")]
    base = bw[bw.policy.eq("Session-local")].groupby("sensitivity_value")["task_latency_ms"].mean()
    full = bw[bw.policy.eq("WaferAgent-full")].groupby("sensitivity_value")["task_latency_ms"].mean()
    src = FIG / "fig_r2_3_source.csv"
    hot_stats.to_csv(src, index=False)
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 1.9))
    axs[0].bar(hot_stats.tool_type, hot_stats.coverable, color=colors[0])
    axs[1].bar(hot_stats.tool_type, hot_stats.hidden, color=colors[1])
    axs[2].bar(hot_stats.tool_type, (hot_stats.mig_ms - np.minimum(hot_stats.gap_ms, hot_stats.mig_ms)).clip(lower=0), color=colors[2])
    axs[3].plot(full.index, [full.loc[v] / base.loc[v] for v in full.index], marker="o", color=colors[3])
    axs[3].set_xscale("log")
    for ax in axs[:3]:
        ax.tick_params(axis="x", rotation=35)
    axs[0].set_title("(a) Coverable")
    axs[1].set_title("(b) Hidden ratio")
    axs[2].set_title("(c) Resume delay")
    axs[3].set_title("(d) Link BW sens.")
    axs[0].set_ylim(0, 1.05)
    axs[1].set_ylim(0, 1.05)
    axs[3].set_ylabel("Full / baseline")
    fig.tight_layout(w_pad=0.7)
    paths = save(fig, "fig_r2_3_tool_gap_migration")
    plt.close(fig)
    report["Figure R2-3"] = {"files": paths, "source_csv": str(src), "core_values": {"tool_types": hot_stats.tool_type.tolist()}, "limitations": "Migration only moves pre-existing hot state, not tool output."}

    # R2-4
    comp = norm_policy(replay)
    order = ["Session-local", "Load-balance-only", "WaferAgent-role-fixed", "WaferAgent-role-learned", "WaferAgent-role-shuffled"]
    comp4 = comp.set_index("policy").loc[[x for x in order if x in set(comp.policy)]].reset_index()
    src = FIG / "fig_r2_4_source.csv"
    comp4.to_csv(src, index=False)
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 1.9))
    labels = [x.replace("WaferAgent-role-", "").replace("Session-local", "session").replace("Load-balance-only", "balance") for x in comp4.policy]
    for ax, metric, title in zip(axs, ["norm_traffic_mean", "latency_p95", "norm_link_mean"], ["Hop traffic", "P95 latency", "Max link util."]):
        ax.bar(labels, comp4[metric], color=colors[: len(comp4)])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    paths = save(fig, "fig_r2_4_role_controls")
    plt.close(fig)
    report["Figure R2-4"] = {"files": paths, "source_csv": str(src), "core_values": {}, "limitations": "Learned/fixed/shuffled controls use the same session graph and differ only in role labels/layout."}

    # R2-5
    policies = ["Random", "Load-balance-only", "Session-local", "Prefix-cache-only", "Single-home", "Replicate-all", "WaferAgent-prefix", "WaferAgent-toolgap", "WaferAgent-role-learned", "WaferAgent-full"]
    comp5 = comp.set_index("policy").loc[[p for p in policies if p in set(comp.policy)]].reset_index()
    src = FIG / "fig_r2_5_source.csv"
    comp5.to_csv(src, index=False)
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.0))
    labels = [p.replace("WaferAgent-", "WA-").replace("Load-balance-only", "LB") for p in comp5.policy]
    for ax, metric, title in zip(axs, ["norm_latency_mean", "norm_traffic_mean", "norm_link_mean", "norm_sram_mean"], ["Latency", "Hop-KV", "Max link", "SRAM"]):
        ax.bar(range(len(comp5)), comp5[metric], color=colors[0])
        ax.axhline(1, linestyle="--", color="#333333", linewidth=0.8)
        ax.set_title(title)
        ax.set_xticks(range(len(comp5)))
        ax.set_xticklabels(labels, rotation=55, ha="right")
    fig.tight_layout(w_pad=0.6)
    paths = save(fig, "fig_r2_5_end_to_end")
    plt.close(fig)
    report["Figure R2-5"] = {"files": paths, "source_csv": str(src), "core_values": {}, "limitations": "Oracle excluded from deployable policy comparison."}

    # R2-6
    abl = sens[sens.sensitivity_axis.eq("incremental_ablation")].copy()
    order = ["Baseline", "+prefix", "+tool-gap", "+role", "Full"]
    rows = []
    base_lat = abl[abl.sensitivity_value.eq("Baseline")]["task_latency_ms"].mean()
    base_tr = abl[abl.sensitivity_value.eq("Baseline")]["hop_weighted_kv_traffic_bytes"].mean()
    for label in order:
        g = abl[abl.sensitivity_value.eq(label)]
        rows.append({"step": label, "norm_latency": g.task_latency_ms.mean() / base_lat, "norm_traffic": g.hop_weighted_kv_traffic_bytes.mean() / base_tr})
    abl_df = pd.DataFrame(rows)
    src = FIG / "fig_r2_6_source.csv"
    abl_df.to_csv(src, index=False)
    fig, ax = plt.subplots(1, 1, figsize=(3.45, 2.2))
    x = np.arange(len(abl_df))
    ax.plot(x, abl_df.norm_latency, marker="o", label="Latency", color=colors[0])
    ax.plot(x, abl_df.norm_traffic, marker="s", label="Traffic", color=colors[1])
    ax.axhline(1, linestyle="--", color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(abl_df.step, rotation=25, ha="right")
    ax.set_ylabel("Normalized")
    ax.legend()
    fig.tight_layout()
    paths = save(fig, "fig_r2_6_incremental_ablation")
    plt.close(fig)
    report["Figure R2-6"] = {"files": paths, "source_csv": str(src), "core_values": abl_df.to_dict("records"), "limitations": "Ablation is cumulative over the same replay input."}

    (ROOT / "figure_report_round2.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(make_figures(), indent=2)[:4000])
