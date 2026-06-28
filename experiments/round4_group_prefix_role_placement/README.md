# Round4 Group Prefix and Traffic-Aware Role Placement

Round4 is a replay/modeling correction on top of Round3. It does not rerun the
agent workload and does not call the SGLang/Qwen model.

Inherited model context:

```text
endpoint: http://127.0.0.1:30004/v1
model: qwen3.6-27b-sglang-gpu1
model path: /data2/model_zoo/Qwen/Qwen3.6-27B
round4 model calls: 0
```

Inputs are read from `../round3_adaptive_prefix/`:

```text
sessions.csv
llm_calls.csv
tool_calls.csv
prompt_blocks.csv
fanout_events.csv
tool_gap_events.csv
role_transitions.csv
kv_reuse_edges.csv
critical_path_edges.csv
config_round3.yaml
```

Run:

```bash
./run_all_round4.sh
```

Main outputs:

```text
prefix_groups.csv
prefix_admission_decisions_round4.csv
prefix_group_replay_breakdown.csv
role_transition_graph.csv
role_placement_map_round4.csv
role_placement_costs.csv
role_alpha_beta_sweep.csv
wafer_replay_round4_natural.csv
wafer_replay_round4_all_sanity.csv
ablation_round4.csv
sensitivity_group_prefix.csv
sensitivity_role_placement.csv
summary_round4.json
analysis_report_round4.md
figures_round4/
figure_report_round4.json
```

Main claims use natural-only replay. Controlled fan-out remains sanity/stress
only.
