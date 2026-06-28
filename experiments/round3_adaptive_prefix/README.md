# Round3 Adaptive Prefix Admission

This directory replays the frozen Round2 trace with natural-only filtering and
admission-controlled prefix placement.

Round3 does not rerun the agent workload or call the model. The SGLang/Qwen27B
server used for the inherited trace is recorded as:

```text
endpoint: http://127.0.0.1:30004/v1
model: qwen3.6-27b-sglang-gpu1
model path: /data2/model_zoo/Qwen/Qwen3.6-27B
```

Run:

```bash
./run_all_round3.sh
```

Frozen Round2 inputs are copied into this directory as:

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
inherited_summary_round2.json
```

Main outputs:

```text
wafer_replay_natural.csv
wafer_replay_all.csv
sensitivity_adaptive_prefix.csv
sensitivity_toolgap_role.csv
ablation_adaptive.csv
ablation_old_prefix.csv
admission_decisions.csv
figures_round3/
figure_report_round3.json
summary_round3.json
analysis_report_round3.md
```

Main figures use natural-only replay. Controlled fan-out rows are only used in
Figure R3-5 as sanity/stress evidence.
