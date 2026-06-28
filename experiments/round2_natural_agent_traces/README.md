# Round2 Natural Agent Traces

This directory contains the second-round trace and wafer replay artifact.

The main Round2 run used the already-running SGLang OpenAI-compatible server on
GPU1:

```text
endpoint: http://127.0.0.1:30004/v1
model: qwen3.6-27b-sglang-gpu1
checkpoint: /data2/model_zoo/Qwen/Qwen3.6-27B
```

Run the reproducible pipeline:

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

## Current data scale

The committed Round2 run contains 72 sessions: 56 natural sessions and 16
controlled fan-out sessions. The main trace has 652 LLM calls, 314 tool calls,
98 fan-out events, and 314 hot-state tool gaps across build, docker, file_read,
patch, search, shell, and test tools.

## Supplementary SWE-bench agent run

The `swe_agent_vllm/` directory keeps real mini-SWE-agent/SWE-bench trajectories.
The newest supplemental run targets the GPU1 SGLang 27B server:

```text
trajectory: swe_agent_vllm/trajectories/swebench_lite_test_django_13933_qwen_sglang27b.traj.json
summary: swe_agent_vllm/swebench_lite_test_django_13933_sglang27b_summary.json
trace: swe_agent_vllm/swebench_lite_test_django_13933_sglang27b_trace.jsonl
exit_status: RepeatedFormatError
llm_calls: 11
tool_calls: 11
```

This supplemental SWE-bench run is preserved as failed real agent data; it is
not mixed into the main Round2 CSVs or policy replay averages.
