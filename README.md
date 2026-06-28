# Wafer Agent Traces

This directory contains a reproducible prototype for:

**Trace-Guided Fabric-Aware Serving for Agent Workflows on Wafer-Scale Chips**

The pipeline runs real local agent workloads, logs LLM/tool traces, derives KV
reuse and workflow-structure metrics, replays them on a simplified 2D wafer mesh,
and generates ISCA-style figures.

## One-command run

```bash
./run_all.sh
```

Defaults: 20 coding sessions plus 10 multi-role sessions using the local
`qwen-local` OpenAI-compatible SGLang server at ports 30001/30002.

Useful shorter run:

```bash
./run_all.sh --coding-count 2 --multi-count 1
```

## Outputs

- `raw_traces.jsonl`
- `sessions.csv`
- `llm_calls.csv`
- `tool_calls.csv`
- `prompt_blocks.csv`
- `fanout_events.csv`
- `tool_gap_events.csv`
- `role_transitions.csv`
- `kv_reuse_edges.csv`
- `wafer_replay_results.csv`
- `summary.json`
- `figures/*.pdf`, `figures/*.svg`, `figures/*.png`
- `figure_report.json`
- `analysis_report.md`

## Notes

- Main workload traces are not synthetic: every LLM call hits the local model
  endpoint and every tool event executes a real command.
- Figure 4 sensitivity scales trace-derived quantities and is marked as a sanity
  sweep, not a main workload result.
- vLLM is checked by `environment.json`. This run uses the active SGLang service
  to avoid taking over H100s already serving `/data2/model_zoo/Qwen/Qwen3.6-27B`.
