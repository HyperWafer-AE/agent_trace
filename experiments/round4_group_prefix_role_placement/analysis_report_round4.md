# Round4 Group Prefix and Traffic-Aware Role Placement

## Setup

- Round4 is replay/modeling only; it did not call Qwen/SGLang (`model_calls_in_round4 = 0`).
- Inherited serving context: `qwen3.6-27b-sglang-gpu1` at `http://127.0.0.1:30004/v1`, model path `/data2/model_zoo/Qwen/Qwen3.6-27B`.
- Inputs are frozen Round3 trace CSVs from `experiments/round3_adaptive_prefix/`.
- Main results are natural-only. Controlled fan-out appears only in sanity/stress data.

## Data Scale

- Natural sessions: 56.
- Natural LLM calls: 544.
- Natural tool calls: 298.
- Natural fan-out events: 86.
- Natural hot-state tool gaps: 298.

## Required Questions

1. Current data supports the workload motivation: **supported**. Natural traces show shared-prefix fan-out, tool-gap windows, and skewed role transitions.
2. Group-level prefix admission has positive net saving: **yes**. Safe-state accepted 23.400 groups, rejected 62.600, copy traffic=2.306 GB-hop, avoided reads=5.674 GB-hop, net saving=3.368 GB-hop.
3. Traffic-aware role placement lowers hop traffic versus round3 role-learned-current: **yes**. Role-learned-current traffic=1.587x; Safe-state traffic=0.314x.
4. WaferAgent-safe-state versus Session-local: latency=0.933x, traffic=0.314x, SRAM=0.863x, max-link=1.166x. This is a **strong success**.
5. Claims we still cannot make: no real wafer hardware validation, no real SGLang prefix-cache hit counters, no proof that prefix replication alone improves performance, and no claim that controlled fan-out is natural evidence.
6. Paper story update: present agent traces as a state-reuse DAG. Tool-gap is the clean latency win. Prefix replication is a risk unless admitted at fan-out group granularity. Role placement must be traffic-aware; SRAM-only role locality can increase mesh traffic.

## Policy Table

| Policy | Latency | Traffic | SRAM | Max link |
|---|---:|---:|---:|---:|
| Session-local | 1.000 | 1.000 | 1.000 | 1.000 |
| Single-home | 1.000 | 1.000 | 1.000 | 1.000 |
| Replicate-all | 0.999 | 0.985 | 1.133 | 1.549 |
| WaferAgent-toolgap | 0.966 | 1.000 | 1.000 | 1.035 |
| WaferAgent-role-learned-current | 1.043 | 1.587 | 0.536 | 1.900 |
| WaferAgent-role-shuffled-control | 1.078 | 2.064 | 0.603 | 0.926 |
| WaferAgent-toolgap-role | 0.995 | 1.587 | 0.536 | 1.992 |
| WaferAgent-full-old-round3 | 1.024 | 1.978 | 0.860 | 3.048 |
| WaferAgent-full-adaptive-round3 | 0.995 | 1.587 | 0.556 | 1.992 |
| WaferAgent-safe-state | 0.933 | 0.314 | 0.863 | 1.166 |

## Limitations

- Replay is analytical, not a real wafer kernel or hardware counter trace.
- Main trace comes from the inherited self-written dynamic runtime.
- The supplemental mini-SWE-agent trajectory is not yet integrated into replay.
- No streaming TTFT is available.
- Group-prefix hit/miss is inferred from trace structure and mesh placement, not measured from a production cache.
