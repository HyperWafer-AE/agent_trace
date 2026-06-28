# Round2 Natural Agent Trace Analysis

## Data scale

- Sessions: 72 total, 56 natural, 16 controlled.
- LLM calls: 652 (0 timeout/error calls retained).
- Tool calls: 314.
- Fan-out events: 98 total, 86 natural, 12 controlled.
- Hot-state tool gaps: 314 across build, docker, file_read, patch, search, shell, test.
- Failed/incomplete sessions retained: 14.

## Hypothesis verdicts

- Shared-prefix fan-out characterization: **supported**. Natural fan-out events = 86; controlled sweep covers degree 1/2/4/8.
- Shared-prefix wafer placement benefit: **partial/weak in the default replay**. The trace has large reusable prefixes, but the current prefix/full policies are too aggressive under the default SRAM and movement-cost parameters.
- Tool-gap migration: **supported**. Hot-state gaps = 314 across 7 tool types; WaferAgent-toolgap normalized latency = 0.787 versus Session-local.
- Role-aware placement: **partial**. Learned-role beats shuffled-role in hop traffic (0.948 vs. 1.249 normalized, learned/shuffled ratio = 0.759) and modestly beats Session-local, but the gain is not enough to rescue the full policy when combined with aggressive prefix replication.
- End-to-end replay: **not a claimed win in the default configuration**. WaferAgent-full normalized latency = 1.212 and normalized hop traffic = 1.694, so Figure R2-5/R2-6 should be read as a control result exposing the need to tune prefix replication rather than as final deployable-system evidence.

## Natural vs controlled

Natural sessions come from the self-written dynamic runtime over Terminal-Bench and local repo-repair/debug tasks. Controlled fan-out sessions are labeled separately and only used for stress/sensitivity claims.

A supplemental mini-SWE-agent/SWE-bench Lite run against the GPU1 SGLang 27B server is kept in `swe_agent_vllm/`. It contains 11 LLM calls and 11 shell tool calls for `django__django-13933`, exits with `RepeatedFormatError`, and is not mixed into the main Round2 CSVs or replay averages.

## Replay status

The wafer replay is analytical, not a real wafer kernel. Round2 moves policy constants into `config_round2.yaml` and reports raw replay outputs plus sensitivity over link bandwidth, SRAM, and role prediction accuracy.

## Limitations

- The main CSV/replay pipeline uses a self-written dynamic runtime; mini-SWE-agent is included only as a supplemental SWE-bench trajectory, not yet as a fully instrumented main workload source. SWE-agent, Aider, and OpenHands were not integrated in this round.
- The SGLang 27B server on GPU1 completed the main trace with 0 LLM timeout/error calls. Any future timeout/error calls should be retained and not replaced.
- `first_token_time` is unavailable because the robust call path uses non-streaming curl with a hard timeout.
- Role graph evidence still depends on the dynamic runtime's role vocabulary; learned-vs-fixed-vs-shuffled controls are included but not a proof of generality.
- Wafer parameters are calibrated only analytically; real fabric counters and kernel-level validation remain future work. The default replay shows that aggressive prefix replication can hurt latency/traffic, so the prefix policy requires additional calibration before it can support an end-to-end improvement claim.

## Figures

- Figure R2-1: source `fig_r2_1_source.csv`; Natural role branching comes from the dynamic runtime; controlled sweep is labeled separately.
- Figure R2-2: source `fig_r2_2_source.csv`; Panel b-d use trace-derived controlled fan-out proxies plus replay source data.
- Figure R2-3: source `fig_r2_3_source.csv`; Migration only moves pre-existing hot state, not tool output.
- Figure R2-4: source `fig_r2_4_source.csv`; Learned/fixed/shuffled controls use the same session graph and differ only in role labels/layout.
- Figure R2-5: source `fig_r2_5_source.csv`; Oracle excluded from deployable policy comparison. The default full policy is worse than Session-local and should not be presented as a main benefit.
- Figure R2-6: source `fig_r2_6_source.csv`; Ablation is cumulative over the same replay input and shows prefix replication as the current negative component.

## Next steps

- Promote the mini-SWE-agent/SGLang path into the main trace logger instead of keeping it as a supplemental trajectory.
- Add server-side prefix-cache counters and per-link replay calibration.
- Run larger natural tasks with streaming TTFT capture when model serving is isolated.
