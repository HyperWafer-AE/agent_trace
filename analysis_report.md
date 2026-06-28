# Trace-Guided Fabric-Aware Serving Prototype

Generated: 2026-06-28T14:59:53+0800

## Environment and model

- Python: `/home/duzc/data/agent_wafer/.venv/bin/python`
- Model directory: `/data2/model_zoo/Qwen/Qwen3.6-27B`
- KV config source: `config_json_text_config`
- KV bytes/token: `262144`
- Serving: local OpenAI-compatible SGLang endpoint (`qwen-local`). vLLM is installed in the project venv, but the H100s were already occupied by SGLang, so this run reused the active server instead of starting a new vLLM process.
- LLM calls use non-streaming `curl --max-time` for robust experiment completion under shared-server load; `first_token_time` is therefore null in the main trace.

## Workload source

- Coding workload: local Terminal-Bench software-engineering tasks under `/data2/lx/code/terminal-bench`.
- Multi-role workload: the same real tasks wrapped in planner / worker-coder / searcher / tool-tester / reviewer-verifier / summarizer LLM roles.
- All sessions include real LLM calls and real shell/file/test tool commands. Failed tests are retained.

## Trace counts

- Sessions: 30
- Coding sessions: 20
- Multi-role sessions: 10
- LLM calls: 130
- Tool calls: 140
- LLM calls with recorded API timeout/error: 20
- Fan-out events: 10
- Tool-gap events: 140
- Tool-gap events with hot state: 30
- Quality gate met: True

## Hypothesis checks

1. Shared-prefix fan-out: supported. Median shared-prefix ratio = 0.870; estimated replication waste = 2.285 GB.
2. Tool-gap migration: supported. Coverable fraction = 1.000; mean hidden migration ratio = 1.000.
3. Role-aware placement: weak/partial. Transition entropy = 3.252; top-3 edge mass = 0.417.
4. 2D wafer replay benefit: supported in replay. WaferAgent-full normalized latency = 0.810; normalized hop traffic = 0.460.

## Figure conclusions

- Figure 1: source `fig1_source.csv`; Derived from real harness traces; migration time is an analytical mesh estimate.
- Figure 2: source `fig2_source.csv`; Simplified analytical replay; compares relative policy effects, not real wafer kernel runtime.
- Figure 3: source `fig3_source.csv`; Ablations are replay policies over the same real trace, not separately rerun workloads.
- Figure 4: source `fig4_source.csv`; Sensitivity scales trace-derived bytes/gaps/accuracy for sanity; it is intentionally not claimed as a real workload result.

## Limitations and next steps

- This is a systems-paper prototype, not a kernel-accurate wafer simulator.
- The main trace data is real, but Figure 4 sensitivity deliberately scales trace-derived quantities for sanity checking.
- SWE-bench was not downloaded in this run; the coding workload uses local Terminal-Bench tasks because they were already available with Docker images and tests.
- Test success is not cherry-picked. Failing and incomplete task sessions remain in the trace and CSVs.
- `first_token_time` is null in this run because the robust path uses non-streaming `curl --max-time` to avoid hanging on the shared SGLang service.
- LLM timeout/error calls are retained as real failed calls; no replacement text is fabricated.
- Next steps: run official SWE-bench Lite/Verified with the same logger, add real server-side prefix-cache counters, and calibrate mesh bandwidth/SRAM against target wafer hardware.
- Failed/incomplete sessions retained: 11.
