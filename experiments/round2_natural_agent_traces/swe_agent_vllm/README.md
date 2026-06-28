# mini-SWE-agent SWE-bench Runs

This directory records real mini-SWE-agent runs against local OpenAI-compatible
servers on GPU1. The vLLM/7B run is kept for reproducibility from the earlier
smoke test. The newer Round2 supplemental run uses the SGLang 27B server already
serving the main trace collection.

## SGLang 27B Supplemental Run

Endpoint:

```text
http://127.0.0.1:30004/v1
```

Model:

```text
qwen3.6-27b-sglang-gpu1
```

Command:

```bash
PORT=30004 \
SERVED_MODEL=qwen3.6-27b-sglang-gpu1 \
MODEL_PATH=/data2/model_zoo/Qwen/Qwen3.6-27B \
INSTANCE=django__django-13933 \
OUTPUT=experiments/round2_natural_agent_traces/swe_agent_vllm/trajectories/swebench_lite_test_django_13933_qwen_sglang27b.traj.json \
timeout 900 experiments/round2_natural_agent_traces/swe_agent_vllm/run_swebench_vllm_gpu1.sh
```

Summary:

```text
exit_status: RepeatedFormatError
llm_calls: 11
tool_calls: 11
prompt_tokens: 68298
completion_tokens: 1796
submission_bytes: 0
```

The agent made real shell calls inside the SWE-bench container, read Django
source and tests, and failed due repeated response-format issues after an
operator interrupt at the step-limit prompt. This failed run is retained as real
trace data rather than filtered out.

Files:

```text
trajectories/swebench_lite_test_django_13933_qwen_sglang27b.traj.json
swebench_lite_test_django_13933_sglang27b_summary.json
swebench_lite_test_django_13933_sglang27b_trace.jsonl
```

## Earlier vLLM Smoke Server

The tested server command is saved in `logs/vllm_gpu1_command.txt`.

```bash
CUDA_VISIBLE_DEVICES=1 /home/duzc/data/agent_wafer/.venv/bin/vllm serve /data2/hyb_data/models/Qwen2.5-7B-Instruct \
  --served-model-name qwen-vllm-gpu1 \
  --host 127.0.0.1 --port 30003 \
  --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --gpu-memory-utilization 0.72 --max-model-len 32768 \
  --disable-log-requests
```

The local `/data2/model_zoo/Qwen/Qwen3.6-27B` checkpoint was checked but not used
by this earlier vLLM smoke run: its `qwen3_5` architecture is not supported by
the installed vLLM 0.6.4.post1 / transformers 4.46.3 stack.

## Earlier vLLM SWE-bench Run

The real SWE-bench Lite instance is `django__django-13933` from the `test` split. This instance was selected because its Docker evaluation image already existed locally. A prior attempt on the default dev instance failed before agent execution because Docker could not pull the missing image through the configured registry mirror.

Reproduce the run after starting vLLM:

```bash
experiments/round2_natural_agent_traces/swe_agent_vllm/run_swebench_vllm_gpu1.sh
```

Main trajectory:

```text
trajectories/swebench_lite_test_django_13933_qwen_vllm_clean.traj.json
```

Lightweight trace JSONL exported from the trajectory:

```text
swebench_lite_test_django_13933_trace.jsonl
```

Result summary:

```text
exit_status: LimitsExceeded
llm_calls: 8
tool_calls: 8
prompt_tokens: 15570
completion_tokens: 676
submission_bytes: 0
```

The agent made real shell calls inside the SWE-bench container but did not solve
the task within the 8-step limit. The failed run is kept as real trace data
rather than filtered out.

The earlier `*_schema_error_partial.traj.json` file is a one-step partial run kept to document the LiteLLM/vLLM message-history compatibility error fixed by `vllm_litellm_model.py`.

## Compatibility Wrapper

`vllm_litellm_model.py` strips LiteLLM provider-private response fields from chat history before sending the next turn to vLLM. Without it, vLLM rejects subsequent turns with OpenAI schema validation errors.
