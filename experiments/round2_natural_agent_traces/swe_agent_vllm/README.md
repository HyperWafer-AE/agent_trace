# vLLM GPU1 + mini-SWE-agent SWE-bench Smoke

This directory records a real mini-SWE-agent run against a local vLLM OpenAI-compatible server on GPU1.

## Server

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

The local `/data2/model_zoo/Qwen/Qwen3.6-27B` checkpoint was checked but not used: its `qwen3_5` architecture is not supported by the installed vLLM 0.6.4.post1 / transformers 4.46.3 stack.

## SWE-bench Run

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

The agent made real shell calls inside the SWE-bench container but did not solve the task within the 8-step limit. The failed run is kept as real trace data rather than filtered out.

The earlier `*_schema_error_partial.traj.json` file is a one-step partial run kept to document the LiteLLM/vLLM message-history compatibility error fixed by `vllm_litellm_model.py`.

## Compatibility Wrapper

`vllm_litellm_model.py` strips LiteLLM provider-private response fields from chat history before sending the next turn to vLLM. Without it, vLLM rejects subsequent turns with OpenAI schema validation errors.
