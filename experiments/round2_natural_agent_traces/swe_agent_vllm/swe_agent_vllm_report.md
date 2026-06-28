# SWE-agent/vLLM GPU1 Real Run Report

## Environment

- GPU target: GPU1, NVIDIA H100 PCIe.
- vLLM endpoint: `http://127.0.0.1:30003/v1`.
- Served model: `/data2/hyb_data/models/Qwen2.5-7B-Instruct` as `qwen-vllm-gpu1`.
- vLLM flags: prefix caching enabled, OpenAI tool calling enabled, `hermes` tool parser.
- Tool-call probe: `logs/tool_call_probe.json` returned a valid `bash` tool call.

The requested local 27B model at `/data2/model_zoo/Qwen/Qwen3.6-27B` was not served by vLLM because the installed stack does not support `qwen3_5` / `Qwen3_5ForConditionalGeneration`.

## Workload

- Agent: mini-SWE-agent 2.4.2, SWE-agent family lightweight runner.
- Benchmark: SWE-bench Lite.
- Split: `test`.
- Instance: `django__django-13933`.
- Docker image: `swebench/sweb.eval.x86_64.django_1776_django-13933:latest`, already present locally.

## Result

The run produced a real LLM/tool trajectory:

- LLM calls: 8.
- Shell tool calls: 8.
- Failed shell tool calls: 5.
- Prompt tokens: 15,570.
- Completion tokens: 676.
- Exit status: `LimitsExceeded`.
- Submission bytes: 0.

The model did not solve the task within the 8-step limit. It repeatedly attempted unavailable interactive editors (`vim`, `nano`) despite the prompt guidance, then used weak grep commands and reached the step limit. This is retained as a failed real trace, not cherry-picked away.

## Notes

- A first attempt reached one successful tool call but failed on the second LLM call because LiteLLM replayed `provider_specific_fields` into message history and vLLM rejected the strict OpenAI schema. The local wrapper `vllm_litellm_model.py` fixes only that transport artifact.
- A default SWE-bench Lite dev instance attempted to use `marshmallow-code__marshmallow-1343`, but the Docker image was missing locally and pull failed through the configured mirror `docker.mirrors.ustc.edu.cn`.
- This smoke run validates that GPU1 vLLM + OpenAI tool calls + SWE-bench Docker execution works end-to-end, but it is not yet a strong SWE-bench accuracy result.
