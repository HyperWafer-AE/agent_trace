#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${ROOT_DIR}/../../.." && pwd)"
PORT="${PORT:-30003}"
MODEL_PATH="${MODEL_PATH:-/data2/hyb_data/models/Qwen2.5-7B-Instruct}"
SERVED_MODEL="${SERVED_MODEL:-qwen-vllm-gpu1}"
INSTANCE="${INSTANCE:-django__django-13933}"
OUTPUT="${OUTPUT:-${ROOT_DIR}/trajectories/swebench_lite_test_django_13933_qwen_vllm_clean.traj.json}"

mkdir -p "${ROOT_DIR}/logs" "${ROOT_DIR}/trajectories"

cat > "${ROOT_DIR}/logs/vllm_gpu1_command.txt" <<EOF
CUDA_VISIBLE_DEVICES=1 vllm serve ${MODEL_PATH} \\
  --served-model-name ${SERVED_MODEL} \\
  --host 127.0.0.1 --port ${PORT} \\
  --enable-prefix-caching \\
  --enable-auto-tool-choice --tool-call-parser hermes \\
  --gpu-memory-utilization 0.72 --max-model-len 32768 \\
  --disable-log-requests
EOF

if ! curl --noproxy '*' -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
  echo "Start vLLM first with the command recorded in ${ROOT_DIR}/logs/vllm_gpu1_command.txt" >&2
  exit 2
fi

cd "${REPO_DIR}"
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
  NO_PROXY=127.0.0.1,localhost \
  HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  PYTHONPATH="${ROOT_DIR}" \
  OPENAI_API_KEY=EMPTY \
  OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1" \
  OPENAI_API_BASE="http://127.0.0.1:${PORT}/v1" \
  MSWEA_COST_TRACKING=ignore_errors \
  uvx --from mini-swe-agent mini-extra swebench-single \
    --subset lite --split test --instance "${INSTANCE}" \
    -m "openai/${SERVED_MODEL}" \
    --model-class vllm_litellm_model.VLLMLitellmModel \
    -c swebench.yaml \
    -c agent.step_limit=8 \
    -c model.model_kwargs.temperature=0 \
    -c model.model_kwargs.max_tokens=768 \
    -y -l 0 \
    -o "${OUTPUT}"
