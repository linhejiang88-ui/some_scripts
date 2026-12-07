#!/usr/bin/env bash
# 启动本地 vLLM 的 OpenAI 兼容服务，供 run_verify.py 复核规则标签使用。
#
# 两个必须（缺一即启动失败，详见 ../references/environment.md）：
#   1. 用 ./venv-serve/bin/python：conda py312 的 vllm 是 CUDA 0.10.1，但 transformers 5.x 与
#      vLLM API 冲突，venv-serve 是用 system-site-packages 叠 transformers 4.57 的兼容层；
#      系统默认 python 的 vllm 是 ROCm 版，A10 上不可用。
#   2. VLLM_PLUGINS="" 屏蔽 ms-swift 注入的坏插件。
#
# 用法: ./start_vllm.sh              后台启动，日志 out/llm_verify/logs/vllm_server.log
#      ./start_vllm.sh --foreground  前台运行
#      ./start_vllm.sh --status      查看状态/健康
#      ./start_vllm.sh --stop        停止本机 vllm 服务
# 可覆盖: MODEL_PATH SERVED_NAME PORT PY MAX_MODEL_LEN GPU_MEM_UTIL LOG
set -euo pipefail
cd "$(dirname "$0")"

SKILL="$(cd .. && pwd)"
REPO="$(cd "$SKILL/../.." && pwd)"
MODEL_PATH="${MODEL_PATH:-/mnt/workspace/work_dir/data/Qwen3-4B-Instruct-2507}"
SERVED_NAME="${SERVED_NAME:-$(basename "$MODEL_PATH")}"
PORT="${PORT:-8000}"
PY="${PY:-$SKILL/venv-serve/bin/python}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
LOG_DIR="${LOG:-$REPO/out/llm_verify/logs}"
mkdir -p "$LOG_DIR"

health() { curl -s -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; }

case "${1:-}" in
  --stop)
    pkill -f "vllm.entrypoints.openai.api_server" && echo "已发送停止信号" || echo "没有运行中的服务"
    exit 0 ;;
  --status)
    pgrep -af "vllm.entrypoints.openai.api_server" || echo "进程：无"
    health && echo "健康：OK (port $PORT)" || echo "健康：不可达 (port $PORT)"
    exit 0 ;;
esac

if health; then echo "服务已在运行 (port $PORT)"; exit 0; fi
[ -x "$PY" ] || { echo "找不到 $PY（venv-serve 兼容层缺失，见 ../references/environment.md）"; exit 1; }
[ -d "$MODEL_PATH" ] || { echo "找不到模型目录 $MODEL_PATH"; exit 1; }
export VLLM_PLUGINS="${VLLM_PLUGINS-}"

CMD=("$PY" -m vllm.entrypoints.openai.api_server
     --model "$MODEL_PATH"
     --served-model-name "$SERVED_NAME"
     --host 127.0.0.1 --port "$PORT"
     --max-model-len "$MAX_MODEL_LEN"
     --gpu-memory-utilization "$GPU_MEM_UTIL")

if [[ "${1:-}" == "--foreground" ]]; then
  exec "${CMD[@]}"
fi

setsid nohup "${CMD[@]}" >> "$LOG_DIR/vllm_server.log" 2>&1 < /dev/null &
echo "vLLM 服务已后台启动 (port $PORT, model $SERVED_NAME)，日志: $LOG_DIR/vllm_server.log"
echo "4B/A10 约需 60-90s 加载，就绪检测: $0 --status"
