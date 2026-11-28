#!/bin/bash
# Quick local benchmark for MiniCPM5 vs LFM2.5 / vibethinker reference
# Runs on xwing with ROCm llama-server

BASE_DIR="$HOME/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-amd-rocm-avx2-2.34.0"
MODEL_DIR="$HOME/.lmstudio/models"

# Models to benchmark (local gguf paths)
MODELS=(
  "MiniCPM5-1B-Q4_K_M:openbmb/MiniCPM5-1B-GGUF/MiniCPM5-1B-Q4_K_M.gguf"
  "MiniCPM5-1B-Q8_0:openbmb/MiniCPM5-1B-GGUF/MiniCPM5-1B-Q8_0.gguf"
  "MiniCPM5-2B-Q4_K_M:openbmb/MiniCPM5-2B-GGUF/MiniCPM5-2B-Q4_K_M.gguf"
  "MiniCPM5-2B-Q8_0:openbmb/MiniCPM5-2B-GGUF/MiniCPM5-2B-Q8_0.gguf"
)

PORT_START=38890

# PIDs of llama-server instances launched by this script, stored as "pid:port".
# Only PIDs in this list are ever signalled; the cmdline check guards against a
# recycled PID or a server started by somebody else.
SERVER_PIDS=()

is_our_server() {
  local pid=$1 port=$2 cmd
  [[ -r "/proc/$pid/cmdline" ]] || return 1
  cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null) || return 1
  [[ "$cmd" == *"$BASE_DIR/llama-server"* && "$cmd" == *"--port $port "* ]]
}

stop_server() {
  local pid=$1 port=$2 entry kept=()
  if is_our_server "$pid" "$port"; then
    kill "$pid" 2>/dev/null || true
  fi
  for entry in "${SERVER_PIDS[@]}"; do
    [[ "${entry%%:*}" == "$pid" ]] || kept+=("$entry")
  done
  SERVER_PIDS=("${kept[@]}")
  return 0
}

stop_servers() {
  local entry pid port
  for entry in "${SERVER_PIDS[@]}"; do
    pid=${entry%%:*}
    port=${entry##*:}
    stop_server "$pid" "$port"
  done
  SERVER_PIDS=()
  return 0
}

on_exit() {
  local rc=$?
  stop_servers
  return "$rc"
}

# Clean up on every normal/abnormal exit. INT/TERM/HUP keep their conventional
# exit codes; ERR cleans up but does not change the script's exit status.
trap on_exit EXIT
trap stop_servers ERR
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

echo "=== MiniCPM5 Quick Benchmark — xwing localhost ==="
echo "Host: $(hostname) - $(cat /proc/cpuinfo | grep 'model name' | head -1)"
echo "Memory: $(free -h | grep Mem | awk '{print $2}')"
echo "Backend: $BASE_DIR/llama-server"
echo ""

for model_def in "${MODELS[@]}"; do
  IFS=':' read -r name path <<< "$model_def"
  port=$((PORT_START + ${#MODELS[@]} - 1))
  PORT_START=$((PORT_START + 1))

  echo "--- Testing $name ---"
  echo "Path: $MODEL_DIR/$path"
  echo "Port: $port"

  # `setsid` may fork, so $! is not necessarily the llama-server PID. A tiny
  # wrapper writes the real PID from inside the new session, then execs the
  # server (exec keeps that PID).
  pidfile="/tmp/minicpm5_bench_${name}.pid"
  rm -f "$pidfile"

  # Defer signals until the new PID is tracked. Without this, a signal in the
  # launch window could run the cleanup trap before the server is registered
  # and leave it running. The signal is replayed after registration.
  pending_signal=""
  trap 'pending_signal=INT' INT
  trap 'pending_signal=TERM' TERM
  trap 'pending_signal=HUP' HUP
  trap '' ERR

  setsid bash -c 'echo "$$" > "$1"; exec "${@:2}"' _ "$pidfile" \
    "$BASE_DIR/llama-server" \
    -m "$MODEL_DIR/$path" \
    --host 127.0.0.1 --port "$port" \
    -ngl 99 -c 2048 \
    --no-warmup --no-webui \
    > "/tmp/minicpm5_bench_${name}.log" 2>&1 &

  launcher_pid=$!
  pid=""
  for i in {1..20}; do
    if [[ -s "$pidfile" ]]; then
      pid=$(cat "$pidfile")
      break
    fi
    sleep 0.1
  done
  [[ -n "$pid" ]] || pid=$launcher_pid
  SERVER_PIDS+=("$pid:$port")

  trap stop_servers ERR
  trap 'exit 130' INT
  trap 'exit 143' TERM
  trap 'exit 129' HUP
  echo "Started PID: $pid"
  case "$pending_signal" in
    INT) exit 130 ;;
    TERM) exit 143 ;;
    HUP) exit 129 ;;
  esac

  # Wait for server
  for i in {1..30}; do
    if curl -s "http://127.0.0.1:$port/v1/models" | grep -q '"id"'; then
      echo "✅ $name is READY (port $port)"
      break
    else
      echo "  ... waiting ($i)"
      sleep 1
    fi
  done

  # Quick inference probe
  echo "Running quick inference..."
  start_time=$(date +%s)
  curl -s -X POST "http://127.0.0.1:$port/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"test","messages":[{"role":"user","content":"Say OK briefly."}],"max_tokens":10,"temperature":0.0}' \
    | head -c 500
  echo ""
  end_time=$(date +%s)
  echo "Response time: $((end_time - start_time))s"

  # Stop server (and drop it from the tracked list)
  stop_server "$pid" "$port"
  echo "Stopped $name (PID $pid)"
  echo ""
done

echo "=== Quick Benchmark Complete ==="
echo "Results saved to /tmp/minicpm5_bench_*.log"
