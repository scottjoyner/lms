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

  # Quick start with minimal config for speed test
  setsid "$BASE_DIR/llama-server" \
    -m "$MODEL_DIR/$path" \
    --host 127.0.0.1 --port $port \
    -ngl 99 -c 2048 \
    --no-warmup --no-webui \
    > "/tmp/minicpm5_bench_${name}.log" 2>&1 &

  pid=$!
  echo "Started PID: $pid"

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

  # Stop server
  kill $pid 2>/dev/null || true
  echo "Stopped $name (PID $pid)"
  echo ""
done

echo "=== Quick Benchmark Complete ==="
echo "Results saved to /tmp/minicpm5_bench_*.log"
