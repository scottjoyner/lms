#!/bin/bash
# Regression check: quick_bench.sh cleanup must never signal a bystander
# llama-server listening on an unrelated port. Stubs only; no real server starts.
set -uo pipefail

ROOT=$(mktemp -d)
BACKEND="$ROOT/home/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-amd-rocm-avx2-2.34.0"
SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/quick_bench.sh"
export HOME="$ROOT/home"
export PATH="$ROOT/bin:$PATH"
mkdir -p "$ROOT/bin" "$BACKEND"

cleanup() {
  pkill -f -- "$BACKEND/llama-server" 2>/dev/null || true
  rm -f /tmp/minicpm5_bench_*.pid /tmp/minicpm5_bench_*.log
  rm -rf "$ROOT"
}
trap cleanup EXIT

cat > "$BACKEND/llama-server" <<'STUB'
#!/bin/bash
# Stays alive until signalled; cmdline still contains the backend path and port.
child=""
cleanup() { trap - TERM INT EXIT; [[ -n "$child" ]] && kill "$child" 2>/dev/null || true; exit 0; }
trap cleanup TERM INT EXIT
sleep 300 & child=$!
wait "$child"
STUB
chmod +x "$BACKEND/llama-server"

cat > "$ROOT/bin/curl" <<'STUB'
#!/bin/bash
if [[ "$*" == *"/v1/models"* ]]; then
  [[ "${STUB_CURL_MODE:-}" == failall ]] && exit 1
  echo '{"data":[{"id":"stub-model"}]}'
else
  echo '{"choices":[{"message":{"content":"OK"}}]}'
fi
STUB
chmod +x "$ROOT/bin/curl"

# Bystander: same backend path, port 9999 (unrelated to the benchmark's ports).
"$BACKEND/llama-server" --port 9999 >/dev/null 2>&1 &
bystander=$!
/usr/bin/sleep 0.2

fails=0
bystander_alive() {
  if kill -0 "$bystander" 2>/dev/null; then
    echo "PASS: bystander server on port 9999 survived $1"
  else
    echo "FAIL: bystander server on port 9999 was killed by $1"
    fails=$((fails + 1))
  fi
}

echo "=== Normal completion ==="
rm -f /tmp/minicpm5_bench_*.pid /tmp/minicpm5_bench_*.log
bash "$SCRIPT" > "$ROOT/normal.out" 2>&1
rc=$?
if [[ "$rc" == 0 && "$(grep -c 'Stopped .* (PID' "$ROOT/normal.out")" == 4 ]]; then
  echo "PASS: benchmark completed and stopped its 4 own servers"
else
  echo "FAIL: benchmark did not complete cleanly (rc=$rc)"
  fails=$((fails + 1))
fi
bystander_alive "normal completion"

echo "=== SIGINT mid-run ==="
export STUB_CURL_MODE=failall
rm -f /tmp/minicpm5_bench_*.pid /tmp/minicpm5_bench_*.log
set -m  # background script must not inherit SIGINT=ignore
bash "$SCRIPT" > "$ROOT/int.out" 2>&1 &
script_pid=$!
set +m
for _ in $(seq 1 100); do
  [[ -s /tmp/minicpm5_bench_MiniCPM5-1B-Q4_K_M.pid ]] && break
  /usr/bin/sleep 0.05
done
/usr/bin/sleep 0.3
kill -INT "$script_pid"
wait "$script_pid"; rc=$?
if [[ "$rc" == 130 ]]; then
  echo "PASS: INT trap exited 130"
else
  echo "FAIL: INT trap exit code $rc (expected 130)"
  fails=$((fails + 1))
fi
bystander_alive "INT trap"

echo "=== Failures: $fails ==="
exit "$fails"
