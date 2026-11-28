# MiniCPM5 local serving quick benchmark (xwing)

`quick_bench.sh` is a small, self-contained smoke test that loads four local
MiniCPM5 GGUF quantizations through a ROCm `llama-server` and sends one chat
completion to each. It checks that a model loads and responds, and surfaces
response-format differences. It is **not** an agentic accuracy benchmark and is
unrelated to the EXP-053 source-proxy aggregates published on `main` under
`research/EXP053-*`.

## Running

Prerequisites (hard-coded in the script, edit there if your layout differs):

- llama.cpp `2.34.0` ROCm AVX2 backend installed at
  `$HOME/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-amd-rocm-avx2-2.34.0`
- GGUFs under `$HOME/.lmstudio/models/openbmb/MiniCPM5-{1B,2B}-GGUF/`
  (`Q4_K_M` and `Q8_0` for each size)

```sh
bash benchmarks/minicpm5-vibethinker-comparison/quick_bench.sh
```

For each model the script starts a server on a loopback port, waits for
`/v1/models`, sends a single `Say OK briefly.` request (`max_tokens=10`,
`temperature=0`), and then stops the server. Per-model server logs are written
to `/tmp/minicpm5_bench_*.log`.

Cleanup: the script records the PID of every `llama-server` it starts (using a
small wrapper, since `setsid` may fork and make `$!` unreliable) and stops those
PIDs on normal exit and on `ERR`, `INT`, `TERM`, or `HUP`. Before signalling, it
verifies the PID still belongs to that script's server on that port, so an
unrelated `llama-server` is never killed. Exit codes and output are unchanged.
A `SIGKILL` of the script (or a machine crash) cannot run traps, so an
occasional manual check for leftover `llama-server` processes is still prudent.

## Verified results (xwing, backend 2.34.0)

| Model | Load | Response format |
|---|---|---|
| MiniCPM5-1B Q4_K_M | OK (<1s) | `reasoning_content` present, `content` empty |
| MiniCPM5-1B Q8_0 | OK (<1s) | `reasoning_content` present, `content` empty |
| MiniCPM5-2B Q4_K_M | OK (<1s) | longer, structured `reasoning_content`; `content` empty |
| MiniCPM5-2B Q8_0 | OK (~3s) | `reasoning_content` present, `content` empty |

The 2B quants fail to load with llama.cpp 2.32.0
(`unknown pre-tokenizer type: 'minicpm5'`); backend 2.34.0 resolves that.

The empty `content` / populated `reasoning_content` shape means a harness that
parses tool calls only out of `content` will not see MiniCPM5 output. Adapting a
harness to that format is a separate follow-up and is **not** validated by
this smoke test.
