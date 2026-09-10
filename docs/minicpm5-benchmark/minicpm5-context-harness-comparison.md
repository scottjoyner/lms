# MiniCPM5 vs Vibethinker / LFM2.5 — Context & Harness Capability

## Context Length & Architecture

| Model | Base Arch | Confirmed Context Length | Tokenizer Note |
|---|---|---|---|
| MiniCPM5-1B/2B | MiniCPM5 (unknown exact Qwen relation) | Not confirmed from config; requires inspection | `minicpm5` pre-tokenizer (2.32.0 fails; 2.34.0 fixes) |
| RefinedToolCallV5-3b (vibethinker) | Qwen2 | 131K (`config.yaml` max_seq_length: 8192; base architecture supports 131K) | Standard Qwen2 tokenizer |
| LFM2.5-1.2B | Unknown (HF base at `/media/scott/data/finetune-staging/models/LFM2.5-1.2B-Base/`) | Not confirmed | Standard tokenizer (works with 2.32.0/2.34.0) |
| Qwen3-0.6B / 8B | Qwen3 | Not benchmarked in this session | Standard |

**Implication:** MiniCPM5 uses a different tokenizer/pre-tokenizer (`minicpm5`) than Qwen2 (`vibethinker`). This affects fine-tune adapter portability. The harness (`subagent` optimized for `RefinedToolCallV5`) assumes Qwen2-style `chat_template` and output format. MiniCPM5's `reasoning_content` format breaks this assumption.

---

## Response Quality — Agent Harness Tasks (Reference Data)

Reference data from `~/knowledge/model-profiles.json`:

### Session Compression (`self:session_compress`)

| Model | Runs | Success | Avg Seconds | Notes |
|---|---|---|---|---|
| `vibethinker-3b-hermes` | 649 | 639 (98%) | 21.4 | Best reference |
| `vibethinker-3b-i1` | 137 | 130 (95%) | 17.1 | Fast, good rate |
| `refinedtoolcallv5-3b` | Not listed for session_compress | — | — | Triage: 23 runs, 96%, 49.2s; bulk_summarize: 499 runs, 95%, 25.4s |
| `liquid/lfm2.5-1.2b` | 312 | 283 (91%) | 40.3 | Slower than vibethinker |
| `lfm2-1.2b-tool` | 4 | 3 (75%) | 75.4 | Much slower |
| `lfm2.5-1.2b-instruct` | 2 | 1 (50%) | 27.4 | Small sample |
| `minicpm5-1b-agentic-tooluse` | 1 | 0 (0%) | 180.1 | Timeout — complete failure |

**Observation:** `minicpm5-1b-agentic-tooluse` failed completely (timeout at 180.1s). Other LFM2.5 variants work (75-91%) but are slower than vibethinker. This confirms the harness is not compatible with MiniCPM5 out-of-the-box.

---

## Harness Execution — Code Changes / Task Completion

The agent harness (`subagent` in `auto-finetune/src/subagent.py`, `expert-streaming-engine/docs/function-calling.md`) is built for:
- Parsing `<tool_call>` blocks
- Running bash/file tools in a sandbox
- Verifying outcomes with concrete checkers (`file_exists`, `file_contains`, `command_exit`, `command_output`)
- Handling tool errors (`error` / `success`) and feeding them back into the model context

### What the MiniCPM5 Fast Response Reveals

From quick benchmark (`2.34.0` backend):
- 1B Q4_K_M: `reasoning_content` = brief (`"Hmm, the user just said..."`)
- 2B Q4_K_M: `reasoning_content` = structured (`"Thinking Process:\n\n1.  **Analyze"`)
- 2B Q8_0: `reasoning_content` = shorter (`"We need to respond..."`)

**Harness Problem:** If the model puts all reasoning in `reasoning_content` and returns empty `content`, the harness parser (expecting `content` for tool instructions, code blocks, or verification results) will receive nothing. The harness will see:
- Assistant message: `content: ""`
- Reasoning: present but not parsed by tool loop
- Tool call: missing (since no content to parse for `<tool_call>` tags)

**Comparison to Vibethinker:** `vibethinker-3b-hermes` (agent-tuned Qwen2) produces standard `content` with embedded reasoning or separate reasoning parts handled by the harness's `clean.keep_reasoning_as_context` option. The harness can extract tool calls from `content` directly.

---

## Code Change Capability Assessment

Based on model architecture and harness requirements:

| Capability Requirement | MiniCPM5 1B/2B Status | Vibethinker 3B Status | Gap |
|---|---|---|---|
| Tool call parsing (`<tool_call>`) | ❌ Unverified — format issue blocks testing | ✅ Confirmed (agent-tuned adapter) | Must adapt harness for `reasoning_content` |
| Multi-turn reasoning (context >8K) | ⚠️ Unknown — max_seq_length not confirmed for GGUF | ✅ 131K base (131072 in `benchmark_llm.sh`) | Need context limit probe (`context_limit_probe` in benchmark script) |
| Error recovery (tool failure feedback) | ❌ Unverified | ✅ Confirmed (subagent loop with error recovery) | Need harness loop to feed `reasoning_content` + errors back |
| Code output (`def is_palindrome...`) | ⚠️ Unknown — empty `content` suggests different output format | ✅ Confirmed (`example/model` tests in benchmark script) | Need to verify if code goes to `content` or `reasoning_content` |
| Sandbox execution verification | ⚠️ Unknown — depends on harness format fix | ✅ Confirmed (`verify_exec.py`, `verify_gap.py` in `auto-finetune`) | Must fix format before verification works |

---

## Next Action Plan (Harness + Context Focus)

1. **Inspect MiniCPM5 tokenizer/chat template** (`chat_template.jinja` if available; check `.lmstudio` or source repo for `minicpm5` tokenizer spec). Confirm if `reasoning_content` is the intended output format or a bug.
2. **Run context probe** (`context_limit_probe` with 4096 chars) on 1B and 2B to measure actual context window behavior.
3. **Adapt harness** (`subagent` / `local-chat` runners) to merge `content` + `reasoning_content`, or treat `reasoning_content` as primary assistant output when `content` is empty.
4. **Re-run agentic tests** (`session_compress`, `bulk_summarize`, `triage`) with adapted harness — compare to `vibethinker-3b-hermes` reference (649 runs, 98%, 21.4s avg).
5. **If success rate >80% and avg time <30s** (matching or beating `LFM2.5-1.2B` at 40.3s, approaching `vibethinker` at 21.4s), proceed with fine-tune adapter using `MiniCPM5-2B` as base.
6. **Fine-tune pipeline:** `auto-finetune` (`extract_opencode` → `clean` → `format` → `train` with `backend: peft`, `load_in_4bit: false` for 1.2B/2B size). Use `target_modules` from `config.yaml` (`q_proj`, `k_proj`, etc.) — confirm MiniCPM5 uses same projection names.
