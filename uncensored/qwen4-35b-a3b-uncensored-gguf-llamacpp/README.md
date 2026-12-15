# Qwen4-35B-A3B-Uncensored (GGUF / llama.cpp)

[OpenUncensored/Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) served through mainline llama.cpp for OpenCode, with start and stop scripts.

The model is [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE, 3B active, plus a 20B n-gram embedding table and a 2B MTP head; text and image in; Apache-2.0) with refusals removed by directional ablation. The [GGUFs](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF) follow ggml-org's official Qwen4 recipe file for file, so they run the same way as the official model.

**Status:** 🟢 working. Verified live on an M5 Max 128 GB, macOS 27.2.1, on 2026-12-14 (see [Verified](#verified)).

## Quick start

```bash
./1_setup_download.sh          # build llama.cpp b13269 + Q4_K_M (36 GB) + vision encoder + MTP head
./install-opencode-json.sh     # make this the default model in ~/.config/opencode/opencode.json
./2_start_llama.sh             # start, detached; returns when the API answers (~3 s once weights are cached)
./3_stop_llama.sh              # stop
```

Then run `opencode`. It opens on this model; in the model list it is **Qwen4-35B-A3B Uncensored (llama.cpp, local :8111)** → **Qwen4 35B-A3B Uncensored (thinking: set by 2_start_llama.sh)** (`qwen4unc/qwen4-35b-a3b-uncensored`).

The download is about 36 GiB and takes around 40 minutes at 16 MiB/s. Keep the laptop awake for it: a lid-close sleep at 80% aborted the first attempt here and the partial file was discarded, so the whole file had to be fetched again.

## Scripts

| Script | Does |
|--|--|
| `1_setup_download.sh` | Builds llama.cpp into `./engine`, downloads weights into `./models`, writes `.qwen4unc_config`. `q6` / `q8` pick a larger quant; `--no-mmproj`, `--no-mtp`, `--build-only` |
| `2_start_llama.sh` | `start` (default), `stop`, `restart`, `status`, `logs`. Detached; waits for readiness; cleans up a half-running stack before starting |
| `3_stop_llama.sh` | Same as `2_start_llama.sh stop`. Waits until both ports are free (TERM, then KILL after 20 s) |
| `install-opencode-json.sh` | Merges the provider into the global OpenCode config, sets it as default, backs up the old file |

`2_start_llama.sh` flags: `--ctx N`, `--think`, `--effort low|high|xhigh`, `--think-budget N`, `--no-think`, `--no-mtp`, `--port`, `--engine-port`, `--host`. `status` exits 0 only when both the proxy and the engine are up.

## Ports

| | |
|--|--|
| Public API | `http://127.0.0.1:8111/v1` (loop proxy) |
| Engine | `127.0.0.1:8121` (llama-server) |
| Kilo / OpenCode id | `qwen4unc/qwen4-35b-a3b-uncensored` |

Engine context **131072** (`--ctx` / `Q4U_CTX`; card max 1,048,576). Client caps in `kilo.json` / `opencode.json`: context **100000**, output **16384**. One slot. Prompt cache **16384 MiB**.

## Why llama.cpp, not LM Studio or Ollama

- **The n-gram offload is a llama.cpp flag.** The official GGUFs rely on `--lazy-mode auto`, and llama-server is where that flag is documented and can be set and checked from a script.
- **Everything is scriptable.** Start, stop, readiness, logs, reasoning mode, the MTP head and the loop proxy are all plain command-line flags and ports, with no GUI step.
- **This repo's llama.cpp stacks already have the loop proxy and OpenCode wiring.**

LM Studio and Ollama were not tested with this model. Ollama's library has the official `qwen4`, but this uncensored GGUF would need a hand-written Modelfile, and neither tool is known here to expose the lazy-mode setting.

## N-gram offload

Qwen4 carries a 20B-parameter n-gram embedding table. With `--lazy-mode auto` (llama.cpp's default, and what the official model card describes) its rows are read from disk on demand instead of being held in RAM. `2_start_llama.sh` passes `--lazy-mode auto` explicitly, so the behaviour does not depend on a default changing, and never disables mmap, which lazy mode needs.

Measured here with Q4_K_M (engine resident memory after the same 600-token request):

| `--lazy-mode` | Engine RSS |
|--|--|
| `auto` (this stack) | **28.1 GiB** |
| `off` (table resident) | 41.3 GiB |

So the flag keeps about 13 GiB out of RAM. `Q4U_LAZY_MODE=off ./2_start_llama.sh restart` reproduces the second row. Decode speed was the same either way (129 vs 133 tok/s).

## Speed (M5 Max, Q4_K_M, reasoning off)

| | |
|--|--|
| Decode, MTP on (default) | **120–136 tok/s** (drafts accepted: about 65%) |
| Decode, `--no-mtp` | 96 tok/s |
| Prefill, 32k-token prompt, cold | **1,639 tok/s** (20 s) |
| Same prompt again (cached) | 0.4 s |
| Start to ready, weights in page cache | 3 s |

MTP speculative decoding uses the card's flags, `--spec-type draft-mtp --spec-draft-n-max 3`, with the `mtp-…-Q8_0.gguf` sidecar passed as `--spec-draft-model`. It is on by default because it measured about 38% faster with no failures in the tests below.

## Reasoning and sampling

Reasoning is **off** by default (`--reasoning off`): tool calls come back directly and fast, which suits OpenCode. `--think` turns it on at effort `high` (the model's own default) with an 8192-token budget; `--effort low|xhigh` and `--think-budget N` adjust it.

The OpenCode label does not change with the mode: thinking is a server setting, so the entry reads "thinking: set by 2_start_llama.sh" either way. When the server runs with `--think`, OpenCode shows the thinking blocks.

Sampling is Qwen's card preset:

| | temp | top-p | top-k | presence |
|--|--|--|--|--|
| Reasoning off | 0.7 | 0.8 | 20 | 1.5 (`Q4U_PRESENCE`) |
| Reasoning on | 1.0 | 0.95 | 20 | 0 |

`loop_proxy.py` is the OrcaSAQ proxy, unchanged. It rewrites a repeated identical tool result in place and ends the turn on the 4th identical result, the 6th issuance, or after 200 tool calls.

## Weights

| Arg | File | Size | Notes |
|--|--|--|--|
| *(default)* | `…-Q4_K_M.gguf` | 36.0 GB | imatrix. Publisher measured 1 / 0 refusals of 100 (thinking off / on) on this file |
| `q6` | `…-Q6_K.gguf` | 51.0 GB | Not measured by the publisher |
| `q8` | `…-Q8_0.gguf` | 59.4 GB | Publisher measured 2 / 3 refusals of 100 |

Plus `mmproj-…-BF16.gguf` (903 MB, vision) and `mtp-…-Q8_0.gguf` (2.0 GB, draft head). Q4_K_M is the default because it is a publisher-measured quant, the smallest download, and the edit survives it. Only Q4_K_M was run here.

## Engine pin

Mainline `ggml-org/llama.cpp` @ **`b13269`**, built into `./engine` with Metal (`MTL0: Apple M5 Max`). Override with `Q4U_LLAMACPP_URL` / `Q4U_LLAMACPP_REF`. Qwen4 support landed in [#33626](https://github.com/ggml-org/llama.cpp/pull/33626) (first release `b12973`); the setup script refuses an older `bNNNNN` pin. Homebrew's `llama.cpp` 0.7.0 on this machine predates it.

## Verified

All on 2026-12-14 with the default configuration unless noted:

- Chat: correct code, 136 tok/s.
- Tool call through the proxy on `:8111`: `finish_reason: tool_calls`, valid JSON arguments. A two-step exchange (call, tool result, final answer) also completes.
- Image input: a solid red PNG is answered "red".
- 32k-token prompt: correct answer, prefill 1,639 tok/s; the repeat is served from cache.
- `restart` four times across configurations, `stop`, and `status` exit codes.
- **OpenCode end to end:** `opencode run` on the global config, default model, wrote `primes.py` and `test_primes.py` and ran the tests (4 passed) in 13 s.

## Not done

- Refusal behaviour was not re-measured here; the numbers above are the publisher's.
- Reasoning-on mode (`--think`) was checked with one short OpenCode task (thinking blocks shown, file written and run); it has not had a long session.
- No long multi-hour agent session yet, so stability over a long run is unmeasured. The context default (131072) and the client caps are chosen, not tuned.
- If the engine crashes it is not restarted automatically; run `./2_start_llama.sh` again (it cleans up a half-running stack first).
- llama.cpp logs "Flash Attention over K/V rows not supported, set to disabled" for this architecture at load. It is a warning; the server runs.
- Not in the root `kilo.json` catalog or the root README port list.
