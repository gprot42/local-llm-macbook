# Inkling 2 Mini (GGUF / llama.cpp)

Scaffold for [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines Lab, Apache-2.0, released 2026-11-17).

Inkling 2 Mini is a **looped** mixture-of-experts model: 24 layers of weights, with layers 6–17 run three times per token (48 layer applications). **26.4B** parameters, **3.4B** active per token (about 5.4B effective with the loop). 128 experts, 8 routed per token. Text and image in, text out. Card context up to **1M** tokens. `model_type: inkling2_loop`.

**Status:** 🟡 scaffolding. Nothing is downloaded or built, and the server has never been started here. Not in the root `kilo.json` catalog. Checked so far: both scripts pass `bash -n`, the JSON configs parse, and `loop_proxy.py --self-test` passes.

## Why llama.cpp

- **TensorFold does not serve it.** Native 1.2.9 has no Inkling family, and the 1.3.x notes only add host-side groundwork for Inkling 2 *Small*.
- **Mainline llama.cpp does**, since [#32694](https://github.com/ggml-org/llama.cpp/pull/32694). The official card lists llama.cpp for quantized GGUFs.
- An MLX route exists (`mlx-community/Inkling-2-Mini-oQ4e-mtp`, needs oMLX 0.8.1+, with the bundled DSpark draft head for speculative decoding). It is likely faster, but this repo has no oMLX stack. Not built here.

## Ports

| | |
|--|--|
| Public API | `http://127.0.0.1:8110/v1` |
| Engine | `127.0.0.1:8120` (llama-server) |
| Kilo / OpenCode id | `inkling2mini/inkling-2-mini` |

Client caps in `kilo.json` / `opencode.json`: context **49152**, output **16384**. Engine default context is **65536** (`--ctx` / `INK2M_CTX`). One slot. Prompt cache **8192 MiB**. Each loop pass keeps its own KV, so context costs more memory here than on a plain 24-layer model; the default is deliberately modest and unmeasured.

## Run

```bash
./1_setup_download.sh          # mainline llama.cpp b12651 + IQ4_NL (17.6 GB) + vision projector
./2_start_llama.sh             # reasoning effort low, 4096-token budget
./2_start_llama.sh status
./2_start_llama.sh stop
./2_start_llama.sh --effort medium --think-budget 8192
```

Other quants: `q8` (ggml-org Q8_0, 27.8 GB), `ud-q4` (unsloth UD-Q4_K_M, 16.6 GB), `ud-q8` (unsloth UD-Q8_K_XL, 22.9 GB). `--no-mmproj` skips the vision projector (text only). `--build-only` skips the download.

## Engine pin

Mainline `ggml-org/llama.cpp` @ **`b12651`**. Override with `INK2M_LLAMACPP_URL` / `INK2M_LLAMACPP_REF`.

**Do not go below `b12611`.** Earlier builds lose the per-expert NVFP4 scales on the second and third loop passes and give wrong output with no error (perplexity about 130 instead of 7.65, per unsloth's `Mainline_Support` notes). `1_setup_download.sh` refuses a `bNNNNN` pin under that. Homebrew's `llama.cpp` 0.7.0 on this machine predates Inkling support, so the stack builds its own copy in `./engine`.

## Weights

| Arg | Repo / file | Size | Notes |
|--|--|--|--|
| *(default)* | `ggml-org/Inkling-2-Mini-GGUF` · `IQ4_NL` | 17.6 GB | imatrix; 4-bit experts in layers 0–19, everything else Q8_0. KLD 0.0095 vs BF16 (95.5% same top token), per the ggml-org card |
| `q8` | `ggml-org/Inkling-2-Mini-GGUF` · `Q8_0` | 27.8 GB | KLD 0.0030 (97.6% same top token) |
| `ud-q4` | `unsloth/Inkling-2-Mini-GGUF` · `Mainline_Support/…UD-Q4_K_M` | 16.6 GB | |
| `ud-q8` | `unsloth/Inkling-2-Mini-GGUF` · `Mainline_Support/…UD-Q8_K_XL` | 22.9 GB | |

unsloth's **root** GGUFs use their own looped layout and do not load in mainline llama.cpp. Only the `Mainline_Support` files do; they are published as `.gguf_file` on purpose, and the setup script renames them to `.gguf`.

Vision projector: `mmproj-Inkling-2-Mini-Q8_0.gguf` (346 MB) from the ggml-org repo, pulled by default.

## Reasoning and sampling

- Reasoning depth is `reasoning_effort`: `none`, `minimal`, `low`, `medium`, `high` (the model's default), `xhigh`, `max`. **The minimum does not fully disable reasoning** (card), so there is no no-think mode here.
- The card warns that the model can get stuck in long reasoning loops, especially when debugging code, and recommends limits on output tokens and agent turns. This stack serves effort **low** with a **4096-token** reasoning budget, and `loop_proxy.py` ends runaway tool loops.
- Sampling is the checkpoint's `generation_config.json`: temperature **1.0**, nothing else set. The card publishes no coding preset, so none is invented. `INK2M_TEMP` overrides it.
- The card also says the model is less reliable than larger ones at following project conventions and may take destructive actions without confirming. Keep the `rm -rf` denies in the client configs.

`loop_proxy.py` is the OrcaSAQ proxy, unchanged. It rewrites a repeated identical tool result in place and ends the turn on the 4th identical result, the 6th issuance, or after 200 tool calls.

```bash
python3 loop_proxy.py --self-test
./install-opencode-json.sh     # merge provider into ~/.config/opencode/opencode.json
```

## Not done

- No build, no weight download, no live chat, tool-call or image check. Every number above is from the upstream cards, not measured here.
- Metal is unverified for this pin. The DeepSeek 9B stack found a stock ggml-org build that registered no Metal device on this M5 Max (hence its Prism fork pin). That fork has no Inkling support, so this stack uses mainline; the setup script warns if the build lists no Metal device.
- The `--reasoning-effort` and `--reasoning-budget` flags exist in llama-server 0.7.0's help; that they exist and behave the same at `b12651` with this model's template is unchecked.
- Speculative decoding with the DSpark draft is off. unsloth ships `dspark-Inkling-2-Mini-Q8_0`, but llama.cpp's DSpark support ([#32218](https://github.com/ggml-org/llama.cpp/pull/32218)) was still open on 2026-11-23.
- Context default, cache size and the client caps are carried over from the other llama.cpp stacks, not tuned for this model.
