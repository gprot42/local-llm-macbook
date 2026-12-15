# DeepSeek-V4-Pro-Qwen3.5-9B Heretic (GGUF / llama.cpp)

Scaffold for the model in [this post](https://x.com/0x0SojalSec/status/2119172737608634811).

The linked repo is BF16 safetensors (~19 GB):

[xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic](https://huggingface.co/xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic)

The **5.6 GB** figure is the weight file, not resident RAM. It matches mradermacher **Q4_K_S**. This stack serves that GGUF. Default download is the **imatrix** Q4_K_S (same size class, higher quality). `--static q4s` fetches the non-imatrix file.

Heretic v2 on the BF16 card: **3/100 refusals** vs 100/100 on the Jackrong teacher distill, KL **0.0422**. That measurement is the unquantized model. The GGUF has not been re-scored here.

Architecture is **qwen35** (Qwen3.5-9B), not DeepSeek V4. Native context **262144**. Text by default. `--mmproj` also pulls `mmproj-Q8_0` for vision.

**Status:** 🟡 scaffolding. Weights are not downloaded. Not in the root `kilo.json` catalog. Loop proxy self-test passes; a live `--gate` has not been run.

## Ports

| | |
|--|--|
| Public API | `http://127.0.0.1:8098/v1` |
| Engine | `127.0.0.1:8108` (llama-server) |
| Kilo / OpenCode id | `dsv4p9b/deepseek-v4-pro-qwen35-9b-heretic` |

Client caps in `kilo.json` / `opencode.json`: context **49152**, output **16384**. Engine default context is **81920** (`--ctx` / `DSV4P_CTX`, card max 262144). One slot. KV cache **8192 MiB**.

## Run

```bash
./1_setup_download.sh          # Prism llama.cpp + i1 Q4_K_S
./2_start_llama.sh             # reasoning off
./2_start_llama.sh status
./2_start_llama.sh stop
./2_start_llama.sh --think     # 2048-token budget
```

Other quants: `q4m`, `iq4`, `q5`, `q6`. `q8` needs `--static q8`. `--build-only` skips the download. `--mmproj` adds the vision projector.

Sampling with reasoning off: temp **0.7**, top-p **0.8**, top-k **20**, presence penalty **1.5** (Qwen3.5 non-thinking preset, same as the OrcaSAQ llama stack). Thinking: temp **1.0**, top-p **0.95**, top-k **20**, presence **0**.

`loop_proxy.py` is the OrcaSAQ proxy. It rewrites a repeated identical tool result in place and ends the turn on the 4th identical result, the 6th issuance, or after 200 tool calls.

```bash
python3 loop_proxy.py --self-test
./install-opencode-json.sh     # merge provider into ~/.config/opencode/opencode.json
```

Engine pin: PrismML `llama.cpp` @ `prism-b10743-adfffbe` (Metal on this M5 Max). Override with `DSV4P_LLAMACPP_URL` / `DSV4P_LLAMACPP_REF`.

## Not done

- No weight download and no live chat or tool-call check.
- Speculative MTP is off. The BF16 repo ships `model-mtp.safetensors`; these GGUFs are not started with a drafter.
- Qwen3.5 GGUFs have shipped with a ghost MTP layer (`block_count` one higher than the real layer count). If `llama-server` rejects this file on layer count, fix the GGUF metadata before debugging the server flags.
- A 5 GB laptop is the file size. Runtime plus KV cache need more memory than 5.6 GB.
