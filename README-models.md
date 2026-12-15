# Model guide — good vs not-good use cases

When to pick which local stack on Apple Silicon. Pair with the port/Kilo table in [README.md](README.md).

**Legend:** 🟢 working · 🟡 partial / flaky · **RAM** assumes unified memory on M-series. 🟡 models are omitted from the global [`kilo.json`](kilo.json) catalog.

---

## Modalities (text-only vs multimodal)

**What the stack accepts as input**, not the engine name. `mlx_vlm` / MTP does **not** mean vision: AtomicChat can use `mlx_vlm.server` only for optional **text MTP** (speculative decode).

| Stack | Folder | Input | Notes |
|-------|--------|-------|-------|
| **Qwen 3.6 27B mtplx** | `censored/qwen3-6-27b-coder-mtplx/` | **Text only** | Coding default; native MTP heads |
| **Qwen 3.8 27B mtplx** | `censored/archive/qwen3-8-27b-coder-mtplx/` | **Text only** | Next 27B; harness ready; weights when published |
| **Qwen 3.8 27B TensorFold** | `censored/qwen3-8-27b-coder-tensorfold/` | **Text only** | Same 27B family via TensorFold; Vontra MLX 4-bit + DFlash2; `:8769` |
| **Qwen3.8-Flash-Next Slotstream** | `censored/qwen3-8-flash-next-slotstream/` | **Text + image** | 125B MoE, experts streamed from SSD; ~105 GB on disk; `:8097` |
| **Qwen 3.8 27B OBLITERATED TensorFold** | `uncensored/archived/qwen3-8-27b-obliterated-mlx-tensorfold/` | **Text only** | Archived. Same V3 4-bit weights on TensorFold + DFlash2; greedy; `:8096` |
| **Qwen 3.8 27B OBLITERATED mtplx** | `uncensored/archived/qwen3-8-27b-obliterated-mtplx/` | **Text only** | Archived (unstable in Kilo loops); hardened Kilo proxy on :8768; mlx-4bit ~14 GB |
| **Qwen4 35B-A3B Uncensored** | `uncensored/qwen4-35b-a3b-uncensored-gguf-llamacpp/` | **Text + image** | llama.cpp b13269; Q4_K_M 36 GB; n-gram table lazy-loaded; `:8111` |
| **Inkling 2 Mini** | `censored/inkling-2-mini-gguf-llamacpp/` | **Text only** | Scaffolding; mainline llama.cpp ≥ b12611; `:8110` |
| **Muse Glimmer 30B** | `censored/muse-glimmer-30b-mlx/` | **Text + image** | Meta MSL agentic 30B; mlx-vlm + official DFlash |
| **Ternary Bonsai 2 27B** | `censored/ternary-bonsai-2-27b-gguf-llamacpp/` | **Text + image** | PrismML ternary (~1.72 bit) Qwen3.8 27B; llama.cpp fork, `:8089` |
| **Ternary Bonsai 2 27B TensorFold** | `censored/ternary-bonsai-2-27b-tensorfold/` | **Text only** | Same model, MLX 2-bit pack on TensorFold + DFlash2; `:8091` |
| **DeepSeek V4 Flash ds4** | `censored/deepseek-v4-flash-ds4/` | **Text only** | Native Metal GGUF |
| **DeepSeek V4 Flash MLX** | `censored/deepseek-v4-flash-2bit-dq-mlx/` | **Text only** | mlx-lm community path |
| **Gemma 4 31B AtomicChat** | `censored/gemma4-server-atomicchat-mlx-31b-2026-07-15/` | **Text only** | Language quant + chat template; not a vision package |
| **DiffusionGemma 26B** | `censored/diffusiongemma4-26b-a4b-mlx/` | **Text + image** | Discrete diffusion VLM; research / image Q&A |
| **Ornith 1.0 35B** | `censored/ornith-1.0-35b-q8-gguf-ollama/` | **Text only** | Ollama GGUF |
| **YuE2-3B MLX** | `censored/yue2-3b-mlx/` | **Text → audio** | Lyrics/style → 48 kHz song; not a chat/coding model |
| **Gemma 4 31B Heretic** | `uncensored/gemma4-server-heretic-31b-mlx/` | **Text + image** | Language is Heretic; vision **grafted** from stock IT (or text-only with `--skip-vision`) |
| **Gemma 4 31B JANG CRACK** | `uncensored/gemma4-jang-crack-31b-mlx/` | **Text + image** | Vision **native** in checkpoint (no graft step) |
| **Qwen3-32B Heretic** | `uncensored/archived/qwen3-32b-heretic-mlx/` | **Text only** | Dense Qwen3, not 3.6 (archived) |
| **Qwen3.5-122B Abliterated** | `uncensored/archived/qwen3.5-122b-a10b-abliterated-mlx/` | **Text only** | Large MoE AR path |
| **Qwen3.5-122B DFlash** | `uncensored/archived/qwen3.5-122b-a10b-dflash-mlx/` | **Text only** | Same target + draft; text OpenAI server |
| **GLM-4.7 Flash Heretic** | `uncensored/glm-4.7-flash-heretic-30b-a3b-gguf-ollama/` | **Text only** | Ollama GGUF |
| **DS V4-Pro Qwen3.5 9B Heretic** | `uncensored/deepseek-v4-pro-qwen35-9b-heretic-gguf-llamacpp/` | **Text only** | llama.cpp GGUF; Q4_K_S ~5.6 GB; scaffolding; `:8098` |

### Related weights (not always a full stack)

| Weight / role | Modality | Purpose |
|---------------|----------|---------|
| `AtomicChat/gemma-4-31B-it-MLX-4bit` | **Text only** | Aligned Gemma target for this AtomicChat folder |
| `mlx-community/gemma-4-31b-it-4bit` | **Text + image** | Stock multimodal quant; **vision graft source** for Heretic (not the AtomicChat text stack) |
| `mlx-community/gemma-4-31B-it-assistant-bf16` | **Text draft only** | MTP speculative drafter (~1 GB); not a chat model; optional / skip for reliability |
| `z-lab/Qwen3.5-122B-A10B-DFlash` | **Text draft only** | DFlash block-diffusion draft; not standalone chat |
| `mlx-community/Muse-Glimmer-30B-4bit` | **Text + image** | Default Muse Glimmer MLX quant (~19.4 GB) |
| `meta-models/Muse-Glimmer-30B-assistant` | **Text draft only** | Official DFlash drafter (~5 GB); not a chat model |
| `m-a-p/YuE2-3B` | **Text → audio** | YuE2 generator; converted by `lyra prepare` |
| `m-a-p/YuE2-Vae` | **Audio decoder** | Default listening VAE (not YuE2-Vae-legacy) |

### Pick by modality

| You need… | Use |
|-----------|-----|
| Text coding / agents | Qwen 3.6, DeepSeek, AtomicChat, Ornith, Qwen3/3.5/GLM stacks, Muse Glimmer, Bonsai TensorFold, Qwen3.8-Flash-Next Slotstream |
| Images in Kilo (attach / paste) | **Muse Glimmer** (aligned), **Bonsai 2 GGUF** (`:8089`), **Slotstream Flash-Next** (`:8097`), **Heretic** (grafted), **JANG CRACK** (native), or **DiffusionGemma** (vision-first research) |
| Aligned Gemma text only | **AtomicChat** — do not expect image understanding |
| Vision weights for grafting | `mlx-community/gemma-4-31b-it-4bit`, not AtomicChat |
| Local songs from lyrics / style | **YuE2-3B MLX** (`:8088`) |

Kilo image attach needs a **vision** stack + its server running. See [README.md](README.md) (Image attach) and [DiffusionGemma README](censored/diffusiongemma4-26b-a4b-mlx/README-diffusiongemma4.md).

---

## Quick chooser

| You want… | Prefer | Avoid |
|-----------|--------|-------|
| Snappy Kilo tool loops | **Qwen 3.6 27B mtplx** (`:8765`); try **Qwen 3.8** (`:8766`) when weights land | DeepSeek / Qwen3.5-122B for “feel fast” |
| Qwen 3.8 27B, TensorFold decode | **Qwen 3.8 TensorFold** (`:8769`, DFlash2) | Loading it next to mtplx Qwen 3.8; image input (API is text) |
| Ternary Bonsai 2, smaller weights, DFlash2 | **Bonsai TensorFold** (`:8091`) | Image input (use **Bonsai GGUF** `:8089`); co-loading Qwen 3.8 TensorFold or the GGUF sibling |
| Aligned local agents + screenshots | **Muse Glimmer 30B** (`:8087`) | Ultra-snappy loops (thinking is always on) |
| Hard multi-file coding quality | **DeepSeek V4 Flash ds4** (`:8083`) | ≤64 GB machines; co-loading another 70+ GB model |
| 125B Flash-Next on 16–128 GB without holding the pack resident | 🟡 **Slotstream** (`:8097`) | Fastest decode on a 128 GB Mac (a resident engine is faster); unmeasured agent quality |
| Uncensored chat (Gemma + vision) | **Gemma Heretic** or **JANG CRACK** (`:8080`) | Unattended huge agent refactors |
| Uncensored Qwen 3.8 27B, TensorFold | 🟡 **Qwen 3.8 OBLITERATED TensorFold** (`:8096`, DFlash2, greedy) | Co-loading aligned Qwen 3.8 TensorFold; image input |
| Uncensored Qwen 3.8 27B (MTP) | 📦🟡 **Qwen 3.8 OBLITERATED** (archived, **unstable**) | Kilo hangs; aligned refusals |
| Uncensored dense Qwen | **Qwen3-32B Heretic** (`:8084`) | Expecting Qwen3.6 / MTP speed |
| Uncensored big MoE (quality) | **Qwen3.5-122B Abliterated** (`:8085`) | RAM ≪ 128 GB; snappy loops |
| Uncensored 122B **fast decode** (🟡 flaky agents) | **Qwen3.5-122B DFlash** (`:8086`) | Long Kilo agent loops; prefill-heavy short turns; vision |
| Uncensored MoE coding (lighter) | **GLM-4.7 Flash Heretic** (`:18083`) | Vision; max coding quality vs DeepSeek |
| Multimodal / diffusion research | **DiffusionGemma** (`:8080`) | Agentic coding as primary job |
| Guided agent experiments | **Ornith** (`:18082`) | Fast iteration; unattended large tasks |
| Local music generation | 🟡 **YuE2-3B MLX** (`:8088`) | Kilo coding; NVIDIA CUDA `yue2-infer`; commercial (CC BY-NC) |
| Aligned stock Gemma | **Gemma 4 31B IT** (`:8080`) | Heavy uncensored needs |

**Don’t load two huge models at once on 128 GB** (DeepSeek + Qwen3.5-122B, two DeepSeeks, etc.). Port `8080` is shared among Gemma/Diffusion stacks — one at a time.

---

## Censored (aligned)

### Qwen 3.6 27B — mtplx (`censored/qwen3-6-27b-coder-mtplx/`)

| | |
|--|--|
| **Role** | 🟢 **Default coding** — snappy agent loops |
| **Modality** | **Text only** |
| **Engine / size** | mtplx + built-in MTP heads · ~18 GB MLX 4-bit |
| **API** | `:8765/v1` · Kilo: `mtplx/qwen3.6-27b-mtplx` |

**Good for**

- Day-to-day Kilo tool loops (`read`, edit, short turns)
- Fast decode via native MTP (no second draft model)
- Machines that can’t spare 70–100 GB for frontier MoE

**Not good for**

- Uncensored / low-refusal chat
- Frontier-level greenfield apps where DeepSeek quality wins
- Very long histories without compacting (prefill dominates; MTP helps decode, not prefill)

---

### Qwen 3.8 27B — mtplx (`censored/archive/qwen3-8-27b-coder-mtplx/`)

| | |
|--|--|
| **Role** | 🟡 **Next coding 27B** — harness ready; pull when HF publishes |
| **Modality** | **Text only** |
| **Engine / size** | mtplx (+ MTP when checkpoint has heads) · ~similar to 3.6 4-bit |
| **API** | `:8766/v1` · Kilo: `mtplx-qwen38/qwen3.8-27b-mtplx` |
| **Harness** | `test_harness.py` (`--gate` on post-start) |

**Good for**

- Evaluating Qwen3.8-27B as soon as open weights / MLX quants land
- Same Kilo tool-loop workflow as Qwen 3.6 (different port)

**Not good for**

- Machines that still only have Qwen3.6 weights (use the 3.6 stack)
- Co-loading with Qwen 3.6 on tight RAM

---

### Qwen 3.8 27B — TensorFold (`censored/qwen3-8-27b-coder-tensorfold/`)

| | |
|--|--|
| **Role** | 🟢 **Qwen 3.8 27B coding** on TensorFold (DFlash2 drafts, exact verify) |
| **Modality** | **Text only** (checkpoint has a vision tower; the API does not take images) |
| **Engine / size** | TensorFold · `Vontra/Qwen3.8-27B-MLX-4bit` ~16.1 GB + drafter `z-lab/Qwen3.8-27B-DFlash2` ~3.8 GB |
| **API** | `:8769/v1` · Kilo: `tensorfold-qwen38/qwen3.8-27b-tensorfold` |
| **Harness** | `test_harness.py` (`--gate` on post-start) |
| **Sampling** | `temperature=0.6`, `top_p=0.95`, `top_k=20`, thinking off (`--thinking` to enable) |
| **Context** | 262144 (checkpoint max). Prompt plus reply. |

**Good for**

- The same Kilo tool loop as Qwen 3.8 mtplx, on the checkpoint TensorFold actually tests
- M5 lane kernels (this repo's Mac). M1–M4 still run, through the row-exact matvec

**Not good for**

- Image input
- The mtplx / mlx-community quant (different conversion; not this folder's default)
- Co-loading with Qwen 3.6 or Qwen 3.8 mtplx on 128 GB

---

### Qwen3.8-Flash-Next — Slotstream (`censored/qwen3-8-flash-next-slotstream/`)

| | |
|--|--|
| **Role** | 🟡 **125B MoE** streamed from SSD. Harness ready; live gate not run in this repo |
| **Modality** | **Text + image** (vision encoder loads on first image; no accuracy bench here) |
| **Engine / size** | Slotstream v0.2.30 · `qwen3.8-flash-next:4bit` · ~105 GB on disk. `doctor` on this Mac with 52.7 GB reclaimable: auto plan 45.9 GB, est. ~11 tok/s. Start-script ceiling 64 GB |
| **API** | `:8097/v1` (proxy → `:8107`) · Kilo: `slotstream/qwen3.8-flash-next:4bit` |
| **Harness** | `loop_proxy.py` + `test_harness.py` (`--gate` on post-start) |
| **Context** | Server default 262144 (what `doctor` picked on this 128 GB Mac). Client limit 65536 / output 8192 |

**Good for**

- Running the 105 GB Flash-Next pack when you do not want ~75 GB resident
- 16–64 GB Macs, which are Slotstream's target, and a 128 GB Mac that wants a cap
- Kilo or OpenCode through the loop proxy (repeat guard), not raw `:11434`

**Not good for**

- The fastest decode on 128 GB (a resident engine wins once the pack fits)
- Treating upstream's 20.91–23.69 tok/s (48 GB M5 Pro, 33 GB budget) as this machine's number
- Co-loading another large model under the 64 GB ceiling
- Binding `:11434` (Ollama)

---

### Ternary Bonsai 2 27B — TensorFold (`censored/ternary-bonsai-2-27b-tensorfold/`)

| | |
|--|--|
| **Role** | 🟢 **Ternary Qwen3.8 27B** on TensorFold (DFlash2 drafts, exact verify) |
| **Modality** | **Text only** (the MLX pack has a vision tower; TensorFold does not load it) |
| **Engine / size** | TensorFold 0.6.6 (Python engine; native 1.x does not serve this pack) · `prism-ml/Ternary-Bonsai-2-27B-mlx-2bit` ~8.5 GB + drafter `z-lab/Qwen3.8-27B-DFlash2` ~3.8 GB |
| **API** | `:8091/v1` · Kilo: `tensorfold-bonsai/ternary-bonsai-2-27b-tensorfold` |
| **Harness** | `loop_proxy.py` + `test_harness.py` (`--gate` on post-start) |
| **Sampling** | Non-thinking `0.7 / 0.8 / top-k 20` (no presence penalty; TensorFold has no such flag). Thinking preset is per-request on the OpenCode `-think` model |
| **Context** | 262144 (checkpoint max). Prompt plus reply |

**Good for**

- The same Bonsai 2 weights as the GGUF stack, with DFlash2 drafts on the M5 lane kernels
- A smaller resident set than Qwen 3.8 4-bit (~8.5 GB vs ~16 GB, plus the shared drafter)

**Not good for**

- Image input — use `censored/ternary-bonsai-2-27b-gguf-llamacpp/` (`:8089`)
- Co-loading with that GGUF sibling or with Qwen 3.8 TensorFold on 128 GB

---

### Muse Glimmer 30B — mlx-vlm (`censored/muse-glimmer-30b-mlx/`)

| | |
|--|--|
| **Role** | 🟢 **Aligned local agents** — tools + images + DFlash |
| **Modality** | **Text + image** |
| **Engine / size** | mlx-vlm ≥ 0.6.12 + official DFlash · ~19.4 GB 4-bit + ~5 GB drafter |
| **HF** | `mlx-community/Muse-Glimmer-30B-4bit` · drafter `meta-models/Muse-Glimmer-30B-assistant` |
| **API** | `:8087/v1` · Kilo: `muse-glimmer/muse-glimmer-30b-mlx` |
| **Harness** | `test_harness.py` (`--gate` on post-start) |
| **Sampling** | `temperature=1.0`, `top_p=0.95`, `top_k=64` |
| **Announcement** | [Alexandr Wang 2026-08-10](https://x.com/alexandr_wang/status/2086756152034066792) · [Meta post](https://research.meta.ai/blog/introducing-muse-glimmer-open-agentic-model) |

**Good for**

- Local agent / function-calling loops with a dedicated perception encoder
- Screenshots, charts, and documents alongside chat
- SWE-style coding on a 24–32 GB-class 4-bit envelope

**Not good for**

- Ultra-snappy Qwen-style tool loops (thinking cannot be switched off)
- Uncensored / low-refusal chat
- Co-loading with another 20+ GB model on ≤128 GB

**Reasoning:** put `Reasoning strength: low|medium|high|xhigh` in the system prompt. This stack’s `kilo.json` uses **high** for build/debug.

---

### DeepSeek V4 Flash — ds4 (`censored/deepseek-v4-flash-ds4/`)

| | |
|--|--|
| **Role** | 🟢 **Great for coding** — quality over latency |
| **Modality** | **Text only** |
| **Engine / size** | Native Metal `ds4` · ~81 GB q2-imatrix GGUF |
| **API** | `:8083/v1` (proxy; server on `:18083`) · Kilo: `ds4/deepseek-v4-flash` |

**Good for**

- Hard multi-file / SWE-style agent work
- Long context, real tool calling (use **`./2_start_ds4.sh`** so the kilo proxy is up — thinking OFF by default)
- Best DeepSeek path on Mac in this repo

**Not good for**

- Ultra-snappy tool loops (prefer Qwen 3.6 mtplx)
- RAM well under ~128 GB
- Co-loading with MLX DeepSeek or Qwen3.5-122B

**Sampling:** `temperature=1.0`, `top_p=1.0` (official defaults).

---

### DeepSeek V4 Flash — MLX 2bit-DQ (`censored/deepseek-v4-flash-2bit-dq-mlx/`)

| | |
|--|--|
| **Role** | 🟡 Heavy coding via MLX |
| **Modality** | **Text only** |
| **Engine / size** | `mlx_lm` (community V4 fork) · ~97 GB |
| **API** | `:8082/v1` · Kilo: `deepseek-mlx/deepseek-v4-flash-2bit-dq` |

**Good for**

- Same class of hard coding/reasoning as ds4 when you want the MLX stack
- Experimenting with mlx-lm harness / patches

**Not good for**

- Prefer **ds4** for the more polished Metal + proxy path
- Snappy iteration; machines under ~128 GB
- Treating 2-bit MoE as cloud-frontier on huge greenfield apps

---

### Gemma 4 31B IT stock AtomicChat (`censored/gemma4-server-atomicchat-mlx-31b-2026-07-15/`)

| | |
|--|--|
| **Role** | 🟢 Aligned Gemma 31B (2026-07-15 chat-template / tool-calling fix) |
| **Modality** | **Text only** (language quant; not multimodal) |
| **Engine / size** | mlx-lm (default) / optional mlx-vlm + text MTP · AtomicChat 4-bit (~17 GB) |
| **HF** | `AtomicChat/gemma-4-31B-it-MLX-4bit` |
| **API** | `:8080/v1` · Kilo: `openai-compatible/gemma-4-31b-it-atomicchat-mlx-4bit` |

**Good for**

- Aligned chat and light agents with updated tool-call / chat templates
- Optional **text** MTP experiments on Gemma (drafter is not vision)

**Not good for**

- Image / multimodal input (use Heretic, JANG, or DiffusionGemma)
- Uncensored needs (use Heretic / JANG)
- Primary coding agent vs Qwen 3.6 / DeepSeek
- Vision graft source (use `mlx-community/gemma-4-31b-it-4bit` for multimodal shards)

---

### DiffusionGemma 26B A4B (`censored/diffusiongemma4-26b-a4b-mlx/`)

| | |
|--|--|
| **Role** | 🟢 Multimodal / research |
| **Modality** | **Text + image** (diffusion VLM) |
| **Engine / size** | mlx-vlm diffusion · ~52 GB bf16 |
| **API** | `:8080/v1` · Kilo: `diffusiongemma/diffusiongemma-26b-a4b-it-bf16` |

**Good for**

- Image + text Q&A, description, diffusion-LM experiments
- Researching non-autoregressive generation

**Not good for**

- Reliable agentic coding (often narrates instead of tool-calling)
- Production Kilo multi-file refactors

---

### YuE2-3B — MLX (`censored/yue2-3b-mlx/`)

| | |
|--|--|
| **Role** | 🟡 **Music generation** — lyrics/style → 48 kHz stereo song |
| **Modality** | **Text in, audio out** (not a chat or coding model) |
| **Engine / size** | [yue2-mlx](https://github.com/daig/yue2-mlx) `lyra` · ~7.8 GB download, ~15 GB after BF16 convert; ~12.6 GiB peak on 32 GB M5 Air |
| **HF** | `m-a-p/YuE2-3B` + listening decoder `m-a-p/YuE2-Vae` |
| **API** | `:8088` · `POST /generate` (not `/v1/chat/completions`) |
| **Harness** | `test_harness.py` (`--offline`; `--gate` after `./2_start_server.sh`) |
| **License** | Weights **CC BY-NC 4.0** |

**Good for**

- Local songs from a style prompt and section-tagged lyrics
- Editable ABC plans (`cot=full` / `melody`) then regenerate
- A short ~16s install clip (`examples/quickstart.json`)

**Not good for**

- Kilo tool loops or any OpenAI chat-completions client
- NVIDIA-only official `yue2-infer` (do not mix venvs)
- Commercial shipping (non-commercial weights)
- Co-loading another 20+ GB model on a 32 GB machine

---

### Ornith 1.0 35B (`censored/ornith-1.0-35b-q8-gguf-ollama/`)

| | |
|--|--|
| **Role** | 🟢 Guided agent trials |
| **Modality** | **Text only** |
| **Engine / size** | Ollama GGUF Q8 · ~37 GB |
| **API** | `:18082/v1` · Kilo: `ornith/ornith-1.0-35b-q8` |

**Good for**

- Trying guided / thinking-style agent behavior on Ollama
- Side-by-side comparison with MLX stacks

**Not good for**

- Fast iteration (slow first load; thinking can burn `max_tokens` without the tool proxy)
- Unattended large coding tasks vs Qwen 3.6 / DeepSeek

---

## Uncensored

### Qwen 3.8 27B OBLITERATED — TensorFold (`uncensored/archived/qwen3-8-27b-obliterated-mlx-tensorfold/`) — archived

| | |
|--|--|
| **Role** | 🟡 Uncensored Qwen 3.8 27B on TensorFold (DFlash2, exact verify, greedy) |
| **Modality** | **Text only** |
| **Engine / size** | TensorFold 0.3.4.1 · local V3 MLX 4-bit ~14 GB + drafter `z-lab/Qwen3.8-27B-DFlash2` ~3.8 GB |
| **API** | `:8096/v1` · Kilo: `tensorfold-qwen38-obl/qwen3.8-27b-obliterated-tensorfold` |
| **Harness** | `loop_proxy.py` on `:8096`, `test_harness.py --gate` after start |
| **Sampling** | Greedy `temperature=0`. No frequency penalty (TensorFold has no such flag). Kilo context cap 49152 |

**Good for**

- Uncensored Qwen 3.8 27B when you want the TensorFold lane instead of mtplx MTP
- Reusing the V3 4-bit convert already on disk (the setup script symlinks it)

**Not good for**

- A proven daily Kilo driver (the mtplx sibling was archived for agent loops; this stack's live gate has not been run yet)
- Aligned coding (use `censored/qwen3-8-27b-coder-tensorfold/`)
- Co-loading aligned Qwen 3.8 TensorFold on 128 GB
- Image input

---

### Qwen 3.8 27B OBLITERATED — mtplx (`uncensored/archived/qwen3-8-27b-obliterated-mtplx/`) — archived

| | |
|--|--|
| **Role** | 📦🟡 Archived / **unstable** — Uncensored Qwen 3.8 27B (OBLITERATUS, mtplx MTP) |
| **Modality** | **Text only** |
| **Engine / size** | mtplx + built-in MTP heads · ~14 GB MLX 4-bit (`mlx-4bit/`) |
| **HF** | [`OBLITERATUS/Qwen3.8-27B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen3.8-27B-OBLITERATED) **V3** (snapshot bf16, convert locally — Hub dropped mlx folders; do not `mtplx pull` the full repo) |
| **API** | `:8768/v1` (kilo proxy → `:8767` mtplx) · Kilo: `mtplx-qwen38-obl/qwen3.8-27b-obliterated-mtplx` |
| **Harness** | `test_harness.py` (`--gate` on post-start) |
| **Sampling** | `temperature=0` (greedy; model card) |

**Good for**

- Uncensored Qwen 3.8 27B with the same mtplx MTP loop as aligned 3.8
- Local-first / research use of a refusal-removed 27B on Apple Silicon
- Machines that already run Qwen 3.6/3.8 4-bit (~14–18 GB)

**Not good for**

- Daily Kilo agent use (**unstable**: session-in-flight, 10+ min Thinking, recap loops)
- Aligned / refusal-preserving coding (use `censored/archive/qwen3-8-27b-coder-mtplx/` or `censored/qwen3-8-27b-coder-tensorfold/`)
- Pulling the Hub repo as a whole (GGUF + leftover shards + bf16 — hundreds of GB)
- Using the Aug-20 Hub `mlx-4bit/` snapshot (V1; Hub deleted it — run `./1_setup_download.sh --force`)
- Co-loading aligned Qwen 3.8 on tight RAM (same size class)

---

### Gemma 4 31B Heretic (`uncensored/gemma4-server-heretic-31b-mlx/`)

| | |
|--|--|
| **Role** | 🟢 Uncensored chat (uniform 4-bit + vision graft) |
| **Modality** | **Text + image** (after graft; text-only if `--skip-vision`) |
| **Engine / size** | vllm-mlx + Kilo proxy · ~20 GB |
| **API** | `:8080/v1` · Kilo: `openai-compatible/gemma-4-31b-heretic-mlx-4bit` |
| **Harness** | `test_harness.py` (`--gate` on post-start; `--no-harness-gate` to skip) |

**Good for**

- Low-refusal chat with a battle-tested proxy + gemma4 parsers
- Text + image (vision grafted from stock IT)

**Not good for**

- Max refusal-bench compliance (JANG may score higher)
- Unattended huge multi-file agent builds vs Qwen/DeepSeek/GLM

---

### Gemma 4 31B JANG CRACK (`uncensored/gemma4-jang-crack-31b-mlx/`)

| | |
|--|--|
| **Role** | 🟡 Strongest low-refusal Gemma path |
| **Modality** | **Text + image** (native in checkpoint) |
| **Engine / size** | vllm-mlx · mixed quant, native multimodal |
| **API** | `:8080/v1` · Kilo: `openai-compatible/gemma-4-31b-jang-crack-mlx` |

**Good for**

- Maximum uncensored compliance among Gemma stacks here
- Multimodal out of the box without a separate vision graft step

**Not good for**

- **Kilo may still filter** some prompts client-side — limited as a pure Kilo agent
- Primary coding default (prefer Qwen 3.6 / GLM / DeepSeek)

---

### Qwen3-32B Heretic (`uncensored/archived/qwen3-32b-heretic-mlx/`)

| | |
|--|--|
| **Role** | 🟢 Uncensored dense **Qwen3** (not 3.6/3.7) |
| **Modality** | **Text only** |
| **Engine / size** | mlx_lm · ~22.5 GB 5-bit |
| **API** | `:8084/v1` · Kilo: `qwen3-heretic/qwen3-32b-heretic-mlx-5bit` |

**Good for**

- Uncensored general chat / coding on original Qwen3 dense 32B
- Fits 64 GB+; comfortable on 80–128 GB with long sessions

**Not good for**

- Expecting Qwen3.6 features / MTP snappy coding default
- Vision (text-only stack)

---

### Qwen3.5-122B-A10B Abliterated (`uncensored/archived/qwen3.5-122b-a10b-abliterated-mlx/`)

| | |
|--|--|
| **Role** | 🟢 Uncensored large MoE (~10B active) |
| **Modality** | **Text only** |
| **Engine / size** | mlx_lm · ~70 GB 4-bit |
| **API** | `:8085/v1` · Kilo: `qwen35-122b-abliterated/qwen3.5-122b-a10b-abliterated-mlx-4bit` |

**Good for**

- High-capacity uncensored MoE reasoning / coding when you have **128 GB**
- Stronger “big model” feel than 27–35B stacks while staying local

**Not good for**

- Snappy tool loops (prefer Qwen 3.6 mtplx)
- RAM ≪ 128 GB; co-loading DeepSeek or another 70+ GB model
- Peak decode speed (use the **DFlash** stack below when you want that)

---

### Qwen3.5-122B-A10B + DFlash (`uncensored/archived/qwen3.5-122b-a10b-dflash-mlx/`)

| | |
|--|--|
| **Role** | 🟡 Uncensored 122B with **block-diffusion speculative decode** (Kilo agents flaky) |
| **Modality** | **Text only** (draft is text speculative, not vision) |
| **Engine / size** | dflash-mlx · same ~65–70 GB target + ~1.5 GB draft |
| **API** | `:8086/v1` · Kilo: `qwen35-122b-dflash/qwen3.5-122b-a10b-dflash` |

**Good for**

- Same quality as the abliterated target with **much faster decode** when accept length is high
- Verified exact greedy match vs plain target (lossless speculative decoding)
- Long generations where decode dominates wall time

**Not good for**

- Long unattended **Kilo agent** loops (context bloat / prefill thrash; often feels stuck between tool turns)
- Prefill-heavy / very short turns (DFlash does not speed prefill)
- Vision / rich multimodal (text-only OpenAI server)
- Co-loading another huge model; RAM ≪ 128 GB
- Expecting NVIDIA SGLang 3–4× marketing numbers on every workload

**Status:** 🟡 Stack works (API, tool-call conversion, decode speed) but agent reliability is partial — see [`AGENT_OPS.md`](uncensored/archived/qwen3.5-122b-a10b-dflash-mlx/AGENT_OPS.md).

---

### GLM-4.7 Flash Heretic (`uncensored/glm-4.7-flash-heretic-30b-a3b-gguf-ollama/`)

| | |
|--|--|
| **Role** | 🟢 Uncensored MoE coding (Ollama) |
| **Modality** | **Text only** |
| **Engine / size** | Ollama GGUF · ~18–32 GB (q4–q8) |
| **API** | `:18083/v1` · Kilo: `glm/glm-4.7-flash-heretic-q8` |

**Good for**

- Uncensored coding agents with a smaller footprint than Qwen3.5-122B
- Easy Ollama lifecycle; can sit beside Ornith on a different port

**Not good for**

- Vision / multimodal
- Absolute max coding quality vs DeepSeek V4 on hard SWE tasks

---

### DS V4-Pro Qwen3.5 9B Heretic (`uncensored/deepseek-v4-pro-qwen35-9b-heretic-gguf-llamacpp/`)

| | |
|--|--|
| **Role** | 🟡 Uncensored 9B reasoning distill (llama.cpp). Scaffolding — weights not pulled |
| **Modality** | **Text only** (optional `mmproj` via `--mmproj`) |
| **Engine / size** | Prism llama.cpp GGUF · default i1 Q4_K_S ~5.6 GB file |
| **API** | `:8098/v1` (engine `:8108`) · Kilo: `dsv4p9b/deepseek-v4-pro-qwen35-9b-heretic` |

Heretic of [Jackrong/DeepSeek-V4-Pro-Qwen3.5-9B](https://huggingface.co/Jackrong/DeepSeek-V4-Pro-Qwen3.5-9B): Qwen3.5-9B, not DeepSeek V4. BF16 card reports 3/100 refusals (KL 0.0422). The tweet’s 5.6 GB is the Q4_K_S file, not RAM.

**Good for**

- A small uncensored local model on this 128 GB Mac
- STEM-style reasoning once the GGUF is actually served

**Not good for**

- A 5 GB laptop claim (KV cache and the runtime sit on top of the 5.6 GB file)
- Replacing Qwen 3.6 27B or DeepSeek V4 Flash for coding agents — not measured here

---

## DFlash (`z-lab/Qwen3.5-122B-A10B-DFlash`)

[HF: z-lab/Qwen3.5-122B-A10B-DFlash](https://huggingface.co/z-lab/Qwen3.5-122B-A10B-DFlash) is a **~0.8B / ~1.5 GB draft** for **block-diffusion speculative decoding** — not a standalone chat model.

### What it is

- Proposes multi-token blocks; the **target** verifies them (lossless if exact mode passes)
- Official demos: SGLang on multi-GPU NVIDIA
- **This repo:** working MLX path at [`uncensored/archived/qwen3.5-122b-a10b-dflash-mlx/`](uncensored/archived/qwen3.5-122b-a10b-dflash-mlx/) (patched dflash-mlx + abliterated MLX target)

### Paths

| Path | Status |
|------|--------|
| `mlx_lm.server` alone | **No** DFlash loop |
| SGLang + NVIDIA | Upstream supported |
| **This Mac stack (`:8086`)** | **Yes** — exact greedy smoke passed; high accept length on coding prompt |

### Bottom line

Use **`:8085`** for plain AR abliterated 122B; use **`:8086`** when you want DFlash decode acceleration with the same target quality.

---

## RAM cheat sheet

| Machine | Reasonable picks |
|---------|------------------|
| **~128 GB** | All stacks; never two huge models resident |
| **~80 GB** | Skip full DeepSeek 2bit-DQ; prefer ds4 q2 carefully or Qwen/Gemma/GLM |
| **≤64 GB** | Qwen 3.6, Qwen3-32B, Gemma, GLM, Ornith, **Slotstream Flash-Next** — not 122B / full DeepSeek / resident Flash-Next |

---

## Latency notes (all stacks)

- Speculative decode (MTP, DFlash, draft models) speeds **generation**, not **prefill**.
- Long Kilo histories → large first-token latency; compact or restart when context balloons.
- DeepSeek first token is slow after load (~81–97 GB) — expected, not a misconfiguration.
