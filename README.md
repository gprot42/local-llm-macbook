# Local LLM on MacBook

Apple Silicon stacks for **coding agents** (Kilo Code), chat, and experiments. OpenAI-compatible APIs; mostly MLX-native (`mlx_lm`, `vllm-mlx`, `mtplx`). Native Metal **ds4** for DeepSeek V4 Flash GGUF. Two stacks use Ollama + GGUF (Ornith 1.0, GLM).

Status: 🟢 working · 🟡 partial / flaky (e.g. Kilo filters some prompts). 🟡 stacks are **not** in the global [`kilo.json`](kilo.json) catalog.

## Model ↔ folder (select this in Kilo)

After `./1_setup_download.sh` + `./2_start_*.sh` in a folder, pick the matching **Kilo model ID** below (must match the running server).

### Censored (aligned)

| Folder | Select this model (Kilo) | Role | Modalities | API |
|--------|--------------------------|------|------------|-----|
| [`censored/qwen3-6-27b-coder-mtplx/`](censored/qwen3-6-27b-coder-mtplx/) | `mtplx/qwen3.6-27b-mtplx` | 🟢 **Default coding** — Qwen 3.6 27B (mtplx MTP) | Text | `:8765/v1` |
| [`censored/archive/qwen3-8-27b-coder-mtplx/`](censored/archive/qwen3-8-27b-coder-mtplx/) | `mtplx-qwen38/qwen3.8-27b-mtplx` | 🟡 **Qwen 3.8 27B** (mtplx MTP; weights when published) | Text | `:8766/v1` |
| [`censored/qwen3-8-27b-coder-tensorfold/`](censored/qwen3-8-27b-coder-tensorfold/) | `tensorfold-qwen38/qwen3.8-27b-tensorfold` | 🟢 **Qwen 3.8 27B** (TensorFold + DFlash2; Vontra MLX 4-bit) | Text | `:8769/v1` |
| [`censored/muse-glimmer-30b-mlx/`](censored/muse-glimmer-30b-mlx/) | `muse-glimmer/muse-glimmer-30b-mlx` | 🟢 **Muse Glimmer 30B** (mlx-vlm + DFlash; local agents) | **Text + image** | `:8087/v1` |
| [`censored/archive/ternary-bonsai-2-27b-gguf-llamacpp/`](censored/archive/ternary-bonsai-2-27b-gguf-llamacpp/) | `bonsai/ternary-bonsai-2-27b` | 🟢 **Ternary Bonsai 2 27B** (ternary Qwen3.8; llama.cpp fork) | **Text + image** | `:8089/v1` |
| [`censored/ternary-bonsai-2-27b-tensorfold/`](censored/ternary-bonsai-2-27b-tensorfold/) | `tensorfold-bonsai/ternary-bonsai-2-27b-tensorfold` | 🟢 **Ternary Bonsai 2 27B** (same model; TensorFold + DFlash2; MLX 2-bit) | Text | `:8091/v1` |
| [`censored/gemma4-26b-a4b-mlx-tensorfold/`](censored/gemma4-26b-a4b-mlx-tensorfold/) | `tensorfold-gemma4/gemma-4-26b-a4b-tensorfold` | 🟢 **Gemma 4 26B-A4B** (MoE; TensorFold + DFlash; base, censored) | Text | `:8092/v1` |
| [`censored/nemotron-3.5-lightning-30b-a3b-mlx-tensorfold/`](censored/nemotron-3.5-lightning-30b-a3b-mlx-tensorfold/) | `tensorfold-nemotron/nemotron-3.5-lightning-30b-tensorfold` | 🟡 **Nemotron 3.5 Lightning 30B-A3B** (MoE; TensorFold nemotron_h; MTP self-draft) | Text | `:8093/v1` |
| [`censored/qwen3-8-flash-next-slotstream/`](censored/qwen3-8-flash-next-slotstream/) | `slotstream/qwen3.8-flash-next:4bit` | 🟡 **Qwen3.8-Flash-Next** (125B MoE; Slotstream SSD experts; ~105 GB on disk) | **Text + image** | `:8097/v1` |
| [`censored/inkling-2-mini-gguf-llamacpp/`](censored/inkling-2-mini-gguf-llamacpp/) | `inkling2mini/inkling-2-mini` | 🟡 **Inkling 2 Mini** (26.4B looped MoE; mainline llama.cpp ≥ b12611; scaffolding, nothing built or downloaded) | Text | `:8110/v1` |
| [`censored/deepseek-v4-flash-ds4/`](censored/deepseek-v4-flash-ds4/) | `ds4/deepseek-v4-flash` | 🟢 **Great for coding** (128 GB, native Metal) | Text | `:8083/v1` |
| [`censored/deepseek-v4-flash-2bit-dq-mlx/`](censored/deepseek-v4-flash-2bit-dq-mlx/) | `deepseek-mlx/deepseek-v4-flash-2bit-dq` | 🟡 **Heavy coding** (128 GB, MLX) | Text | `:8082/v1` |
| [`censored/archive/gemma4-server-atomicchat-mlx-31b-2026-07-15/`](censored/archive/gemma4-server-atomicchat-mlx-31b-2026-07-15/) | `openai-compatible/gemma-4-31b-it-atomicchat-mlx-4bit` | 📦 Archived — Stock Gemma 4 31B IT (AtomicChat 2026-07-15) | Text | `:8080/v1` |
| [`censored/diffusiongemma4-26b-a4b-mlx/`](censored/diffusiongemma4-26b-a4b-mlx/) | `diffusiongemma/diffusiongemma-26b-a4b-it-bf16` | 🟢 Multimodal / research | **Text + image** | `:8080/v1` |
| [`censored/ornith-1.0-35b-q8-gguf-ollama/`](censored/ornith-1.0-35b-q8-gguf-ollama/) | `ornith/ornith-1.0-35b-q8` | 🟢 Guided agent trials | Text | `:18082/v1` |
| [`censored/yue2-3b-mlx/`](censored/yue2-3b-mlx/) | `yue2-3b-mlx` (not a Kilo chat model) | 🟡 **YuE2-3B** music generation (lyra / yue2-mlx) | **Text → audio** | `:8088` |

### Uncensored

| Folder | Select this model (Kilo) | Role | Modalities | API |
|--------|--------------------------|------|------------|-----|
| [`uncensored/archived/gemma4-jang-crack-31b-mlx/`](uncensored/archived/gemma4-jang-crack-31b-mlx/) | `openai-compatible/gemma-4-31b-jang-crack-mlx` | 📦 Archived — Uncensored chat (JANG) | **Text + image** | `:8080/v1` |
| [`uncensored/archived/gemma4-server-heretic-31b-mlx/`](uncensored/archived/gemma4-server-heretic-31b-mlx/) | `openai-compatible/gemma-4-31b-heretic-mlx-4bit` | 📦 Archived — Uncensored chat (Heretic) | **Text + image** | `:8080/v1` |
| [`uncensored/archived/gemma4-26b-a4b-abliterated-mlx-tensorfold/`](uncensored/archived/gemma4-26b-a4b-abliterated-mlx-tensorfold/) | `tensorfold-gemma4-abliterated/gemma-4-26b-a4b-abliterated-tensorfold` | 📦 Archived — Gemma 4 26B-A4B abliterated (MoE; TensorFold + DFlash; local self-quant) | Text | `:8094/v1` |
| [`uncensored/archived/qwen3-8-27b-obliterated-mlx-tensorfold/`](uncensored/archived/qwen3-8-27b-obliterated-mlx-tensorfold/) | `tensorfold-qwen38-obl/qwen3.8-27b-obliterated-tensorfold` | 📦 Archived: **Qwen 3.8 27B OBLITERATED** (TensorFold + DFlash2; local MLX 4-bit; greedy) | Text | `:8096/v1` |
| [`uncensored/archived/qwen3-8-27b-obliterated-mtplx/`](uncensored/archived/qwen3-8-27b-obliterated-mtplx/) | `mtplx-qwen38-obl/qwen3.8-27b-obliterated-mtplx` | 📦 Archived uncensored OBLITERATUS 27B — hardened Kilo proxy (greedy, thinking off); unstable in Kilo loops | Text | `:8768/v1` (proxy) |
| [`uncensored/archived/qwen3-32b-heretic-mlx/`](uncensored/archived/qwen3-32b-heretic-mlx/) | `qwen3-heretic/qwen3-32b-heretic-mlx-5bit` | 📦 Archived uncensored dense 32B (MLX; not 3.6/3.7) | Text | `:8084/v1` |
| [`uncensored/archived/qwen3.5-122b-a10b-abliterated-mlx/`](uncensored/archived/qwen3.5-122b-a10b-abliterated-mlx/) | `qwen35-122b-abliterated/qwen3.5-122b-a10b-abliterated-mlx-4bit` | 📦 Archived (weights removed) | Text | `:8085/v1` |
| [`uncensored/archived/qwen3.5-122b-a10b-dflash-mlx/`](uncensored/archived/qwen3.5-122b-a10b-dflash-mlx/) | `qwen35-122b-dflash/qwen3.5-122b-a10b-dflash` | 📦 Archived DFlash (weights removed) | Text | `:8086/v1` |
| [`uncensored/glm-4.7-flash-heretic-30b-a3b-gguf-ollama/`](uncensored/glm-4.7-flash-heretic-30b-a3b-gguf-ollama/) | `glm/glm-4.7-flash-heretic-q8` | 🟢 Uncensored MoE (Ollama) | Text | `:18083/v1` |
| [`uncensored/deepseek-v4-pro-qwen35-9b-heretic-gguf-llamacpp/`](uncensored/deepseek-v4-pro-qwen35-9b-heretic-gguf-llamacpp/) | `dsv4p9b/deepseek-v4-pro-qwen35-9b-heretic` | 🟡 **DS V4-Pro Qwen3.5 9B Heretic** (llama.cpp; Q4_K_S ~5.6 GB; scaffolding, weights not pulled) | Text | `:8098/v1` |
| [`uncensored/qwen4-35b-a3b-uncensored-gguf-llamacpp/`](uncensored/qwen4-35b-a3b-uncensored-gguf-llamacpp/) | `qwen4unc/qwen4-35b-a3b-uncensored` | 🟢 **Qwen4 35B-A3B Uncensored** (llama.cpp b13269; Q4_K_M 36 GB; n-gram table lazy-loaded; MTP draft head) | **Text + image** | `:8111/v1` |
| [`private-security-models/orcasaq-2-cyber-27b-uncensored-gguf-llamacpp/`](../../private-security-models/orcasaq-2-cyber-27b-uncensored-gguf-llamacpp/) | `orcasaq/orca` | 🟡 **OrcaSAQ-2 Cyber 27B** (uncensored Qwen3.8; security research; llama.cpp; gated GGUF; lives outside this repo) | Text | `:8090/v1` |
| [`private-security-models/cyberpal-2.0-20b-gguf-llamacpp/`](../../private-security-models/cyberpal-2.0-20b-gguf-llamacpp/) | `cyberpal/secops` | 🟡 **CyberPal 2.0 20B** (gpt-oss SecOps; CTI, ATT&CK, CVE to CWE; llama.cpp; lives outside this repo) | Text | `:8095/v1` |

**Ports:** `8080` is shared (Gemma / Diffusion) — one of those at a time. DeepSeek ds4 (`8083`), DeepSeek MLX (`8082`), Qwen3-32B Heretic (`8084`), Qwen3.5-122B Abliterated (`8085`), Qwen3.5-122B DFlash (`8086`), Muse Glimmer (`8087`), YuE2 (`8088`), Ternary Bonsai 2 GGUF (`8089` proxy / `8099` engine), Ternary Bonsai 2 TensorFold (`8091` proxy / `8101` engine), Gemma 4 26B-A4B TensorFold (`8092` proxy / `8102` engine), Gemma 4 26B-A4B abliterated TensorFold (archived, `8094` proxy / `8104` engine), Nemotron 3.5 Lightning TensorFold (`8093` proxy / `8103` engine), OrcaSAQ-2 Cyber 27B (`8090` proxy / `8100` engine), CyberPal 2.0 20B (`8095` proxy / `8105` engine), DeepSeek-V4-Pro-Qwen3.5-9B Heretic (`8098` proxy / `8108` engine), Inkling 2 Mini (`8110` proxy / `8120` engine), Qwen4 35B-A3B Uncensored (`8111` proxy / `8121` engine), Qwen 3.6 mtplx (`8765`), Qwen 3.8 mtplx (`8766`), Qwen 3.8 TensorFold (`8769`), Qwen 3.8 OBLITERATED TensorFold (archived, `8096` proxy / `8106` engine), Qwen 3.8 OBLITERATED mtplx (`8768` proxy / `8767` engine), Ornith 1.0 (`18082`), and GLM (`18083`) can run together — but do **not** load multiple huge models at once on 128 GB. YuE2 is a song generator (`POST /generate`), not a Kilo chat-completions provider.

---

## Quick start

```bash
# Global Kilo (all providers + default model + agent harness) — from monorepo root
./install_kilo.sh
# equivalent: mkdir -p ~/.config/kilo && cp kilo.json ~/.config/kilo/kilo.jsonc

# Snappy coding (default recommendation)
cd censored/qwen3-6-27b-coder-mtplx
./1_setup_download.sh && ./2_start_mtplx.sh     # once ~18 GB; then leave server running
# In Kilo: model mtplx/qwen3.6-27b-mtplx

# Great for coding (native Metal DeepSeek — ~81 GB q2)
# cd ../deepseek-v4-flash-ds4 && ./1_setup_download.sh && ./2_start_ds4.sh
# In Kilo: model ds4/deepseek-v4-flash  (temp=1.0 top_p=1.0)
```

Other stacks: `1_*` setup/download → `2_*` start → select the model ID for that folder (table above). Details in each directory’s README.

**Kilo config layers:** monorepo root [`kilo.json`](kilo.json) is the global source of truth (providers + default model + harness prompts). Install it with **`./install_kilo.sh`** → `~/.config/kilo/kilo.jsonc`. Stack folders also have a local `kilo.json` (used when you launch Kilo from that directory). When changing harness rules or the default model for everyone, edit **root** `kilo.json` and re-run `./install_kilo.sh` — not only a stack file. The shared `Conclude decisively` block is the exception: it is inline in every agent prompt that carries it, across the `kilo.json` files listed in `sync_agent_prompts.py` (Kilo's `instructions` resolves against the opened project, so it cannot reach them). Edit it once in [`AGENTS.md`](AGENTS.md) and run **`./sync_agent_prompts.py`**; `install_kilo.sh` refuses to install if a copy has drifted. Current default: **`muse-glimmer/muse-glimmer-30b-mlx`**.

---

## When to use which

### Censored (aligned)

| Goal | Use | Avoid when |
|------|-----|------------|
| Snappy Kilo tool loops | 🟢 **Qwen 3.6** (or 🟡 **Qwen 3.8** when weights are up) | Uncensored needs; frontier-level greenfield apps |
| Qwen 3.8 27B via TensorFold (DFlash2, M5 lane kernels) | 🟢 **Qwen 3.8 TensorFold** (`:8769`) | Co-loading Qwen 3.8 mtplx; need the mtplx checkpoint |
| Ternary Bonsai 2 27B, faster MLX decode | 🟢 **Bonsai TensorFold** (`:8091`, DFlash2, text) | Image input (use the GGUF sibling on `:8089`); co-loading either Bonsai or Qwen 3.8 TensorFold |
| Great for coding — hard multi-file / SWE-style (128 GB, native Metal) | 🟢 **DeepSeek V4 Flash (ds4)** | You need snappy loops; RAM ≪ 128 GB |
| Hard multi-file via MLX | 🟡 **DeepSeek V4 Flash MLX** | Prefer ds4 for official GGUF path; RAM ≪ 128 GB |
| Aligned Gemma 31B | 🟢 **Gemma stock IT** | Same limits as Heretic for heavy agents |
| Diffusion / vision experiments | 🟢 **DiffusionGemma** | Coding or reliable tool use |
| Local multimodal agents (tools + images, 4-bit ~20 GB) | 🟢 **Muse Glimmer 30B** | Snappy Qwen-style loops; thinking cannot be switched off |
| Guided Ollama agent trials | 🟢 **Ornith** | Fast iteration; unattended large tasks |
| Local songs from lyrics / style | 🟡 **YuE2-3B MLX** (`:8088`) | Kilo tool loops; NVIDIA `yue2-infer`; commercial use (CC BY-NC) |
| 125B Qwen3.8-Flash-Next without a ~75 GB resident load | 🟡 **Slotstream** (`:8097`, experts from SSD) | You want the fastest resident decode on 128 GB; agent quality is unmeasured here |
| Uncensored large MoE (Qwen3.5 122B abliterated) | 🟢 **Qwen3.5-122B-A10B Abliterated** | RAM ≪ 128 GB; prefer Qwen3.6 27B mtplx for snappy coding |

### Uncensored

| Goal | Use | Avoid when |
|------|-----|------------|
| Uncensored / low-refusal chat (Gemma) | 🟡 **Gemma JANG_4M CRACK** | **Kilo Code may filter** — some questions still get blocked; not of much use as a Kilo agent |
| Uncensored / uniform 4-bit Gemma | 🟢 **Gemma Heretic** | Want native multimodal without vision graft |
| Uncensored Qwen 3.8 27B, TensorFold decode | 📦🟡 **Qwen 3.8 OBLITERATED TensorFold** (archived; `:8096`, greedy, DFlash2) | Co-loading aligned Qwen 3.8 TensorFold (`:8769`); long Kilo sessions (the mtplx sibling looped) |
| Uncensored Qwen 3.8 27B (mtplx MTP) | 📦🟡 **Qwen 3.8 OBLITERATED** (archived, **unstable**) | Kilo agent loops hang; prefer the TensorFold sibling on `:8096` or Gemma Heretic / GLM |
| Uncensored dense 32B (MLX, **Qwen3** not 3.6) | 🟢 **Qwen3-32B Heretic** | Need Qwen3.6; prefer snappy `mtplx/qwen3.6-27b-mtplx` for coding |
| Uncensored 122B with **fast decode** (DFlash) | 🟡 **Qwen3.5-122B DFlash** | Long Kilo agent loops (context/prefill thrash); co-load another 70+ GB model; need vision; prefer Qwen3.6 mtplx for snappy tools |
| Uncensored MoE coding (Ollama) | 🟢 **GLM-4.7 Flash Heretic** | Need vision; prefer MLX Gemma for chat UI polish |
| Small uncensored Qwen3.5 9B (Heretic GGUF, ~5.6 GB file) | 🟡 **DS V4-Pro Qwen3.5 9B Heretic** (`:8098`) | Weights not pulled yet; expecting DeepSeek-V4 coding quality from a 9B STEM distill |

**RAM:** ~128 GB → all stacks. ~80 GB → skip full DeepSeek 2bit-DQ / prefer ds4 q2. ≤64 GB → Qwen and smaller only. Don’t load two huge models at once.

**Latency:** speculative decode helps generation, not prefill. Long Kilo histories still cost a large first token — compact or restart when context balloons ([Qwen README](censored/qwen3-6-27b-coder-mtplx/README.md)).

**DeepSeek sampling:** official defaults are `temperature=1.0`, `top_p=1.0` (see stack `kilo.json`). Qwen coding uses `0.6 / 0.95 / top_k 20`. Qwen 3.8 OBLITERATED uses **temp 0** (greedy). Muse Glimmer uses `1.0 / 0.95 / top_k 64` and always thinks (`Reasoning strength: low|medium|high|xhigh`).

---

## Kilo Code

Config order: `.kilo/kilo.jsonc` → project `kilo.json` → `~/.config/kilo/kilo.jsonc`.

**Censored (aligned)** — folder → model to select

| | Folder | Base URL | Select model ID |
|---|--------|----------|-----------------|
| 🟢 | [`censored/qwen3-6-27b-coder-mtplx/`](censored/qwen3-6-27b-coder-mtplx/) | `http://localhost:8765/v1` | `mtplx/qwen3.6-27b-mtplx` |
| 🟡 | [`censored/archive/qwen3-8-27b-coder-mtplx/`](censored/archive/qwen3-8-27b-coder-mtplx/) | `http://localhost:8766/v1` | `mtplx-qwen38/qwen3.8-27b-mtplx` |
| 🟢 | [`censored/qwen3-8-27b-coder-tensorfold/`](censored/qwen3-8-27b-coder-tensorfold/) | `http://127.0.0.1:8769/v1` | `tensorfold-qwen38/qwen3.8-27b-tensorfold` |
| 🟢 | [`censored/muse-glimmer-30b-mlx/`](censored/muse-glimmer-30b-mlx/) | `http://127.0.0.1:8087/v1` | `muse-glimmer/muse-glimmer-30b-mlx` |
| 🟢 | [`censored/archive/ternary-bonsai-2-27b-gguf-llamacpp/`](censored/archive/ternary-bonsai-2-27b-gguf-llamacpp/) | `http://127.0.0.1:8089/v1` | `bonsai/ternary-bonsai-2-27b` |
| 🟢 | [`censored/ternary-bonsai-2-27b-tensorfold/`](censored/ternary-bonsai-2-27b-tensorfold/) | `http://127.0.0.1:8091/v1` | `tensorfold-bonsai/ternary-bonsai-2-27b-tensorfold` |
| 🟢 | [`censored/gemma4-26b-a4b-mlx-tensorfold/`](censored/gemma4-26b-a4b-mlx-tensorfold/) | `http://127.0.0.1:8092/v1` | `tensorfold-gemma4/gemma-4-26b-a4b-tensorfold` |
| 🟡 | [`censored/nemotron-3.5-lightning-30b-a3b-mlx-tensorfold/`](censored/nemotron-3.5-lightning-30b-a3b-mlx-tensorfold/) | `http://127.0.0.1:8093/v1` | `tensorfold-nemotron/nemotron-3.5-lightning-30b-tensorfold` |
| 🟡 | [`censored/qwen3-8-flash-next-slotstream/`](censored/qwen3-8-flash-next-slotstream/) | `http://127.0.0.1:8097/v1` | `slotstream/qwen3.8-flash-next:4bit` |
| 🟡 | [`censored/inkling-2-mini-gguf-llamacpp/`](censored/inkling-2-mini-gguf-llamacpp/) | `http://127.0.0.1:8110/v1` | `inkling2mini/inkling-2-mini` |
| 🟢 | [`censored/deepseek-v4-flash-ds4/`](censored/deepseek-v4-flash-ds4/) | `http://127.0.0.1:8083/v1` | `ds4/deepseek-v4-flash` |
| 🟡 | [`censored/deepseek-v4-flash-2bit-dq-mlx/`](censored/deepseek-v4-flash-2bit-dq-mlx/) | `http://127.0.0.1:8082/v1` | `deepseek-mlx/deepseek-v4-flash-2bit-dq` |
| 🟢 | [`censored/archive/gemma4-server-atomicchat-mlx-31b-2026-07-15/`](censored/archive/gemma4-server-atomicchat-mlx-31b-2026-07-15/) | `http://localhost:8080/v1` | `openai-compatible/gemma-4-31b-it-atomicchat-mlx-4bit` |
| 🟢 | [`censored/diffusiongemma4-26b-a4b-mlx/`](censored/diffusiongemma4-26b-a4b-mlx/) | `http://localhost:8080/v1` | `diffusiongemma/diffusiongemma-26b-a4b-it-bf16` |
| 🟢 | [`censored/ornith-1.0-35b-q8-gguf-ollama/`](censored/ornith-1.0-35b-q8-gguf-ollama/) | `http://127.0.0.1:18082/v1` | `ornith/ornith-1.0-35b-q8` |

**Uncensored** — folder → model to select

| | Folder | Base URL | Select model ID |
|---|--------|----------|-----------------|
| 🟡 | [`uncensored/archived/gemma4-jang-crack-31b-mlx/`](uncensored/archived/gemma4-jang-crack-31b-mlx/) | `http://localhost:8080/v1` | `openai-compatible/gemma-4-31b-jang-crack-mlx` |
| 🟢 | [`uncensored/archived/gemma4-server-heretic-31b-mlx/`](uncensored/archived/gemma4-server-heretic-31b-mlx/) | `http://localhost:8080/v1` | `openai-compatible/gemma-4-31b-heretic-mlx-4bit` |
| 📦 | [`uncensored/archived/gemma4-26b-a4b-abliterated-mlx-tensorfold/`](uncensored/archived/gemma4-26b-a4b-abliterated-mlx-tensorfold/) | `http://127.0.0.1:8094/v1` | `tensorfold-gemma4-abliterated/gemma-4-26b-a4b-abliterated-tensorfold` |
| 📦 | [`uncensored/archived/qwen3-8-27b-obliterated-mlx-tensorfold/`](uncensored/archived/qwen3-8-27b-obliterated-mlx-tensorfold/) | `http://127.0.0.1:8096/v1` | `tensorfold-qwen38-obl/qwen3.8-27b-obliterated-tensorfold` |
| 📦 | [`uncensored/archived/qwen3-8-27b-obliterated-mtplx/`](uncensored/archived/qwen3-8-27b-obliterated-mtplx/) | `http://127.0.0.1:8768/v1` | `mtplx-qwen38-obl/qwen3.8-27b-obliterated-mtplx` |
| 📦 | [`uncensored/archived/qwen3-32b-heretic-mlx/`](uncensored/archived/qwen3-32b-heretic-mlx/) | `http://127.0.0.1:8084/v1` | `qwen3-heretic/qwen3-32b-heretic-mlx-5bit` |
| 📦 | [`uncensored/archived/qwen3.5-122b-a10b-abliterated-mlx/`](uncensored/archived/qwen3.5-122b-a10b-abliterated-mlx/) | `http://127.0.0.1:8085/v1` | `qwen35-122b-abliterated/qwen3.5-122b-a10b-abliterated-mlx-4bit` |
| 📦 | [`uncensored/archived/qwen3.5-122b-a10b-dflash-mlx/`](uncensored/archived/qwen3.5-122b-a10b-dflash-mlx/) | `http://127.0.0.1:8086/v1` | `qwen35-122b-dflash/qwen3.5-122b-a10b-dflash` |
| 🟢 | [`uncensored/glm-4.7-flash-heretic-30b-a3b-gguf-ollama/`](uncensored/glm-4.7-flash-heretic-30b-a3b-gguf-ollama/) | `http://127.0.0.1:18083/v1` | `glm/glm-4.7-flash-heretic-q8` |
| 🟡 | [`uncensored/deepseek-v4-pro-qwen35-9b-heretic-gguf-llamacpp/`](uncensored/deepseek-v4-pro-qwen35-9b-heretic-gguf-llamacpp/) | `http://127.0.0.1:8098/v1` | `dsv4p9b/deepseek-v4-pro-qwen35-9b-heretic` |
| 🟢 | [`uncensored/qwen4-35b-a3b-uncensored-gguf-llamacpp/`](uncensored/qwen4-35b-a3b-uncensored-gguf-llamacpp/) | `http://127.0.0.1:8111/v1` | `qwen4unc/qwen4-35b-a3b-uncensored` |
| 🟡 | [`private-security-models/orcasaq-2-cyber-27b-uncensored-gguf-llamacpp/`](../../private-security-models/orcasaq-2-cyber-27b-uncensored-gguf-llamacpp/) | `http://127.0.0.1:8090/v1` | `orcasaq/orca` |
| 🟡 | [`private-security-models/cyberpal-2.0-20b-gguf-llamacpp/`](../../private-security-models/cyberpal-2.0-20b-gguf-llamacpp/) | `http://127.0.0.1:8095/v1` | `cyberpal/secops` |

Use **`127.0.0.1`** (not `localhost`) for ds4 / deepseek-mlx / Ollama stacks — macOS may resolve `localhost` to `::1`.

**Image attach (Kilo 7.3.x):** paperclip often missing — use Cmd+V, Shift+drag, or `@` → Attach. Need a vision model + its server (**Muse Glimmer** `:8087`, Heretic/JANG/Diffusion on `:8080`). See [Muse Glimmer README](censored/muse-glimmer-30b-mlx/README.md) or [diffusion README](censored/diffusiongemma4-26b-a4b-mlx/README-diffusiongemma4.md).

---

## More docs

- **[README-models.md](README-models.md)** — **text-only vs multimodal** matrix, good / not-good use cases, DFlash notes

**Censored (aligned)**

- [qwen3-6-27b-coder-mtplx/README.md](censored/qwen3-6-27b-coder-mtplx/README.md) — mtplx MTP, latency vs context  
- [deepseek-v4-flash-ds4/README.md](censored/deepseek-v4-flash-ds4/README.md) — V4 Flash via antirez/ds4 (native Metal, resumable ~81 GB download)  
- [deepseek-v4-flash-2bit-dq-mlx/README.md](censored/deepseek-v4-flash-2bit-dq-mlx/README.md) — V4 Flash / community mlx-lm  
- [diffusiongemma4 README](censored/diffusiongemma4-26b-a4b-mlx/README-diffusiongemma4.md) · [ornith README](censored/ornith-1.0-35b-q8-gguf-ollama/README.md)  
- [gemma4 stock IT AtomicChat 2026-07-15](censored/archive/gemma4-server-atomicchat-mlx-31b-2026-07-15/README.md)  
- [YuE2-3B MLX](censored/yue2-3b-mlx/README.md) — lyrics/style → 48 kHz song (`lyra` / yue2-mlx; not a Kilo chat model)  
- [ternary-bonsai-2-27b-tensorfold/README.md](censored/ternary-bonsai-2-27b-tensorfold/README.md) — Bonsai 2 MLX 2-bit on TensorFold + DFlash2 (`:8091`, text)
- [gemma4-26b-a4b-heretic-mlx-tensorfold/README.md](censored/gemma4-26b-a4b-mlx-tensorfold/README.md) — Gemma 4 26B-A4B MoE (base, censored) on TensorFold + DFlash (`:8092`, text)
- [nemotron-3.5-lightning-30b-a3b-mlx-tensorfold/README.md](censored/nemotron-3.5-lightning-30b-a3b-mlx-tensorfold/README.md) — Nemotron 3.5 Lightning 30B-A3B on TensorFold nemotron_h (MTP self-draft, `:8093`, text)
- [qwen3-8-flash-next-slotstream/README.md](censored/qwen3-8-flash-next-slotstream/README.md) — Qwen3.8-Flash-Next 4-bit via Slotstream (SSD experts, `:8097`, text + image)
- [inkling-2-mini-gguf-llamacpp/README.md](censored/inkling-2-mini-gguf-llamacpp/README.md) — Inkling 2 Mini GGUF on mainline llama.cpp (`:8110`, text; scaffolding)
- [ternary-bonsai-2-27b-gguf-llamacpp/README.md](censored/archive/ternary-bonsai-2-27b-gguf-llamacpp/README.md) — Bonsai 2 GGUF on the PrismML llama.cpp fork (`:8089`, text + image)


**Uncensored**

- [gemma4-jang-crack-31b-mlx/README.md](uncensored/archived/gemma4-jang-crack-31b-mlx/README.md) — JANG_4M CRACK (why over Heretic, no re-quantize needed)  
- [gemma4-server-heretic-31b-mlx/README.md](uncensored/archived/gemma4-server-heretic-31b-mlx/README.md) — Heretic + proxy · [Continue.dev](uncensored/archived/gemma4-server-heretic-31b-mlx/README.md#continuedev)  
- [gemma4-26b-a4b-abliterated-mlx-tensorfold/README.md](uncensored/archived/gemma4-26b-a4b-abliterated-mlx-tensorfold/README.md) — archived uncensored Gemma 4 26B-A4B (local self-quant) on TensorFold + DFlash (`:8094`, text)  
- [qwen3-8-27b-obliterated-mlx-tensorfold/README.md](uncensored/archived/qwen3-8-27b-obliterated-mlx-tensorfold/README.md) — archived Qwen3.8-27B OBLITERATED on TensorFold + DFlash2 (`:8096`, text, greedy)
- [qwen3-8-27b-obliterated-mtplx/README.md](uncensored/archived/qwen3-8-27b-obliterated-mtplx/README.md) — Qwen3.8-27B OBLITERATED V3 (hardened Kilo proxy on :8768; archived)  
- [qwen3-32b-heretic-mlx/README.md](uncensored/archived/qwen3-32b-heretic-mlx/README.md) — Qwen3-32B Heretic (original Qwen3 dense, not 3.6/3.7; archived)  
- [qwen3.5-122b-a10b-abliterated-mlx/README.md](uncensored/archived/qwen3.5-122b-a10b-abliterated-mlx/README.md) — Qwen3.5-122B-A10B Abliterated MLX 4-bit (~70 GB; 128 GB recommended)  
- [qwen3.5-122b-a10b-dflash-mlx/README.md](uncensored/archived/qwen3.5-122b-a10b-dflash-mlx/README.md) — same target + z-lab DFlash draft (fast decode; exactness verified)  
- [GLM Heretic README](uncensored/glm-4.7-flash-heretic-30b-a3b-gguf-ollama/README.md)
- [deepseek-v4-pro-qwen35-9b-heretic-gguf-llamacpp/README.md](uncensored/deepseek-v4-pro-qwen35-9b-heretic-gguf-llamacpp/README.md) — Heretic 9B Q4_K_S GGUF on Prism llama.cpp (`:8098`, text; scaffolding)
- [qwen4-35b-a3b-uncensored-gguf-llamacpp/README.md](uncensored/qwen4-35b-a3b-uncensored-gguf-llamacpp/README.md) — Qwen4 35B-A3B Uncensored GGUF on mainline llama.cpp (`:8111`, text + image, start/stop scripts)

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Cannot connect to API` | Start that provider’s server; check with `curl` on the stack’s port |
| Wrong model / blank Base URL | Match `kilo.json` model ID + `baseURL` to the running server |
| OOM | Prefer Qwen 27B; DeepSeek wants ~128 GB — don’t run ds4 + MLX DeepSeek together |
| Port in use | `./2_start_*.sh status` / `restart` / `stop`, or change `--port` |
| Kilo hangs / bad tool markup (Gemma) | Use JANG/Heretic start **with** proxy + gemma4 parsers; don’t enable Kilo “reasoning” unless the server is started for thinking |
| DeepSeek slow first token | Expected (load/prefill of ~81–97 GB) — not a snappy tool-loop model |
| ds4 download `Connection reset by peer` | Normal on long HF transfers — re-run `./1_setup_download.sh`; `download_gguf.py` resumes `.part` automatically |
| ds4 “incomplete download” / refuses to start | Finish weights first: `python3 validate_model.py ds4/gguf/*.gguf` then re-run setup |
| Ornith empty replies | Use the tool proxy (default); thinking can burn `max_tokens` |
| Vision only in CLI, not Kilo | Use the **server** path + vision model ID |
| Qwen fast in curl, slow in Kilo | Prefill/context — compact the session ([Qwen README](censored/qwen3-6-27b-coder-mtplx/README.md)) |
