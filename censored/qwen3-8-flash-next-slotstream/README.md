# Qwen3.8-Flash-Next — Slotstream + harness

Run [Qwen3.8-Flash-Next](https://github.com/QwenLM/Qwen3.8-Flash-Next) 4-bit
(125B MoE, ~105 GB on disk) by streaming experts from SSD with
[Slotstream](https://github.com/carloslfu/slotstream) **v0.2.30**. One native
Swift binary. The Python here is only the loop proxy and the harness checks.

**Port `:8097`** (engine `:8107`). Do not use `:11434` (Ollama / Ornith) or
`:8080`.

Upstream's published decode band is **20.91–23.69 tok/s** on a 48 GB M5 Pro
at a 33 GB budget (their 5 Oct 2026 benches). This folder does not repeat
that measurement. On a 128 GB Mac the whole pack can sit resident in another
engine and that path is faster; Slotstream is the bounded-budget path.

| | |
|--|--|
| Model id | `qwen3.8-flash-next:4bit` |
| Weights | `~/.slotstream/models/qwen38-flash-next-mlx-4bit` (~105 GB) |
| Kilo | `slotstream/qwen3.8-flash-next:4bit` (launch Kilo from this folder) |
| OpenCode | `./install-opencode-json.sh --force` |

Not in the root `kilo.json`. Agent behavior on this Mac is unmeasured, so the
catalog stays 🟡 until a live `--gate` passes.

## Quick start

```bash
./1_setup_download.sh          # pinned binary only
./1_setup_download.sh --pull   # plus the 105 GB checkpoint
./2_start_slotstream.sh
python3 test_harness.py --gate
```

## Architecture

```
Kilo / OpenCode
    │  http://127.0.0.1:8097/v1
    ▼
loop_proxy.py            (repeat guard, :8097)
    │  http://127.0.0.1:8107/v1
    ▼
slotstream serve         (SSD expert cache, :8107)
    ▼
qwen3.8-flash-next:4bit
```

## Defaults

`2_start_slotstream.sh` passes:

- `--memory-limit-gb 64` — adaptive ceiling, not a reservation. Upstream auto
  stops at a 33 GB base ceiling. On this Mac, `slotstream doctor` (26 Oct 2026,
  other apps holding memory) saw 52.7 GB reclaimable and sized an auto plan to
  **45.9 GB**, ~123 experts/layer, estimated **~11 tok/s**. That is a planner
  estimate from M5 Pro anchors, not a completed decode. 64 GB is the ceiling
  the cache may grow to when more memory is free.
- `--max-context 262144` — the window `doctor` selected automatically on this
  machine. Client `limit` stays 65536 context / 8192 output.
- `--prefix-cache-dir ~/.slotstream/prefix-cache` — agent instructions survive
  a restart.
- `--idle-exit 0` — the server stays up until `./2_start_slotstream.sh stop`.

Override with `--memory-limit-gb` and `--max-context`. A prompt above the
server window returns 400.

Thinking stays off unless the client asks for it. Vision is Slotstream's
`auto` (encoder loads on the first image). Tool calls go through the OpenAI
API; the gate treats a missing tool call as a soft fail and leaves the
server up.

## Files

| File | Purpose |
|------|---------|
| `1_setup_download.sh` | Install pinned v0.2.30. `--pull` downloads weights |
| `2_start_slotstream.sh` | Engine `:8107`, loop proxy `:8097`, harness gate |
| `loop_proxy.py` | Repeat guard. `python3 loop_proxy.py --self-test` |
| `test_harness.py` | Live API checks. Chat timeout 600s for cold SSD prefill |
| `kilo.json` | Provider `slotstream` for a Kilo launch in this folder |
| `opencode.json` | OpenCode fragment |
| `install-opencode-json.sh` | Merge that fragment; does not touch other providers |

## Harness

Same two tiers as the other stacks: nudge on a repeated tool result, stop on
the 4th identical result, the 6th issuance, or 200 calls. A new user message
resets the count.

First token on a long prompt is the slow part. Upstream's own note at a 10 GB
target: a 2K first read about 14–28 s, a 16K prompt about 54 s. The 20 tok/s
figure is decode after that, at a much larger budget. `tail -f .slotstream_engine.log`
while you wait.

## SSD writes

Generation reads the checkpoint. macOS swap writes when the budget is tight.
`--prefix-cache-dir` also stores conversation state (quota default 20 GB).
Do not set `--memory-limit-gb` above what is free.

## Not this stack

- A second Slotstream process. The engine holds one model lock per user.
- Co-loading another 70 GB model on 128 GB next to a 64 GB ceiling.
- Editing root `kilo.json` to make this the global default before a live gate.
