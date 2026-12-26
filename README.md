# Local Coding Stack for HP ZBook Fury (64GB RAM · i9/Ultra 9 · 16GB RTX PRO 4000 Blackwell)

One-shot Windows + WSL2 setup for fast, non-truncating local codebase debugging and editing with **Qwen3.5-35B-A3B** and **Qwen3-Coder-30B-A3B**, wired cleanly into both **Roo Code** (VS Code) and **OpenCode TUI** (WSL2).

---

## Quickstart (100% inside WSL2 — no Windows `git` or PowerShell needed)

Open your **WSL2 Ubuntu** terminal on the ZBook Fury and run **one command**:

```bash
curl -fsSL https://raw.githubusercontent.com/csaben/fury-64gb-i9-16gb-blackwell-rtx-4000/main/wsl/bootstrap.sh | bash
```

*(Want both `Qwen3.5-35B-A3B` and `Qwen3-Coder-30B-A3B` downloaded up front instead of on-demand? Pass `--model both`:)*
```bash
curl -fsSL https://raw.githubusercontent.com/csaben/fury-64gb-i9-16gb-blackwell-rtx-4000/main/wsl/bootstrap.sh | bash -s -- --model both
```

*(If IT blocks `raw.githubusercontent.com`, clone directly inside WSL instead:)*
```bash
git clone https://github.com/csaben/fury-64gb-i9-16gb-blackwell-rtx-4000.git ~/fury-llm-setup && bash ~/fury-llm-setup/wsl/setup-wsl.sh
```

What that single WSL command does automatically:
- Writes the 48GB `.wslconfig` to your Windows home directory via WSL interop (and reminds you if you need a one-time `wsl --shutdown` for the RAM boost)
- Installs **Remote - WSL** and **Roo Code** into VS Code via WSL interop, and copies `roo-code-settings.json` straight into your Windows `Downloads` folder
- Installs NVIDIA `cuda-toolkit` for WSL2 (toolkit-only, never touching the Windows GPU driver)
- Compiles `llama.cpp` natively for your Blackwell GPU (`sm_120`) with FlashAttention all-quants
- Installs **OpenCode TUI** + `~/.config/opencode/opencode.json` + the `fury-llm` CLI
- Downloads `Qwen3.5-35B-A3B` (`UD-Q4_K_XL`) if not already cached, starts `llama-server`, and runs end-to-end verification (`fury-llm verify`)

*(Alternative if you DO have git in Windows PowerShell: clone the repo on Windows and run `.\setup.cmd`.)*

### What to do in VS Code (WSL) once setup finishes

1. **Open your project in VS Code (WSL):**
   - Click the blue **`><`** icon in VS Code's bottom-left corner → **Connect to WSL** → open your repo folder (or from WSL terminal run `code .`).
2. **Try Roo Code (VS Code sidebar, one-time 2-click import):**
   - Click the **Roo Code** icon in the VS Code sidebar → **Settings (gear icon)** → scroll to bottom → **Import Settings**.
   - Pick `roo-code-settings.json` from your Windows **`Downloads`** folder (copied there automatically during setup; also at `configs/roo-code-settings.json` in the repo).
   - Start pasting tracebacks or asking it to inspect/fix files — it talks to `http://127.0.0.1:8080/v1` with `maxTokens: 16384`.
3. **Try OpenCode TUI (VS Code's WSL terminal):**
   - Already pre-configured at `~/.config/opencode/opencode.json`.
   - Open VS Code's integrated WSL terminal (`Ctrl+\``) inside your project and run:
     ```bash
     fury-llm opencode
     ```
4. **Switch models anytime** (downloads automatically if not cached yet; both Roo Code & OpenCode follow automatically with zero config changes):
   ```bash
   fury-llm start qwen3-coder   # Dedicated non-thinking coder MoE (auto-fetches on first run)
   fury-llm start qwen35        # Qwen3.5-35B-A3B (tuned thinking)
   fury-llm start qwen35-fast   # Qwen3.5-35B-A3B (instant non-thinking)
   fury-llm tune qwen35         # Optional: benchmark & save fastest VRAM/RAM split on your Fury
   ```

---

## Why the old Continue v2 + `llama.cpp` setup cut off after 50s

1. **Thinking tokens ate `max_tokens`:** Qwen3.5 thinks inside `<think>...</think>` by default. Continue's default output cap (`2048`–`4096`) includes reasoning tokens, so it burned ~50s thinking, emitted two sentences (*"the crash happens at X, so the real question is why..."*), and hit `max_tokens` right before answering or calling a tool.
2. **Broken tool-call / reasoning handoff:** Without `--jinja` and `--reasoning-format deepseek` (and with Continue's flaky `reasoning_content` + tool-call handling), structured tool calls get dropped or swallowed, leaving the chat stopped mid-investigation.
3. **Suboptimal Blackwell + 16GB VRAM layout:**
   - Generic prebuilt `llama.cpp` binaries often lack native Blackwell (`sm_120`) SASS kernels and `-DGGML_CUDA_FA_ALL_QUANTS=ON` (causing silent 10–30x FlashAttention fallbacks with quantized KV caches).
   - Both 30B–35B MoE models (~18–22GB at 4-bit) spill out of 16GB VRAM. Putting hot attention layers & KV cache in the 16GB GPU and spilling only MoE routed experts (`--n-cpu-moe`) into the 64GB DDR5 RAM (with `.wslconfig` raised from 32GB default to 48GB) keeps token generation responsive.

---

## Which Profile Should I Use? (Quick Guide)

Every profile serves the exact same OpenAI endpoint (`http://127.0.0.1:8080/v1`, alias `local-coder`), so you can swap freely without touching OpenCode or Roo Code settings. Run `fury-llm bench` after switching to compare TTFT and decode speed directly.

| Profile | Engine & Size | What's the point? | When to use it | One-time setup / start |
| --- | --- | --- | --- | --- |
| **`basalt-inkling2`** *(top pick on Fury)* | Basalt (`sm_120`), 19.6 GB (NVFP4/MXFP8 + DSpark) | **Best quality + fast TTFT & decode on Blackwell.** Uses native `sm_120` NVFP4/MXFP8 kernels, built-in speculative drafting, and OpenCode prefix caching (~2,400 tok/s prefill, ~59–118 tok/s decode). | **Daily driver on Fury** when running Ubuntu 24.04 + CUDA 13 + R580+ driver and WSL2 pinned RAM behaves cleanly. | `bash wsl/setup-basalt.sh --start` → `fury-llm start basalt-inkling2` |
| **`inkling2-q2`** *(fastest 100%-VRAM)* | Clark's fused `llama.cpp` (`inkling-3090`), **9.26 GB** | **Zero CPU spill & zero WDDM pinned-RAM risk.** Fits 100% inside 16 GB VRAM (~6.7 GB free for 64K–128K KV!) with fused CUDA ops (~650 launches/tok instead of 7,200). Small +3.8% PPL trade for 2-bit experts. | **Snappiest feel / backup if Basalt hits WSL2 pinned-RAM limits or Ubuntu < 24.04**, or when you want huge 64K–128K context entirely in VRAM. | `bash wsl/setup-inkling-fused.sh --start` → `fury-llm start inkling2-q2` |
| **`basalt-qwen4`** | Basalt (`sm_120`), NVFP4 | Next-gen Qwen4-35B-A3B with native Blackwell NVFP4 kernels & prefix caching. | Want Qwen-family coding style on Basalt instead of Inkling 2 Mini. | `fury-llm start basalt-qwen4` |
| **`qwen35`** / **`qwen35-fast`** | Upstream `llama.cpp`, 22.2 GB (`UD-Q4_K_XL`) | High-precision 4-bit Qwen3.5 reasoning (`qwen35`) or instant non-thinking (`qwen35-fast`). Spills ~half of MoE experts to 64 GB RAM (slower TTFT than Inkling). | Hard debugging where you want Qwen3.5's 4-bit reasoning (`qwen35`), or quick Q&A (`qwen35-fast`). Run `fury-llm tune qwen35` once to minimize TTFT. | `fury-llm start qwen35` (or `qwen35-fast`) |
| **`qwen3-coder`** | Upstream `llama.cpp`, 17.7 GB (`UD-Q4_K_XL`) | Dedicated non-thinking coding MoE — zero `<think>` loops, strong syntax & tool calling. | Pure code edits / refactors when you want zero thinking overhead. | `fury-llm start qwen3-coder` |
| **`inkling2-iq3`** / **`inkling2`** | Upstream `llama.cpp`, 11.7 / 13.6 GB | Unsloth 3-bit Inkling 2 Mini on stock `llama.cpp` (fits in 16 GB VRAM, no custom fork needed). | Only needed if you want stock upstream `llama.cpp` without compiling `inkling-3090` or installing Basalt. | `fury-llm start inkling2-iq3` |

**Simple rule of thumb on the Fury:**
1. Start with **`basalt-inkling2`** (best quality + fast prefill + speculative decoding).
2. Also try **`inkling2-q2`** (`fury-llm bench` both!) — if it feels even snappier or if WSL2 WDDM ever complains about Basalt's pinned RAM, `inkling2-q2` lives 100% inside your 16 GB VRAM with zero spill.
3. Keep **`qwen35`** / **`qwen3-coder`** around as a second opinion for tricky bugs.
4. For voice dictation in OpenCode, run **`bash wsl/setup-asr.sh`** once — pure-C Qwen3-ASR loads in ~1–2s and uses **0 MB VRAM** so it never fights your LLM.

---

## Daily Commands (inside WSL2)

All profiles expose the same OpenAI model alias (`local-coder` on `http://127.0.0.1:8080/v1`), so switching backend models or engines works immediately in both Roo Code and OpenCode without touching UI settings:

```bash
# --- Fastest TTFT & decode on Blackwell sm_120 (Basalt native NVFP4/MXFP8 + DSpark drafter) ---
bash ~/fury-llm-setup/wsl/setup-basalt.sh --start   # Installs Basalt v0.11.0 & starts Inkling 2 Mini
fury-llm start basalt-inkling2                      # Inkling 2 Mini (~2,400 tok/s prompt read, 59-118 tok/s decode)
fury-llm start basalt-qwen4                         # Qwen4-35B-A3B NVFP4 on Basalt

# --- Clark's fused Inkling 2 Mini (csaben/llama.cpp@inkling-3090 + 9.26 GB 2-bit GGUF) ---
bash ~/fury-llm-setup/wsl/setup-inkling-fused.sh --start  # Compiles llama-server-inkling & starts 9.26 GB Inkling 2 Mini
fury-llm start inkling2-q2                                # 100% in 16 GB VRAM (~6.7 GB free for 64K KV, 0 CPU spill!)

# --- Upstream llama.cpp GGUF profiles (works on Blackwell + non-Blackwell GPUs) ---
fury-llm start inkling2-iq3  # Inkling 2 Mini UD-IQ3_XXS (~11.7 GB -> 100% in 16 GB VRAM, 0 CPU spill!)
fury-llm start inkling2      # Inkling 2 Mini UD-Q3_K_XL (~13.6 GB, near-full 16 GB VRAM residency)
fury-llm start qwen35        # Qwen3.5-35B-A3B (64k ctx, thinking enabled, reasoning_budget=2048)
fury-llm start qwen35-fast   # Qwen3.5-35B-A3B (64k ctx, thinking OFF — instant replies, reuses same GGUF)
fury-llm start qwen3-coder   # Qwen3-Coder-30B-A3B (32k ctx, dedicated non-thinking coding MoE)

# Auto-tune TTFT + decode, benchmark, & verify on the Fury hardware
fury-llm bench               # Measure ~1.5k-token TTFT + prompt/decode tok/s on active server (A/B compare!)
fury-llm tune qwen35         # Sweeps --n-cpu-moe down to 0 measuring 1.5k-token TTFT + decode tok/s
fury-llm tune inkling2       # Same for Inkling 2 Mini on llama.cpp
fury-llm tune qwen3-coder    # Same for Qwen3-Coder
fury-llm verify              # Proves GPU active, zero FA fallback, non-truncated traceback fix, and OpenAI tool_calls

# Operations
fury-llm status              # PID, active profile, VRAM usage, /health
fury-llm logs -f             # Live server logs
fury-llm stop                # Stop background server
fury-llm opencode            # Start server if needed, then launch offline OpenCode TUI
fury-llm models              # Print profile details & overrides path

# Local Qwen3-ASR dictation server (100% CPU, 0 MB VRAM, ~1-2s cold load via pure-C mmap!)
fury-llm asr start 0.6b      # Start pure-C Qwen3-ASR 0.6B (~1-2s load, ~2.7 GB RAM, fastest)
fury-llm asr start 1.7b      # Start pure-C Qwen3-ASR 1.7B (~6.8 GB RAM, highest accuracy)
fury-llm asr status          # Check ASR PID, backend, & load time
fury-llm asr test            # Test live transcription against /v1/audio/transcriptions
fury-llm asr mic-test        # Record 3s from your WSLg mic and transcribe it via Qwen3-ASR
fury-llm asr stop            # Stop ASR server
```

---

## Fast TTFT & Inkling 2 Mini on 16 GB Blackwell (`Basalt` vs `llama.cpp`)

Why `qwen35` on `llama.cpp` can feel sluggish on TTFT: with `--n-cpu-moe 18..22`, half the MoE layers run prompt prefill on CPU/DDR5 instead of Blackwell Tensor Cores, plus first-turn CUDA context warmup adds cold-start lag. Two ways to eliminate that:

1. **Best on Fury (`sm_120` + Ubuntu 24.04 + CUDA 13): Basalt + Inkling 2 Mini**
   ```bash
   cd ~/fury-llm-setup && git pull && bash wsl/setup-basalt.sh --start
   ```
   - Uses [`jesdga95/basalt`](https://github.com/jesdga95/basalt) native Blackwell `sm_120` NVFP4/MXFP8 kernels, built-in **DSpark speculative drafter**, `--kv nvfp4` (10 KiB/pos), OpenCode session prefix caching (`x-opencode-session-id` + `--prompt-cache-root 2048`), and WSL2-safe pinned RAM (`--checkpoint-pool-mib 512`).
   - On 16 GB Blackwell cards, Basalt hits **~2,400 tok/s prompt read** and **59–118 tok/s decode** on `Inkling-2-Mini-NVFP4-MX8.basalt`.
   - *Note:* Requires Ubuntu 24.04 (`glibc >= 2.38`), CUDA 13 (`libcublas.so.13`), driver R580+, and Blackwell (`sm_120`/`121`). On older GPUs or Ubuntu < 24.04, `setup-basalt.sh` exits cleanly and points you to the `llama.cpp` profiles below.
2. **100% VRAM-resident Fused Inkling 2 Mini (`csaben/llama.cpp@inkling-3090` + 9.26 GB 2-bit GGUF):**
   ```bash
   cd ~/fury-llm-setup && git pull && bash wsl/setup-inkling-fused.sh --start
   ```
   - Compiles Clark's fused-CUDA `llama.cpp` branch ([`Looping on a 3090`](https://clark.saben.org/looping-on-a-3090)) side-by-side as `~/.local/bin/llama-server-inkling` for `sm_120a` (keeps upstream `llama-server` untouched) and pulls the **9.26 GB** `arelius/Inkling-2-Mini-Q2-3090-GGUF`.
   - Leaves **~6.7 GB free VRAM** on 16 GB Blackwell for 64K–128K KV cache — **zero CPU spill, zero WDDM pinned-RAM limits**, and easy A/B comparison against `basalt-inkling2` via `fury-llm bench`.
3. **Optimized upstream `llama.cpp` path (works on any GPU / Ubuntu version):**
   - **Zero-CPU-spill Inkling 2 Mini:** `fury-llm start inkling2-iq3` (`UD-IQ3_XXS`, ~11.7 GB) or `inkling2` (`UD-Q3_K_XL`, ~13.6 GB) fits completely inside 16 GB VRAM so 100% of prompt prefill runs on GPU!
   - **Tuned `llama.cpp` flags:** Compiled with `sm_120a` on Blackwell, `-b 4096 -ub 2048`, `--cache-reuse 256` (KV prefix reuse across OpenCode turns), automatic 1-token CUDA warmup after start, and `fury-llm tune` now sweeps `--n-cpu-moe` down to `0` optimizing directly for 1.5k-token TTFT + decode.

---

## Local Voice Dictation inside OpenCode (100% WSL2 — zero Windows `.exe` needed)

Dictate directly into OpenCode's typing bar using **pure-C Qwen3-ASR** (`antirez/qwen-asr` compiled as `libqwen_asr.so` + OpenBLAS — **~1–2s cold load via mmap** instead of 20–40s ONNX Runtime graph compilation, **0 MB VRAM**) + WSLg PulseAudio mic capture + our native **OpenCode TUI plugin** (`~/.config/opencode/plugins/fury-voice/`).

### 1. One-line setup in WSL
```bash
cd ~/fury-llm-setup && git pull && bash wsl/setup-asr.sh
```
*(Pass `--1.7b` for Qwen3-ASR 1.7B, or `--backend sherpa` if you want the smaller 700 MB INT8 `sherpa-onnx` archive instead.)*

What this does automatically:
- Installs `pulseaudio-utils` (`parec`/`pactl`) and `libopenblas-dev` (falls back to pure-C AVX2 if OpenBLAS isn't installed)
- Compiles `antirez/qwen-asr` into `~/.local/share/fury-llm/libqwen_asr.so` (~160 KB, zero Python ML dependencies!) and downloads `Qwen/Qwen3-ASR-0.6B` safetensors
- Starts the local OpenAI-compatible server on **`http://127.0.0.1:8001/v1/audio/transcriptions`** (with prompt biasing via `qwen_set_prompt`) and verifies it on real speech
- Installs the **`fury-voice` OpenCode TUI plugin** into `~/.config/opencode/plugins/fury-voice/` and writes `~/.config/opencode/fury-voice.json` pre-wired to `http://127.0.0.1:8001/v1`

### 2. Dictate live right inside OpenCode
1. Open OpenCode in any WSL project:
   ```bash
   fury-llm opencode
   ```
2. Start dictating any of 3 ways:
   - **Click `[ 🎙 Mic alt+m ]`** in OpenCode's prompt footer bar
   - Press **`Alt+M`**
   - Type **`/mic`**
3. Speak naturally — words stream **live into OpenCode's typing bar** as you talk (chunked at natural pauses via energy VAD, just like `sucklesswhispr`).
4. Click **`[ ● Rec ]`** or press **`Alt+M`** again to commit the final words, then review/edit and press **Enter** to send.

*(Verify your WSLg mic anytime with `fury-llm asr mic-test`. Customize hotkey, VAD pause threshold, URL, or model anytime in `~/.config/opencode/fury-voice.json` — reloaded automatically on each mic press.)*

*(Optional Windows-wide dictation if IT allows per-user `.exe`s: `sucklesswhispr Setup 0.1.0.exe` is also available in [GitHub Releases (`sucklesswhispr-v0.1.0`)](https://github.com/csaben/fury-64gb-i9-16gb-blackwell-rtx-4000/releases/tag/sucklesswhispr-v0.1.0) and points at the same `http://127.0.0.1:8001/v1` endpoint.)*

### Automatic OOM Safety Net
Because `llama.cpp`'s `--fit on` and explicit `--n-cpu-moe` conflict if combined, `fury-llm` defaults to `--fit off -ngl 99 --n-cpu-moe <N>`. If Windows desktop apps (browsers, Electron apps) consume extra VRAM and trigger an OOM on startup, `fury-llm start` automatically retries with `--fit on --fit-target 1024`. You can also force auto-fit anytime via `fury-llm start qwen35 --auto-fit`.

---

## Repo Layout

| Path | Purpose |
| --- | --- |
| `wsl/bootstrap.sh` | One-line WSL2 bootstrap (`curl \| bash`): installs `git` if missing, clones repo, runs `wsl/setup-wsl.sh` |
| `wsl/setup-wsl.sh` | Full WSL2 setup: configures `.wslconfig` & VS Code extensions via WSL interop, copies Roo settings to `Downloads`, installs WSL CUDA Toolkit (toolkit-only), builds `llama.cpp` with `-DCMAKE_CUDA_ARCHITECTURES=120a -DGGML_CUDA_FA_ALL_QUANTS=ON -DLLAMA_CURL=ON`, installs OpenCode + `fury-llm` |
| `wsl/setup-basalt.sh` | One-line WSL2 installer for [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (`sm_120` NVFP4/MXFP8 + DSpark drafter for Inkling 2 Mini & Qwen4-35B-A3B) |
| `wsl/setup-inkling-fused.sh` | Side-by-side build of `csaben/llama.cpp@inkling-3090` (`llama-server-inkling`) for 9.26 GB 100%-VRAM-resident `inkling2-q2` |
| `setup.cmd` / `setup.ps1` | Optional Windows entrypoints (only needed if you prefer launching from PowerShell/CMD) |
| `configs/wslconfig.template` | Raises WSL2 RAM cap to `48GB` (of 64GB), enables `localhostForwarding=true` and gradual memory reclaim |
| `configs/models.env` | Tuned Basalt (`basalt-inkling2`, `basalt-qwen4`), `llama.cpp` (`inkling2`, `inkling2-iq3`, `qwen35`, `qwen3-coder`), and pure-C Qwen3-ASR profiles |
| `configs/opencode.json` | OpenCode provider wired to `http://127.0.0.1:8080/v1` with `tool_call: true`, `output: 16384` |
| `configs/roo-code-settings.json` | Importable Roo Code profiles (`fury-local-coder` 64k / `fury-local-coder-32k`) with `maxTokens: 16384` |
| `wsl/fury-llm` | CLI manager (`start`, `stop`, `status`, `logs`, `pull`, `tune`, `verify`, `opencode`, `asr`) supporting both Basalt and `llama.cpp` |
| `wsl/setup-asr.sh` | One-line 100%-WSL2 setup for pure-C `antirez/qwen-asr` (`libqwen_asr.so`, ~1–2s load, 0 MB VRAM), WSLg mic (`parec`), and OpenCode voice plugin |
| `wsl/asr-server.py` | Minimal persistent OpenAI `/v1/audio/transcriptions` server supporting pure-C `libqwen_asr.so` (default) and `sherpa-onnx` fallback |
| `opencode-plugin/fury-voice/` | Native OpenCode v2 TUI plugin adding a clickable `[ 🎙 Mic ]` button, `Alt+M` hotkey, `/mic` command, and live streaming into the typing bar |
| `configs/fury-voice.json` | Default voice plugin settings (`baseUrl`, `model`, `hotkey`, VAD timing, WSLg PulseAudio source) |
| `wsl/verify.py` | Zero-dependency Python end-to-end verification suite (CUDA log scan, `/health`, non-truncated traceback fix, real OpenAI `tool_calls` round-trip, tok/s) |

---

## Tuning & Overrides

Edit `~/.config/fury-llm/overrides.env` (created automatically by `fury-llm tune`) to customize anything without modifying the repo:

```bash
# Example ~/.config/fury-llm/overrides.env
QWEN35_CPU_MOE=18
QWEN35_REASONING_BUDGET=3072
QWEN35_CTX=65536
# Or try the slightly smaller IQ4_XS quant to fit even more experts in 16GB VRAM:
# QWEN35_HF_REPO="unsloth/Qwen3.5-35B-A3B-GGUF:UD-IQ4_XS"
```

---

## Troubleshooting

### Existing `llama-server` squatting on port 8080 (`verify` shows wrong model alias or no CUDA in log)
If an older `llama-server` (in WSL or on Windows via `localhostForwarding`) is already listening on port `8080`, `fury-llm` will refuse to start (or `verify` will report that `local-coder` is missing from `/v1/models` and CUDA is missing from the log). Run this in WSL to stop any old server, update `fury-llm`, and start/verify the real Blackwell `sm_120` server:

```bash
# 1. Stop any old llama-server (both WSL and Windows)
fury-llm stop || true
pkill -f llama-server 2>/dev/null || true
taskkill.exe /IM llama-server.exe /F 2>/dev/null || true

# 2. Pull the latest fury-llm CLI & model URLs (switches to IPv4 curl downloads + reuses existing cache)
cd ~/fury-llm-setup && git pull && cp wsl/fury-llm configs/models.env ~/.local/share/fury-llm/

# 3. Start the real Blackwell sm_120 server and verify
#    (Tip: qwen3-coder is already cached if you ran --model both, so it starts in ~15s!)
fury-llm start qwen35
fury-llm verify
```

- **Roo Code gets a connection refused error from Windows:** Ensure `.wslconfig` has `localhostForwarding=true` (written automatically during setup) and run `fury-llm status` inside WSL to verify `llama-server` is running.
- **First start seems to take a long time:** The first run of a profile downloads ~18–22 GB from HuggingFace into `~/models/llama-cache`. Run `fury-llm logs -f` in another WSL terminal to watch download progress.
- **Low tok/s (<10 tok/s):** Run `fury-llm verify` to confirm CUDA is active with no FlashAttention KV fallback warnings, then run `fury-llm tune qwen35` while heavy browser tabs are closed.
- **Want even snappier responses for quick edits:** Switch instantly with `fury-llm start qwen35-fast` (disables `<think>` using the same GGUF) or `fury-llm start qwen3-coder`.
