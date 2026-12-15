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

## Daily Commands (inside WSL2)

All profiles expose the same OpenAI model alias (`local-coder` on `http://127.0.0.1:8080/v1`), so switching backend models works immediately in both Roo Code and OpenCode without touching UI settings:

```bash
# Switch models / modes
fury-llm start qwen35        # Qwen3.5-35B-A3B (64k ctx, thinking enabled, reasoning_budget=2048)
fury-llm start qwen35-fast   # Qwen3.5-35B-A3B (64k ctx, thinking OFF — instant replies, reuses same GGUF)
fury-llm start qwen3-coder   # Qwen3-Coder-30B-A3B (32k ctx, dedicated non-thinking coding MoE)

# Auto-tune & verify on the Fury hardware
fury-llm tune qwen35         # Benchmarks --n-cpu-moe ladder on your live VRAM and saves the fastest stable split
fury-llm tune qwen3-coder    # Same for Qwen3-Coder
fury-llm verify              # Proves CUDA active, zero FA fallback, non-truncated traceback fix, and OpenAI tool_calls

# Operations
fury-llm status              # PID, active profile, VRAM usage, /health
fury-llm logs -f             # Live llama-server logs (useful during first GGUF download)
fury-llm stop                # Stop background server
fury-llm opencode            # Start server if needed, then launch OpenCode TUI
fury-llm models              # Print profile details & overrides path

# Local Qwen3-ASR dictation server (100% CPU, 0 MB VRAM)
fury-llm asr start 0.6b      # Start Qwen3-ASR 0.6B INT8 (~1.5 GB RAM, fastest)
fury-llm asr start 1.7b      # Start Qwen3-ASR 1.7B INT8 (~3.5 GB RAM, highest accuracy)
fury-llm asr status          # Check ASR PID & health
fury-llm asr test            # Test live transcription against /v1/audio/transcriptions
fury-llm asr mic-test        # Record 3s from your WSLg mic and transcribe it via Qwen3-ASR
fury-llm asr stop            # Stop ASR server
```

---

## Local Voice Dictation inside OpenCode (100% WSL2 — zero Windows `.exe` needed)

Dictate directly into OpenCode's typing bar using **Qwen3-ASR** on CPU (**0 MB VRAM**, ~1.5–3.5 GB RAM out of your 48 GB WSL2 cap) + WSLg PulseAudio mic capture + our native **OpenCode TUI plugin** (`~/.config/opencode/plugins/fury-voice/`) — no fork to compile and no unsigned Windows apps required.

### 1. One-line setup in WSL
```bash
cd ~/fury-llm-setup && git pull && bash wsl/setup-asr.sh
```
*(Pass `--1.7b` instead of default `0.6b` for higher accuracy: `bash wsl/setup-asr.sh --1.7b`.)*

What this does automatically:
- Installs `pulseaudio-utils` (`parec`/`pactl`) for WSLg microphone passthrough (`/mnt/wslg/PulseServer`)
- Installs a tiny CPU-only `sherpa-onnx` venv (~25 MB, no PyTorch/CUDA) and downloads Qwen3-ASR INT8
- Starts the local OpenAI-compatible server on **`http://127.0.0.1:8001/v1/audio/transcriptions`** and verifies it on real speech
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
| `wsl/setup-wsl.sh` | Full WSL2 setup: configures `.wslconfig` & VS Code extensions via WSL interop, copies Roo settings to `Downloads`, installs WSL CUDA Toolkit (toolkit-only), builds `llama.cpp` with `-DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_CUDA_FA_ALL_QUANTS=ON -DLLAMA_CURL=ON`, installs OpenCode + `fury-llm` |
| `setup.cmd` / `setup.ps1` | Optional Windows entrypoints (only needed if you prefer launching from PowerShell/CMD) |
| `configs/wslconfig.template` | Raises WSL2 RAM cap to `48GB` (of 64GB), enables `localhostForwarding=true` and gradual memory reclaim |
| `configs/models.env` | Tuned `Qwen3.5-35B-A3B` and `Qwen3-Coder-30B-A3B` Unsloth `UD-Q4_K_XL` profiles + sampling parameters |
| `configs/opencode.json` | OpenCode provider wired to `http://127.0.0.1:8080/v1` with `tool_call: true`, `output: 16384` |
| `configs/roo-code-settings.json` | Importable Roo Code profiles (`fury-local-coder` 64k / `fury-local-coder-32k`) with `maxTokens: 16384` |
| `wsl/fury-llm` | CLI manager (`start`, `stop`, `status`, `logs`, `pull`, `tune`, `verify`, `opencode`, `asr`) |
| `wsl/setup-asr.sh` | One-line 100%-WSL2 setup for local CPU Qwen3-ASR (`sherpa-onnx`, 0 MB VRAM), WSLg mic (`parec`), and OpenCode voice plugin |
| `wsl/asr-server.py` | Minimal persistent OpenAI `/v1/audio/transcriptions` server for Qwen3-ASR on CPU |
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
