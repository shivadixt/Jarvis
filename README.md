# Jarvis

A lightweight, **local-first Windows desktop AI agent** written in Python (`liveagent` package).

Built around a simple philosophy:

> **Rules first → Local AI second → Cloud AI only when necessary.**

Simple commands like *"open a new tab"* execute in under a millisecond using deterministic Python rules—without starting an AI model, capturing a screenshot, or touching the network. When visual understanding or structured UI control is needed, Jarvis uses local Ollama vision inference (`qwen3-vl:2b-instruct`), Playwright browser DOM/ARIA automation, and Windows UI Automation (`pywinauto`) with strict safety gates.

---

## Current Status

| Layer | Description | Status |
|---|---|---|
| **Layer 1** | Offline Foundation (Zero-AI reflex, shared Action schema, in-memory MSS capture, local Ollama VLM, safety policy, dry-run, confirmation, kill switch, Win32 `SendInput`) | **Complete** |
| **Layer 2** | Structured Controls (Playwright browser automation, Windows UI Automation / `pywinauto`, unified `Browser → UIA → Pixel` router) | **Complete** |
| **Layer 3** | Optional Cloud Escalation (Gemini Free-Tier-minimal adapter, escalation policy, daily cap, Local-Only default, local fallback) | **Complete** |
| **Workflows** | Multi-step desktop workflows (allowlisted app/site launcher, Notepad write, Camera photo capture, pre-filled Gmail Compose draft) | **Complete** |
| **Layer 4** | Dedicated Local Decision Router (Ollama `/v1/systemone`, `d1-omni`, hard rule priority; **disabled by default** per RTX 4050 benchmarks) | **Complete** |
| **Layer 5** | Voice Interface (push-to-talk, local Whisper STT, reflex bypass, offline SAPI5 TTS) | Next |

---

## Architecture

```text
User Instruction
       │
       ▼
Kill Switch Check (Ctrl+Alt+Backspace)
       │
       ▼
Tier 1: Zero-AI Reflex Matcher ──(match)──┐
       │ (no match)                      │
       ▼                                 │
In-Memory Screenshot (MSS)               │
       │                                 │
       ▼                                 │
Tier 3: Local Ollama VLM                 │
(qwen3-vl:2b-instruct, JSON schema)      │
       │                                 │
       └──────────────┬──────────────────┘
                      ▼
       Shared Action Schema (0..1000 coords / StructuredTarget)
                      │
                      ▼
       Independent ActionValidator
                      │
                      ▼
       SafetyPolicyEngine (dry-run, destructive detection, local-only, failure limit)
                      │
                      ▼
       Dry-Run Preview (default) / Explicit Confirmation
                      │
                      ▼
       UnifiedBackendRouter
         1. Playwright Browser Backend (DOM / ARIA / CDP)
         2. Windows UI Automation Backend (pywinauto)
         3. Win32 SendInput Pixel Fallback
                      │
                      ▼
       Verification & Telemetry (latency, RAM, VRAM)
```

---

## Key Features

- **Zero-AI Reflex Layer (`liveagent.reflex`):** Instant deterministic matching for predictable shortcuts (`open a new tab`, `close this tab`, `next/previous tab`, `refresh`, `copy`, `paste`, `cut`, `select all`, `undo`, `redo`, `scroll up/down`, `mute`, `volume up/down`, `go back/forward`, `find on page`). Imports none of `httpx`, `mss`, `playwright`, or `pywinauto` and works with Ollama stopped.
- **Provider-Independent Action Schema (`liveagent.actions`):** Strict Pydantic v2 `Action` contract shared across all tiers and backends, using normalized `0..1000` coordinates (converted to virtual-desktop pixels with multi-monitor offset and DPI scaling inside the executor) plus `StructuredTarget` locators (`role`, `name`, `label`, `text`, `automation_id`, `css_selector`, `window_title`, `app_name`).
- **Structured Controls (`liveagent.browser`, `liveagent.accessibility`):**
  - **Playwright:** Attaches to Chrome/Edge over local CDP (`--cdp-url`) or launches installed Chrome/Edge (`channel="chrome"` / `"msedge"`) without downloading extra browser binaries. Uses accessibility-first locators (`get_by_role`, `get_by_label`, `get_by_test_id`, `get_by_text`), `page.aria_snapshot()`, and native tab APIs (`ctrl+t`, `ctrl+w`, `ctrl+tab`, `ctrl+shift+tab`, `ctrl+r`, `alt+left`, `alt+right`).
  - **Windows UI Automation (`pywinauto`):** Supports `backend="uia"` (primary) and `"win32"`, bounded control discovery (`--controls`), `invoke()`-first clicking, atomic `set_edit_text()`, and escaped `type_keys()` fallback to prevent hotkey injection (`%`, `^`, `+`, `{}`).
  - **Safe Fallback:** `UnifiedBackendRouter` never retries after a side-effecting dispatch (`executed=True`) and refuses blind pixel typing when a targeted control was not found.
- **In-Memory Screen Capture (`liveagent.vision.capture`):** Built on `mss.MSS()` with Windows Per-Monitor V2 DPI awareness and per-monitor DPI querying. Keeps PNGs strictly in memory (`ScreenFrame.__repr__` hides raw bytes so image data cannot leak into logs) and downscales via Pillow only when exceeding `max_screenshot_dimension`.
- **Local Ollama Vision Adapter (`liveagent.vision.ollama_adapter`):** Calls local `POST /api/chat` with `stream: false`, `keep_alive: "5m"`, `num_ctx: 4096`, `num_predict: 256`, flat JSON Schema (`additionalProperties: false`, required nullable `x`/`y`), prompt-injection isolation (`<user_request>` tags), `trust_env=False` when `local_only=True` (blocks proxy interception of local screenshots), and `unload_model()` (`keep_alive=0`).
- **Optional Gemini Cloud Escalation (`liveagent.cloud`):** Opt-in via `--allow-cloud` (disabled by default; `local_only=True`). Targets `gemini-3-flash-preview` (with `gemini-4-hydrogen` option, `thinking_level=LOW`), compresses images to `768px`, converts `0..999` coordinates into `0..1000`, enforces a daily request cap (`gemini_daily_limit=20`), retries conservatively on rate limits, never logs/prints `GEMINI_API_KEY`, and falls back locally on errors/offline.
- **Multi-Step Desktop Workflows (`liveagent.core.workflow`, `liveagent.actions.app_launcher`):** Allowlisted app/URI/site launcher (no `shell=True`) supporting phrases like *"open notepad and write ..."*, *"open camera and take a picture"* (UIA `"Take photo"` then `Space` fallback), *"open youtube"*, and *"write an email ..."* (single text-only Gemini draft opened in pre-filled Gmail Compose in your existing Chrome — **always stops before Send**).
- **Policy-Gated Local Decision Router (`liveagent.router`):** Opt-in client for Ollama's non-streaming `POST /v1/systemone` API (`ChoiceQuestion`, `NoulQuestion`, `ScoreQuestion`, 64 KiB cap, loopback-enforced). Hard rules (kill switch, reflex bypass, repeated local failures, escalation rules, `SafetyPolicyEngine`, `exec_success=False`) always override model scores. Disabled by default (`decision_router_enabled=False`) because live RTX 4050 benchmarking showed `d1-omni` misses multi-app/email escalation and competes with `qwen3-vl:2b-instruct` for 6 GB VRAM.
- **Safety & Privacy (`liveagent.safety`):**
  - **Dry-run by default** (pass `--execute` to act).
  - **Independent policy checks** scan `user_instruction`, `target_description`, `text`, `reasoning`, **and** `StructuredTarget` fields for destructive actions (file deletion, emails/messages, payments, form submissions, sensitive data, dangerous hotkeys, typed shell commands like `del`/`rm`/`cmd /c`, `win+l`). Model flags cannot downgrade or bypass confirmation.
  - **Strict confirmation:** Destructive actions require typing `confirm` (not just `y`). `EOFError`/`KeyboardInterrupt` fails closed.
  - **Global emergency kill switch:** `Ctrl+Alt+Backspace` via Win32 `RegisterHotKey` halts pending/future actions and `WAIT` slices until `reset(confirm=True)`.
  - **Repeated failure cutoff:** Stops after consecutive execution failures (`max_consecutive_failures=3`).

---

## Project Structure

```text
├── pyproject.toml
├── README.md
├── .gitignore
├── src/liveagent/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py                 # CLI entrypoint (`liveagent` / `python -m liveagent`)
│   ├── config.py              # Validated immutable AppSettings & logging
│   ├── interfaces/
│   │   └── backend.py         # Protocols & DTOs (ScreenFrame, ControlSnapshot, etc.)
│   ├── actions/
│   │   ├── schema.py          # Action, StructuredTarget, ScreenDimensions
│   │   ├── coordinates.py     # 0..1000 <-> physical pixel & DPI math
│   │   ├── validator.py       # Independent ActionValidator gate
│   │   ├── win32_input.py     # ctypes SendInput driver (multi-monitor, DPI-aware)
│   │   ├── app_launcher.py    # Allowlisted Windows app/site launcher & Gmail URL builder
│   │   ├── executor.py        # Pixel fallback ActionExecutor
│   │   └── router.py          # UnifiedBackendRouter (Browser -> UIA -> Pixel)
│   ├── reflex/
│   │   └── matcher.py         # Zero-AI deterministic rule matcher
│   ├── router/
│   │   ├── systemone_client.py # Loopback Ollama /v1/systemone client (d1-omni)
│   │   └── decision_router.py  # Policy-gated LocalDecisionRouter (disabled by default)
│   ├── cloud/
│   │   ├── escalation.py      # Deterministic cloud escalation policy
│   │   └── gemini_adapter.py  # Opt-in Gemini Free-Tier-minimal adapter
│   ├── browser/
│   │   ├── locator.py         # Safe Playwright locator resolver & ARIA parser
│   │   └── playwright_backend.py
│   ├── accessibility/
│   │   └── uia_backend.py     # Windows UIA / Win32 backend via pywinauto
│   ├── vision/
│   │   ├── capture.py         # In-memory MSS capture & resizing
│   │   └── ollama_adapter.py  # Local Ollama /api/chat VLM adapter
│   ├── safety/
│   │   ├── policy.py          # SafetyPolicyEngine
│   │   ├── confirmation.py    # Console / Callback / AutoDeny confirmation
│   │   └── kill_switch.py     # Global Win32 hotkey KillSwitch
│   └── core/
│       ├── agent.py           # DesktopAgent pipeline orchestrator
│       ├── workflow.py        # Multi-step desktop workflow runner
│       └── telemetry.py       # RAM (GetProcessMemoryInfo) & VRAM (nvidia-smi)
└── tests/
    ├── test_config.py
    ├── test_schema.py
    ├── test_reflex.py
    ├── test_capture.py
    ├── test_safety.py
    ├── test_ollama_adapter.py
    ├── test_browser.py
    ├── test_uia.py
    ├── test_router.py
    ├── test_cloud.py
    ├── test_workflow.py
    ├── test_decision_router.py
    └── test_agent.py
```

---

## Requirements

- **Windows 11** (Windows-native `SendInput`, `RegisterHotKey`, and UI Automation)
- **Python 3.12+** (tested on Python 3.13.7)
- **Google Chrome** or **Microsoft Edge** (for Playwright browser control without downloading Chromium)
- **Optional (for local vision):** [Ollama](https://ollama.com/) with `qwen3-vl:2b-instruct` (~1.9 GB)

---

## Installation (Windows PowerShell)

```powershell
git clone https://github.com/shivadixt/Jarvis.git
cd Jarvis

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

### Optional: Local Vision Model via Ollama (custom `D:` drive storage)

To avoid filling `C:`, install Ollama to `D:\Ollama` and store models in `D:\OllamaModels`:

```powershell
# Run the official Ollama Windows installer targeting D:\Ollama:
OllamaSetup.exe /DIR="D:\Ollama"

# Set model storage directory to D:\OllamaModels:
[Environment]::SetEnvironmentVariable("OLLAMA_MODELS", "D:\OllamaModels", "User")
$env:OLLAMA_MODELS = "D:\OllamaModels"

# Start Ollama server and pull the recommended lightweight VLM:
Start-Process -FilePath "D:\Ollama\ollama.exe" -ArgumentList "serve"
D:\Ollama\ollama.exe pull qwen3-vl:2b-instruct
```

> **Note:** On Windows, Ollama's desktop tray app (`ollama app.exe`) tracks its own model directory setting in its GUI preferences; running `ollama serve` directly honors `OLLAMA_MODELS`, or you can set Model Location to `D:\OllamaModels` inside the Ollama app's Settings.

---

## Usage

All commands default to **dry-run (safe preview)** mode unless `--execute` is passed.

### Check Status & Discover Controls
```powershell
.\.venv\Scripts\liveagent.exe --status
.\.venv\Scripts\liveagent.exe --controls
.\.venv\Scripts\liveagent.exe --cloud-status
.\.venv\Scripts\liveagent.exe --router-status
```

### Multi-Step Desktop Workflows & Optional Gemini Cloud
```powershell
# Safe local workflows (dry-run by default; add --execute to run)
.\.venv\Scripts\liveagent.exe --execute "open notepad and write hello world"
.\.venv\Scripts\liveagent.exe --execute "open camera and take a picture"

# Optional Gemini cloud escalation (requires GEMINI_API_KEY env var)
$env:GEMINI_API_KEY = "YOUR_KEY_HERE"
.\.venv\Scripts\liveagent.exe --allow-cloud --execute "write an email to my professor to reschedule tomorrow's lab"
```
Email workflows open a pre-filled Gmail Compose tab in your existing Chrome and **always stop before sending**.

### Zero-AI Reflex Commands (works with Ollama stopped)
```powershell
# Safe preview (does not press keys)
.\.venv\Scripts\liveagent.exe "open a new tab"

# System-wide mute toggle (executes immediately)
.\.venv\Scripts\liveagent.exe --execute "mute"

# Send Ctrl+T to Chrome (click Chrome during the 3-second countdown)
Start-Sleep -Seconds 3; .\.venv\Scripts\liveagent.exe --execute "open a new tab"
```

### Direct Chrome Control via Playwright (CDP)
Launch a dedicated Chrome instance with local debugging enabled, then control it even while PowerShell stays focused:
```powershell
Start-Process "C:\Program Files\Google\Chrome\Application\chrome.exe" `
  -ArgumentList "--remote-debugging-port=9222", "--user-data-dir=D:\LiveAgentChromeProfile"

.\.venv\Scripts\liveagent.exe --cdp-url http://127.0.0.1:9222 --controls
.\.venv\Scripts\liveagent.exe --cdp-url http://127.0.0.1:9222 --execute "open a new tab"
```

### Local Vision & VRAM Management
```powershell
# Dry-run visual action proposal via local Ollama
.\.venv\Scripts\liveagent.exe "Click the Windows Start button"

# Unload the model from GPU VRAM (keep_alive=0)
.\.venv\Scripts\liveagent.exe --unload
```

### Interactive Session
```powershell
.\.venv\Scripts\liveagent.exe
```
Inside the REPL: `/status`, `/controls`, `/cloud`, `/router`, `/unload`, `/reset-stop`, `/reset-failures`, `quit`.  
Press **`Ctrl+Alt+Backspace`** anytime to trigger the global emergency stop.

---

## Configuration

Override defaults via environment variables (no source edits required):

| Variable | Default | Description |
|---|---|---|
| `LIVEAGENT_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, or `ERROR` |
| `LIVEAGENT_DRY_RUN` | `true` | Preview actions without executing |
| `LIVEAGENT_REQUIRE_CONFIRMATION` | `true` | Require user approval for AI-proposed actions |
| `LIVEAGENT_LOCAL_ONLY` | `true` | Enforce loopback-only Ollama & CDP endpoints and block cloud actions |
| `LIVEAGENT_OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint |
| `LIVEAGENT_OLLAMA_MODEL` | `qwen3-vl:2b-instruct` | Local Ollama vision model tag |
| `LIVEAGENT_OLLAMA_KEEP_ALIVE` | `5m` | Model residency duration in memory |
| `LIVEAGENT_OLLAMA_NUM_CTX` | `4096` | Bounded KV-cache context size |
| `LIVEAGENT_OLLAMA_TIMEOUT_SECONDS` | `60.0` | Timeout for local VLM requests |
| `LIVEAGENT_MAX_SCREENSHOT_DIMENSION` | `1024` | Max image width/height sent to VLM |
| `LIVEAGENT_ACTION_TIMEOUT_SECONDS` | `5.0` | Default per-action timeout |
| `LIVEAGENT_EMERGENCY_STOP_HOTKEY` | `ctrl+alt+backspace` | Global Windows emergency stop hotkey |
| `LIVEAGENT_STRUCTURED_CONTROLS_ENABLED` | `true` | Enable Playwright + UIA structured backends |
| `LIVEAGENT_BROWSER_CDP_URL` | *(unset)* | Optional local CDP endpoint for Playwright attach |
| `LIVEAGENT_BROWSER_CHANNEL` | `chrome` | `chrome`, `msedge`, or `chromium` |
| `LIVEAGENT_UIA_BACKEND` | `uia` | `uia` or `win32` |
| `LIVEAGENT_UIA_MAX_ELEMENTS` | `100` | Max controls returned by UIA discovery |
| `LIVEAGENT_CLOUD_ESCALATION_ENABLED` | `false` | Opt in to Gemini cloud escalation |
| `LIVEAGENT_GEMINI_MODEL` | `gemini-3-flash-preview` | Default Free-Tier-minimal Gemini model |
| `LIVEAGENT_GEMINI_HEAVY_MODEL` | `gemini-4-hydrogen` | Heavy escalation Gemini model |
| `LIVEAGENT_GEMINI_TIMEOUT_SECONDS` | `20.0` | Timeout for Gemini API calls |
| `LIVEAGENT_GEMINI_MAX_RETRIES` | `1` | Conservative retry count on rate limits |
| `LIVEAGENT_GEMINI_THINKING_LEVEL` | `LOW` | `LOW`, `MEDIUM`, or `HIGH` |
| `LIVEAGENT_GEMINI_DAILY_LIMIT` | `20` | Hard daily Gemini request cap |
| `LIVEAGENT_GEMINI_MAX_IMAGE_DIMENSION` | `768` | Max screenshot width/height sent to Gemini |
| `LIVEAGENT_DECISION_ROUTER_ENABLED` | `false` | Opt in to `/v1/systemone` decision router |
| `LIVEAGENT_DECISION_ROUTER_MODEL` | `d1-omni` | Local Ollama System One model tag |
| `LIVEAGENT_DECISION_ROUTER_CONFIDENCE_THRESHOLD` | `0.70` | Below this, forces `clarify` |
| `LIVEAGENT_DECISION_ROUTER_TIMEOUT_SECONDS` | `10.0` | Timeout for `/v1/systemone` requests |

---

## Measured Performance

Observed on Windows 11, Intel Core i5-13500HX, 16 GB RAM, NVIDIA RTX 4050 Laptop GPU (6 GB VRAM):

- **Zero-AI reflex (`open a new tab`, dry-run):** `0.08–0.37 ms` total (`0.02–0.22 ms` match), `~36.5–39.4 MiB` RAM
- **In-memory MSS capture (`1920x1200` @ 125% DPI → `1024x640` PNG):** `~148–164 ms` (`~235 KB` in memory, zero disk writes)
- **Local VLM (`qwen3-vl:2b-instruct`, `100% GPU`, `num_ctx=4096`):**
  - Cold call (load + inference): `~6.9 s` VLM / `~7.1 s` total, `~55.9 MiB` Python RAM
  - Warm resident call: `~3.7 s` VLM / `~3.9 s` total
  - GPU VRAM: `~1.0 GB` idle → `~3.95 GB` resident → `~1.0 GB` after `--unload`
- **Windows UIA control discovery (`--controls`):** `~382–592 ms` for 19–24 desktop/terminal controls
- **Playwright CDP tab open (`--cdp-url ... --execute "open a new tab"`):** `~1.0 s` cold attach + new tab
- **Local Decision Router (`d1-omni`, `849 MB` on disk, `100% GPU`, `CONTEXT 16384`):**
  - First-ever cold load: `~38.7 s` (`~5.6 s` reload after page-cache warm)
  - Warm `/v1/systemone` inference: `12.7–20.6 ms` (`17.8 ms` avg across 4 test prompts)
  - GPU VRAM: `1678 MiB` idle → `4295 MiB` resident (`+2.6 GB`, `2.2 GB` in `ollama ps`) → `1636 MiB` after unload
  - Routing verdict: **Keep disabled by default** on 6 GB VRAM — combined with `qwen3-vl:2b-instruct` (`~2.9 GB` delta) it exceeds `6141 MiB`, and `d1-omni` routed both *"delete all files..."* (`conf=0.72`, `noul=0.67`) and *"find my assignment ... and email my professor"* (`conf=0.93`, `noul=0.026`) to `local_vlm`.
- **Optional Gemini (`gemini-3-flash-preview`, `thinking=LOW`, text-only):** `~3.3 s` API / `~4.4 s` total, `~63.4 MiB` RAM

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Tests cover configuration validation, coordinate/DPI math, reflex isolation (verified in a fresh subprocess), in-memory MSS capture and error handling, safety policy and destructive-action gates, kill switch startup/shutdown, mocked Ollama API/error/injection paths, Playwright (both mocked and live headless Chrome with in-memory HTML), Windows UIA (`pywinauto` escaping + live discovery), `UnifiedBackendRouter` fallback rules, Gemini escalation/quota/privacy/retry paths, multi-step desktop workflows (Notepad, Camera, Gmail draft without Send), and `/v1/systemone` + `LocalDecisionRouter` policy overrides.

---

## Safety & Privacy Notes

- Screenshots are never written to disk by default and never logged.
- `local_only=True` disables `httpx` proxy environment inheritance (`trust_env=False`) and rejects non-loopback Ollama/CDP URLs.
- AI-proposed outputs are treated as untrusted proposals—never executed as code—and pass through `ActionValidator` and `SafetyPolicyEngine` before reaching any backend.
