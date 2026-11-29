# 🚁 Drone Security Analyst Agent

An autonomous, offline-first **Drone Security Analyst Agent** prototype for a docked property-monitoring drone. It ingests simulated drone telemetry and frame descriptions, extracts structured objects/activities, tracks entity identities across the day, triggers stateful security and drone-safety alerts, indexes every frame in a 3-layer hybrid retrieval engine (SQLite + Semantic + Hybrid), maintains hierarchical context summaries for long-duration monitoring, and exposes a tool-calling conversational agent for follow-up Q&A and action recommendations.

> **Runs 100% offline with zero API keys required** — and automatically upgrades to OpenAI / Anthropic / Gemini, LangChain tool-calling, and BLIP VLM captioning when configured.

---

## Key Features

- **Resilient Telemetry & Frame Ingestion** (`src/drone_agent/ingestion.py`): Normalizes timestamps (`HH:MM` / ISO), handles missing zones, deduplicates `frame_id`s, flags out-of-order frames, and never crashes on malformed input.
- **Pluggable Frame Analysis** (`src/drone_agent/analyzer/`):
  - `RuleBasedAnalyzer` (default, offline): Deterministic regex/keyword extraction of object type, color, make/model (e.g., `Ford F150`, `Toyota Camry`, `UPS Delivery Truck`), activity, and attributes.
  - `LLMAnalyzer` (optional): Strict JSON extraction via OpenAI, Anthropic, or Gemini with Pydantic validation and automatic fallback.
  - `VLMAnalyzer` (optional): BLIP image captioning (`Salesforce/blip-image-captioning-base`) for real video frames.
- **Cross-Frame Identity Tracking** (`src/drone_agent/tracker.py`): Re-identifies vehicles across the entire day (e.g., `Blue Ford F150` at `12:00` and `15:00` → `visit_count = 2`) and tracks consecutive frames per zone for loitering detection.
- **Stateful YAML-Configured Alert Engine** (`src/drone_agent/alerts.py`, `config/rules.yaml`, `config/zones.yaml`):
  - `NIGHT_PERSON`, `LOITERING` (consecutive frames + no spam), `RESTRICTED_ZONE`, `UNKNOWN_VEHICLE_NIGHT`, `REPEAT_VISITOR`, plus drone safety alerts (`DRONE_LOW_ALTITUDE`, `LOW_BATTERY`, `GPS_JUMP`).
  - Per-rule cooldown/deduplication and actionable security recommendations.
- **3-Layer Frame-by-Frame Indexing & Search** (`src/drone_agent/storage.py`, `indexer.py`, `search.py`):
  1. **Structured Index (SQLite WAL)**: Indexed tables (`frames`, `objects`, `events`, `alerts`, `tracks`) for exact time-range, object, color, make/model, and zone queries.
  2. **Semantic Index**: `sentence-transformers` (`all-MiniLM-L6-v2`) dense embeddings with automatic `TF-IDF` (`scikit-learn`) offline fallback.
  3. **Hybrid Retrieval**: Structured SQL/metadata filtering combined with semantic re-ranking.
- **Hierarchical Context & Summarization** (`src/drone_agent/context.py`, `summarizer.py`): Summarizes frames in 50-frame chunks into a session-level summary-of-summaries so the agent never overflows its context window.
- **Tool-Calling Agent** (`src/drone_agent/agent/`): Offline `RouterAgent` and optional LangChain `LLMAgent` sharing 7 tools (`query_by_time`, `query_by_object`, `semantic_search`, `get_alerts`, `get_object_history`, `summarize_video`, `recommend_actions`) with conversation memory.
- **Interactive Web Dashboard & CLI**: Streamlit web app (`app.py`) + Typer/Rich CLI (`src/drone_agent/cli.py`).

---

## System Architecture

```mermaid
flowchart LR
    A[Telemetry + Frame Feed] --> B[Ingestion & Validation]
    B --> C[Frame Analyzer\nRule-Based / LLM / VLM]
    C --> D[Identity Tracker]
    D --> E[Event Logger\nConsole + events.log]
    D --> F[Stateful Alert Engine\nrules.yaml + zones.yaml]
    E --> G[(SQLite Index\nframes/objects/events/alerts/tracks)]
    C --> H[Semantic Index\nSBERT / TF-IDF]
    D --> I[Context Manager\n50-frame Chunk Summaries]
    G --> J[Unified Searcher\nStructured + Semantic + Hybrid]
    H --> J
    I --> K[Summarizer]
    J --> L[Security Analyst Agent\nRouterAgent / LangChain LLMAgent]
    K --> L
    L --> M[CLI / Streamlit Web UI]
```

---

## Repository Structure

```
drone-security-agent/
├── app.py                        # Streamlit web UI (for live deployment)
├── README.md
├── SUBMISSION_CHECKLIST.md       # Step-by-step checklist for final submission
├── requirements.txt
├── pyproject.toml
├── .env.example
├── config/
│   ├── rules.yaml                # Alert thresholds, night hours, loitering N, safety limits
│   └── zones.yaml                # Zone definitions & restricted flags
├── data/scenarios/
│   ├── day_scenario.json         # 48-frame full-day scenario
│   ├── night_intrusion.json      # 25-frame night intrusion scenario
│   └── edge_cases.json           # 15-frame malformed/edge-case scenario
├── src/drone_agent/
│   ├── models.py                 # Pydantic schemas
│   ├── config.py                 # YAML + env configuration loader
│   ├── simulator.py              # Scenario loader + seedable synthetic generator
│   ├── ingestion.py              # Validation, deduplication, out-of-order handling
│   ├── analyzer/                 # base.py, rule_based.py, llm_analyzer.py, vlm_analyzer.py
│   ├── tracker.py                # Cross-frame identity & visit tracking
│   ├── event_logger.py           # Human-readable event formatting & logging
│   ├── alerts.py                 # Stateful rule engine with cooldowns
│   ├── storage.py                # SQLite repository (WAL mode)
│   ├── indexer.py                # SBERT / TF-IDF semantic + hybrid indexer
│   ├── search.py                 # Unified structured/semantic/hybrid search API
│   ├── context.py                # Rolling state + hierarchical chunk summaries
│   ├── summarizer.py             # 1-sentence summary + timeline
│   ├── agent/                    # tools.py, router_agent.py, llm_agent.py, recommendations.py
│   ├── pipeline.py               # End-to-end orchestrator
│   └── cli.py                    # Typer + Rich CLI
├── scripts/
│   ├── run_demo.py               # End-to-end console demo
│   ├── benchmark_scale.py        # 1k / 5k / 10k frame throughput & latency benchmark
│   └── compare_experiments.py    # Extraction, search P@5, dedup, throughput experiments
├── tests/                        # 85 pytest tests (83 unit/integration + 2 slow scale tests)
└── docs/
    ├── 01_feature_spec.md
    ├── 02_architecture.md
    ├── 03_testing.md
    ├── 04_ai_usage_log.md
    ├── 05_video_recording_guide.md
    ├── 06_report.md
    └── results/                  # Real benchmark.md and experiments.md outputs
```

---

## Setup & Installation

### Prerequisites
- Python 3.10+ (tested on Python 3.12)

### 1. Create Virtual Environment & Install
```powershell
git clone <your-repo-url>
cd drone-security-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # On macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Optional Enhancements (No API Keys Needed by Default)
- **LLM Mode (OpenAI / Anthropic / Gemini)**: Copy `.env.example` to `.env`, set `LLM_PROVIDER`, `LLM_API_KEY`, and `LLM_MODEL`, and install `langchain` + provider SDK.
- **Dense Embeddings**: `pip install sentence-transformers faiss-cpu` (otherwise `TF-IDF` is used automatically).
- **Real Video Frames (BLIP VLM)**: `pip install opencv-python transformers torch Pillow`.

---

## How to Run

### 1. Interactive Web Dashboard (Streamlit)
```powershell
streamlit run app.py
```
> **Deploying to Streamlit Community Cloud:** Push this repo to GitHub, go to [share.streamlit.io](https://share.streamlit.io), select the repo, set main file path to `app.py`, and deploy. That gives you a public URL for the **Deployed Assignment Link**.

### 2. Vercel Dashboard
For Vercel, import the `drone-security-agent` repository (or set its project root to this directory) and deploy with the included `vercel.json`. The API uses the lightweight TF-IDF index rather than downloading a sentence-transformer model, keeping requests within serverless limits. After deployment, check `/api/health`; the dashboard reports API errors in-page if a request fails.

### 3. End-to-End Console Demo
```powershell
python scripts/run_demo.py
```

### 4. CLI Commands
Set `PYTHONPATH=src` in your terminal session:
```powershell
$env:PYTHONPATH = "src"   # macOS/Linux: export PYTHONPATH=src
```
Then run:
```powershell
# Run full pipeline on a scenario
python -m drone_agent.cli run --scenario data/scenarios/day_scenario.json

# Structured queries
python -m drone_agent.cli query --object truck
python -m drone_agent.cli query --from 00:00 --to 01:00

# Semantic / Hybrid search
python -m drone_agent.cli search "suspicious activity near entrance"
python -m drone_agent.cli search "truck near garage" --hybrid

# View alerts
python -m drone_agent.cli alerts --severity HIGH

# Video summary & timeline
python -m drone_agent.cli summarize

# Interactive Q&A chat
python -m drone_agent.cli chat

# Generate large synthetic dataset
python -m drone_agent.cli generate --frames 10000 --seed 42

# Run benchmark
python -m drone_agent.cli benchmark
```

---

## Running Tests & Benchmarks

```powershell
# Run unit & integration tests (81 tests)
python -m pytest

# Include 10k-frame scale tests
python -m pytest --run-slow

# Run scalability benchmark (writes docs/results/benchmark.md)
python scripts/benchmark_scale.py

# Run comparison experiments (writes docs/results/experiments.md)
python scripts/compare_experiments.py
```

---

## Configuration Guide

- [config/rules.yaml](file:///c:/flytebase/drone-security-agent/config/rules.yaml): Controls `night_hours` (`22`–`06`), `loitering.consecutive_frames` (`5`), `repeat_visitor.min_visits` (`2`), `restricted_zone_severity` (`HIGH`), `drone_safety` (`low_altitude_m: 5`, `low_battery_pct: 15`, `gps_jump_meters: 500`), and `alert_cooldown_seconds` (`60`).
- [config/zones.yaml](file:///c:/flytebase/drone-security-agent/config/zones.yaml): Defines property zones (`main_gate`, `garage`, `perimeter`, `backyard`, `restricted_area`, `rooftop`, `unknown`) and `restricted` flags.

---

## Design Decisions & Assumptions

1. **Offline-First Guarantee**: Property security systems must not fail if an external API is unreachable. Therefore, deterministic rule-based parsing, SQLite WAL storage, TF-IDF indexing, and intent-routing are the guaranteed baseline, while LLMs/VLMs/SBERT are drop-in upgrades.
2. **Simulated Text Frames as Baseline**: Simulated frame descriptions allow deterministic testing of multi-hour scenarios (e.g., 10,000 frames in ~14 seconds) without GPU bottlenecks, while `VLMAnalyzer` supports real images via BLIP.
3. **Hierarchical Context Management**: Instead of stuffing thousands of frame logs into an LLM prompt, `ContextManager` rolls frames into 50-frame chunk summaries and the agent retrieves exact frames via tool calls.
4. **SQLite + Vector Hybrid**: SQLite handles exact structured filters (`timestamp`, `zone`, `type`, `make_model`) in `~0.3–1.8 ms` p50 latency, while SBERT/TF-IDF handles fuzzy natural-language queries.

---

## AI Tools Used

- **AI Coding Assistant (Antigravity / Claude & Gemini models)**: Used to scaffold the modular architecture, generate the Pydantic models, rule-based parser, stateful alert engine, SQLite/SBERT indexer, Streamlit UI, pytest suite, and documentation drafts. All generated code was verified via `pytest`, `run_demo.py`, `benchmark_scale.py`, and `compare_experiments.py`. See [docs/04_ai_usage_log.md](file:///c:/flytebase/drone-security-agent/docs/04_ai_usage_log.md) for the full breakdown.

---

## Known Limitations & Future Work

- **Limitations**: Rule-based extraction relies on known vehicle/activity vocabulary; `RouterAgent` uses regex intent patterns when no LLM key is provided; `day_scenario.json` simulates text descriptions rather than live RTSP video.
- **Future Work**: Real-time RTSP/WebRTC ingestion with YOLOv8 + ByteTrack/DeepSORT, stronger multimodal VLMs (Qwen2-VL / GPT-4o / Gemini Flash), multi-drone fleet coordination, and webhook/SMS push notifications.
