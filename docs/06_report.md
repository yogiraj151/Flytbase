# Drone Security Analyst Agent — Technical Report

**Candidate Submission — FlytBase AI Engineer Assignment**

---

## 1. Executive Summary & Problem Approach

Property owners using autonomous docked drones face an information overload problem: continuous video feeds and flight telemetry produce thousands of frames per day, making manual monitoring impractical. The **Drone Security Analyst Agent** solves this by transforming raw frame observations and telemetry into:

1. **Structured Event Logs** with cross-frame object identity tracking (e.g., `Blue Ford F150 spotted at Garage, 12:00` and `visit #2` at `15:00`).
2. **Stateful Real-Time Alerts** with cooldown deduplication and actionable security/safety recommendations.
3. **A 3-Layer Frame-by-Frame Index** (SQLite + Semantic Embeddings/TF-IDF + Hybrid Retrieval) for instant historical lookup.
4. **A Tool-Calling Conversational Agent** that summarizes the session, maintains conversation memory, and answers follow-up questions.

Our guiding engineering principle was **offline-first reliability**: the complete system runs end-to-end with `pip install -r requirements.txt` and **zero external API keys**, while seamlessly upgrading to LLMs (OpenAI/Anthropic/Gemini + LangChain), dense embeddings (`sentence-transformers`), and real-image captioning (BLIP) when configured.

---

## 2. Assumptions

- **Simulated Text Frames as Guaranteed Baseline**: Real-time RTSP video + GPU inference is optional (`VLMAnalyzer` with BLIP). Using structured JSON scenarios (`day_scenario.json`, `night_intrusion.json`, `edge_cases.json`) and a seedable synthetic generator (`simulator.py`) enables deterministic testing up to 10,000+ frames on CPU.
- **Same-Day Time Horizon**: Timestamps are normalized to `HH:MM` within a monitoring cycle, with midnight wrap-around handled explicitly for nighttime rules (`22:00–06:00`) and time-range queries.
- **Vehicle vs. Pedestrian Re-Identification**: Vehicles carry strong persistent identifiers (`make_model`, `color`, `type`), so they are matched across the entire day. Pedestrians lack persistent IDs in text descriptions and are matched within a 30-minute window using attributes (e.g., `dark clothing`) and zone proximity.

---

## 3. Architecture & Tool Justification

### 3.1 Pipeline Architecture
The pipeline (`src/drone_agent/pipeline.py`) executes six stages per frame:
`Ingestion` → `Analyzer` → `Tracker` → `EventLogger` → `AlertEngine` → `ContextManager` → `SQLite + Semantic Index`.

### 3.2 Tool & Model Choices
- **Why SQLite (WAL mode) + Vector Index instead of a single store?**
  - SQLite with B-tree indexes on `timestamp`, `zone`, `type`, `color`, and `make_model` delivers exact boolean filtering in `0.3–1.8 ms` p50 latency with zero external server overhead.
  - A semantic vector layer (`all-MiniLM-L6-v2` via `sentence-transformers`, with `scikit-learn` TF-IDF fallback) handles fuzzy natural-language queries like *"suspicious activity near entrance"* where exact keywords fail.
  - Combining both in `hybrid_search` filters candidates structurally first and re-ranks semantically, giving both precision and speed.
- **Why CLIP vs. BLIP vs. Text Embeddings?**
  - `CLIP` aligns images and text in a shared embedding space, which is ideal for zero-shot image classification/retrieval, whereas `BLIP` (`Salesforce/blip-image-captioning-base`) generates rich natural-language captions from raw frames. Because our downstream analyzer, event logger, and hybrid search operate on text descriptions, `BLIP` integrates directly into `VLMAnalyzer` while `all-MiniLM-L6-v2` / `TF-IDF` indexes the resulting text.
- **Why a Shared-Tool Agent Design (`RouterAgent` + `LLMAgent`)?**
  - Instead of passing thousands of frames into an LLM prompt (which causes context overflow and high latency/cost), `ContextManager` summarizes frames in 50-frame chunks, and both the offline `RouterAgent` and optional LangChain `LLMAgent` call the exact same 7 Python tool functions (`query_by_time`, `query_by_object`, `semantic_search`, `get_alerts`, `get_object_history`, `summarize_video`, `recommend_actions`).

---

## 4. Results & Sample Outputs

Running `python scripts/run_demo.py` on `day_scenario.json` (48 frames) produced the following verified output:

- **Pipeline Throughput**: `48 frames`, `27 events logged`, `19 alerts raised`, `14 unique tracks`.
- **Sample Event Logs**:
  - `08:30  White Toyota Camry entering spotted at Main Gate, 08:30.`
  - `12:00  Blue Ford F150 spotted at Garage, 12:00.`
  - `12:30  Blue Ford F150 spotted at Garage, 12:30 (visit #2 today).`
- **Sample Alerts & Recommendations**:
  - `[HIGH  ] Person detected at Main Gate during nighttime hours, 00:01.` → *Dispatch security patrol to investigate. Review live feed immediately. Verify all entry points are locked.*
  - `[HIGH  ] Person loitering at Main Gate, 00:09 (5 consecutive frames).` → *Dispatch patrol to location. Review footage for the last 10 minutes.*
  - `[SAFETY] Drone low altitude warning: 4.0m at 04:00.` → *Increase drone altitude immediately.*
  - `[SAFETY] Drone low battery: 14.0% at 05:00.` → *Return drone to charging dock now.*
- **1-Sentence Video Summary**:
  > *"The drone monitored property across 48 frames, detecting 27 events with 19 alerts (15 high/safety priority) involving 14 unique objects across zones: backyard, garage, main_gate, perimeter, restricted_area."*

*(See Demo Videos 2, 3, and 4 in `docs/05_video_recording_guide.md` for live walkthroughs.)*

---

## 5. Experiments & Quantitative Evaluation

All experiments were executed locally via `python scripts/compare_experiments.py` (saved in `docs/results/experiments.md`):

| Experiment | Metric / Configuration | Observed Result | Notes |
| :--- | :--- | :--- | :--- |
| **1. Extraction Accuracy** | Rule-based vs. LLM (7 labeled frames) | Rule-based: **100.0% (7/7)** | LLM comparison: **N/A (no API key)** in offline environment |
| **2. Search Precision@5** | Keyword vs. Semantic (4 labeled queries) | Keyword P@5: **0.40** vs. Semantic P@5: **0.75** | Semantic retrieval improved Precision@5 by **+87.5%** |
| **3. Alert Deduplication** | Cooldown/dedup ON vs. OFF | **22 alerts** (with dedup) | Prevents per-frame loitering spam across consecutive frames |
| **4. Pipeline Throughput** | Rule-only (no semantic build) | **4,947.4 fps** (500f), **5,428.7 fps** (1k), **4,581.7 fps** (5k) | Linear scaling on CPU |

---

## 6. Scalability Benchmark

Executed via `python scripts/benchmark_scale.py` with full pipeline + SQLite + semantic index build enabled (`docs/results/benchmark.md`):

| Frames | Elapsed (s) | Throughput (FPS) | Events | Alerts | Struct p50 (ms) | Struct p95 (ms) | Semantic p50 (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1,000** | 10.32 | 96.9 | 660 | 404 | 0.30 | 1.19 | 10.54 |
| **5,000** | 7.38 | 677.7 | 2,525 | 1,834 | 1.27 | 2.22 | 16.37 |
| **10,000** | 14.40 | 694.4 | 4,718 | 3,353 | 1.80 | 3.21 | 24.75 |

At **10,000 frames** (equivalent to ~2.7 hours at 1 fps), the full pipeline completes in **14.4 seconds** (`694.4 fps`), while structured queries stay at **1.8 ms** (p50) and semantic queries at **24.75 ms** (p50).

---

## 7. Testing & Validation

- **Suite**: `python -m pytest` → **81 passed, 2 skipped in 17.74s** (the 2 skipped tests are `@pytest.mark.slow` 10k-frame scale tests).
- **Coverage**: Ingestion edge cases, analyzer extraction, cross-frame tracking, alert thresholds & cooldowns, SQLite/semantic/hybrid search, context chunking, and offline agent Q&A. See `docs/03_testing.md` for the full test matrix.

---

## 8. Limitations & Future Work

### Current Limitations
- `RuleBasedAnalyzer` relies on predefined regex patterns for vehicle makes/models and activities; unseen phrasing may fall back to `unknown` unless `LLMAnalyzer` is enabled.
- `RouterAgent` uses regex intent routing offline; complex multi-hop reasoning requires enabling `LLMAgent` with an API key.
- Simulated text frames do not capture visual occlusion or lighting noise present in real drone footage.

### What Could Be Done With More Time
1. **Real-Time Vision Pipeline**: Integrate `YOLOv8` + `ByteTrack`/`DeepSORT` for bounding-box tracking and `Qwen2-VL` / `GPT-4o` for frame captioning on live RTSP streams.
2. **Multi-Drone Fleet Coordination**: Extend `Storage` and `Tracker` with `drone_id` to hand off tracks across docked drones patrolling adjacent sectors.
3. **Automated Push Notifications**: Webhook integration (Slack, Twilio SMS, PagerDuty) for `HIGH` and `SAFETY` alerts.
4. **Live Video Clip Summarization**: Extract 10-second MP4 clips around each `HIGH` alert for instant operator playback.

---

## 9. How AI Tools Assisted

AI-assisted tooling (Antigravity IDE Agent) accelerated scaffolding, Pydantic schema design, test-case generation, Streamlit dashboard creation, and documentation. Every generated module was validated against real `pytest` runs and benchmark scripts, and several AI-generated edge-case bugs (vehicle match-window cutoff, midnight time-range wrap-around, empty-index NumPy axis error, and plural intent regexes) were caught and fixed through iterative testing. See `docs/04_ai_usage_log.md` for the full log.
