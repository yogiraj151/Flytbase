# Demo Video Recording Guide (With Voiceover)

> **IMPORTANT:** The assignment requires **voiceover explanation** in your demo video(s). Videos without voiceover may lead to incorrect evaluation. Record your screen at 1080p with your microphone enabled, speaking clearly through each step below.

---

## Video 1: System Architecture & Code Walkthrough (~1.5 min)
- **Show on screen:** Open `README.md` (architecture diagram) and `docs/02_architecture.md`, then briefly show `config/rules.yaml` and `src/drone_agent/pipeline.py`.
- **Voiceover Script (~150 words):**
  > "Hi, this is my submission for the FlytBase AI Engineer assignment: the Drone Security Analyst Agent. The goal is to monitor a fixed property using a docked drone that processes telemetry and video frame descriptions in real time. Let's look at the architecture. Raw frames and telemetry enter the ingestion layer, which normalizes timestamps and handles malformed or out-of-order inputs. Next, a pluggable analyzer extracts objects, colors, vehicle models, and activities—running 100% offline with a deterministic rule-based parser by default, with optional upgrades to an LLM or BLIP vision-language model. A lightweight tracker links entities across frames so we can detect repeat visitors and loitering. Finally, everything is persisted into a dual-layer index—SQLite for structured queries and sentence-transformers or TF-IDF for semantic search—which powers our conversational security agent."

---

## Video 2: Live Pipeline Run, Logs & Alerts (~1.5 min)
- **Commands to run:**
  ```powershell
  cd c:\flytebase\drone-security-agent
  python scripts/run_demo.py
  ```
- **Voiceover Script (~150 words):**
  > "Now let's run the end-to-end demo on our 48-frame full-day scenario. As the pipeline runs, you can see it processing ingestion, analysis, tracking, logging, alerting, and indexing. Notice two key behaviors here. First, at 12:00 a Blue Ford F150 is logged at the garage, and when it returns at 15:00, the tracker recognizes it as the same vehicle and logs a repeat visitor alert. Second, at 00:01 a person in dark clothing is detected at the main gate. This triggers a high-severity night-person alert, and after five consecutive frames, it escalates to a loitering alert—with cooldown deduplication so the operator isn't spammed. We also catch drone safety events like low altitude at 4 meters and low battery below 15 percent, each paired with an actionable recommendation."

---

## Video 3: Frame-by-Frame Indexing & Hybrid Search (~1.5 min)
- **Commands to run (or show in `streamlit run app.py` → Frame Index & Search tab):**
  ```powershell
  $env:PYTHONPATH = "src"
  python -m drone_agent.cli query --object truck
  python -m drone_agent.cli query --from 00:00 --to 01:00
  python -m drone_agent.cli search "suspicious activity near entrance"
  ```
- **Voiceover Script (~150 words):**
  > "For the cross-domain requirement, I implemented a three-layer frame-by-frame indexing system. Layer one is a structured SQLite database in WAL mode with indexes on timestamp, zone, object type, color, and make/model. When I query for all truck events or filter between midnight and 1 AM, SQLite returns exact matches in under two milliseconds. Layer two is a semantic index using sentence-transformers embeddings with an automatic TF-IDF fallback. When I search for a fuzzy concept like 'suspicious activity near entrance', it ranks the most relevant frames by cosine similarity even when the exact words don't appear. Layer three combines both into hybrid retrieval—filtering by object or zone first and then semantically re-ranking the candidates."

---

## Video 4: Agent Q&A, Video Summary & Web Dashboard (~1.5 min)
- **Show on screen:** Open `streamlit run app.py` in the browser (or your deployed Streamlit link), click through Alerts, Summary, and Security Agent Chat, and ask:
  - *"How many times did the Ford F150 enter today?"*
  - *"What were the most serious alerts?"*
  - *"What actions should security take?"*
- **Voiceover Script (~150 words):**
  > "Here is the deployed Streamlit web dashboard for the agent. At the top, we see session KPIs—frames processed, events, alerts, unique tracks, and throughput. In the Video Summary tab, our hierarchical context manager summarizes frames in 50-frame chunks to produce a concise one-sentence overview and chronological timeline without overflowing an LLM context window. In the Security Agent Chat tab, the agent uses seven shared tools to answer follow-up questions with conversation memory. For example, asking about the Ford F150 queries the tracker history and confirms multiple visits, while asking for recommended actions surfaces targeted next steps like dispatching patrol to the main gate or returning the low-battery drone to its dock."

---

## Video 5: Scalability Benchmark & Automated Test Suite (~1 min)
- **Commands to run:**
  ```powershell
  python -m pytest
  python scripts/benchmark_scale.py
  ```
- **Voiceover Script (~130 words):**
  > "Finally, let's verify reliability and scalability. Running `pytest` executes 81 unit and integration tests covering ingestion edge cases, analyzer extraction, loitering thresholds, repeat-visitor tracking, indexing, and offline agent Q&A—all passing with zero errors. Next, `benchmark_scale.py` tests the full pipeline on synthetic datasets of 1,000, 5,000, and 10,000 frames. At 10,000 frames, the pipeline processes at nearly 700 frames per second, finishing in 14.4 seconds, while structured SQLite queries stay at 1.8 milliseconds median latency and semantic queries at 24.8 milliseconds. Thanks for watching!"
