# AI Tools Usage Log

This log documents how AI-assisted development tools were used across every stage of the **Drone Security Analyst Agent** project, including what was generated, what was modified/debugged, and lessons learned.

---

## 1. AI Tooling Log (Pre-filled from Development Session)

| Task | AI Tool Used | What AI Generated | What Was Modified / Fixed | Lessons Learned |
| :--- | :--- | :--- | :--- | :--- |
| **Architecture & Data Models** | Antigravity IDE Agent | Designed modular package layout (`src/drone_agent/`), Pydantic schemas (`models.py`), and YAML config loaders (`rules.yaml`, `zones.yaml`). | Added `pythonpath = [".", "src"]` and `tests/__init__.py` to prevent `site-packages/tests` shadowing during pytest collection. | Explicit package markers (`__init__.py`) and `pythonpath` config prevent subtle environment import conflicts. |
| **Ingestion & Rule-Based Analyzer** | Antigravity IDE Agent | Generated `ingestion.py` (dedup, out-of-order, malformed timestamp handling) and regex-based `RuleBasedAnalyzer`. | Verified edge cases via `edge_cases.json` and `test_ingestion.py`. | Separating `BaseAnalyzer` interface makes swapping Rule-Based, LLM, and BLIP VLM trivial. |
| **Cross-Frame Identity Tracker** | Antigravity IDE Agent | Generated `Tracker` with attribute, zone, and time-proximity matching. | **Fixed bug:** `_MATCH_WINDOW = 30` prevented matching a returning vehicle 3 hours later (`12:00` → `15:00`). Removed the 30-min cap for vehicles while keeping it for persons. | Same-day vehicle re-identification requires day-wide matching; short windows only apply to pedestrians. |
| **Stateful Alert Engine** | Antigravity IDE Agent | Generated `AlertEngine` with 8 configurable rules, cooldowns, and action recommendations. | Verified loitering threshold (`N=5` consecutive frames) and cooldown dedup via unit tests. | Stateful tracking + cooldowns are essential to prevent alert fatigue. |
| **3-Layer Frame Indexing** | Antigravity IDE Agent | Generated SQLite WAL schema (`storage.py`), `SBERTIndex`/`TFIDFIndex` (`indexer.py`), and `Searcher`. | **Fixed bug:** `SBERTIndex.build([])` created a 1D empty NumPy array that crashed `np.linalg.norm(..., axis=1)`. Added empty-frame guards and `# type: ignore[import-not-found]` for optional imports. | Always test empty-input edge cases on vector/NumPy pipelines. |
| **Agent & Tool Layer** | Antigravity IDE Agent | Generated shared 7-tool layer (`tools.py`), offline `RouterAgent`, and LangChain `LLMAgent`. | **Fixed bugs:** `query_by_time` failed on midnight wrap (`22:00`–`06:00`); `_INTENT_PATTERNS` missed plural nouns (`alerts`, `actions`); `query_by_object` now falls back to `state.frames` if `event.objects` is empty. | Regex intent routers need plural-aware patterns and midnight-safe time comparisons. |
| **Web Dashboard (`app.py`)** | Antigravity IDE Agent | Built interactive Streamlit dashboard for live deployment. | Added `sys.path` setup so `streamlit run app.py` works out of the box on cloud hosts. | Self-contained entrypoints simplify cloud deployment. |
| **Testing, Benchmarks & Docs** | Antigravity IDE Agent | Generated 83 pytest tests, `benchmark_scale.py`, `compare_experiments.py`, and full documentation. | Ran all scripts and tests locally to replace placeholders with real measured metrics. | Running benchmarks early ensures documentation reflects verified performance. |

---

## 2. Candidate's Personal Notes (Fill Before Submitting)

> **[TODO — Candidate Manual Notes]**
> - *Which tools/frameworks were new to you (e.g., LangChain, SQLite WAL, sentence-transformers, Streamlit, pytest)?*
> - *How did you review, test, and customize the AI-generated code?*
> - *What specific prompts or iterations helped you debug issues faster?*
