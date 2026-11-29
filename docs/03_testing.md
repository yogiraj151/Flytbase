# Testing & Quality Assurance Documentation

## 1. Test Strategy

The test suite uses `pytest` and validates every stage of the pipeline independently and end-to-end:
- **Ingestion & Edge Cases**: Malformed timestamps (`INVALID`, `25:70`, empty), missing zones, duplicate `frame_id`s, out-of-order frames, empty descriptions, very long descriptions.
- **Frame Analysis**: Vehicle make/model/color extraction (`Blue Ford F150`, `White Toyota Camry`, `UPS Delivery Truck`), person attributes (`dark clothing`), activity classification (`standing`, `walking`, `loitering`), clear-scene filtering.
- **Identity Tracking**: Cross-frame vehicle re-identification, same-day visit counting (`12:00` → `15:00`), person attribute matching, consecutive-frame loitering counters.
- **Alert Engine**: `NIGHT_PERSON` (triggers at `00:01`, silent at `12:00`), `LOITERING` (silent at `N-1`, triggers once at `N`, no duplicate spam), `RESTRICTED_ZONE`, `UNKNOWN_VEHICLE_NIGHT`, `REPEAT_VISITOR`, and drone safety alerts (`DRONE_LOW_ALTITUDE`, `LOW_BATTERY`, `GPS_JUMP`).
- **Indexing & Search**: Time-range queries, object/zone filters, semantic similarity search, hybrid search, empty-index safety.
- **Context, Summarizer & Agent**: 50-frame chunk summarization, 1-sentence summary, timeline generation, offline `RouterAgent` Q&A, conversation memory.
- **Vercel API**: `/api/run` returns the expected scenario results without initializing the optional sentence-transformer model; hybrid search works without scikit-learn.
- **Scalability (`--run-slow`)**: 10,000-frame end-to-end pipeline and query latency thresholds.

---

## 2. Actual Pytest Run Summary

Executed command:
```powershell
python -m pytest
```
Observed result:
- **83 passed, 2 skipped in 29.13s** (0 failures, 0 errors).
- The 2 skipped tests are `@pytest.mark.slow` 10,000-frame scale tests in [tests/test_scale.py](file:///c:/flytebase/drone-security-agent/tests/test_scale.py), which run when passing `--run-slow`.

---

## 3. Test Case Matrix

| ID | Test File | Scenario / Case | Input | Expected Outcome | Result |
| :--- | :--- | :--- | :--- | :--- | :--- |
| TC-01 | `test_analyzer.py` | Blue Ford F150 detection | `"Blue Ford F150 truck parked near garage"` | `type=truck`, `color=blue`, `make_model=Ford F150` | **PASSED** |
| TC-02 | `test_tracker.py` | Repeat vehicle visit across day | `Blue Ford F150` at `12:00` and `15:00` | Single track, `visit_count == 2` | **PASSED** |
| TC-03 | `test_alerts.py` | Night person alert | Person at `00:01` (`main_gate`) | `NIGHT_PERSON` (`HIGH`) raised | **PASSED** |
| TC-04 | `test_alerts.py` | Daytime false-positive control | Person at `12:00` (`main_gate`) | No `NIGHT_PERSON` alert | **PASSED** |
| TC-05 | `test_alerts.py` | Loitering threshold & dedup | 3 frames vs 5 frames vs 14 frames | 0 alerts at 3; 1 alert at 5+ (no spam) | **PASSED** |
| TC-06 | `test_alerts.py` | Restricted zone & safety alerts | `restricted_area`, alt `3.0m`, bat `10%`, GPS jump `1000m` | `RESTRICTED_ZONE` + `SAFETY` alerts raised | **PASSED** |
| TC-07 | `test_indexer_search.py` | Structured, semantic & hybrid search | Time `12:00–16:00`, `truck`, `"suspicious person at night gate"` | Relevant frames returned with scores | **PASSED** |
| TC-08 | `test_edge_cases.py` | Malformed & edge inputs | `edge_cases.json` (15 frames) | Graceful fallbacks, 0 crashes | **PASSED** |
| TC-09 | `test_agent.py` | Offline agent Q&A & memory | 6 security questions + multi-turn follow-up | Accurate answers, history preserved | **PASSED** |
| TC-10 | `test_context_summarizer.py` | Hierarchical chunk summarization | 12 frames (`chunk_size=5`) | Chunk summaries + 1-sentence summary | **PASSED** |
