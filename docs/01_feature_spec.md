# Feature Specification: Drone Security Analyst Agent

## 1. Product Vision & Value to Property Owners

Autonomous docked drones are increasingly deployed to patrol residential estates, warehouses, and commercial campuses. However, raw video feeds and telemetry streams overwhelm human operators—critical events (such as a person loitering at midnight or an unauthorized vehicle returning multiple times) are easily missed during manual review.

The **Drone Security Analyst Agent** transforms raw drone telemetry and frame observations into **actionable security intelligence**:
- **24/7 Automated Monitoring**: Continuously analyzes frames and telemetry without operator fatigue.
- **Immediate Threat Escalation**: Raises real-time, context-aware alerts with concrete response recommendations while suppressing duplicate alert spam.
- **Instant Historical Recall**: Indexes every frame by time, object, zone, and semantic meaning so owners and guards can ask natural-language questions (e.g., *"How many times did the blue Ford F150 enter today?"*).

---

## 2. Key Requirements & Acceptance Criteria

### Requirement 1: Real-Time Telemetry & Frame Analysis with Identity Tracking
- **Description**: Ingest synchronized drone telemetry (`timestamp`, `zone`, `altitude_m`, `battery_pct`, `position`) and frame descriptions; extract structured objects (`type`, `color`, `make_model`, `activity`, `attributes`) and maintain persistent object identities across frames.
- **Acceptance Criteria**:
  - Malformed timestamps, missing zones, empty descriptions, duplicate `frame_id`s, and out-of-order frames are handled gracefully without crashing.
  - A vehicle appearing at `12:00` and returning at `15:00` is matched to the same track with `visit_count == 2` and logged as e.g. `Blue Ford F150 spotted at Main Gate, 15:00 (visit #2 today).`

### Requirement 2: Stateful, Configurable Security & Safety Alert Engine
- **Description**: Evaluate each frame against configurable rules in `config/rules.yaml` and `config/zones.yaml` using cross-frame state (consecutive frames, visit counts, previous telemetry).
- **Acceptance Criteria**:
  - Triggers `NIGHT_PERSON` (`HIGH`) for a person detected between `22:00` and `06:00`, and does **not** trigger at noon.
  - Triggers `LOITERING` (`HIGH`) only once the same person remains in the same zone for $\ge N$ consecutive frames (default `5`), without spamming alerts on every subsequent frame.
  - Triggers `RESTRICTED_ZONE`, `UNKNOWN_VEHICLE_NIGHT`, `REPEAT_VISITOR`, and drone safety alerts (`DRONE_LOW_ALTITUDE`, `LOW_BATTERY`, `GPS_JUMP`), each paired with a specific action recommendation.

### Requirement 3: Cross-Domain Frame-by-Frame Indexing & Conversational Agent
- **Description**: Index every processed frame in both a structured relational database (SQLite) and a semantic vector index (SBERT / TF-IDF), and expose an interactive agent capable of answering follow-up questions, summarizing the session, and recommending actions.
- **Acceptance Criteria**:
  - Supports structured queries (`query_by_time`, `query_by_object`), fuzzy semantic queries (`semantic_search`), and combined `hybrid_search`.
  - Generates a 1-sentence video summary and chronological timeline via hierarchical chunk summarization.
  - Operates 100% offline by default, with seamless upgrade to LLM/LangChain tool-calling when an API key is configured.
