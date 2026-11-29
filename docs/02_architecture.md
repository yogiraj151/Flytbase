# System Architecture & Design

## 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph Input["1. Input & Simulation"]
        SIM[Scenario Loader / Synthetic Generator]
        TEL[Telemetry + Frame Text / Image]
        SIM --> TEL
    end

    subgraph Core["2. Processing Pipeline"]
        ING[Ingestion & Validator]
        ANA[Frame Analyzer\nRuleBased / LLM / VLM]
        TRK[Identity Tracker]
        LOG[Event Logger]
        ALT[Stateful Alert Engine]
        CTX[Context Manager\n50-frame Chunks]
        ING --> ANA --> TRK
        TRK --> LOG
        TRK --> ALT
        ALT --> CTX
        LOG --> CTX
    end

    subgraph Index["3. Cross-Domain Indexing"]
        DB[(SQLite WAL\nframes, objects, events, alerts, tracks)]
        VEC[Semantic Index\nSBERT / TF-IDF]
        SRCH[Unified Searcher\nStructured + Semantic + Hybrid]
        DB --> SRCH
        VEC --> SRCH
    end

    subgraph Agent["4. Analyst Agent & Interfaces"]
        SUM[Session Summarizer]
        TOOLS[Shared Toolset\n7 Tools]
        AGT[RouterAgent / LangChain LLMAgent]
        UI[CLI + Streamlit Web App]
        SUM --> TOOLS
        SRCH --> TOOLS
        TOOLS --> AGT --> UI
    end

    TEL --> ING
    LOG --> DB
    ALT --> DB
    TRK --> DB
    ANA --> VEC
    CTX --> SUM
```

---

## 2. Per-Frame Processing Flowchart

```mermaid
flowchart TD
    F[RawFrame Input] --> V{Validate & Normalize\nIngestion.ingest}
    V --> A[Analyze Description\nRuleBased / LLM / VLM]
    A --> O{Objects Detected?}
    O -- Yes --> T[Tracker.update\nMatch Vehicle/Person & Visit Count]
    O -- No --> S[AlertEngine.check_safety\nAltitude / Battery / GPS]
    T --> L[EventLogger.log_frame\nConsole + events.log]
    T --> R[AlertEngine.check\nNight / Loiter / Restricted / Repeat + Safety]
    L --> C[ContextManager.add_frame\nChunk Summary every 50 frames]
    R --> C
    S --> C
    C --> D[(Batch Commit to SQLite)]
```

---

## 3. SQLite Entity-Relationship Diagram

```mermaid
erDiagram
    FRAMES ||--o{ OBJECTS : contains
    FRAMES ||--o{ EVENTS : logs
    FRAMES {
        int frame_id PK
        text timestamp
        text zone
        real altitude_m
        real position_x
        real position_y
        real battery_pct
        text description
    }
    OBJECTS {
        int id PK
        int frame_id FK
        text type
        text color
        text make_model
        text attributes
        text activity
        real confidence
    }
    EVENTS {
        int event_id PK
        int frame_id FK
        text timestamp
        text zone
        text description
        text track_ids
        text log_message
    }
    ALERTS {
        int alert_id PK
        text rule_id
        text severity
        text timestamp
        text zone
        text message
        text frame_ids
        text track_id
        text recommendation
    }
    TRACKS {
        text track_id PK
        text object_type
        text color
        text make_model
        text attributes
        text first_seen
        text last_seen
        int visit_count
        text zone_history
        text frame_ids
    }
```

---

## 4. Agent & Tool Execution Sequence

```mermaid
sequenceDiagram
    actor User
    participant Agent as RouterAgent / LLMAgent
    participant Tools as Agent Tools
    participant Search as Unified Searcher
    participant DB as SQLite + Semantic Index

    User->>Agent: "How many times did the Ford F150 enter today?"
    Agent->>Agent: Classify intent / Select tool
    Agent->>Tools: get_object_history("Ford F150")
    Tools-->>Agent: {track_id: "truck_1", visit_count: 2, first_seen: "12:00", last_seen: "15:00"}
    Agent-->>User: Formatted track history & visit count

    User->>Agent: "Find suspicious activity near the entrance"
    Agent->>Tools: semantic_search("suspicious activity near entrance")
    Tools->>Search: semantic_search(query, top_k=5)
    Search->>DB: Cosine similarity (SBERT / TF-IDF)
    DB-->>Search: Top-k matching frames
    Search-->>Tools: Ranked frame results
    Tools-->>Agent: Frame hits with scores
    Agent-->>User: Ranked timestamps & descriptions
```

---

## 5. Hierarchical Context & Summarization Flow

```mermaid
flowchart LR
    F1["Frames 1..50"] --> C1["Chunk Summary 1"]
    F2["Frames 51..100"] --> C2["Chunk Summary 2"]
    FN["Frames N-49..N"] --> CN["Chunk Summary K"]
    C1 --> S["Summary of Summaries\n(1-Sentence + Timeline)"]
    C2 --> S
    CN --> S
    S --> AG["Agent Context\n(Bounded Prompt Size)"]
```

---

## 6. Design Choices & Alternatives Considered

| Component | Chosen Design | Alternative Considered | Rationale |
| :--- | :--- | :--- | :--- |
| **Storage** | SQLite (WAL mode) | PostgreSQL / DuckDB | Zero-config, single-file persistence, sub-2ms indexed queries (`p50 = 1.8ms` at 10k frames). |
| **Semantic Index** | `sentence-transformers` + `TF-IDF` fallback | ChromaDB / Pinecone only | Guarantees 100% offline execution without external vector DB services or model download failures. |
| **Frame Analysis** | `RuleBasedAnalyzer` baseline + `LLMAnalyzer` / `VLMAnalyzer` | LLM-only | Deterministic, zero-cost, ~5,000 FPS throughput, and 100% reproducible in CI/testing. |
| **Agent Design** | Shared 7-tool layer with `RouterAgent` + `LLMAgent` | Monolithic prompt with all frames | Prevents context-window overflow on 10k+ frame days and keeps tool behavior identical offline and online. |
