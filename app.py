"""
Streamlit Web UI for the Drone Security Analyst Agent.
Deployable to Streamlit Community Cloud, Hugging Face Spaces, or Render.
Run locally: streamlit run app.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Ensure src/ is importable on cloud deployments without PYTHONPATH=src
_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT / "src"))

import streamlit as st

from drone_agent.agent import get_agent
from drone_agent.pipeline import Pipeline
from drone_agent.simulator import generate_synthetic_scenario, load_scenario

st.set_page_config(
    page_title="Drone Security Analyst Agent",
    page_icon="🚁",
    layout="wide",
)

SCENARIOS = {
    "Day Scenario (48 frames)": _ROOT / "data" / "scenarios" / "day_scenario.json",
    "Night Intrusion (25 frames)": _ROOT / "data" / "scenarios" / "night_intrusion.json",
    "Edge Cases (15 frames)": _ROOT / "data" / "scenarios" / "edge_cases.json",
    "Synthetic (500 frames)": "synthetic_500",
}


def _run_pipeline(scenario_choice: str, use_semantic: bool):
    if scenario_choice == "Synthetic (500 frames)":
        scenario = generate_synthetic_scenario(num_frames=500, seed=42, inject_events=True)
    else:
        scenario = load_scenario(SCENARIOS[scenario_choice])

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = Path(tmp.name)

    pipeline = Pipeline(analyzer_mode="rule", use_semantic=use_semantic, db_path=db_path)
    result = pipeline.run(scenario.frames)
    agent = get_agent("router")
    agent.set_state(result.agent_state)
    pipeline.close()
    try:
        db_path.unlink()
    except OSError:
        pass
    return scenario, result, agent


# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.title("🚁 Drone Security Agent")
st.sidebar.caption("Docked property monitoring • Offline-first AI pipeline")

scenario_choice = st.sidebar.selectbox("Select Scenario", list(SCENARIOS.keys()))
use_semantic = st.sidebar.checkbox("Enable Semantic Index", value=True)
run_btn = st.sidebar.button("▶ Run Pipeline", type="primary", use_container_width=True)

if "result" not in st.session_state or run_btn:
    with st.spinner("Running ingest → analyze → track → log → alert → index..."):
        scenario, result, agent = _run_pipeline(scenario_choice, use_semantic)
        st.session_state["scenario_name"] = scenario.name
        st.session_state["result"] = result
        st.session_state["agent"] = agent
        st.session_state["chat_history"] = []

result = st.session_state["result"]
agent = st.session_state["agent"]
stats = result.stats

# ── Header & KPIs ──────────────────────────────────────────────────────────────
st.title("🚁 Drone Security Analyst Agent")
st.markdown(
    f"**Active Scenario:** `{st.session_state['scenario_name']}` — "
    "Real-time telemetry & frame analysis, stateful alerting, hybrid indexing, and Q&A."
)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Frames Processed", stats["total_frames"])
c2.metric("Events Logged", stats["total_events"])
c3.metric("Alerts Raised", stats["total_alerts"])
c4.metric("Unique Tracks", stats["unique_tracks"])
c5.metric("Throughput", f"{stats['fps']} fps")

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_alerts, tab_logs, tab_search, tab_summary, tab_chat = st.tabs([
    "🚨 Alerts & Recommendations",
    "📋 Event Logs & Tracks",
    "🔍 Frame Index & Search",
    "📝 Video Summary",
    "💬 Security Agent Chat",
])

with tab_alerts:
    st.subheader("Security & Safety Alerts")
    sev_filter = st.multiselect(
        "Filter by Severity",
        ["HIGH", "SAFETY", "MEDIUM", "LOW", "INFO"],
        default=["HIGH", "SAFETY", "MEDIUM", "LOW", "INFO"],
    )
    filtered_alerts = [a for a in result.alerts if a.severity.value in sev_filter]
    if not filtered_alerts:
        st.success("No alerts matching the selected severity levels.")
    else:
        for al in filtered_alerts:
            badge = f"[{al.severity.value}]"
            if al.severity.value in ("HIGH", "SAFETY"):
                st.error(f"**{badge}** {al.message}\n\n*Recommendation:* {al.recommendation}")
            elif al.severity.value == "MEDIUM":
                st.warning(f"**{badge}** {al.message}\n\n*Recommendation:* {al.recommendation}")
            else:
                st.info(f"**{badge}** {al.message}\n\n*Recommendation:* {al.recommendation}")

with tab_logs:
    col_ev, col_tr = st.columns([3, 2])
    with col_ev:
        st.subheader("Human-Readable Event Log")
        for ev in result.events:
            st.text(f"[{ev.timestamp}] Frame {ev.frame_id:04d} | {ev.log_message}")
    with col_tr:
        st.subheader("Tracked Entities")
        track_rows = [
            {
                "Track ID": t.track_id,
                "Object": t.display_name,
                "Visits": t.visit_count,
                "First Seen": t.first_seen,
                "Last Seen": t.last_seen,
                "Zones": ", ".join(dict.fromkeys(t.zone_history)),
            }
            for t in result.agent_state.tracks.values()
        ]
        if track_rows:
            st.dataframe(track_rows, use_container_width=True)

with tab_search:
    st.subheader("Frame-by-Frame Index Search")
    search_mode = st.radio(
        "Search Mode",
        ["Semantic Search", "Structured: By Object", "Structured: By Time Range", "Hybrid Search"],
        horizontal=True,
    )
    if search_mode == "Semantic Search":
        q = st.text_input("Query", value="suspicious person near entrance")
        if q:
            hits = result.searcher.semantic_search(q, top_k=8)
            st.dataframe(hits, use_container_width=True)
    elif search_mode == "Structured: By Object":
        obj_type = st.selectbox("Object Type", ["", "truck", "car", "van", "person", "unknown"])
        hits = result.searcher.query_by_object(obj_type=obj_type or None)
        st.dataframe(hits, use_container_width=True)
    elif search_mode == "Structured: By Time Range":
        tc1, tc2 = st.columns(2)
        t_from = tc1.text_input("From (HH:MM)", value="00:00")
        t_to = tc2.text_input("To (HH:MM)", value="06:00")
        hits = result.searcher.query_by_time(t_from, t_to)
        st.dataframe(hits, use_container_width=True)
    else:
        hc1, hc2, hc3 = st.columns(3)
        hq = hc1.text_input("Semantic Query", value="truck near garage")
        htype = hc2.selectbox("Object Filter", ["", "truck", "car", "van", "person"])
        hzone = hc3.selectbox("Zone Filter", ["", "main_gate", "garage", "perimeter", "backyard", "restricted_area"])
        hits = result.searcher.hybrid_search(hq, obj_type=htype or None, zone=hzone or None, top_k=10)
        st.dataframe(hits, use_container_width=True)

with tab_summary:
    st.subheader("Session Summary & Timeline")
    summary_data = result.summarizer.full_summary()
    st.info(summary_data["summary"])
    st.markdown("**Chronological Timeline:**")
    for item in summary_data["timeline"]:
        st.markdown(f"- {item}")

with tab_chat:
    st.subheader("Ask Follow-Up Questions")
    st.caption("Try: *What objects were detected?*, *How many times did the Ford F150 enter?*, *What were the most serious alerts?*, *What actions should security take?*")

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.chat_input("Ask the Drone Security Analyst Agent...")
    if user_q:
        st.session_state["chat_history"].append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)
        answer = agent.chat(user_q)
        st.session_state["chat_history"].append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.text(answer)
