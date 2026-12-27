# =============================================================================
# dashboard/app.py
# Streamlit dashboard for SmartGrid Sentinel (serves real results/* only).
# Run: streamlit run dashboard/app.py
# =============================================================================

import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

RESULTS_DIR = os.path.join(BASE_DIR, "results")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
METRICS_FILE = os.path.join(RESULTS_DIR, "fl_metrics.json")
BASELINE_FILE = os.path.join(RESULTS_DIR, "baseline_metrics.json")
TWIN_EVENTS_FILE = os.path.join(RESULTS_DIR, "twin_events.json")
ARA_ACTIONS_FILE = os.path.join(RESULTS_DIR, "ara_actions.json")

st.set_page_config(
    page_title="SmartGrid Sentinel — Cybersecurity Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

PLOTLY_DARK = {
    "paper_bgcolor": "#0d1426",
    "plot_bgcolor": "#0d1426",
    "font": {"color": "#94a3b8", "size": 11},
    "xaxis": {"gridcolor": "#1e2d4a", "linecolor": "#1e2d4a"},
    "yaxis": {"gridcolor": "#1e2d4a", "linecolor": "#1e2d4a"},
}


@st.cache_data(ttl=3)
def load_json(path: str, default):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


with st.sidebar:
    st.markdown("## ⚡ SmartGrid Sentinel")
    st.markdown("**Resilient Federated Learning & Digital Twin**")
    st.markdown("---")
    st.markdown(f"`{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC`")
    st.markdown("FL Server: `127.0.0.1:8080`")
    st.markdown("Privacy: Raw data stays local")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["Overview", "FL Training", "Attack Analysis", "Digital Twin & ARA"],
        label_visibility="collapsed",
    )
    auto_refresh = st.checkbox("Auto-refresh (3s)", value=False)
    if auto_refresh:
        time.sleep(3)
        st.rerun()

fl_data = load_json(METRICS_FILE, {"rounds": []})
baseline_data = load_json(BASELINE_FILE, {})
twin_list = load_json(TWIN_EVENTS_FILE, [])
ara_list = load_json(ARA_ACTIONS_FILE, [])

rounds_df = pd.DataFrame(fl_data.get("rounds", []))
twin_df = pd.DataFrame(twin_list)
ara_df = pd.DataFrame(ara_list)

if page == "Overview":
    st.title("⚡ SmartGrid Sentinel — Cybersecurity Dashboard")
    latest_acc = rounds_df["accuracy"].iloc[-1] if not rounds_df.empty else 0.0
    latest_f1 = rounds_df["f1"].iloc[-1] if not rounds_df.empty else 0.0
    latest_round = int(rounds_df["round"].iloc[-1]) if not rounds_df.empty else 0
    flagged_cnt = int(twin_df["flagged"].sum()) if "flagged" in twin_df.columns else 0
    iso_cnt = int((ara_df["to_state"] == "isolated").sum()) if "to_state" in ara_df.columns else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("FL Accuracy", f"{latest_acc*100:.2f}%")
    c2.metric("FL F1 Score", f"{latest_f1*100:.2f}%")
    c3.metric("FL Rounds", f"{latest_round}/10")
    c4.metric("Flagged Flows", str(flagged_cnt))
    c5.metric("ARA Isolations", str(iso_cnt))

    if not rounds_df.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rounds_df["round"], y=rounds_df["accuracy"] * 100, name="Accuracy"))
        fig.add_trace(go.Scatter(x=rounds_df["round"], y=rounds_df["f1"] * 100, name="F1"))
        fig.update_layout(**PLOTLY_DARK, height=300, xaxis_title="Round", yaxis_title="%")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No FL metrics found yet (`results/fl_metrics.json`).")

elif page == "FL Training":
    st.title("🔄 Federated Learning Training")
    if rounds_df.empty:
        st.warning("No FL run found yet.")
    else:
        st.dataframe(rounds_df, use_container_width=True)

elif page == "Attack Analysis":
    st.title("🚨 Attack Analysis")
    fm = baseline_data.get("final_metrics")
    if fm and "confusion_matrix" in fm:
        cm = np.array(fm["confusion_matrix"])
        names = list(baseline_data.get("class_names", {"0": "Normal", "1": "Attack"}).values())
        fig = go.Figure(go.Heatmap(
            z=cm,
            x=[f"Pred: {n}" for n in names],
            y=[f"True: {n}" for n in names],
            text=cm,
            texttemplate="%{text}",
            colorscale="Teal",
        ))
        fig.update_layout(**PLOTLY_DARK, height=340)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No `results/baseline_metrics.json` found yet.")

elif page == "Digital Twin & ARA":
    st.title("🔗 Digital Twin & ARA Monitor")
    if st.button("▶ Run Digital Twin + ARA"):
        with st.spinner("Running Digital Twin on held-out flows..."):
            from ara.agent import AutonomousResponseAgent
            from digital_twin.simulator import DigitalTwin
            twin = DigitalTwin()
            events = twin.run()
            agent = AutonomousResponseAgent(hysteresis=True)
            actions = agent.run(events)
            with open(ARA_ACTIONS_FILE, "w", encoding="utf-8") as f:
                json.dump(actions, f, indent=2)
            st.cache_data.clear()
            st.success(f"Evaluated {len(events)} flows; ARA recorded {len(actions)} actions.")
            st.rerun()

    if not twin_df.empty:
        agg = twin_df.groupby(["substation", "predicted_class"]).size().reset_index(name="count")
        fig = px.bar(agg, x="substation", y="count", color="predicted_class")
        fig.update_layout(**PLOTLY_DARK, height=280)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(twin_df.tail(50), use_container_width=True)
    else:
        st.info("No `results/twin_events.json` found yet.")

    if not ara_df.empty:
        st.markdown("### ARA Actions")
        st.dataframe(ara_df, use_container_width=True)
