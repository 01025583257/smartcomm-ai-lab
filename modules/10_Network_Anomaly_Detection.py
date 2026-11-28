import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from common import setup, show, csv_button
from lib import netanom as NA

setup("AI-Based Wireless Network Anomaly Detection", "🔍",
      "KPI monitoring with Isolation Forest, event grouping and probable-cause classification")

with st.sidebar:
    st.header("Data")
    src = st.radio("Source", ["Simulated network", "Upload CSV"], index=0)
    hours = st.slider("Simulated hours", min_value=6, max_value=72, value=24, step=6)
    epd = st.slider("Injected events per day", min_value=2, max_value=16, value=8)
    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=0, step=1)
    st.header("Detector")
    contam = st.slider("Expected anomaly fraction", min_value=0.01, max_value=0.20, value=0.08, step=0.01)
    min_len = st.slider("Minimum event length (min)", min_value=1, max_value=10, value=3)

@st.cache_resource(show_spinner=False)
def cause_model():
    return NA.train_cause_model()

lab = None
if src == "Simulated network":
    df, lab = NA.simulate(hours, int(seed), epd)
else:
    up = st.file_uploader("CSV with columns: timestamp (optional), " + ", ".join(NA.COLS), type=["csv"])
    if up is None:
        st.info("Upload a CSV, or switch to the simulated network.")
        sample, _ = NA.simulate(6, 0)
        csv_button(sample, "Download a sample file", "sample_network_kpis.csv")
        st.stop()
    try:
        df = pd.read_csv(up)
        miss = [c for c in NA.COLS if c not in df.columns]
        if miss:
            st.error(f"Missing columns: {miss}"); st.stop()
        df = df.dropna(subset=NA.COLS).reset_index(drop=True)
        if len(df) < 120:
            st.error("Need at least 120 rows."); st.stop()
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce") if "timestamp" in df.columns else pd.NaT
        if df["timestamp"].isna().any():
            df["timestamp"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(len(df)), unit="m")
    except Exception as exc:
        st.error(f"Could not read the file: {exc}"); st.stop()

flag, score = NA.detect(df, contam)
with st.spinner("Training the probable-cause model..."):
    cm = cause_model()
cause = cm.predict(NA.features(df))
ev = NA.events(flag, score, cause, min_len=min_len, timestamps=df["timestamp"].values)

tabs = st.tabs(["Dashboard", "Alerts", "Evaluation", "Notes"])

with tabs[0]:
    c = st.columns(4)
    c[0].metric("Samples", f"{len(df)}")
    c[1].metric("Flagged samples", f"{flag.mean() * 100:.1f} %")
    c[2].metric("Events", f"{len(ev)}")
    c[3].metric("Worst severity", f"{ev['severity'].max():.2f}" if len(ev) else "-")
    fig, axs = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    x = df["timestamp"].values
    for ax, col in zip(axs, NA.COLS):
        ax.plot(x, df[col].values, lw=0.7)
        ax.fill_between(x, ax.get_ylim()[0], ax.get_ylim()[1], where=flag, color="red", alpha=0.15, label="Detected")
        ax.set_ylabel(col)
    axs[0].legend(loc="upper right"); fig.autofmt_xdate(); show(fig)

with tabs[1]:
    if len(ev):
        st.dataframe(ev.assign(severity=ev['severity'].round(3)))
        csv_button(ev, "Download alerts (CSV)", "alerts.csv")
        top = ev.sort_values("severity", ascending=False).iloc[0]
        st.error(f"Highest-severity event: {top['start']} for {top['minutes']} min, probable cause: {top['likely_cause']}.")
    else:
        st.success("No events above the minimum length.")

with tabs[2]:
    if lab is None:
        st.info("Ground truth is only available for the simulated network.")
    else:
        m = NA.metrics(flag, lab)
        c = st.columns(4)
        c[0].metric("Precision", f"{m['precision']:.2f}"); c[1].metric("Recall", f"{m['recall']:.2f}")
        c[2].metric("F1", f"{m['f1']:.2f}"); c[3].metric("True anomaly fraction", f"{(lab > 0).mean() * 100:.1f} %")
        idx = lab > 0
        ca = (cause[idx] == lab[idx]).mean()
        st.metric("Cause classification accuracy on true anomalous minutes", f"{ca * 100:.1f} %")
        from sklearn.metrics import confusion_matrix
        cmx = confusion_matrix(lab[idx], cause[idx], labels=range(1, 5))
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(cmx, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cmx[i, j], ha="center", va="center", color="black" if cmx[i, j] < cmx.max() / 2 else "white")
        ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(NA.CAUSES[1:], rotation=25); ax.set_yticklabels(NA.CAUSES[1:])
        ax.set_xlabel("Predicted cause"); ax.set_ylabel("True cause"); ax.grid(False); show(fig)

with tabs[3]:
    st.markdown("""
**Detector.** Isolation Forest (unsupervised) on the raw KPIs plus rolling mean/std, first difference and deviation from the 2-hour
median. Flagged minutes are merged into events (gaps up to 2 min). **Cause.** A Random Forest trained on a separate 5-day simulation
labels each flagged minute as outage, interference, congestion or coverage fade; the event cause is the majority vote.

**Real data.** The detector is unsupervised and works on any CSV, but the cause model learned the simulator's signatures, so treat
causes on real networks as hints until you retrain with labelled incidents. Connect real measurements through
`timestamp, signal_dbm, snr_db, packet_loss_pct, latency_ms`.
""")
