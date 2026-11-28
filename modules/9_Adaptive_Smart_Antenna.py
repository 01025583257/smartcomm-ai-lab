import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from common import setup, show
from lib import adaptive as A

setup("AI-Based Adaptive Smart Antenna System", "📶",
      "8-element ULA: conventional, MVDR, LMS and ML-assisted beamforming against a moving interferer")

with st.sidebar:
    st.header("Scenario")
    th_u = st.slider("User direction (deg)", min_value=-60, max_value=60, value=10)
    th_i = st.slider("Interferer direction (deg)", min_value=-80, max_value=80, value=-30)
    snr = st.slider("User SNR per element (dB)", min_value=0, max_value=25, value=10)
    inr = st.slider("Interferer INR per element (dB)", min_value=0, max_value=30, value=20)
    K = st.select_slider("Snapshots", options=[32, 64, 128, 256], value=64)
    mu = st.slider("LMS step size", min_value=0.05, max_value=1.0, value=0.5, step=0.05)
    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=2, step=1)

@st.cache_resource(show_spinner=False)
def get_doa():
    return A.train_doa()

if abs(th_u - th_i) < 8:
    st.warning("User and interferer are closer than 8 degrees: they fall inside the main-lobe width of an 8-element array, "
               "so no beamformer can separate them well.")

with st.spinner("Training the direction-estimation model..."):
    doa = get_doa()
out, ws, err, th_hat = A.compare(th_u, th_i, snr, inr, K, np.random.default_rng(int(seed)), doa, mu)

tabs = st.tabs(["Beamforming result", "Monte-Carlo comparison", "Notes"])

with tabs[0]:
    c = st.columns(5)
    for col, (k, v) in zip(c, out.items()):
        col.metric(k, f"{v:.1f} dB")
    st.caption(f"ML estimate of user direction: {th_hat:.1f} deg (true {th_u} deg). Values are output SINR.")
    left, right = st.columns([3, 2])
    with left:
        fig, ax = plt.subplots(figsize=(7.5, 4))
        for k in ("Conventional", "MVDR (true angle)", "ML-assisted MVDR", "LMS (pilot)"):
            g, p = A.pattern_db(ws[k])
            ax.plot(g, p - p.max() if k == "Conventional" else p, label=k, lw=1.6)
        ax.axvline(th_u, color="g", ls="--", label="User"); ax.axvline(th_i, color="r", ls="--", label="Interferer")
        ax.set_ylim(-60, 15); ax.set_xlabel("Angle (deg)"); ax.set_ylabel("Array response (dB)"); ax.legend(fontsize=7, ncol=2)
        ax.set_title("Beam patterns (conventional normalised to 0 dB)"); show(fig)
    with right:
        fig, ax = plt.subplots(figsize=(4.8, 4))
        ax.semilogy(err + 1e-6); ax.set_xlabel("Iteration"); ax.set_ylabel("|e|^2"); ax.set_title("LMS convergence"); show(fig)

with tabs[1]:
    n_mc = st.slider("Random scenarios", min_value=20, max_value=300, value=100, step=20)
    rows = []
    rg = np.random.default_rng(99)
    for _ in range(n_mc):
        tu = rg.uniform(-50, 50)
        ti = float(np.clip(tu + rg.choice([-1, 1]) * rg.uniform(12, 40), -85, 85))
        rows.append(A.compare(tu, ti, snr, inr, K, rg, doa, mu)[0])
    mc = pd.DataFrame(rows)
    summ = pd.DataFrame({"mean SINR (dB)": mc.mean(), "5th percentile (dB)": mc.quantile(0.05)}).round(2)
    st.dataframe(summ)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(summ.index, summ["mean SINR (dB)"]); ax.set_xlabel("Mean SINR (dB)"); show(fig)
    st.metric("Direction-estimator error (hold-out): mean / 95th percentile", f"{doa['mae_deg']:.2f} / {doa['p95_deg']:.1f} deg")

with tabs[2]:
    st.markdown("""
**Signal model.** Known QPSK pilot from the user + Gaussian interferer + unit-power noise, half-wavelength spacing.
**MVDR** uses sample-matrix inversion on the interference-plus-noise covariance (user signal removed with the pilot to avoid signal
cancellation) with diagonal loading. **LMS** is normalised LMS driven by the pilot. **ML-assisted** estimates the user direction from
the pilot cross-correlation with a k-nearest-neighbour model and then forms the MVDR beam with extra loading, so it needs no
prior knowledge of the user angle.
""")
