import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from common import setup, show, csv_button
from lib import mimo as M

setup("Smart MIMO & V2X Antenna Switching Simulator", "🚗",
      "Conformal vs linear vehicle arrays: ECC, mutual coupling and antenna-selection strategies on a moving vehicle")

with st.sidebar:
    st.header("Vehicle & link")
    kind = st.selectbox("Antenna layout", M.LAYOUTS)
    scen = st.selectbox("Scenario", ["Straight road", "S-curve road", "Roundabout"], index=1)
    v = st.slider("Speed (m/s)", min_value=5.0, max_value=30.0, value=15.0, step=1.0)
    dur = st.slider("Duration (s)", min_value=2.0, max_value=6.0, value=4.0, step=0.5)
    delay = st.slider("CSI feedback delay (ms)", min_value=0.2, max_value=3.0, value=1.0, step=0.2)
    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=1, step=1)
    st.caption("5.9 GHz (V2X), roadside unit at (0, 60 m), 10 MHz channel, Rayleigh fading correlated by the array's ECC.")

res = M.evaluate(scen, kind, v, dur, delay, int(seed))
tab = pd.DataFrame(res["table"])
sim = res["sim"]
pos, psi, directional = M.layout(kind)
ecc = M.ecc_matrix(pos, psi, directional)

tabs = st.tabs(["Results", "Array analysis (ECC / S21)", "Scenario", "Notes"])

with tabs[0]:
    best = tab.iloc[:4].sort_values("throughput_mbps", ascending=False).iloc[0]
    gain = tab.loc[tab.strategy == "Decision tree (geometry + CSI)", "throughput_mbps"].iloc[0] / tab.loc[tab.strategy == "Fixed antenna #1", "throughput_mbps"].iloc[0] - 1
    c = st.columns(3)
    c[0].metric("Best practical strategy", best["strategy"])
    c[1].metric("Its mean throughput", f"{best['throughput_mbps']:.1f} Mbit/s")
    c[2].metric("Decision tree vs fixed antenna", f"{gain * 100:+.1f} %")
    st.dataframe(tab.round(2))
    csv_button(tab, "Download results (CSV)", "mimo_results.csv")
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.barh(tab["strategy"], tab["throughput_mbps"]); ax.set_xlabel("Mean throughput (Mbit/s)")
        ax.set_xlim(tab["throughput_mbps"].min() * 0.8, tab["throughput_mbps"].max() * 1.03); show(fig)
    with right:
        step = max(1, len(sim["snr"]) // 2000)
        tt = np.arange(len(sim["snr"])) * sim["dt"]
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for i in range(4):
            ax.plot(tt[::step], sim["snr"][::step, i], lw=0.7, label=f"Ant {i + 1}")
        sel = res["picks"]["Decision tree (geometry + CSI)"]
        ax.plot(tt[::step], sim["snr"][np.arange(len(tt)), sel][::step], "w", lw=1.2, alpha=0.7, label="Selected (tree)")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("SNR (dB)"); ax.legend(fontsize=7, ncol=3); ax.set_title("Per-antenna SNR"); show(fig)

with tabs[1]:
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(4.4, 3.8))
        im = ax.imshow(ecc, vmin=0, vmax=1, cmap="magma_r")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{ecc[i, j]:.2f}", ha="center", va="center", color="w" if ecc[i, j] > 0.5 else "k")
        ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(range(1, 5)); ax.set_yticklabels(range(1, 5))
        ax.set_title("Envelope correlation coefficient"); ax.grid(False); fig.colorbar(im, ax=ax); show(fig)
    with right:
        s21 = M.s21_db(pos)
        fig, ax = plt.subplots(figsize=(4.4, 3.8))
        im = ax.imshow(np.nan_to_num(s21, nan=0.0), cmap="viridis")
        for i in range(4):
            for j in range(4):
                if i != j:
                    ax.text(j, i, f"{s21[i, j]:.0f}", ha="center", va="center", color="w")
        ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(range(1, 5)); ax.set_yticklabels(range(1, 5))
        ax.set_title("Estimated |S21| (dB)"); ax.grid(False); fig.colorbar(im, ax=ax); show(fig)
    off = ecc[np.triu_indices(4, 1)]
    st.write(f"Maximum off-diagonal ECC = **{off.max():.3f}** ({'good' if off.max() < 0.3 else 'high'}; a common target is below 0.3).")
    phi = np.linspace(-np.pi, np.pi, 361)
    fig = plt.figure(figsize=(4.5, 4.5))
    ax = fig.add_subplot(111, projection="polar")
    for i in range(4):
        ax.plot(phi, 10 * np.log10(M.gain(phi, psi[i], directional)), label=f"Ant {i + 1}")
    ax.set_rlim(-15, 1); ax.set_title("Element azimuth patterns (dB)"); ax.legend(fontsize=7, loc="lower left"); show(fig)

with tabs[2]:
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.plot(sim["x"], sim["y"], "c-", label="Vehicle path")
    ax.plot(*sim["rsu"], "r^", ms=12, label="Roadside unit")
    k = len(sim["x"]) // 2
    ax.arrow(sim["x"][k], sim["y"][k], 6 * np.cos(sim["heading"][k]), 6 * np.sin(sim["heading"][k]), width=0.8, color="g")
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(); ax.set_title("Scenario geometry"); show(fig)

with tabs[3]:
    st.markdown("""
**Channel model.** Log-distance path loss (exponent 2.2), 3 dB log-normal shadowing, and Rayleigh fading with Clarke time correlation
`J0(2 pi fd dt)`; cross-antenna correlation is `sqrt(ECC)`, with ECC computed numerically from the complex azimuth patterns
(element gain + position phase). **Mutual coupling** is a first-order spacing-based estimate, not measured S-parameters.

**Strategies.** Fixed antenna, greedy choice from delayed CSI, a decision tree trained on a separate run (features: bearing to the RSU in the
vehicle frame, distance and delayed per-antenna SNR) and an oracle. Results are honest simulation output: the tree does not always beat the
greedy rule; the gap changes with speed and feedback delay.
""")
