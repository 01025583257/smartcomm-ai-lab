import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from common import setup, show, csv_button
from lib import cogradio as CR
from lib.dsp import N_CH, ch_psd, ch_centers

setup("Cognitive Radio & Dynamic Spectrum Sensing", "📻",
      "Energy detection, ML occupancy classification and free-channel recommendation for an 8-channel band")

with st.sidebar:
    st.header("Scene")
    n = st.select_slider("Samples per capture", options=[2048, 4096, 8192, 16384], value=4096)
    occ = st.slider("Probability a channel is occupied", min_value=0.0, max_value=1.0, value=0.4, step=0.05)
    snr_rng = st.slider("Signal SNR range (dB, in channel)", min_value=-20, max_value=20, value=(-10, 10))
    pfa = st.select_slider("Target false-alarm probability", options=[0.01, 0.05, 0.1], value=0.05)
    band = st.slider("Monitored bandwidth (MHz)", min_value=1, max_value=100, value=20)
    fc = st.number_input("Centre frequency (MHz)", min_value=1.0, max_value=6000.0, value=900.0, step=10.0)
    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=3, step=1)

@st.cache_resource(show_spinner=False)
def get_svm(n_, pfa_):
    return CR.train(300, n_, 0, pfa_)

tabs = st.tabs(["Spectrum monitor", "Detector performance", "ML vs energy detector", "Notes"])

with tabs[0]:
    rng = np.random.default_rng(int(seed))
    x, truth, snrs = CR.make_scene(n, rng, occ, snr_rng)
    P = ch_psd(x, nfft=CR.NFFT)
    ed, pw, thr = CR.ed_decide(P, 1.0, pfa)
    svm = get_svm(n, pfa)
    sv = svm["model"].predict(CR.channel_features(P))
    best = CR.recommend(~(ed | sv), pw)
    freqs = fc + (np.arange(CR.NFFT) - CR.NFFT / 2) / CR.NFFT * band
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(freqs, 10 * np.log10(P.mean(axis=0)), lw=1)
    edges = fc + (np.arange(N_CH + 1) / N_CH - 0.5) * band
    for k in range(N_CH):
        col = "tab:red" if (ed[k] or sv[k]) else "tab:green"
        ax.axvspan(edges[k], edges[k + 1], color=col, alpha=0.12)
        ax.text((edges[k] + edges[k + 1]) / 2, ax.get_ylim()[1], f"Ch{k}", ha="center", va="top", fontsize=8)
    ax.axhline(10 * np.log10(thr), color="white", ls="--", lw=1, label="Energy-detector threshold")
    ax.set_xlabel("Frequency (MHz)"); ax.set_ylabel("PSD (dB re noise)"); ax.legend(loc="upper right"); ax.set_title("Spectrum monitor")
    show(fig)
    tbl = pd.DataFrame({"Channel": range(N_CH), "Centre (MHz)": (fc + ch_centers() * band).round(3),
                        "Power (dB re noise)": (10 * np.log10(pw)).round(2),
                        "Energy detector": np.where(ed, "OCCUPIED", "free"), "SVM": np.where(sv, "OCCUPIED", "free"),
                        "Truth (simulation)": [t if t else "free" for t in truth]})
    st.dataframe(tbl)
    if best is None:
        st.warning("No free channel found in this capture.")
    else:
        st.success(f"Recommended channel: Ch{best} ({fc + ch_centers()[best] * band:.3f} MHz) - lowest power among channels judged free.")
    csv_button(tbl, "Download channel table (CSV)", "spectrum_monitor.csv")

with tabs[1]:
    trials = st.slider("Monte-Carlo trials per SNR", min_value=20, max_value=200, value=40, step=20)
    grid = np.arange(-20, 7, 2)

    @st.cache_data(show_spinner=False)
    def curve(n_, pfa_, trials_):
        return CR.pd_curve(grid, n_, trials_, pfa_)

    with st.spinner("Running Monte-Carlo simulation..."):
        pdm, pfm = curve(n, pfa, trials)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    axs[0].plot(grid, pdm, "o-", label="Simulation")
    axs[0].plot(grid, CR.pd_theory(grid, n, pfa), "--", label="Gaussian theory")
    axs[0].set_xlabel("SNR in channel (dB)"); axs[0].set_ylabel("Probability of detection"); axs[0].legend(); axs[0].set_title("Pd vs SNR")
    axs[1].plot(grid, pfm, "s-"); axs[1].axhline(pfa, color="r", ls="--", label="Target Pfa")
    axs[1].set_ylim(0, 0.3); axs[1].set_xlabel("SNR of the occupied channel (dB)"); axs[1].set_ylabel("Measured Pfa"); axs[1].legend()
    axs[1].set_title("False alarm on free channels")
    show(fig)
    st.caption("Longer captures average more bins and detect weaker signals (sensitivity improves roughly with 1/sqrt(samples)).")

with tabs[2]:
    svm = get_svm(n, pfa)
    c = st.columns(4)
    c[0].metric("Accuracy: energy detector", f"{svm['acc_ed'] * 100:.1f} %")
    c[1].metric("Accuracy: SVM", f"{svm['acc_svm'] * 100:.1f} %")
    c[2].metric("False alarm: energy detector", f"{svm['pfa_ed'] * 100:.1f} %")
    c[3].metric("False alarm: SVM", f"{svm['pfa_svm'] * 100:.1f} %")
    st.dataframe(pd.DataFrame(svm["table"]).round(3))
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(svm["cm"], cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, svm["cm"][i, j], ha="center", va="center", color="black" if svm["cm"][i, j] < svm["cm"].max() / 2 else "white")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["free", "occupied"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["free", "occupied"])
    ax.set_xlabel("SVM prediction"); ax.set_ylabel("Truth"); ax.grid(False); ax.set_title("SVM confusion matrix")
    show(fig)

with tabs[3]:
    st.markdown("""
**Signals.** AM, FM and 16-QAM, each about 0.08 of the sampling rate wide, in an 8-channel band with unit-power noise.
SNR is measured inside the channel bandwidth.

**Energy detector.** Mean channel power from a Hann periodogram against a threshold set for the chosen Pfa
(Gaussian approximation, known noise power). **SVM.** Four per-channel features (power, spectral flatness, peak-to-mean,
log-PSD spread). Everything is simulated; with a real SDR, replace `make_scene` by captured IQ and calibrate the noise power.
""")
