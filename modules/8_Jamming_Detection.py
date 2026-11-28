import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from common import setup, show
from lib import jam as J
from lib.dsp import N_CH, ch_psd

setup("AI-Based Wireless Jamming Detection & Prevention", "🛡️",
      "Simulated jamming attacks, feature-based detection / classification and alternative-channel recommendation")
st.info("Everything here is a simulation in software. Never transmit real jamming signals.")

with st.sidebar:
    st.header("Scenario")
    kind = st.selectbox("Jammer type", J.CLASSES, index=1)
    snr = st.slider("Link SNR in channel (dB)", min_value=5, max_value=30, value=15)
    jsr = st.slider("Jammer-to-signal ratio (dB)", min_value=0, max_value=20, value=8)
    tgt = st.slider("Target channel", min_value=0, max_value=N_CH - 1, value=3)
    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=7, step=1)

@st.cache_resource(show_spinner=False)
def get_model():
    return J.train()

tabs = st.tabs(["Live detection", "Attack gallery", "Model evaluation", "Notes"])

with tabs[0]:
    rng = np.random.default_rng(int(seed))
    sc = J.make_scene(kind, rng, snr_db=snr, jsr_db=jsr, tgt=tgt)
    res = get_model()
    feat = J.features(sc["x"], sc["tgt"])
    pr = res["model"].predict_proba(feat.reshape(1, -1))[0]
    label = J.CLASSES[int(np.argmax(pr))]
    rep = J.link_report(sc)
    c = st.columns(4)
    c[0].metric("Detected state", label)
    c[1].metric("Jamming probability", f"{(1 - pr[0]) * 100:.0f} %")
    c[2].metric("SINR on target channel", f"{rep['sinr_db']:.1f} dB")
    c[3].metric("Packet loss (approx.)", f"{rep['plr_now'] * 100:.1f} %")
    left, right = st.columns([3, 2])
    with left:
        P = ch_psd(sc["x"], N_CH, J.NFFT)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        fr = (np.arange(J.NFFT) - J.NFFT / 2) / J.NFFT
        ax.plot(fr, 10 * np.log10(P.mean(axis=0)), lw=1)
        ax.axvspan(tgt / N_CH - 0.5, (tgt + 1) / N_CH - 0.5, color="tab:blue", alpha=0.15, label="Target channel")
        ax.set_xlabel("Normalised frequency"); ax.set_ylabel("PSD (dB re noise)"); ax.legend(); ax.set_title("Received spectrum"); show(fig)
    with right:
        fig, ax = plt.subplots(figsize=(4.6, 3.6))
        ax.barh(J.CLASSES, pr * 100); ax.set_xlim(0, 100); ax.set_xlabel("Classifier confidence (%)"); show(fig)
    if label == "Normal":
        st.success("No jamming detected on the target channel.")
    else:
        if label == "Sweep":
            st.warning(f"{label} jamming detected. A sweeping jammer covers the whole band, so switching channel will not help "
                       f"(expected packet loss on Ch{rep['alt']}: {rep['plr_alt'] * 100:.1f} %). Use frequency hopping / spread spectrum.")
        else:
            st.error(f"{label} jamming detected on Ch{tgt}. Recommended action: switch to Ch{rep['alt']} "
                     f"(SINR {rep['sinr_alt_db']:.1f} dB, packet loss {rep['plr_alt'] * 100:.1f} % instead of {rep['plr_now'] * 100:.1f} %).")
    st.dataframe(pd.DataFrame([feat], columns=J.FEATURE_NAMES).round(3))

with tabs[1]:
    fig, axs = plt.subplots(1, 5, figsize=(16, 3.2))
    rg = np.random.default_rng(11)
    for ax, k in zip(axs, J.CLASSES):
        s = J.make_scene(k, rg, snr_db=snr, jsr_db=jsr, tgt=tgt)
        ax.specgram(s["x"], NFFT=256, Fs=1.0, noverlap=128, sides="twosided", cmap="viridis")
        ax.set_title(k); ax.set_xlabel("Time (samples)"); ax.grid(False)
    axs[0].set_ylabel("Frequency (cycles/sample)")
    show(fig)

with tabs[2]:
    res = get_model()
    c = st.columns(2)
    c[0].metric("5-class accuracy (hold-out)", f"{res['acc'] * 100:.1f} %")
    c[1].metric("Jammed vs normal accuracy", f"{res['detect_acc'] * 100:.1f} %")
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(5, 4.2))
        ax.imshow(res["cm"], cmap="Blues")
        for i in range(5):
            for j in range(5):
                ax.text(j, i, res["cm"][i, j], ha="center", va="center", color="black" if res["cm"][i, j] < res["cm"].max() / 2 else "white")
        ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels(J.CLASSES, rotation=30); ax.set_yticklabels(J.CLASSES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.grid(False); show(fig)
    with right:
        imp = pd.Series(res["importance"]).sort_values()
        fig, ax = plt.subplots(figsize=(5, 3.6)); ax.barh(imp.index, imp.values); ax.set_title("Feature importance"); show(fig)
    st.info("Trained on simulated attacks with JSR 0-15 dB and SNR 5-20 dB. Weaker jammers than that are hard to separate from noise, "
            "and real RF environments contain interference the simulator does not model.")

with tabs[3]:
    st.markdown("""
**Jammers.** CW tone, barrage noise (about 0.2 of the band), pulsed noise (15-40 % duty) and a linear sweep across the band.
**Features.** Target-channel excess power, neighbour power, temporal variation of channel energy, spectral flatness,
peak-to-mean, position of the spectral peak over time, band occupancy. **Packet loss.** Approximate QPSK BER from the measured
in-band signal, noise and jammer powers, packet length 200 bits (pulsed jammer averaged over its duty cycle).
""")
