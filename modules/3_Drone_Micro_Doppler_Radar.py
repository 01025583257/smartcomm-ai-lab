import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from common import setup, show
from lib import radar as R

setup("AI Radar for Micro-Drone Detection", "🛸",
      "Micro-Doppler simulation, spectrogram features and drone / bird / static-object classification")

BANDS = {"C-band 5.8 GHz": 5.8e9, "X-band 10 GHz": 10e9, "K-band 24 GHz": 24e9}
with st.sidebar:
    st.header("Radar")
    band = st.selectbox("Carrier", list(BANDS), index=1)
    fs = st.select_slider("Sample rate (Hz)", options=[12000, 16000, 24000], value=12000)
    lam = 3e8 / BANDS[band]
    st.caption(f"Wavelength {lam * 100:.1f} cm; unambiguous Doppler +-{fs / 2:.0f} Hz "
               f"= +-{fs / 2 * lam / 2:.0f} m/s radial speed")

@st.cache_resource(show_spinner=False)
def get_model(fs_, lam_):
    return R.train(fs_, lam_)

tabs = st.tabs(["Signal simulator", "Train & evaluate", "Classify", "Notes"])

with tabs[0]:
    c = st.columns(3)
    kind = c[0].selectbox("Target", R.CLASSES)
    snr = c[1].slider("SNR (dB)", min_value=-5, max_value=25, value=15)
    seed = c[2].number_input("Random seed", min_value=0, max_value=9999, value=1, step=1)
    x = R.synth(kind, np.random.default_rng(int(seed)), fs, 0.4, lam, snr)
    f, tt, S = R.spectrogram(x, fs)
    left, right = st.columns([2, 3])
    with left:
        fig, ax = plt.subplots(figsize=(5, 3.8))
        n = int(0.05 * fs)
        ax.plot(np.arange(n) / fs * 1e3, x.real[:n], lw=0.8, label="I")
        ax.plot(np.arange(n) / fs * 1e3, x.imag[:n], lw=0.8, label="Q")
        ax.set_xlabel("Time (ms)"); ax.set_ylabel("Amplitude"); ax.legend(); ax.set_title("I/Q (first 50 ms)")
        show(fig)
    with right:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        db = 10 * np.log10(S / S.max() + 1e-9)
        im = ax.pcolormesh(tt, f, db, shading="auto", vmin=-50, vmax=0, cmap="jet")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Doppler (Hz)"); ax.set_title(f"Micro-Doppler spectrogram - {kind}")
        fig.colorbar(im, ax=ax, label="dB")
        show(fig)
    st.write("Features:", pd.DataFrame([R.features(f, tt, S)], columns=R.FEATURE_NAMES).round(3))

with tabs[1]:
    with st.spinner("Simulating 750 signals and training the classifier..."):
        res = get_model(fs, lam)
    c = st.columns(4)
    c[0].metric("Hold-out accuracy", f"{res['acc'] * 100:.1f} %")
    for col, (name, v) in zip(c[1:], res["acc_by_snr"]):
        col.metric(f"Accuracy, SNR {name}", f"{v * 100:.1f} %")
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ax.imshow(res["cm"], cmap="Blues")
        ax.set_xticks(range(3)); ax.set_xticklabels(R.CLASSES, rotation=20); ax.set_yticks(range(3)); ax.set_yticklabels(R.CLASSES)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, res["cm"][i, j], ha="center", va="center", color="black" if res["cm"][i, j] < res["cm"].max() / 2 else "white")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion matrix"); ax.grid(False)
        show(fig)
    with right:
        rep = pd.DataFrame(res["report"]).T.loc[R.CLASSES, ["precision", "recall", "f1-score", "support"]].round(3)
        st.dataframe(rep)
        imp = pd.Series(res["importance"]).sort_values()
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.barh(imp.index, imp.values); ax.set_title("Feature importance"); show(fig)
    st.info("These scores come from a physics-based simulator, where the classes are cleaner than in real radar data. "
            "Expect lower accuracy on measured data; retrain with your own labelled recordings for real use.")

with tabs[2]:
    res = get_model(fs, lam)
    st.write("Classify a generated signal or upload a CSV of complex baseband samples "
             f"(columns I,Q or a single real column) sampled at {fs} Hz, at least 0.2 s long.")
    up = st.file_uploader("IQ CSV", type=["csv"])
    sig = None
    if up is not None:
        try:
            raw = pd.read_csv(up, header=None).apply(pd.to_numeric, errors="coerce").dropna()
            arr = raw.values
            sig = arr[:, 0] + 1j * arr[:, 1] if arr.shape[1] >= 2 else arr[:, 0].astype(complex)
            if len(sig) < 2 * 256 + 512:
                st.error("Signal too short."); sig = None
        except Exception as exc:
            st.error(f"Could not read the file: {exc}")
    else:
        c = st.columns(2)
        k2 = c[0].selectbox("Generate", R.CLASSES, key="gen_kind")
        s2 = c[1].slider("SNR (dB)", min_value=-5, max_value=25, value=10, key="gen_snr")
        sig = R.synth(k2, np.random.default_rng(np.random.randint(0, 10 ** 6)), fs, 0.4, lam, s2)
    if sig is not None:
        label, pr = R.classify(res, sig)
        st.subheader(f"Prediction: {label}")
        fig, ax = plt.subplots(figsize=(5, 2.6))
        ax.bar(R.CLASSES, pr * 100); ax.set_ylabel("Confidence (%)"); ax.set_ylim(0, 100); show(fig)
        if label == "Drone":
            st.warning("ALERT: rotor-blade micro-Doppler signature detected.")

with tabs[3]:
    st.markdown("""
**Model.** Each target is a sum of point scatterers, `s(t) = sum a_i exp(j 4 pi r_i(t) / lambda)`:
a drone has a fuselage plus fast rotating blades (blade-flash Doppler up to several kHz), a bird has slow wing-beat
modulation (a few Hz) and a static object has almost no Doppler. Spectrograms use a 256-point Hann STFT.

**Classifier.** Ten hand-crafted spectrogram features (Doppler spread, modulation frequency, zero-Doppler energy, ...) feed a
Random Forest. You can replace it with a CNN on the spectrogram images (TensorFlow/PyTorch) using `lib/radar.py:spectrogram`.
Do not use ordinary images instead of radar spectrograms.
""")
