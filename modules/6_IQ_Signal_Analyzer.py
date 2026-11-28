import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import signal as sg
from common import setup, show
from lib.dsp import modulate, cn

setup("IQ Signal Analyzer", "📊", "Spectrum, spectrogram, I/Q plane and power-vs-time of generated or uploaded IQ recordings")

KINDS = ["QAM (16)", "QPSK", "AM", "FM", "CW tone", "LFM chirp (radar)"]
with st.sidebar:
    st.header("Source")
    src = st.radio("IQ data", ["Generate", "Upload CSV"], index=0)
    fs_mhz = float(st.number_input("Sample rate (MHz)", min_value=0.001, max_value=1000.0, value=40.0, step=1.0))
    fc_mhz = float(st.number_input("Centre frequency (MHz)", min_value=0.0, max_value=100000.0, value=2400.0, step=10.0))
    if src == "Generate":
        kind = st.selectbox("Signal", KINDS, index=5)
        bw = st.slider("Bandwidth (fraction of sample rate)", min_value=0.02, max_value=0.4, value=0.2, step=0.01)
        off = st.slider("Frequency offset (fraction of sample rate)", min_value=-0.4, max_value=0.4, value=0.0, step=0.01)
        snr = st.slider("SNR (dB)", min_value=-10, max_value=50, value=25)
        n = st.select_slider("Samples", options=[4096, 8192, 16384, 32768, 65536], value=16384)
        seed = st.number_input("Random seed", min_value=0, max_value=9999, value=1, step=1)
    nper = st.select_slider("FFT size", options=[128, 256, 512, 1024, 2048], value=512)

fs = fs_mhz * 1e6
x = None
if src == "Generate":
    rng = np.random.default_rng(int(seed))
    t = np.arange(n)
    if kind == "CW tone":
        s = np.exp(2j * np.pi * off * t)
    elif kind.startswith("LFM"):
        s = np.exp(1j * np.pi * (bw / n) * (t - n / 2) ** 2) * np.exp(2j * np.pi * off * t)
    else:
        s = modulate({"QAM (16)": "QAM"}.get(kind, kind), n, max(bw, 0.03), rng, off)
    x = s + cn(n, 10 ** (-snr / 10), rng)
else:
    up = st.file_uploader("CSV with I and Q columns (or one real column)", type=["csv"])
    if up is None:
        st.info("Upload a CSV, or switch the source to Generate.")
        st.stop()
    try:
        arr = pd.read_csv(up, header=None).apply(pd.to_numeric, errors="coerce").dropna().values
        if arr.shape[1] >= 2:
            x = arr[:, 0] + 1j * arr[:, 1]
        else:
            x = arr[:, 0].astype(complex)
    except Exception as exc:
        st.error(f"Could not read the file: {exc}")
        st.stop()
    if len(x) < 4 * nper:
        st.error(f"Need at least {4 * nper} samples for FFT size {nper}.")
        st.stop()

# ---- analysis
f, Pxx = sg.welch(x, fs, nperseg=nper, return_onesided=False, detrend=False)
f, Pxx = np.fft.fftshift(f), np.fft.fftshift(Pxx)
Pdb = 10 * np.log10(Pxx / Pxx.max() + 1e-12)
floor = np.median(Pxx)
tot = Pxx.sum()
cum = np.cumsum(Pxx) / tot
obw = f[min(np.searchsorted(cum, 0.995), len(f) - 1)] - f[min(np.searchsorted(cum, 0.005), len(f) - 1)]
sig_pw = np.sum(np.clip(Pxx - floor, 0, None))
snr_est = 10 * np.log10(sig_pw / (floor * len(Pxx))) if sig_pw > 0 else float("nan")
pw = np.abs(x) ** 2
papr = 10 * np.log10(pw.max() / pw.mean())
fpk = f[int(np.argmax(Pxx))]

tabs = st.tabs(["Analyzer", "Details"])
with tabs[0]:
    c = st.columns(5)
    c[0].metric("Peak frequency", f"{(fc_mhz + fpk / 1e6):.3f} MHz")
    c[1].metric("Occupied BW (99%)", f"{obw / 1e6:.2f} MHz")
    c[2].metric("Est. SNR", f"{snr_est:.1f} dB")
    c[3].metric("PAPR", f"{papr:.1f} dB")
    c[4].metric("Duration", f"{len(x) / fs * 1e3:.3f} ms")
    left, right = st.columns([3, 2])
    with left:
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(fc_mhz + f / 1e6, Pdb, lw=1)
        ax.axhline(10 * np.log10(floor / Pxx.max()), color="gray", ls="--", lw=1, label="Noise floor (median)")
        ax.set_xlabel("Frequency (MHz)"); ax.set_ylabel("PSD (dB re peak)"); ax.set_ylim(-100, 3); ax.legend(); ax.set_title("Spectrum")
        show(fig)
    with right:
        fig, ax = plt.subplots(figsize=(4.4, 3.5))
        if src == "Generate" and kind in ("QAM (16)", "QPSK"):
            sps = max(2, int(round(1 / max(bw, 0.03))))
            idx = np.arange(sps // 2, len(x), sps)
            xs = x[idx] * np.exp(-2j * np.pi * off * idx)
            ttl = "I/Q plane (symbol-rate samples)"
        else:
            xs, ttl = x[:4000], "I/Q plane"
        ax.scatter(xs.real, xs.imag, s=4, alpha=0.6)
        ax.set_aspect("equal"); ax.set_xlabel("I"); ax.set_ylabel("Q"); ax.set_title(ttl); show(fig)
    left, right = st.columns([3, 2])
    with left:
        ff, tt, S = sg.spectrogram(x, fs, window="hann", nperseg=nper, noverlap=nper * 3 // 4, return_onesided=False)
        ff, S = np.fft.fftshift(ff), np.fft.fftshift(S, axes=0)
        fig, ax = plt.subplots(figsize=(8, 3.8))
        im = ax.pcolormesh(fc_mhz + ff / 1e6, tt * 1e3, 10 * np.log10(S.T / S.max() + 1e-12), shading="auto", vmin=-90, vmax=0, cmap="jet")
        ax.set_xlabel("Frequency (MHz)"); ax.set_ylabel("Time (ms)"); ax.set_title("Spectrogram"); fig.colorbar(im, ax=ax, label="dB"); show(fig)
    with right:
        w = max(8, len(x) // 400)
        pdb = 10 * np.log10(np.convolve(pw, np.ones(w) / w, mode="valid") / pw.mean() + 1e-12)
        fig, ax = plt.subplots(figsize=(4.4, 3.8))
        ax.plot(np.arange(len(pdb)) / fs * 1e3, pdb)
        ax.set_xlabel("Time (ms)"); ax.set_ylabel("Power (dB re mean)"); ax.set_title("Power vs time"); show(fig)

with tabs[1]:
    st.markdown("""
Spectrum: Welch PSD with a Hann window. Occupied bandwidth is the span containing 99% of the power. The SNR estimate
subtracts the median PSD (noise floor) and integrates what remains, so it is reliable only when the signal occupies less than half
of the band. For uploaded files, enter the correct sample rate in the sidebar; frequencies are shown relative to the centre frequency.
""")
