import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from common import setup, show, csv_button
from lib import beam as B

setup("Smart Satellite Beamforming & Tracking", "🛰️",
      "Phased-array (URA) beam steering, interference nulling and ML phase prediction along a LEO satellite pass")

with st.sidebar:
    st.header("Array")
    nx = st.slider("Elements along x", min_value=2, max_value=8, value=4)
    ny = st.slider("Elements along y", min_value=2, max_value=8, value=4)
    bits = st.select_slider("Phase-shifter resolution (bits)", options=[2, 3, 4, 5, 6], value=4)
    st.header("Satellite pass")
    h_km = st.slider("Orbit altitude (km)", min_value=400, max_value=1200, value=550, step=50)
    beta = st.slider("Cross-track angle (deg), small = overhead", min_value=0.5, max_value=15.0, value=3.0, step=0.5)
    mask = st.slider("Elevation mask (deg)", min_value=0, max_value=30, value=10)
    snr0 = st.slider("SNR per element at zenith (dB)", min_value=-10, max_value=20, value=10)
    st.header("Interferer (terrestrial)")
    az_i = st.slider("Azimuth (deg)", min_value=0, max_value=359, value=40)
    el_i = st.slider("Elevation (deg)", min_value=0, max_value=60, value=15)
    inr = st.slider("INR per element (dB)", min_value=0, max_value=40, value=20)

pos = B.ura_positions(nx, ny)
t, az, el, rng_km = B.sat_pass(h_km, beta, mask)
if len(t) < 3:
    st.error("The satellite never rises above the elevation mask for these settings. Reduce the cross-track angle or the mask.")
    st.stop()
tr, snr = B.track(pos, az, el, rng_km, h_km, snr0, az_i, el_i, inr, bits)

c = st.columns(5)
c[0].metric("Elements", f"{nx * ny}")
c[1].metric("Pass duration", f"{(t[-1] - t[0]) / 60:.1f} min")
c[2].metric("Max elevation", f"{el.max():.1f} deg")
c[3].metric("Mean beam gain", f"{tr['gain_dbi'].mean():.1f} dBi")
c[4].metric("Mean SINR gain from nulling", f"{(tr['nulling'] - tr['conventional']).mean():.1f} dB")

tabs = st.tabs(["Tracking & SINR", "Beam pattern", "AI phase prediction", "Data & notes"])

with tabs[0]:
    left, right = st.columns([2, 3])
    with left:
        fig = plt.figure(figsize=(4.6, 4.6))
        ax = fig.add_subplot(111, projection="polar")
        ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
        ax.plot(np.radians(az), 90 - el, "c-", lw=2, label="Satellite track")
        ax.plot(np.radians(az[0]), 90 - el[0], "go", label="Rise")
        ax.plot(np.radians(az_i), 90 - el_i, "rx", ms=10, mew=3, label="Interferer")
        ax.set_rlim(0, 90); ax.set_rticks([0, 30, 60, 90]); ax.set_yticklabels(["90", "60", "30", "0"])
        ax.set_title("Sky plot (radius = 90 - elevation)"); ax.legend(loc="lower left", fontsize=7)
        show(fig)
    with right:
        fig, ax = plt.subplots(figsize=(7, 4.4))
        tm = (t - t[0]) / 60
        ax.plot(tm, tr["single"], label="Single element")
        ax.plot(tm, tr["conventional"], label=f"Conventional beam ({bits}-bit)")
        ax.plot(tm, tr["nulling"], label="Null-steering beam", lw=2)
        ax.set_xlabel("Time into pass (min)"); ax.set_ylabel("SINR (dB)"); ax.legend()
        ax.set_title("SINR along the pass")
        show(fig)

with tabs[1]:
    k0 = int(t[len(t) // 2])
    tsel = st.slider("Time (s, 0 = closest approach)", min_value=int(t[0]), max_value=int(t[-1]), value=k0, step=5)
    i = int(np.argmin(np.abs(t - tsel)))
    wc = B.conventional(pos, az[i], el[i], bits)
    wn = B.null_steer(pos, az[i], el[i], az_i, el_i, inr)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for ax, w, name in zip(axs, (wc, wn), ("Conventional", "Null-steering")):
        azg, elg, pm = B.pattern_map(pos, w)
        pm = pm - pm.max() + 10 * np.log10(len(pos)) if name == "Conventional" else pm
        im = ax.imshow(np.clip(pm, -40, None), origin="lower", aspect="auto", extent=[0, 360, 0, 90], cmap="viridis")
        ax.plot(az[i], el[i], "wo", mfc="none", ms=12, mew=2, label="Satellite")
        ax.plot(az_i, el_i, "rx", ms=10, mew=3, label="Interferer")
        ax.set_title(f"{name} pattern (dB)"); ax.set_xlabel("Azimuth (deg)"); ax.set_ylabel("Elevation (deg)")
        ax.legend(loc="upper right", fontsize=7); fig.colorbar(im, ax=ax)
    show(fig)
    st.write(f"At t = {t[i]:.0f} s: satellite az/el = {az[i]:.1f} / {el[i]:.1f} deg, range {rng_km[i]:.0f} km. "
             f"Gain toward the interferer: conventional {tr['int_gain_conv'][i]:.1f} dB, nulling {tr['int_gain_null'][i]:.1f} dB.")

with tabs[2]:
    @st.cache_resource(show_spinner=False)
    def get_mlp(nx_, ny_):
        return B.train_mlp(B.ura_positions(nx_, ny_))

    with st.spinner("Training the MLP (a few seconds)..."):
        mres = get_mlp(nx, ny)
    c = st.columns(2)
    c[0].metric("Mean pointing-gain loss (hold-out)", f"{mres['mean_loss_db']:.3f} dB")
    c[1].metric("95th percentile loss", f"{mres['p95_loss_db']:.3f} dB")
    loss = []
    for k in range(len(t)):
        w = B.mlp_weights(mres["model"], pos, az[k], el[k])
        a_s = B.steer(pos, az[k], el[k])
        loss.append(-20 * np.log10(abs(w.conj() @ a_s) / np.sqrt(len(pos))))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot((t - t[0]) / 60, loss)
    ax.set_xlabel("Time into pass (min)"); ax.set_ylabel("Gain loss vs ideal (dB)"); ax.set_title("MLP-predicted phases along this pass")
    show(fig)
    st.caption("The MLP learns the mapping (az, el) -> element phases from simulated examples and gives the phase-shifter "
               "settings without evaluating the steering equation. It is a demonstration; the closed-form law is exact and cheaper.")

with tabs[3]:
    df = pd.DataFrame({"t_s": t, "azimuth_deg": az, "elevation_deg": el, "range_km": rng_km, "snr_element_db": snr,
                       "sinr_single_db": tr["single"], "sinr_conventional_db": tr["conventional"],
                       "sinr_nulling_db": tr["nulling"], "beam_gain_dbi": tr["gain_dbi"]})
    st.dataframe(df.round(2))
    csv_button(df, "Download pass data (CSV)", "satellite_pass.csv")
    st.markdown("""
**Simulation, not a real tracker.** The pass geometry is computed for a circular orbit and a fixed ground station
(great-circle geometry, no Earth rotation or atmosphere). Real tracking would use TLE/ephemeris data and calibrated hardware.
Null steering uses the MVDR/LCMV weights with perfect knowledge of the interferer direction.
""")
