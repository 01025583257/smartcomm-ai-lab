import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from common import setup, show, csv_button
from lib import patch as P

setup("AI-Driven 5G Patch Antenna Optimizer", "📡",
      "Microstrip patch design (transmission-line + cavity model) with a machine-learning design assistant")

BANDS = {"5G n78 (3.5 GHz)": 3.5, "5G n257 (28 GHz)": 28.0, "Wi-Fi 2.4 GHz": 2.4, "Wi-Fi 5.8 GHz": 5.8, "Custom": None}
SUBS = {"Rogers RT/duroid 5880 (er 2.2)": 2.2, "Rogers RO4003C (er 3.55)": 3.55, "FR-4 (er 4.4)": 4.4,
        "Rogers RO3010 (er 10.2)": 10.2, "Custom": None}

with st.sidebar:
    st.header("Design inputs")
    band = st.selectbox("Band", list(BANDS), index=0)
    f0 = BANDS[band] if BANDS[band] else st.number_input("Frequency (GHz)", min_value=1.0, max_value=40.0, value=3.5, step=0.1)
    sub = st.selectbox("Substrate", list(SUBS), index=0)
    er = SUBS[sub] if SUBS[sub] else st.number_input("Relative permittivity er", min_value=1.5, max_value=12.0, value=4.4, step=0.1)
    h_mm = st.slider("Substrate height h (mm)", min_value=0.1, max_value=3.2, value=0.8, step=0.05)
    eff = st.slider("Radiation efficiency", min_value=0.3, max_value=1.0, value=0.85, step=0.05)
    z0 = st.number_input("Feed impedance Z0 (ohm)", min_value=25.0, max_value=100.0, value=50.0, step=5.0)

try:
    a = P.analyse(f0 * 1e9, er, h_mm * 1e-3, z0, eff)
except ValueError as exc:
    st.error(str(exc))
    st.stop()
d = a["d"]
if not a["valid"]:
    st.warning("h/lambda0 is outside 0.002 - 0.06: the thin-substrate formulas become inaccurate. "
               "Use a full-wave tool (e.g. MATLAB Antenna Toolbox) to confirm this design.")

tabs = st.tabs(["Design & S11", "Radiation pattern", "AI optimizer", "Your own dataset (MATLAB/CST)", "Notes"])


def box(ax, x, y, z, dx, dy, dz, color, alpha=1.0):
    v = np.array([[x, y, z], [x + dx, y, z], [x + dx, y + dy, z], [x, y + dy, z],
                  [x, y, z + dz], [x + dx, y, z + dz], [x + dx, y + dy, z + dz], [x, y + dy, z + dz]])
    faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]]
    ax.add_collection3d(Poly3DCollection([v[i] for i in faces], facecolor=color, edgecolor="white", alpha=alpha, linewidths=0.3))


with tabs[0]:
    c = st.columns(6)
    c[0].metric("Width W", f"{d['W'] * 1e3:.2f} mm")
    c[1].metric("Length L", f"{d['L'] * 1e3:.2f} mm")
    c[2].metric("Inset depth y0", f"{a['y0'] * 1e3:.2f} mm")
    c[3].metric("-10 dB bandwidth", f"{a['bw10'] * 100:.2f} %")
    c[4].metric("Directivity", f"{a['D_dbi']:.2f} dBi")
    c[5].metric("Gain (with efficiency)", f"{a['gain_dbi']:.2f} dBi")
    left, right = st.columns([3, 2])
    with left:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.plot(a["f"] / 1e9, a["s11"], lw=2)
        ax.axhline(-10, color="r", ls="--", lw=1, label="-10 dB")
        ax.axvline(f0, color="gray", ls=":", lw=1)
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel("|S11| (dB)")
        ax.set_ylim(-45, 2)
        ax.set_title(f"Return loss, resonance {f0:g} GHz")
        ax.legend()
        show(fig)
    with right:
        marg = max(6 * h_mm, 2.0)
        Lg, Wg, Lp, Wp = d["L"] * 1e3 + 2 * marg, d["W"] * 1e3 + 2 * marg, d["L"] * 1e3, d["W"] * 1e3
        fig = plt.figure(figsize=(5, 3.8))
        ax = fig.add_subplot(111, projection="3d")
        box(ax, 0, 0, -0.035, Lg, Wg, 0.035, "#b87333")
        box(ax, 0, 0, 0, Lg, Wg, h_mm, "#8fbc8f", 0.55)
        box(ax, marg, marg, h_mm, Lp, Wp, 0.035, "#d4af37")
        ax.scatter([marg + a["y0"] * 1e3], [Wg / 2], [h_mm + 0.04], color="red", s=20)
        ax.set_xlim(0, Lg); ax.set_ylim(0, Wg); ax.set_zlim(-0.1, max(h_mm * 3, 1.0))
        ax.set_box_aspect((Lg, Wg, 0.3 * max(Lg, Wg)))
        ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_title("Patch geometry (height exaggerated)")
        show(fig)
    st.dataframe(pd.DataFrame({"Parameter": ["Effective permittivity", "Fringing extension dL (mm)", "Effective length Le (mm)",
                                             "Edge resistance (ohm)", "Input resistance at feed (ohm)", "Fractional BW (VSWR<2)",
                                             "Min |S11| (dB)", "h / lambda0"],
                               "Value": [f"{d['eeff']:.3f}", f"{d['dL'] * 1e3:.3f}", f"{d['Le'] * 1e3:.3f}", f"{a['R_edge']:.1f}",
                                         f"{a['r_in']:.1f}", f"{a['bw_frac'] * 100:.2f} %", f"{a['s11_min']:.1f}",
                                         f"{h_mm * 1e-3 / (P.C0 / (f0 * 1e9)):.4f}"]}))

with tabs[1]:
    ang, e_cut, h_cut = P.cuts(a["th"], a["ph"], a["a2"])
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(ang, e_cut, label="E-plane (phi = 0)", lw=2)
        ax.plot(ang, h_cut, label="H-plane (phi = 90)", lw=2)
        ax.set_ylim(-40, 2); ax.set_xlim(-90, 90)
        ax.set_xlabel("theta (deg)"); ax.set_ylabel("Normalised pattern (dB)"); ax.legend()
        ax.set_title("Pattern cuts")
        show(fig)
    with right:
        th, ph, a2 = a["th"][::2], a["ph"][::2], a["a2"][::2, ::2]
        db = 10 * np.log10(np.maximum(a2 / a["a2"].max(), 1e-3))
        r = np.clip((db + 30) / 30, 0, 1)
        TH, PH = np.meshgrid(th, ph, indexing="ij")
        fig = plt.figure(figsize=(5, 4))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(r * np.sin(TH) * np.cos(PH), r * np.sin(TH) * np.sin(PH), r * np.cos(TH),
                        facecolors=plt.cm.viridis(r), linewidth=0, antialiased=False, shade=False)
        ax.set_box_aspect((1, 1, 0.6)); ax.set_title("3D pattern (30 dB dynamic range)")
        show(fig)
    st.caption("Cavity-model pattern of the upper half space (infinite ground plane). "
               "Use a full-wave simulator for finite-ground and feed effects.")

with tabs[2]:
    n_data = st.slider("Training samples", min_value=500, max_value=10000, value=3000, step=500)

    @st.cache_resource(show_spinner=False)
    def get_model(n, seed=0):
        df = P.make_dataset(n, seed)
        return df, P.train_model(df)

    with st.spinner("Generating dataset and training the model..."):
        df_syn, res = get_model(n_data)
    m = st.columns(4)
    m[0].metric("MAPE width", f"{res['mape_w']:.3f} %")
    m[1].metric("MAPE length", f"{res['mape_l']:.3f} %")
    m[2].metric("R2 width", f"{res['r2_w']:.5f}")
    m[3].metric("R2 length", f"{res['r2_l']:.5f}")
    in_domain = 2 <= f0 <= 30 and 2.2 <= er <= 10.2 and a["valid"]
    if in_domain:
        w_ml, l_ml = P.predict(res["model"], f0, er, h_mm)
        st.dataframe(pd.DataFrame({"": ["Width W (mm)", "Length L (mm)"],
                                   "Analytical": [d["W"] * 1e3, d["L"] * 1e3], "ML prediction": [w_ml, l_ml],
                                   "Error %": [100 * (w_ml / (d["W"] * 1e3) - 1), 100 * (l_ml / (d["L"] * 1e3) - 1)]}).round(3))
    else:
        st.info("Current inputs are outside the ML training domain (2-30 GHz, er 2.2-10.2, valid h/lambda0).")
    st.subheader("Substrate-height sweep")
    sw = P.sweep_height(f0 * 1e9, er, np.arange(0.25, 3.26, 0.25), eff)
    sw["h_over_lambda"] = sw["h_mm"] * 1e-3 / (P.C0 / (f0 * 1e9))
    ok = sw[sw["valid"] & (sw["h_over_lambda"] <= 0.05)]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(sw["h_mm"], sw["BW_pct"], "o-")
    ax.set_xlabel("h (mm)"); ax.set_ylabel("-10 dB bandwidth (%)")
    show(fig)
    if len(ok):
        best = ok.loc[ok["BW_pct"].idxmax()]
        st.success(f"Widest bandwidth within the model's validity range (h/lambda0 <= 0.05): h = {best['h_mm']:.2f} mm "
                   f"-> BW {best['BW_pct']:.2f} %, W = {best['W_mm']:.2f} mm, L = {best['L_mm']:.2f} mm.")
    else:
        st.warning("No height in the sweep stays inside the validity range for these inputs.")
    st.dataframe(sw.round(3))
    csv_button(df_syn, "Download training dataset (CSV)", "patch_dataset.csv")

with tabs[3]:
    st.write("Upload a CSV exported from MATLAB Antenna Toolbox / CST / HFSS with columns "
             "`f_ghz, er, h_mm, w_mm, l_mm` (one row per optimised design). The model is retrained on your data.")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        try:
            dfu = pd.read_csv(up)
            need = ["f_ghz", "er", "h_mm", "w_mm", "l_mm"]
            if not set(need).issubset(dfu.columns):
                st.error(f"Missing columns: {sorted(set(need) - set(dfu.columns))}")
            elif len(dfu) < 30:
                st.error("Please provide at least 30 rows.")
            else:
                dfu = dfu[need].dropna()
                ru = P.train_model(dfu)
                st.success(f"Trained on {len(dfu)} rows.")
                c = st.columns(4)
                c[0].metric("MAPE width", f"{ru['mape_w']:.2f} %"); c[1].metric("MAPE length", f"{ru['mape_l']:.2f} %")
                c[2].metric("R2 width", f"{ru['r2_w']:.3f}"); c[3].metric("R2 length", f"{ru['r2_l']:.3f}")
                wu, lu = P.predict(ru["model"], f0, er, h_mm)
                st.write(f"Prediction for the current inputs: **W = {wu:.2f} mm, L = {lu:.2f} mm**")
        except Exception as exc:
            st.error(f"Could not read the file: {exc}")

with tabs[4]:
    st.markdown("""
**Model.** Width, effective permittivity, fringing extension and length follow the standard transmission-line design equations.
Edge resistance, inset-feed depth and bandwidth use common closed-form approximations; S11 is a single-resonance RLC model
whose Q comes from the bandwidth formula; the pattern is the two-slot cavity model.

**Limits.** This is a fast analytical design aid, not a full-wave solver: surface waves, finite ground, feed inductance and
coupling are ignored. Always verify the final geometry in MATLAB Antenna Toolbox / CST / HFSS, and train the ML model on
those results using the dataset tab.
""")
