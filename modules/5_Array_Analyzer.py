import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from common import setup, show, csv_button
from lib import arrays as AR

setup("Array Analyzer", "🧭", "Uniform, circular or fully manual arrays: taper, steering, 2D / 3D patterns, HPBW, sidelobes, directivity")

with st.sidebar:
    st.header("Array")
    kind = st.selectbox("Array type", AR.TYPES, index=1)
    if kind.startswith("Circular"):
        nx = int(st.number_input("Number of elements", min_value=3, max_value=128, value=12, step=1))
        ny, dx, dy = 1, 0.5, 0.5
        radius = float(st.number_input("Radius (wavelengths)", min_value=0.1, max_value=10.0, value=1.0, step=0.1))
    elif kind.startswith("Manual"):
        nx, ny, dx, dy, radius = 4, 4, 0.5, 0.5, 1.0
        st.caption("Edit the element table in the main panel.")
    else:
        nx = int(st.number_input("Elements along x", min_value=1, max_value=32, value=8 if kind.startswith("Linear") else 4, step=1))
        ny = int(st.number_input("Elements along y", min_value=1, max_value=32, value=4, step=1)) if kind.startswith("Rect") else 1
        dx = float(st.number_input("Spacing x (wavelengths)", min_value=0.05, max_value=3.0, value=0.5, step=0.05))
        dy = float(st.number_input("Spacing y (wavelengths)", min_value=0.05, max_value=3.0, value=0.5, step=0.05))
        radius = 1.0
    taper = st.selectbox("Amplitude taper", AR.TAPERS, index=0)
    sll = float(st.number_input("Taper sidelobe level (dB)", min_value=20.0, max_value=60.0, value=30.0, step=1.0))
    st.header("Steering")
    th0 = float(st.number_input("Scan angle theta from broadside (deg)", min_value=0.0, max_value=80.0, value=0.0, step=1.0))
    ph0 = float(st.number_input("Scan direction phi (deg)", min_value=0.0, max_value=359.0, value=0.0, step=1.0))
    st.header("Element")
    elem = st.selectbox("Element pattern", AR.ELEMENTS, index=1)
    q = float(st.number_input("Cosine exponent q (E ~ cos^q theta)", min_value=0.0, max_value=4.0, value=1.0, step=0.25))
    fghz = float(st.number_input("Frequency (GHz), for physical sizes", min_value=0.1, max_value=100.0, value=3.5, step=0.1))

# ---- element table (geometry + weights), editable by hand
if kind.startswith("Manual"):
    base = pd.DataFrame({"x_lambda": [-0.75, -0.25, 0.25, 0.75], "y_lambda": [0.0] * 4, "amplitude": [1.0] * 4, "phase_deg": [0.0] * 4})
    sig = "manual"
else:
    pos0 = AR.geometry(kind, nx, ny, dx, dy, radius)
    base = pd.DataFrame({"x_lambda": pos0[:, 0], "y_lambda": pos0[:, 1], "amplitude": AR.amplitudes(kind, nx, ny, taper, sll),
                         "phase_deg": np.zeros(len(pos0))})
    sig = f"{kind}-{nx}-{ny}-{dx}-{dy}-{radius}-{taper}-{sll}"
use_table = kind.startswith("Manual") or st.checkbox("Edit element positions / amplitudes / phases manually", value=False)
if use_table:
    st.subheader("Element table")
    st.caption("Add or delete rows, change x/y (in wavelengths), amplitude and an extra phase (deg). Steering is applied on top.")
    tbl = st.data_editor(base.round(4), num_rows="dynamic", key=f"elements_{abs(hash(sig))}")
    tbl = tbl.apply(pd.to_numeric, errors="coerce").dropna()
else:
    tbl = base
if len(tbl) < 1 or len(tbl) > 400:
    st.error("Use between 1 and 400 elements.")
    st.stop()
if (tbl["amplitude"] < 0).any() or not np.isfinite(tbl.values).all() or tbl["amplitude"].sum() == 0:
    st.error("Amplitudes must be non-negative numbers and not all zero.")
    st.stop()
pos = tbl[["x_lambda", "y_lambda"]].values
amp, phs = tbl["amplitude"].values, tbl["phase_deg"].values
warn = AR.grating_warning(kind, dx, dy, th0)
if warn:
    st.warning(warn)

res = AR.analyse(pos, amp, phs, th0, ph0, elem, q)
ch = res["ch"]
lam_mm = 299.792458 / fghz
span = (np.ptp(pos[:, 0]) if len(pos) > 1 else 0.0, np.ptp(pos[:, 1]) if len(pos) > 1 else 0.0)
fmt = lambda v, u="deg": "n/a" if not np.isfinite(v) else f"{v:.1f} {u}"

tabs = st.tabs(["Analyzer", "Scan sweep", "Export"])
with tabs[0]:
    c = st.columns(6)
    c[0].metric("Elements", f"{len(tbl)}")
    c[1].metric("Directivity", f"{ch['D_dbi']:.2f} dBi")
    c[2].metric("Peak direction", f"{ch['peak_theta']:.0f} / {ch['peak_phi']:.0f} deg")
    c[3].metric("HPBW (cut 1)", fmt(ch["hpbw_1"]))
    c[4].metric("HPBW (cut 2)", fmt(ch["hpbw_2"]))
    c[5].metric("Sidelobe level", fmt(min([v for v in (ch["sll_1"], ch["sll_2"]) if np.isfinite(v)] or [np.nan]), "dB"))
    st.caption(f"Span: {span[0]:.2f} x {span[1]:.2f} lambda = {span[0] * lam_mm:.0f} x {span[1] * lam_mm:.0f} mm at {fghz:g} GHz "
               f"(lambda = {lam_mm:.1f} mm). Cut 1: {res['kind1']}.  Cut 2: {res['kind2']}.")
    g1, g2, g3 = st.columns([1, 1.2, 1.2])
    with g1:
        fig, ax = plt.subplots(figsize=(4.4, 4.2))
        sc = ax.scatter(pos[:, 0], pos[:, 1], c=amp, cmap="viridis", s=90, edgecolors="white", linewidths=0.6)
        fig.colorbar(sc, ax=ax, label="Amplitude")
        ax.set_aspect("equal"); ax.set_xlabel("x (lambda)"); ax.set_ylabel("y (lambda)"); ax.set_title("Array geometry"); show(fig)
    with g2:
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        ax.plot(*res["cut1"], lw=2, label="Cut 1")
        ax.plot(*res["cut2"], lw=2, label="Cut 2")
        ax.set_ylim(-60, 3); ax.set_xlabel("Angle (deg)"); ax.set_ylabel("Normalised pattern (dB)"); ax.legend()
        ax.set_title("Principal cuts"); show(fig)
    with g3:
        vs = st.slider("3D view elevation", min_value=5, max_value=85, value=25)
        va = st.slider("3D view azimuth", min_value=-180, max_value=180, value=-55)
        step = 3
        th, ph, db = res["th"][::step], res["ph"][::step], res["db"][::step, ::step]
        if elem.startswith("Cosine"):
            keep = th <= np.pi / 2 + 1e-9
            th, db = th[keep], db[keep]
        rng_db = 40.0
        r = np.clip((db + rng_db) / rng_db, 0, 1)
        TH, PH = np.meshgrid(th, ph, indexing="ij")
        fig = plt.figure(figsize=(5.2, 4.6))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(r * np.sin(TH) * np.cos(PH), r * np.sin(TH) * np.sin(PH), r * np.cos(TH),
                        facecolors=plt.cm.jet(r), linewidth=0, antialiased=False, shade=False)
        ax.view_init(elev=vs, azim=va); ax.set_box_aspect((1, 1, 0.8)); ax.set_title("3D pattern (40 dB range)")
        show(fig)

with tabs[1]:
    st.write("Elevation-plane scan (phi fixed to the scan direction). Shows scan loss and beam broadening of the current array.")
    smax = st.slider("Maximum scan angle (deg)", min_value=10, max_value=80, value=60, step=5)
    sw = AR.scan_sweep(pos, amp, phs, elem, q, ph0, list(range(0, smax + 1, 5)))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    axs[0].plot(sw["scan_deg"], sw["relative_peak_db"], "o-"); axs[0].set_xlabel("Scan angle (deg)"); axs[0].set_ylabel("Peak vs broadside (dB)")
    axs[1].plot(sw["scan_deg"], sw["hpbw_deg"], "o-"); axs[1].set_xlabel("Scan angle (deg)"); axs[1].set_ylabel("HPBW (deg)")
    show(fig)
    st.dataframe(sw.round(2))

with tabs[2]:
    st.dataframe(tbl.round(4))
    csv_button(tbl, "Download element table (CSV)", "array_elements.csv")
    a1, c1 = res["cut1"]; a2, c2 = res["cut2"]
    csv_button(pd.DataFrame({"angle_cut1_deg": a1, "cut1_db": c1}), "Download cut 1 (CSV)", "pattern_cut1.csv")
    st.markdown("Edit the table above, press Enter, and every plot and number recomputes. "
                "Conventions: elements in the x-y plane, broadside = +z, theta measured from +z, weights = amplitude x taper x steering phase.")
