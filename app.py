"""SmartComm AI Lab - entry point.   Run:  streamlit run app.py"""
import sys
import pathlib
import runpy

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import streamlit.components.v1 as components
from common import APP_NAME, APP_TAGLINE, inject_css
from hero3d import hero_html

st.set_page_config(page_title=APP_NAME, page_icon="📡", layout="wide", initial_sidebar_state="expanded")
inject_css()

MODULES = [
    dict(key="patch", icon="📡", short="5G", title="5G Patch Antenna Optimizer", file="1_5G_Patch_Antenna_Optimizer.py",
         color="#0b86d6,#20c9a6", level="Easy", desc="Design a microstrip patch for any band: dimensions, S11, bandwidth, 3D pattern and an ML design assistant."),
    dict(key="sat", icon="🛰️", short="Sat", title="Satellite Beamforming & Tracking", file="2_Satellite_Beamforming_Tracking.py",
         color="#6a5cff,#25b7ff", level="Medium-Hard", desc="URA beam steering along a LEO pass with interference nulling and MLP phase prediction."),
    dict(key="radar", icon="🛸", short="Radar", title="Micro-Drone Detection Radar", file="3_Drone_Micro_Doppler_Radar.py",
         color="#ff6b6b,#ffb347", level="Hard", desc="Micro-Doppler spectrograms and drone / bird / static-object classification."),
    dict(key="cog", icon="📻", short="CR", title="Cognitive Radio Spectrum Sensing", file="4_Cognitive_Radio_Spectrum_Sensing.py",
         color="#20c9a6,#8aff6b", level="Medium", desc="Energy detection vs SVM, Pd/Pfa curves and free-channel recommendation."),
    dict(key="array", icon="🧭", short="Array", title="Array Analyzer", file="5_Array_Analyzer.py",
         color="#ff5fa2,#b69cff", level="Tool", desc="ULA / URA / circular / manual element table, tapers, steering, 2D + 3D patterns, HPBW, SLL, directivity."),
    dict(key="iq", icon="📊", short="IQ", title="IQ Signal Analyzer", file="6_IQ_Signal_Analyzer.py",
         color="#25b7ff,#6a5cff", level="Tool", desc="Spectrum, spectrogram, I/Q plane and power-vs-time of generated or uploaded IQ data."),
    dict(key="mimo", icon="🚗", short="MIMO", title="MIMO & V2X Antenna Switching", file="7_MIMO_V2X_Antenna_Selection.py",
         color="#ffb347,#ff6b6b", level="Medium-Hard", desc="Conformal vs linear vehicle arrays: ECC, coupling and antenna-selection strategies."),
    dict(key="jam", icon="🛡️", short="Jam", title="Jamming Detection & Prevention", file="8_Jamming_Detection.py",
         color="#ff6b6b,#ff5fa2", level="Medium-Hard", desc="Simulated CW / barrage / pulsed / sweep jammers, ML classification and channel switch."),
    dict(key="adapt", icon="📶", short="Adapt", title="Adaptive Smart Antenna", file="9_Adaptive_Smart_Antenna.py",
         color="#8aff6b,#25b7ff", level="Medium-Hard", desc="Conventional, MVDR, LMS and ML-assisted beamforming against an interferer."),
    dict(key="net", icon="🔍", short="Net", title="Network Anomaly Detection", file="10_Network_Anomaly_Detection.py",
         color="#b69cff,#ff5fa2", level="Medium", desc="Isolation-Forest monitoring of KPIs, event grouping and probable-cause classification."),
]
BY_KEY = {m["key"]: m for m in MODULES}

if "page" not in st.session_state:
    st.session_state["page"] = "start"


def go(key):
    st.session_state["page"] = key


page = st.session_state["page"]
if page != "start" and page != "home" and page not in BY_KEY:
    page = st.session_state["page"] = "start"

# ------------------------------------------------------------------ start screen
if page == "start":
    components.html(hero_html(APP_NAME, APP_TAGLINE, ["3D Antenna Patterns", "Beamforming", "Micro-Doppler Radar", "Cognitive Radio",
                                                      "MIMO / V2X", "Jamming Detection", "Machine Learning"]), height=640)
    _, mid, _ = st.columns([2, 1.2, 2])
    with mid:
        st.markdown('<div class="start-btn">', unsafe_allow_html=True)
        st.button("START", key="start", type="primary", on_click=go, args=("home",))
        st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;color:#7fa3cc;margin-top:10px'>10 interactive simulation modules - enter your own parameters and see the results instantly</p>",
                unsafe_allow_html=True)

# ------------------------------------------------------------------ home (icon grid)
elif page == "home":
    st.markdown(f"<h1 style='text-align:center;margin-bottom:0'>{APP_NAME}</h1>"
                "<p style='text-align:center;color:#9fc3e6;margin-top:4px'>Choose a module</p>", unsafe_allow_html=True)
    for i, m in enumerate(MODULES):
        if i % 3 == 0:
            cols = st.columns(3)
        with cols[i % 3]:
            c1, c2 = m["color"].split(",")
            st.markdown(f'<div class="card"><div class="ic" style="background:linear-gradient(135deg,{c1},{c2})">{m["icon"]}</div>'
                        f'<h3>{m["title"]}</h3><p>{m["desc"]}</p><span class="badge">{m["level"]}</span></div>',
                        unsafe_allow_html=True)
            st.button("Open", key=f"open_{m['key']}", on_click=go, args=(m["key"],))
            st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    st.button("Back to start screen", key="to_start", on_click=go, args=("start",))

# ------------------------------------------------------------------ module pages
else:
    cols = st.columns(len(MODULES) + 1)
    cols[0].button("🏠 Home", key="nav_home", on_click=go, args=("home",), help="Back to all modules")
    for c, m in zip(cols[1:], MODULES):
        c.button(f"{m['icon']} {m['short']}", key=f"nav_{m['key']}", on_click=go, args=(m["key"],), help=m["title"],
                 type="primary" if m["key"] == page else "secondary")
    try:
        runpy.run_path(str(ROOT / "modules" / BY_KEY[page]["file"]), run_name="module_page")
    except Exception as exc:        # show the problem inside the app instead of a blank page
        st.error("This module raised an error. Details below.")
        st.exception(exc)
