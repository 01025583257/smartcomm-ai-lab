"""Theme, header and plotting helpers shared by all modules."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

APP_NAME = "SmartComm AI Lab"
APP_TAGLINE = "Antennas  |  Radar  |  Wireless AI  |  Simulation Suite"

_RC = {"figure.facecolor": "#0b1426", "savefig.facecolor": "#0b1426", "axes.facecolor": "#0f1b33",
       "axes.edgecolor": "#2c4a75", "axes.labelcolor": "#cfe3ff", "axes.titlecolor": "#eaf4ff", "text.color": "#e6f0ff",
       "xtick.color": "#a9c4e8", "ytick.color": "#a9c4e8", "grid.color": "#2a4268", "axes.grid": True, "grid.alpha": 0.45,
       "legend.facecolor": "#0f1b33", "legend.edgecolor": "#2c4a75", "figure.dpi": 110, "axes.spines.top": False,
       "axes.spines.right": False, "axes.prop_cycle": matplotlib.cycler(
           color=["#4cc9ff", "#ffb347", "#8affc1", "#ff6b9d", "#b69cff", "#f4e04d"]),
       "axes3d.xaxis.panecolor": (0.06, 0.11, 0.2, 0.8), "axes3d.yaxis.panecolor": (0.06, 0.11, 0.2, 0.8),
       "axes3d.zaxis.panecolor": (0.06, 0.11, 0.2, 0.8)}
for _k, _v in _RC.items():
    try:
        plt.rcParams[_k] = _v
    except KeyError:      # older Matplotlib without some 3D keys
        pass

CSS = """
<style>
.stApp{background:radial-gradient(1200px 600px at 15% -10%,#14305c 0%,rgba(6,11,24,0) 60%),#060b18;color:#e6edf7}
[data-testid="stHeader"]{background:rgba(6,11,24,.6)}
#MainMenu,footer{visibility:hidden}
h1,h2,h3,h4{color:#eaf4ff;letter-spacing:.3px}
[data-testid="stSidebar"]{background:#0a1226;border-right:1px solid #1d3a63}
[data-testid="stSidebar"] label,[data-testid="stSidebar"] p,[data-testid="stSidebar"] span{color:#d5e6fb}
/* readable inputs */
input,textarea,[data-baseweb="input"] input,[data-baseweb="select"] *{color:#f4f9ff !important;font-weight:500}
[data-baseweb="input"],[data-baseweb="select"]>div,[data-baseweb="textarea"]{background:#0e1c38 !important;border-color:#2b5083 !important}
[data-baseweb="popover"] *{color:#f4f9ff}
[data-baseweb="menu"],[data-baseweb="popover"] ul{background:#0e1c38 !important}
label,[data-testid="stWidgetLabel"] p{color:#cfe3ff !important;font-weight:600}
/* buttons */
.stButton>button{width:100%;border-radius:10px;border:1px solid #2d6da3;background:#0f2447;color:#eaf6ff;font-weight:600;
transition:all .15s}
.stButton>button:hover{border-color:#4cc9ff;box-shadow:0 0 14px rgba(76,201,255,.45);color:#fff}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{background:linear-gradient(90deg,#0b86d6,#20c9a6);
border:none;color:#fff}
.start-btn .stButton>button{height:64px;font-size:24px;letter-spacing:6px;border-radius:40px;
box-shadow:0 0 28px rgba(32,201,166,.45)}
/* metrics, tabs, tables */
[data-testid="stMetric"]{background:linear-gradient(160deg,#0f2142,#0b1730);border:1px solid #21457a;border-radius:12px;padding:10px 14px}
[data-testid="stMetricValue"]{color:#6fe3ff}
[data-testid="stMetricLabel"] p{color:#9fc3e6 !important;font-weight:500}
.stTabs [data-baseweb="tab-list"]{gap:6px}
.stTabs [data-baseweb="tab"]{background:#0d1b36;border-radius:10px 10px 0 0;padding:8px 16px;color:#a9c4e8}
.stTabs [aria-selected="true"]{background:#14305c;color:#fff}
[data-testid="stImage"] img,[data-testid="stImageContainer"] img{border-radius:12px;border:1px solid #1d3a63}
/* module header + cards */
.mod-hero{display:flex;align-items:center;gap:18px;padding:16px 22px;margin-bottom:12px;border-radius:16px;
background:linear-gradient(100deg,#0f2a54 0%,#0a1630 70%);border:1px solid #21457a}
.mod-icon{font-size:42px;width:70px;height:70px;display:flex;align-items:center;justify-content:center;border-radius:18px;
background:linear-gradient(135deg,#0b86d6,#20c9a6)}
.mod-hero h1{margin:0;font-size:30px}.mod-hero p{margin:4px 0 0;color:#9fc3e6;font-size:15px}
.card{border:1px solid #21457a;border-radius:16px;padding:18px;background:linear-gradient(160deg,#0f2142,#0a1426);min-height:178px}
.card:hover{border-color:#4cc9ff}
.card .ic{font-size:34px;width:60px;height:60px;border-radius:16px;display:flex;align-items:center;justify-content:center;margin-bottom:10px}
.card h3{margin:0 0 6px;font-size:19px}.card p{margin:0;color:#9fc3e6;font-size:14px;line-height:1.45}
.badge{display:inline-block;margin-top:10px;padding:2px 10px;border-radius:12px;background:#0e2b52;color:#8fd3ff;font-size:12px}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def setup(title, icon, subtitle):
    """Page header. Works inside the router (app.py) and when a module is run on its own."""
    try:
        st.set_page_config(page_title=title, page_icon=icon, layout="wide")
        inject_css()
    except Exception:       # already configured by the router
        pass
    st.markdown(f'<div class="mod-hero"><div class="mod-icon">{icon}</div><div><h1>{title}</h1><p>{subtitle}</p></div></div>',
                unsafe_allow_html=True)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def csv_button(df, label, name):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=name, mime="text/csv")
