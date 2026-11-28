"""Project 1 - Microstrip patch antenna (transmission-line + cavity model) with ML design assistant."""
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

C0 = 299792458.0


def design(f_hz, er, h_m):
    """Balanis transmission-line design equations. Returns dict of W, L, eeff, dL, Le (metres)."""
    W = C0 / (2 * f_hz) * np.sqrt(2 / (er + 1))
    ee = (er + 1) / 2 + (er - 1) / 2 * (1 + 12 * h_m / W) ** -0.5
    dL = 0.412 * h_m * (ee + 0.3) * (W / h_m + 0.264) / ((ee - 0.258) * (W / h_m + 0.8))
    L = C0 / (2 * f_hz * np.sqrt(ee)) - 2 * dL
    return dict(W=W, L=L, eeff=ee, dL=dL, Le=L + 2 * dL)


def edge_resistance(er, L, W):
    return 90 * er ** 2 / (er - 1) * (L / W) ** 2


def inset_depth(R_edge, L, z0=50.0):
    return L / np.pi * np.arccos(np.sqrt(z0 / R_edge)) if R_edge > z0 else 0.0


def frac_bw(er, L, W, h, f):
    """Fractional bandwidth (VSWR<2), thin-substrate approximation (Pozar)."""
    return float(np.clip(3.77 * (er - 1) / er ** 2 * (W / L) * (h / (C0 / f)), 0.002, 0.30))


def s11_db(f, f0, r_in, q, z0=50.0):
    x = q * (f / f0 - f0 / f)
    z = r_in / (1 + 1j * x)
    return 20 * np.log10(np.abs((z - z0) / (z + z0)) + 1e-3)


def analyse(f0_hz, er, h_m, z0=50.0, eff=0.85):
    d = design(f0_hz, er, h_m)
    W, L = d["W"], d["L"]
    if L <= 0 or W <= 2 * h_m:
        raise ValueError("Substrate is too thick for this frequency: the patch length becomes non-physical. "
                         "Reduce h or the frequency.")
    Re = edge_resistance(er, L, W)
    y0 = inset_depth(Re, L, z0)
    r_in = Re * np.cos(np.pi * y0 / L) ** 2
    bw = frac_bw(er, L, W, h_m, f0_hz)
    q = 1 / (np.sqrt(2) * bw)
    f = np.linspace(0.8 * f0_hz, 1.2 * f0_hz, 1601)
    s = s11_db(f, f0_hz, r_in, q, z0)
    below = np.where(s <= -10)[0]
    bw10 = (f[below[-1]] - f[below[0]]) / f0_hz if len(below) else 0.0
    th, ph, a2 = pattern_grid(f0_hz, W, d["Le"], h_m)
    D = directivity(th, ph, a2)
    return dict(d=d, R_edge=Re, y0=y0, r_in=r_in, bw_frac=bw, bw10=bw10, f=f, s11=s,
                s11_min=float(s.min()), D_dbi=10 * np.log10(D), gain_dbi=10 * np.log10(D * eff),
                th=th, ph=ph, a2=a2, valid=bool(0.002 <= h_m / (C0 / f0_hz) <= 0.06))


def pattern_grid(f, W, Le, h, n_th=91, n_ph=181):
    """Cavity-model radiation pattern (power), upper hemisphere only (infinite ground plane)."""
    k0 = 2 * np.pi * f / C0
    th = np.linspace(0, np.pi / 2, n_th)
    ph = np.linspace(0, 2 * np.pi, n_ph)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    sx, sy = np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH)
    F = np.sinc(k0 * h / 2 * sx / np.pi) * np.sinc(k0 * W / 2 * sy / np.pi) * np.cos(k0 * Le / 2 * sx)
    return th, ph, (np.cos(PH) ** 2 + (np.cos(TH) * np.sin(PH)) ** 2) * F ** 2


def directivity(th, ph, a2):
    integ = trapezoid(trapezoid(a2 * np.sin(th)[:, None], ph, axis=1), th)
    return 4 * np.pi * a2.max() / integ


def cuts(th, ph, a2):
    """E-plane (phi=0) and H-plane (phi=90deg) cuts over theta = -90..90 deg, in dB."""
    ie, ih = 0, int(np.argmin(np.abs(ph - np.pi / 2)))
    ang = np.concatenate([-th[::-1], th[1:]])
    out = []
    for i in (ie, ih):
        c = a2[:, i]
        v = np.concatenate([c[::-1], c[1:]])
        out.append(10 * np.log10(np.maximum(v / a2.max(), 1e-6)))
    return np.degrees(ang), out[0], out[1]


def make_dataset(n, seed=0, f_ghz=(2.0, 30.0), er=(2.2, 10.2), h_mm=(0.25, 3.2)):
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < n:
        f = np.exp(rng.uniform(np.log(f_ghz[0]), np.log(f_ghz[1]))) * 1e9
        e, h = rng.uniform(*er), rng.uniform(*h_mm) * 1e-3
        if not 0.002 <= h / (C0 / f) <= 0.06:
            continue
        d = design(f, e, h)
        rows.append([f / 1e9, e, h * 1e3, d["W"] * 1e3, d["L"] * 1e3])
    return pd.DataFrame(rows, columns=["f_ghz", "er", "h_mm", "w_mm", "l_mm"])


def _xy(df):
    lam = C0 / (df["f_ghz"].values * 1e9) * 1e3
    X = np.column_stack([df["er"].values, df["h_mm"].values / lam])
    Y = np.column_stack([df["w_mm"].values / lam, df["l_mm"].values / lam])
    return X, Y, lam


def train_model(df, seed=0):
    X, Y, lam = _xy(df)
    Xtr, Xte, Ytr, Yte, ltr, lte = train_test_split(X, Y, lam, test_size=0.2, random_state=seed)
    m = ExtraTreesRegressor(n_estimators=300, random_state=seed, n_jobs=-1).fit(Xtr, Ytr)
    P = m.predict(Xte)
    mape = np.mean(np.abs(P - Yte) / Yte, axis=0) * 100
    return dict(model=m, mape_w=float(mape[0]), mape_l=float(mape[1]),
                r2_w=float(r2_score(Yte[:, 0], P[:, 0])), r2_l=float(r2_score(Yte[:, 1], P[:, 1])), n=len(df))


def predict(model, f_ghz, er, h_mm):
    lam = C0 / (f_ghz * 1e9) * 1e3
    y = model.predict(np.array([[er, h_mm / lam]]))[0]
    return y[0] * lam, y[1] * lam   # W, L in mm


def sweep_height(f0_hz, er, h_list_mm, eff=0.85):
    rows = []
    for hm in h_list_mm:
        try:
            a = analyse(f0_hz, er, hm * 1e-3, eff=eff)
        except ValueError:
            continue
        rows.append(dict(h_mm=hm, W_mm=a["d"]["W"] * 1e3, L_mm=a["d"]["L"] * 1e3, R_edge_ohm=a["R_edge"],
                         BW_pct=a["bw10"] * 100, Gain_dBi=a["gain_dbi"], valid=a["valid"]))
    return pd.DataFrame(rows)
