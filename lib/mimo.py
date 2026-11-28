"""Project 7 - MIMO / V2X antenna selection simulator (conformal vs linear array)."""
import numpy as np
from scipy.special import j0
from sklearn.tree import DecisionTreeClassifier

C, FC = 3e8, 5.9e9
LAM = C / FC
LAYOUTS = ["Conformal (4 directional antennas)", "Linear array (4 omni on roof, 0.5 lambda)"]


def layout(kind, spacing=0.5):
    """Antenna positions (m, vehicle frame x=forward, y=left) and boresight angles (rad)."""
    if kind.startswith("Conformal"):
        return np.array([[2.0, 0], [-2.0, 0], [0, 0.8], [0, -0.8]]), np.radians([0, 180, 90, -90]), True
    x = (np.arange(4) - 1.5) * spacing * LAM
    return np.column_stack([x, np.zeros(4)]), np.zeros(4), False


def gain(phi, psi, directional):
    """Azimuth power gain of one antenna (cardioid^1.5 for directional, 1 for omni)."""
    if not directional:
        return np.ones_like(phi)
    return 0.05 + 0.95 * ((1 + np.cos(phi - psi)) / 2) ** 1.5


def ecc_matrix(pos, psi, directional, n=720):
    phi = np.linspace(-np.pi, np.pi, n, endpoint=False)
    F = np.array([np.sqrt(gain(phi, p, directional)) * np.exp(1j * 2 * np.pi / LAM * (xy[0] * np.cos(phi) + xy[1] * np.sin(phi)))
                  for xy, p in zip(pos, psi)])
    G = F @ F.conj().T / n
    E = np.abs(G) ** 2 / np.outer(np.real(np.diag(G)), np.real(np.diag(G)))
    return E


def s21_db(pos):
    """First-order mutual-coupling estimate from element spacing (free-space, capped at 0 dB)."""
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    with np.errstate(divide="ignore"):
        s = 20 * np.log10(np.minimum(1.0, LAM / (4 * np.pi * d)))
    np.fill_diagonal(s, np.nan)
    return s


def trajectory(kind, v, dur, dt):
    n = int(dur / dt)
    s = v * np.arange(n) * dt
    if kind == "Straight road":
        x, y = s - s[-1] / 2, np.zeros(n)
    elif kind == "S-curve road":
        x = s - s[-1] / 2
        y = 15 * np.sin(2 * np.pi * x / 120)
    else:  # Roundabout
        R = 25.0
        x, y = R * np.cos(s / R), R * np.sin(s / R)
    return x, y, np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))


def simulate(scenario, kind, v=15.0, dur=4.0, dt=2e-4, seed=0, rsu=(0.0, 60.0), tx_dbm=23.0, noise_dbm=-95.0):
    """Per-sample SNR (dB) of each antenna plus geometry features."""
    rng = np.random.default_rng(seed)
    pos, psi, directional = layout(kind)
    x, y, hd = trajectory(scenario, v, dur, dt)
    n = len(x)
    dist = np.hypot(rsu[0] - x, rsu[1] - y)
    phi = np.angle(np.exp(1j * (np.arctan2(rsu[1] - y, rsu[0] - x) - hd)))
    pl = 20 * np.log10(4 * np.pi / LAM) + 22 * np.log10(dist)
    rho_s = np.exp(-v * dt / 20.0)                                   # shadowing, 20 m decorrelation
    sh = np.zeros(n)
    z = rng.standard_normal(n) * 3.0 * np.sqrt(1 - rho_s ** 2)
    for t in range(1, n):
        sh[t] = rho_s * sh[t - 1] + z[t]
    C_ = np.sqrt(np.clip(ecc_matrix(pos, psi, directional), 0, 1))     # |complex correlation| = sqrt(ECC)
    Lc = np.linalg.cholesky(C_ + 1e-6 * np.eye(4))
    rho = float(j0(2 * np.pi * v / LAM * dt))                          # Clarke time correlation per sample
    inn = (rng.standard_normal((n, 4)) + 1j * rng.standard_normal((n, 4))) / np.sqrt(2) @ Lc.T
    h = np.zeros((n, 4), complex)
    h[0] = inn[0]
    for t in range(1, n):
        h[t] = rho * h[t - 1] + np.sqrt(1 - rho ** 2) * inn[t]
    G = np.stack([gain(phi, p, directional) for p in psi], axis=1)
    snr = tx_dbm - pl[:, None] + 3.0 + sh[:, None] + 10 * np.log10(G) + 10 * np.log10(np.abs(h) ** 2 + 1e-12) - noise_dbm
    return dict(snr=snr, phi=phi, dist=dist, x=x, y=y, heading=hd, dt=dt, pos=pos, psi=psi, rsu=rsu)


def _feat(sim, lag):
    snr_prev = np.vstack([np.repeat(sim["snr"][:1], lag, axis=0), sim["snr"][:-lag]]) if lag > 0 else sim["snr"]
    return np.column_stack([np.cos(sim["phi"]), np.sin(sim["phi"]), sim["dist"], snr_prev]), snr_prev


def evaluate(scenario, kind, v=15.0, dur=4.0, delay_ms=1.0, seed=0, bw_hz=10e6, outage_db=5.0):
    dt = 2e-4
    lag = max(1, int(round(delay_ms * 1e-3 / dt)))
    tr = simulate(scenario, kind, v, dur, dt, seed=seed + 100)
    te = simulate(scenario, kind, v, dur, dt, seed=seed)
    Ftr, _ = _feat(tr, lag)
    tree = DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=0).fit(Ftr, np.argmax(tr["snr"], axis=1))
    Fte, prev = _feat(te, lag)
    s = te["snr"]
    ar = np.arange(len(s))
    picks = {"Fixed antenna #1": np.zeros(len(s), int), "Delayed-CSI greedy": np.argmax(prev, axis=1),
             "Decision tree (geometry + CSI)": tree.predict(Fte), "Oracle (genie)": np.argmax(s, axis=1)}
    rows = []
    for k, p in picks.items():
        sel = s[ar, p]
        rows.append(dict(strategy=k, mean_snr_db=sel.mean(), throughput_mbps=bw_hz * np.log2(1 + 10 ** (sel / 10)).mean() / 1e6,
                         outage_pct=100 * (sel < outage_db).mean(), match_oracle_pct=100 * (p == picks["Oracle (genie)"]).mean()))
    mrc = 10 * np.log10((10 ** (s / 10)).sum(axis=1))
    rows.append(dict(strategy="MRC of all antennas (bound)", mean_snr_db=mrc.mean(),
                     throughput_mbps=bw_hz * np.log2(1 + 10 ** (mrc / 10)).mean() / 1e6, outage_pct=100 * (mrc < outage_db).mean(),
                     match_oracle_pct=np.nan))
    return dict(table=rows, picks=picks, sim=te, lag=lag)
