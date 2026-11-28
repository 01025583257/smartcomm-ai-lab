"""Project 9 - Adaptive smart antenna: conventional / MVDR / LMS / ML-assisted steering (ULA)."""
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler  # noqa: F401  (kept for users who want to swap models)

N, D = 8, 0.5


def a_ula(theta_deg, n=N):
    return np.exp(1j * 2 * np.pi * D * np.arange(n) * np.sin(np.radians(theta_deg)))


def snapshots(th_u, th_i, snr_db, inr_db, K, rng, n=N):
    """K snapshots: known QPSK pilot from the user + Gaussian interferer + unit-power noise."""
    d = (rng.choice([-1, 1], K) + 1j * rng.choice([-1, 1], K)) / np.sqrt(2)
    j = (rng.standard_normal(K) + 1j * rng.standard_normal(K)) / np.sqrt(2)
    nz = (rng.standard_normal((n, K)) + 1j * rng.standard_normal((n, K))) / np.sqrt(2)
    X = np.outer(a_ula(th_u, n), d) * 10 ** (snr_db / 20) + np.outer(a_ula(th_i, n), j) * 10 ** (inr_db / 20) + nz
    return X, d


def sinr_db(w, th_u, th_i, snr_db, inr_db):
    au, ai = a_ula(th_u, len(w)), a_ula(th_i, len(w))
    num = 10 ** (snr_db / 10) * abs(w.conj() @ au) ** 2
    den = np.real(w.conj() @ w) + 10 ** (inr_db / 10) * abs(w.conj() @ ai) ** 2
    return 10 * np.log10(num / den)


def conv_weights(theta, n=N):
    return a_ula(theta, n) / np.sqrt(n)


def smi_mvdr(X, theta, d=None, loading=1.0):
    """Sample-matrix-inversion MVDR with diagonal loading (noise power is 1 in this simulation).
    If the known pilot d is given, the user's signal is projected out first, so R estimates
    interference + noise only (avoids signal cancellation)."""
    if d is not None:
        X = X - np.outer(X @ d.conj() / np.real(d.conj() @ d), d)
    R = X @ X.conj().T / X.shape[1] + loading * np.eye(X.shape[0])
    a = a_ula(theta, X.shape[0])
    x = np.linalg.solve(R, a)
    return x / (a.conj() @ x)


def lms(X, d, mu=0.5):
    """Normalised LMS with the known pilot as reference. Returns final weights and squared-error curve."""
    w = np.zeros(X.shape[0], complex)
    err = np.zeros(X.shape[1])
    for k in range(X.shape[1]):
        x = X[:, k]
        e = d[k] - w.conj() @ x
        w = w + mu * x * np.conj(e) / (np.real(x.conj() @ x) + 1e-9)
        err[k] = abs(e) ** 2
    return w, err


def ml_features(X, d):
    r = X @ d.conj() / X.shape[1]          # cross-correlation with the pilot ~ user steering vector
    u = r / (np.abs(r) + 1e-12)
    u = u[1:] * np.conj(u[0])
    return np.concatenate([u.real, u.imag])


def train_doa(n=8000, K=64, seed=0):
    rng = np.random.default_rng(seed)
    F, y = [], []
    for _ in range(n):
        tu = rng.uniform(-60, 60)
        ti = tu + rng.choice([-1, 1]) * rng.uniform(12, 40)
        ti = float(np.clip(ti, -85, 85))
        X, d = snapshots(tu, ti, rng.uniform(3, 20), rng.uniform(5, 25), K, rng)
        F.append(ml_features(X, d))
        y.append(tu)
    F, y = np.array(F), np.array(y)
    cut = int(0.85 * n)
    m = KNeighborsRegressor(n_neighbors=3, weights="distance").fit(F[:cut], y[:cut])
    err = np.abs(m.predict(F[cut:]) - y[cut:])
    return dict(model=m, mae_deg=float(err.mean()), p95_deg=float(np.percentile(err, 95)), K=K)


def predict_doa(res, X, d):
    return float(res["model"].predict(ml_features(X, d).reshape(1, -1))[0])


def pattern_db(w, grid=np.linspace(-90, 90, 721)):
    A = np.exp(1j * 2 * np.pi * D * np.outer(np.sin(np.radians(grid)), np.arange(len(w))))
    return grid, 20 * np.log10(np.maximum(np.abs(A @ w.conj()), 1e-4))


def compare(th_u, th_i, snr_db, inr_db, K, rng, doa=None, mu=0.5):
    X, d = snapshots(th_u, th_i, snr_db, inr_db, K, rng)
    th_hat = predict_doa(doa, X, d) if doa else th_u
    ws = {"Omni (1 element)": np.array([1.0 + 0j]),
          "Conventional": conv_weights(th_u),
          "MVDR (true angle)": smi_mvdr(X, th_u, d),
          "ML-assisted MVDR": smi_mvdr(X, th_hat, d, loading=3.0)}
    w_l, err = lms(X, d, mu)
    ws["LMS (pilot)"] = w_l
    out = {}
    for k, w in ws.items():
        if len(w) == 1:
            out[k] = 10 * np.log10(10 ** (snr_db / 10) / (1 + 10 ** (inr_db / 10)))
        else:
            out[k] = sinr_db(w, th_u, th_i, snr_db, inr_db)
    return out, ws, err, th_hat
