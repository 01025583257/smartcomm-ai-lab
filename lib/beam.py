"""Project 2 - Satellite beamforming and tracking with a uniform rectangular array (URA)."""
import numpy as np
from sklearn.neural_network import MLPRegressor

RE, MU = 6371.0, 398600.4418   # km, km^3/s^2


def ura_positions(nx, ny, d=0.5):
    m, n = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    return np.column_stack([m.ravel() * d, n.ravel() * d])      # in wavelengths


def dir_vec(az_deg, el_deg):
    """Unit vector (east, north, up); azimuth measured clockwise from north, elevation above horizon."""
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], axis=-1)


def steer(pos, az, el):
    u = dir_vec(az, el)[..., :2]
    return np.exp(1j * 2 * np.pi * (u @ pos.T))


def quantize(w, bits):
    """Phase-shifter quantisation (unit-modulus weights)."""
    step = 2 * np.pi / 2 ** bits
    return np.exp(1j * np.round(np.angle(w) / step) * step) / np.sqrt(len(w))


def conventional(pos, az, el, bits=None):
    a = steer(pos, az, el)
    w = a / np.sqrt(len(a))
    return quantize(w, bits) if bits else w


def null_steer(pos, az, el, az_i, el_i, inr_db, sigma2=1.0):
    """Distortionless-response weights with the interferer in the covariance (MVDR / LCMV)."""
    a, ai = steer(pos, az, el), steer(pos, az_i, el_i)
    R = sigma2 * np.eye(len(a)) + sigma2 * 10 ** (inr_db / 10) * np.outer(ai, ai.conj())
    x = np.linalg.solve(R, a)
    return x / (a.conj() @ x)


def sinr_db(w, a_s, a_i, snr_db, inr_db):
    num = 10 ** (snr_db / 10) * abs(w.conj() @ a_s) ** 2
    den = np.real(w.conj() @ w) + 10 ** (inr_db / 10) * abs(w.conj() @ a_i) ** 2
    return 10 * np.log10(num / den)


def pattern_map(pos, w, n_az=181, n_el=46):
    az = np.linspace(0, 360, n_az)
    el = np.linspace(0, 90, n_el)
    AZ, EL = np.meshgrid(az, el)
    af = np.abs(steer(pos, AZ, EL) @ w.conj())
    return az, el, 20 * np.log10(np.maximum(af, 1e-4))


def sat_pass(h_km=550.0, beta_deg=3.0, el_mask=10.0, dt_s=5):
    """Overhead pass of a circular-orbit satellite as seen from a ground station.
    beta = cross-track angle between the station and the orbital plane (0 = overhead pass)."""
    a = RE + h_km
    w = 2 * np.pi / (2 * np.pi * np.sqrt(a ** 3 / MU))
    t = np.arange(-1200, 1200 + dt_s, dt_s, dtype=float)
    phi, b = w * t, np.radians(beta_deg)
    S = a * np.stack([np.cos(b) * np.cos(phi), np.sin(phi), np.sin(b) * np.cos(phi)], axis=-1)
    d = S - np.array([RE, 0.0, 0.0])
    e, n, u = d[:, 1], d[:, 2], d[:, 0]
    az = np.degrees(np.arctan2(e, n)) % 360
    el = np.degrees(np.arctan2(u, np.hypot(e, n)))
    vis = el >= el_mask
    return t[vis], az[vis], el[vis], np.linalg.norm(d, axis=1)[vis]


def track(pos, az, el, rng_km, h_km, snr_zenith_db, az_i, el_i, inr_db, bits):
    """SINR over the pass for: single element, conventional beam, null-steering beam."""
    ai = steer(pos, az_i, el_i)
    snr = snr_zenith_db - 20 * np.log10(rng_km / h_km)       # free-space range loss
    out = {k: [] for k in ("single", "conventional", "nulling", "gain_dbi", "int_gain_conv", "int_gain_null")}
    for k in range(len(az)):
        a_s = steer(pos, az[k], el[k])
        wc = conventional(pos, az[k], el[k], bits)
        wn = null_steer(pos, az[k], el[k], az_i, el_i, inr_db)
        out["single"].append(10 * np.log10(10 ** (snr[k] / 10) / (1 + 10 ** (inr_db / 10))))
        out["conventional"].append(sinr_db(wc, a_s, ai, snr[k], inr_db))
        out["nulling"].append(sinr_db(wn, a_s, ai, snr[k], inr_db))
        out["gain_dbi"].append(10 * np.log10(abs(wc.conj() @ a_s) ** 2))
        out["int_gain_conv"].append(20 * np.log10(abs(wc.conj() @ ai) + 1e-6))
        out["int_gain_null"].append(20 * np.log10(abs(wn.conj() @ ai) + 1e-6))
    return {k: np.array(v) for k, v in out.items()}, snr


def train_mlp(pos, n=8000, seed=0):
    """MLP that maps (az, el) -> element phases (cos/sin); compared with the exact phase-shift law."""
    rng = np.random.default_rng(seed)
    az, el = rng.uniform(0, 360, n), rng.uniform(10, 90, n)
    A = steer(pos, az, el)
    X, Y = dir_vec(az, el)[:, :2], np.hstack([A.real, A.imag])
    cut = int(0.85 * n)
    m = MLPRegressor(hidden_layer_sizes=(128, 128), activation="tanh", max_iter=600, random_state=seed, early_stopping=True).fit(X[:cut], Y[:cut])
    P = m.predict(X[cut:])
    N = A.shape[1]
    loss = []
    for p, a in zip(P, A[cut:]):
        w = np.exp(1j * np.angle(p[:N] + 1j * p[N:])) / np.sqrt(N)
        loss.append(-20 * np.log10(abs(w.conj() @ a) / np.sqrt(N)))
    return dict(model=m, mean_loss_db=float(np.mean(loss)), p95_loss_db=float(np.percentile(loss, 95)))


def mlp_weights(model, pos, az, el):
    p = model.predict(dir_vec(np.array([az]), np.array([el]))[:, :2])[0]
    N = len(pos)
    return np.exp(1j * np.angle(p[:N] + 1j * p[N:])) / np.sqrt(N)
