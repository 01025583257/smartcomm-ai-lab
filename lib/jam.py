"""Project 8 - Wireless jamming detection, classification and channel-switch recommendation."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from .dsp import *

CLASSES = ["Normal", "CW tone", "Barrage noise", "Pulsed", "Sweep"]
NFFT = 256
FEATURE_NAMES = ["excess_db", "neighbour_excess_db", "temporal_cv", "flatness", "peak_to_mean",
                 "peak_pos_std", "occupancy", "papr_time"]


def jammer(kind, n, rng, tgt):
    """Unit average-power jamming waveform aimed at channel `tgt`; returns (waveform, duty cycle)."""
    cen, t, duty = ch_centers()[tgt], np.arange(n), 1.0
    if kind == "CW tone":
        x = np.exp(1j * (2 * np.pi * (cen + rng.uniform(-0.03, 0.03)) * t + rng.uniform(0, 6.28)))
    elif kind == "Barrage noise":
        x = band_noise(n, 0.20, cen, rng)
    elif kind == "Pulsed":
        per, duty = int(rng.integers(1024, 3072)), rng.uniform(0.15, 0.4)
        x = band_noise(n, 0.15, cen, rng) * ((t % per) < duty * per) / np.sqrt(duty)
    elif kind == "Sweep":
        per = int(rng.integers(1024, 4096))
        x = np.exp(2j * np.pi * np.cumsum((t % per) / per - 0.5))
    else:
        raise ValueError(kind)
    return x, duty


def make_scene(kind, rng, n=8192, snr_db=15.0, jsr_db=5.0, tgt=None, noise_power=1.0):
    tgt = int(rng.integers(N_CH)) if tgt is None else int(tgt)
    S = noise_power * 10 ** (snr_db / 10) / N_CH
    sig = np.sqrt(S) * modulate("QPSK", n, SIG_BW, rng, ch_centers()[tgt])
    noise = cn(n, noise_power, rng)
    jam, duty = np.zeros(n, complex), 1.0
    if kind != "Normal":
        raw, duty = jammer(kind, n, rng, tgt)
        jam = np.sqrt(S * 10 ** (jsr_db / 10)) * raw
    return dict(x=noise + sig + jam, sig=sig, noise=noise, jam=jam, tgt=tgt, duty=duty, S=S, noise_power=noise_power)


def features(x, tgt):
    P = ch_psd(x, N_CH, NFFT)
    b = NFFT // N_CH
    Pm = P.mean(axis=0)
    chp = Pm.reshape(N_CH, b).mean(axis=1)
    ne = np.median(Pm)
    tb = P[:, tgt * b:(tgt + 1) * b]
    tp, tm = tb.mean(axis=1), tb.mean(axis=0)
    nb = [chp[i] for i in (tgt - 1, tgt + 1) if 0 <= i < N_CH]
    return np.array([10 * np.log10(chp[tgt] / ne), 10 * np.log10(np.mean(nb) / ne),
                     tp.std() / tp.mean(), np.exp(np.mean(np.log(tm + 1e-12))) / tm.mean(), tm.max() / tm.mean(),
                     np.std(np.argmax(P, axis=1) / NFFT), np.mean(Pm > 3 * ne), tp.max() / tp.mean()])


def inband_power(x):
    """Power inside each channel (PSD x channel bandwidth)."""
    return chan_power(ch_psd(x, N_CH, NFFT))[0] / N_CH


def plr(S, n_in, j_in, duty=1.0, bits=200):
    """Approximate QPSK packet-loss ratio from in-band powers (pulsed jammer averaged over its duty cycle)."""
    ber = duty * qfunc(np.sqrt(S / (n_in + j_in / duty))) + (1 - duty) * qfunc(np.sqrt(S / n_in))
    return float(1 - (1 - ber) ** bits)


def link_report(sc):
    t = sc["tgt"]
    n_in, j_pw = sc["noise_power"] / N_CH, inband_power(sc["jam"])
    S = float(inband_power(sc["sig"])[t])
    chp = chan_power(ch_psd(sc["x"], N_CH, NFFT))[0]
    alt = int(min((i for i in range(N_CH) if i != t), key=lambda i: chp[i]))
    return dict(sinr_db=10 * np.log10(S / (n_in + j_pw[t])), plr_now=plr(S, n_in, j_pw[t], sc["duty"]),
                alt=alt, plr_alt=plr(S, n_in, j_pw[alt], sc["duty"]),
                sinr_alt_db=10 * np.log10(S / (n_in + j_pw[alt])), chp=chp)


def train(n_per_class=200, seed=0, snr_range=(5, 20), jsr_range=(0, 15)):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for ci, c in enumerate(CLASSES):
        for _ in range(n_per_class):
            sc = make_scene(c, rng, snr_db=rng.uniform(*snr_range), jsr_db=rng.uniform(*jsr_range))
            X.append(features(sc["x"], sc["tgt"]))
            y.append(ci)
    X, y = np.array(X), np.array(y)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    clf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1).fit(Xtr, ytr)
    p = clf.predict(Xte)
    det = (yte > 0) == (p > 0)
    return dict(model=clf, acc=float((p == yte).mean()), detect_acc=float(det.mean()),
                cm=confusion_matrix(yte, p), importance=dict(zip(FEATURE_NAMES, clf.feature_importances_)))
