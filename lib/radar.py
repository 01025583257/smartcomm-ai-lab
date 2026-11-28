"""Project 3 - Micro-Doppler radar simulation and drone / bird / static-object classification."""
import numpy as np
from scipy import signal as sg
from scipy.stats import kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from .dsp import cn

CLASSES = ["Drone", "Bird", "Static object"]
FEATURE_NAMES = ["doppler_std", "doppler_extent", "centroid_std", "width_mean", "width_std",
                 "zero_doppler_frac", "mod_freq", "mod_depth", "far_sideband", "kurtosis"]


def synth(kind, rng, fs=12000, dur=0.4, lam=0.03, snr_db=10.0):
    """Point-scatterer model: s(t) = sum_i a_i exp(j 4 pi r_i(t) / lambda)."""
    n = int(fs * dur)
    t = np.arange(n) / fs
    k = 4 * np.pi / lam
    if kind == "Drone":
        v = rng.uniform(-8, 8)
        s = np.exp(1j * k * (v * t + rng.uniform(0, lam)))                         # fuselage
        for _ in range(int(rng.choice([4, 6]))):                                    # rotors
            f, R, ph = rng.uniform(45, 90), rng.uniform(0.07, 0.12), rng.uniform(0, 2 * np.pi)
            cb = np.cos(np.radians(rng.uniform(0, 35)))                             # rotor-plane tilt
            for b in range(2):                                                      # two blades
                s = s + 0.25 * np.exp(1j * k * (v * t + R * cb * np.cos(2 * np.pi * f * t + ph + b * np.pi)))
    elif kind == "Bird":
        v, f, A = rng.uniform(-12, 12), rng.uniform(2.5, 9), rng.uniform(0.08, 0.25)
        s = np.exp(1j * k * (v * t + 0.01 * np.sin(2 * np.pi * f * t)))             # body bobbing
        for _ in range(2):                                                          # wings
            s = s + 0.6 * np.exp(1j * k * (v * t + A * np.sin(2 * np.pi * f * t + rng.uniform(0, 0.6))))
    else:
        sway = sg.lfilter(sg.firwin(101, 0.01), 1, rng.standard_normal(n + 200))[200:]
        sway = 0.002 * sway / np.std(sway)
        s = np.exp(1j * k * sway) + 0.3 * np.exp(1j * k * (0.5 * sway + 0.01))
    s = s / np.sqrt(np.mean(np.abs(s) ** 2))
    return s + cn(n, 10 ** (-snr_db / 10), rng)


def spectrogram(x, fs):
    f, t, S = sg.spectrogram(x, fs, window="hann", nperseg=256, noverlap=224,
                             return_onesided=False, mode="psd")
    return np.fft.fftshift(f), t, np.fft.fftshift(S, axes=0)


def features(f, t, S):
    tot = S.sum()
    pf = S.sum(axis=1) / tot
    mu = np.sum(f * pf)
    c = np.cumsum(pf)
    lo, hi = f[min(np.searchsorted(c, 0.005), len(f) - 1)], f[min(np.searchsorted(c, 0.995), len(f) - 1)]
    pft = S / S.sum(axis=0, keepdims=True)
    cent = (f[:, None] * pft).sum(axis=0)
    wid = np.sqrt(((f[:, None] - cent) ** 2 * pft).sum(axis=0))
    m = np.abs(np.fft.rfft(wid - wid.mean()))
    fm = np.fft.rfftfreq(len(wid), d=t[1] - t[0])
    j = np.argmax(m[1:]) + 1
    return np.array([np.sqrt(np.sum((f - mu) ** 2 * pf)), hi - lo, cent.std(), wid.mean(), wid.std(),
                     pf[np.abs(f) < 100].sum(), fm[j], m[j] / (m[1:].sum() + 1e-12),
                     pf[np.abs(f - mu) > 800].sum(), kurtosis(pf)])


def feat_from_signal(x, fs):
    f, t, S = spectrogram(x, fs)
    return features(f, t, S)


def train(fs=12000, lam=0.03, n_per_class=250, seed=0, snr_range=(-5, 25)):
    rng = np.random.default_rng(seed)
    X, y, snr = [], [], []
    for ci, c in enumerate(CLASSES):
        for _ in range(n_per_class):
            s = rng.uniform(*snr_range)
            X.append(feat_from_signal(synth(c, rng, fs, 0.4, lam, s), fs))
            y.append(ci)
            snr.append(s)
    X, y, snr = np.array(X), np.array(y), np.array(snr)
    Xtr, Xte, ytr, yte, _, ste = train_test_split(X, y, snr, test_size=0.25, random_state=seed, stratify=y)
    clf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1).fit(Xtr, ytr)
    p = clf.predict(Xte)
    acc_snr = [(f"{lo} to {hi} dB", float((p == yte)[(ste >= lo) & (ste < hi)].mean()))
               for lo, hi in [(-5, 5), (5, 15), (15, 25.01)] if ((ste >= lo) & (ste < hi)).any()]
    return dict(model=clf, fs=fs, lam=lam, acc=float((p == yte).mean()),
                cm=confusion_matrix(yte, p), report=classification_report(yte, p, target_names=CLASSES, output_dict=True),
                acc_by_snr=acc_snr, importance=dict(zip(FEATURE_NAMES, clf.feature_importances_)))


def classify(res, x):
    f = feat_from_signal(x, res["fs"]).reshape(1, -1)
    pr = res["model"].predict_proba(f)[0]
    return CLASSES[int(np.argmax(pr))], pr
