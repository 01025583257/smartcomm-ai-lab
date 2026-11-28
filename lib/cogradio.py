"""Project 4 - Cognitive radio and dynamic spectrum sensing."""
import numpy as np
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from .dsp import *

KINDS = ["AM", "FM", "QAM"]
NFFT = 512


def make_scene(n, rng, occ_prob=0.4, snr_range=(-10, 10), noise_power=1.0, forced=None):
    """Wideband capture with N_CH channels. SNR is defined inside the channel bandwidth."""
    cen = ch_centers()
    x = cn(n, noise_power, rng)
    truth, snrs = [None] * N_CH, np.full(N_CH, np.nan)
    for k in range(N_CH):
        occ = bool(forced[k]) if forced is not None else rng.random() < occ_prob
        if occ:
            kind = KINDS[rng.integers(len(KINDS))]
            snr = rng.uniform(*snr_range)
            x = x + np.sqrt(noise_power * 10 ** (snr / 10) / N_CH) * modulate(kind, n, SIG_BW, rng, cen[k])
            truth[k], snrs[k] = kind, snr
    return x, truth, snrs


def channel_features(P, noise_power=1.0):
    nfr, nfft = P.shape
    b = nfft // N_CH
    Pm = P.mean(axis=0).reshape(N_CH, b)
    pw = Pm.mean(axis=1)
    lg = np.log(Pm + 1e-12)
    return np.column_stack([10 * np.log10(pw / noise_power),            # power over noise (dB)
                            np.exp(lg.mean(axis=1)) / pw,               # spectral flatness
                            Pm.max(axis=1) / pw,                        # peak-to-mean
                            lg.std(axis=1)])                            # log-PSD spread


def ed_decide(P, noise_power=1.0, pfa=0.05):
    pw, nb = chan_power(P)
    thr = ed_threshold(noise_power, nb, pfa)
    return pw > thr, pw, thr


def build_dataset(n_scenes, n, seed, snr_range=(-15, 10), occ_prob=0.4):
    rng = np.random.default_rng(seed)
    F, y, s = [], [], []
    for _ in range(n_scenes):
        x, truth, snr = make_scene(n, rng, occ_prob, snr_range)
        F.append(channel_features(ch_psd(x, nfft=NFFT)))
        y += [t is not None for t in truth]
        s += list(snr)
    return np.vstack(F), np.array(y), np.array(s)


def train(n_scenes=300, n=4096, seed=0, pfa=0.05):
    F, y, s = build_dataset(n_scenes, n, seed)
    cut = int(0.7 * len(y) / N_CH) * N_CH
    Ftr, ytr, Fte, yte, ste = F[:cut], y[:cut], F[cut:], y[cut:], s[cut:]
    model = make_pipeline(StandardScaler(), SVC(C=3.0, gamma="scale")).fit(Ftr, ytr)
    nb = (n // NFFT) * (NFFT // N_CH)
    thr = ed_threshold(1.0, nb, pfa)
    ed = 10 ** (Fte[:, 0] / 10) > thr
    sv = model.predict(Fte)
    bins = [(-15, -10), (-10, -5), (-5, 0), (0, 5), (5, 10.01)]
    rows = []
    for lo, hi in bins:
        m = yte & (ste >= lo) & (ste < hi)
        rows.append(dict(snr_bin=f"{lo} to {min(hi, 10):g} dB", Pd_energy=ed[m].mean() if m.any() else np.nan,
                         Pd_svm=sv[m].mean() if m.any() else np.nan, n=int(m.sum())))
    free = ~yte
    return dict(model=model, n=n, pfa=pfa, acc_ed=float((ed == yte).mean()), acc_svm=float((sv == yte).mean()),
                pfa_ed=float(ed[free].mean()), pfa_svm=float(sv[free].mean()), table=rows,
                cm=confusion_matrix(yte, sv, labels=[False, True]))


def pd_curve(snrs, n=4096, trials=60, pfa=0.05, seed=1):
    """Monte-Carlo Pd (channel 3 occupied) and Pfa (free channels) of the energy detector vs SNR."""
    rng = np.random.default_rng(seed)
    forced = [0, 0, 0, 1, 0, 0, 0, 0]
    pd_, pf_ = [], []
    for sn in snrs:
        hit, fa = 0, 0
        for _ in range(trials):
            x, _, _ = make_scene(n, rng, snr_range=(sn, sn), forced=forced)
            dec, _, _ = ed_decide(ch_psd(x, nfft=NFFT), 1.0, pfa)
            hit += dec[3]
            fa += dec[[0, 1, 5, 6]].mean()
        pd_.append(hit / trials)
        pf_.append(fa / trials)
    return np.array(pd_), np.array(pf_)


def pd_theory(snrs, n, pfa):
    nb = (n // NFFT) * (NFFT // N_CH)
    thr = ed_threshold(1.0, nb, pfa)
    g = 10 ** (np.asarray(snrs) / 10)
    return qfunc((thr / (1 + g) - 1) * np.sqrt(nb / HANN_VAR_FACTOR))


def recommend(free_mask, powers):
    idx = np.where(free_mask)[0]
    return int(idx[np.argmin(np.asarray(powers)[idx])]) if len(idx) else None
