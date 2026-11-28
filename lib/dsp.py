"""Shared DSP helpers. Sampling rate is normalised (fs = 1) so frequencies are in cycles/sample."""
import numpy as np
from scipy import signal as sg
from scipy.special import erfc
from scipy.stats import norm

N_CH = 8                 # channels in the monitored band
SIG_BW = 0.08            # occupied bandwidth of a signal (channel width = 1/N_CH = 0.125)
HANN_VAR_FACTOR = 1.944  # variance inflation of bin-averaged Hann periodogram (non-overlapping)


def qfunc(x):
    return 0.5 * erfc(np.asarray(x) / np.sqrt(2))


def cn(n, power, rng):
    """Complex white Gaussian noise with the given power."""
    return np.sqrt(power / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def _lp_noise(n, bw, rng):
    b = sg.firwin(101, min(0.99, 2 * bw))
    m = sg.lfilter(b, 1, rng.standard_normal(n + 200))[200:]
    return m / np.max(np.abs(m))


def band_noise(n, bw, fc, rng):
    """Complex noise of bandwidth bw centred at fc, unit power."""
    b = sg.firwin(101, min(0.99, bw))
    x = sg.lfilter(b, 1, cn(n + 200, 1.0, rng))[200:]
    x = x / np.sqrt(np.mean(np.abs(x) ** 2))
    return x * np.exp(2j * np.pi * fc * np.arange(n))


def modulate(kind, n, bw, rng, fc=0.0):
    """Unit-power complex-baseband AM / FM / QAM / QPSK signal of bandwidth ~bw centred at fc."""
    if kind == "AM":
        x = (1 + 0.8 * _lp_noise(n, bw / 2, rng)).astype(complex)
    elif kind == "FM":
        x = np.exp(1j * 2 * np.pi * (bw / 4) * np.cumsum(_lp_noise(n, bw / 4, rng)))
    elif kind in ("QAM", "QPSK"):
        sps = max(2, int(round(1 / bw)))
        ns = (n + 120) // sps + 2
        lv = (rng.integers(0, 4, (2, ns)) * 2 - 3) if kind == "QAM" else (rng.integers(0, 2, (2, ns)) * 2 - 1)
        x = np.repeat(lv[0] + 1j * lv[1], sps)
        x = sg.lfilter(sg.firwin(101, min(0.99, 1.0 / sps)), 1, x)[50:50 + n]
    else:
        raise ValueError(kind)
    x = x / np.sqrt(np.mean(np.abs(x) ** 2))
    return x * np.exp(2j * np.pi * fc * np.arange(n))


def ch_centers(n_ch=N_CH):
    return (np.arange(n_ch) + 0.5) / n_ch - 0.5


def ch_psd(x, n_ch=N_CH, nfft=512):
    """Hann periodogram frames, shape (frames, nfft), fft-shifted. Mean value = noise power for white noise."""
    nfr = len(x) // nfft
    w = np.hanning(nfft)
    X = np.fft.fftshift(np.fft.fft(x[:nfr * nfft].reshape(nfr, nfft) * w, axis=1), axes=1)
    return np.abs(X) ** 2 / np.sum(w ** 2)


def chan_power(P, n_ch=N_CH):
    """Mean PSD per channel and number of averaged bins."""
    nfr, nfft = P.shape
    b = nfft // n_ch
    return P.mean(axis=0)[:b * n_ch].reshape(n_ch, b).mean(axis=1), nfr * b


def ed_threshold(noise_power, nb, pfa):
    """Energy-detector threshold (Gaussian approximation, Hann-window correction)."""
    return noise_power * (1 + norm.isf(pfa) / np.sqrt(nb / HANN_VAR_FACTOR))
