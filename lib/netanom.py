"""Project 10 - Wireless network KPI simulation and anomaly detection."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

COLS = ["signal_dbm", "snr_db", "packet_loss_pct", "latency_ms"]
CAUSES = ["Normal", "Outage", "Interference", "Congestion", "Coverage fade"]


def simulate(hours=24, seed=0, events_per_day=8):
    rng = np.random.default_rng(seed)
    n = int(hours * 60)
    t = np.arange(n)
    load = np.clip(0.45 + 0.3 * np.sin(2 * np.pi * ((t / 60) % 24 - 14) / 24) + rng.normal(0, 0.02, n), 0.05, 0.95)
    sig = -85 + 2 * np.sin(2 * np.pi * t / 720) + rng.normal(0, 1.2, n)
    snr = 22 - 3 * load + rng.normal(0, 1.0, n)
    lat = 20 + 25 * load ** 2 + rng.gamma(2, 1.0, n)
    loss = 0.2 + 0.8 * load ** 3 + rng.exponential(0.1, n)
    lab = np.zeros(n, int)
    n_ev, cursor = int(events_per_day * hours / 24), 0
    for _ in range(n_ev):
        start = cursor + int(rng.integers(20, max(21, n // max(n_ev, 1) - 25)))
        dur = int(rng.integers(8, 31))
        if start + dur >= n:
            break
        s, e = start, start + dur
        c = int(rng.integers(1, 5))
        m = e - s
        if c == 1:
            sig[s:e] = -118 + rng.normal(0, 2, m); snr[s:e] = -3 + rng.normal(0, 2, m)
            loss[s:e] = rng.uniform(60, 100, m); lat[s:e] += rng.uniform(80, 300, m)
        elif c == 2:
            snr[s:e] -= rng.uniform(10, 16); loss[s:e] += rng.uniform(3, 12, m); lat[s:e] += rng.uniform(15, 50, m)
        elif c == 3:
            lat[s:e] += rng.uniform(80, 200, m); loss[s:e] += rng.uniform(4, 10, m); snr[s:e] -= rng.uniform(0, 2)
        else:
            sig[s:e] -= rng.uniform(15, 25); snr[s:e] -= rng.uniform(6, 12); loss[s:e] += rng.uniform(2, 8, m)
            lat[s:e] += rng.uniform(5, 25, m)
        lab[s:e] = c
        cursor = e
    df = pd.DataFrame({"timestamp": pd.Timestamp("2026-01-01") + pd.to_timedelta(t, unit="m"),
                       "signal_dbm": sig, "snr_db": snr, "packet_loss_pct": np.clip(loss, 0, 100), "latency_ms": lat})
    return df, lab


def features(df):
    d = df[COLS].astype(float).reset_index(drop=True)
    F = d.copy()
    for c in COLS:
        F[c + "_m5"] = d[c].rolling(5, min_periods=1).mean()
        F[c + "_s5"] = d[c].rolling(5, min_periods=1).std().fillna(0)
        F[c + "_d"] = d[c].diff().fillna(0)
        F[c + "_dev"] = (d[c] - d[c].rolling(120, min_periods=10).median()).fillna(0)
    return F


def detect(df, contamination=0.05, seed=0):
    F = features(df)
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed).fit(F)
    return iso.predict(F) == -1, -iso.score_samples(F)


def train_cause_model(seed=1, hours=24 * 5):
    df, lab = simulate(hours, seed)
    clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1, class_weight="balanced").fit(features(df), lab)
    return clf


def events(flag, score, cause_pred=None, gap=2, min_len=3, timestamps=None):
    idx = np.where(flag)[0]
    if not len(idx):
        return pd.DataFrame(columns=["start", "end", "minutes", "severity", "likely_cause"])
    groups, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] <= gap + 1:
            cur.append(i)
        else:
            groups.append(cur); cur = [i]
    groups.append(cur)
    rows = []
    for g in groups:
        if len(g) < min_len:
            continue
        a, b = g[0], g[-1]
        cause = "n/a"
        if cause_pred is not None:
            v = cause_pred[a:b + 1]
            v = v[v > 0]
            cause = CAUSES[int(np.bincount(v).argmax())] if len(v) else "Unclassified"
        rows.append(dict(start=timestamps[a] if timestamps is not None else a, end=timestamps[b] if timestamps is not None else b,
                         minutes=b - a + 1, severity=float(np.mean(score[a:b + 1])), likely_cause=cause))
    return pd.DataFrame(rows, columns=["start", "end", "minutes", "severity", "likely_cause"])


def metrics(flag, lab):
    p, r, f, _ = precision_recall_fscore_support(lab > 0, flag, average="binary", zero_division=0)
    return dict(precision=p, recall=r, f1=f)
