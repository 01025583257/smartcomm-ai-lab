"""Array analyzer: geometry, tapers, steering, pattern, directivity, HPBW and sidelobe level.
Elements lie in the x-y plane (units: wavelengths); broadside is +z; theta is measured from +z."""
import warnings
import numpy as np
import pandas as pd
from scipy.signal import windows, find_peaks

TYPES = ["Linear array (ULA)", "Rectangular array (URA)", "Circular array", "Manual element table"]
TAPERS = ["None (uniform)", "Hamming", "Hann", "Taylor", "Chebyshev"]
ELEMENTS = ["Isotropic", "Cosine (back-baffled)"]


def geometry(kind, nx, ny, dx, dy, radius):
    if kind.startswith("Linear"):
        return np.column_stack([(np.arange(nx) - (nx - 1) / 2) * dx, np.zeros(nx)])
    if kind.startswith("Rect"):
        gx, gy = np.meshgrid((np.arange(nx) - (nx - 1) / 2) * dx, (np.arange(ny) - (ny - 1) / 2) * dy, indexing="ij")
        return np.column_stack([gx.ravel(), gy.ravel()])
    a = 2 * np.pi * np.arange(nx) / nx
    return np.column_stack([radius * np.cos(a), radius * np.sin(a)])


def taper_1d(name, n, sll=30.0):
    if n == 1 or name.startswith("None"):
        return np.ones(n)
    if name == "Hamming":
        return windows.hamming(n)
    if name == "Hann":
        return windows.hann(n + 2)[1:-1]
    if name == "Taylor":
        return windows.taylor(n, nbar=4, sll=sll)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return windows.chebwin(n, at=sll)


def amplitudes(kind, nx, ny, name, sll):
    if kind.startswith("Linear"):
        return taper_1d(name, nx, sll)
    if kind.startswith("Rect"):
        return np.outer(taper_1d(name, nx, sll), taper_1d(name, ny, sll)).ravel()
    return np.ones(nx)


def field(pos, amp, phase_deg, th0, ph0, TH, PH, element="Isotropic", q=1.0, steer=True):
    """|E(theta, phi)| for broadside-referenced weights, electrically steered to (th0, ph0) in degrees."""
    th0r, ph0r = np.radians(th0), np.radians(ph0)
    u0 = np.array([np.sin(th0r) * np.cos(ph0r), np.sin(th0r) * np.sin(ph0r)])
    w = amp * np.exp(1j * np.radians(phase_deg))
    if steer:
        w = w * np.exp(-2j * np.pi * (pos @ u0))
    out = np.empty(TH.shape)
    rows = TH.shape[0]
    for s in range(0, rows, max(1, 20)):
        th, ph = TH[s:s + 20], PH[s:s + 20]
        u = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph)], axis=-1)       # (r, c, 2)
        a = np.abs(np.exp(2j * np.pi * (u @ pos.T)) @ w)                                 # (r, c)
        if element.startswith("Cosine"):
            a = a * np.maximum(np.cos(th), 0) ** q
        out[s:s + 20] = a
    return out


def grid(n_th=181, n_ph=361):
    th = np.linspace(0, np.pi, n_th)
    ph = np.linspace(0, 2 * np.pi, n_ph)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    return th, ph, TH, PH


def directivity(th, ph, E):
    from scipy.integrate import trapezoid
    p = E ** 2
    integ = trapezoid(trapezoid(p * np.sin(th)[:, None], ph, axis=1), th)
    return 4 * np.pi * p.max() / integ if integ > 0 else np.nan


def _hpbw(ang, db, circular):
    n = len(db)
    i0 = int(np.argmax(db))
    def walk(step):
        k, prev = i0, db[i0]
        for _ in range(n):
            nk = k + step
            if circular:
                nk %= n
            elif nk < 0 or nk >= n:
                return np.nan
            if db[nk] <= db[i0] - 3:
                frac = (db[i0] - 3 - prev) / (db[nk] - prev) if db[nk] != prev else 0
                da = (ang[nk] - ang[k] + 180) % 360 - 180 if circular else ang[nk] - ang[k]
                return abs((ang[k] - ang[i0] + 180) % 360 - 180 if circular else ang[k] - ang[i0]) + abs(da) * frac
            k, prev = nk, db[nk]
        return np.nan
    l, r = walk(-1), walk(1)
    return l + r


def _sll(db, circular):
    x = np.concatenate([db, db, db]) if circular else db
    pk, _ = find_peaks(x)
    if circular:
        pk = pk[(pk >= len(db)) & (pk < 2 * len(db))]
    if len(pk) < 2:
        return np.nan
    v = np.sort(x[pk])[::-1]
    return v[0] - v[1]


def _plane_cut(db, th, ip):
    """Pattern in the plane phi = ip (degrees) over theta = -180..180 (negative theta = opposite half-plane)."""
    ip2 = (ip + 180) % 360
    ang = np.concatenate([-np.degrees(th[::-1])[:-1], np.degrees(th)])
    cut = np.concatenate([db[::-1, ip2][:-1], db[:, ip % 360]])
    keep = np.abs(ang) <= 90                       # front hemisphere only
    return ang[keep], cut[keep]


def analyse(pos, amp, phase_deg, th0, ph0, element, q, steer=True):
    th, ph, TH, PH = grid()
    E = field(pos, amp, phase_deg, th0, ph0, TH, PH, element, q, steer)
    D = directivity(th, ph, E)
    front = np.where(th <= np.pi / 2 + 1e-9)[0]
    it, ip = np.unravel_index(int(np.argmax(E[front])), E[front].shape)
    it, ip = int(front[it]), int(ip) % 360
    db = 20 * np.log10(np.maximum(E / E.max(), 1e-5))
    a1, c1 = _plane_cut(db, th, ip)
    if th[it] > np.radians(1):                       # steered beam: conical azimuth cut through the peak
        ang = (np.degrees(ph[:-1]) - np.degrees(ph[ip]) + 180) % 360 - 180
        order = np.argsort(ang)
        a2, c2, kind2 = ang[order], db[it, :-1][order], f"Azimuth cut at theta = {np.degrees(th[it]):.0f} deg"
    else:
        a2, c2 = _plane_cut(db, th, ip + 90)
        kind2 = f"Plane phi = {(np.degrees(ph[ip]) + 90) % 360:.0f} deg"
    circ2 = th[it] > np.radians(1)
    ch = dict(D_dbi=10 * np.log10(D), peak_theta=float(np.degrees(th[it])), peak_phi=float(np.degrees(ph[ip]) % 360),
              hpbw_1=_hpbw(a1, c1, False), hpbw_2=_hpbw(a2, c2, circ2), sll_1=_sll(c1, False), sll_2=_sll(c2, circ2))
    return dict(th=th, ph=ph, E=E, db=db, cut1=(a1, c1), cut2=(a2, c2), kind1=f"Plane phi = {np.degrees(ph[ip]):.0f} deg", kind2=kind2, ch=ch, peak=(it, ip))


def scan_sweep(pos, amp, phase_deg, element, q, ph0, angles):
    """Elevation-plane scan: peak level vs broadside and half-power beamwidth for each scan angle."""
    th = np.radians(np.linspace(-90, 90, 721))
    TH = th[:, None] * np.ones((1, 2))
    PH = np.array([[np.radians(ph0), np.radians(ph0)]] * len(th))
    TH2, PH2 = np.where(TH < 0, -TH, TH), np.where(TH < 0, PH + np.pi, PH)
    rows, ref = [], None
    for a in angles:
        E = field(pos, amp, phase_deg, a, ph0, TH2, PH2, element, q)[:, 0]
        if ref is None:
            ref = E.max()
        db = 20 * np.log10(np.maximum(E / E.max(), 1e-5))
        rows.append(dict(scan_deg=a, relative_peak_db=20 * np.log10(E.max() / ref),
                         hpbw_deg=_hpbw(np.degrees(th), db, False)))
    return pd.DataFrame(rows)


def grating_warning(kind, dx, dy, th0):
    lim = 1 / (1 + abs(np.sin(np.radians(th0))))
    bad = [n for n, d in (("x", dx), ("y", dy)) if d > lim + 1e-9]
    return None if kind.startswith("Manual") or kind.startswith("Circ") or not bad else \
        f"Spacing along {', '.join(bad)} exceeds {lim:.2f} lambda: grating lobes appear when steering to {th0:.0f} deg."
