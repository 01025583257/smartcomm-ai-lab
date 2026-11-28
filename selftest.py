"""Quick numerical self-test of every simulation library (no browser needed):  python selftest.py"""
import sys, time, warnings
import numpy as np
warnings.simplefilter("ignore")
from lib import patch, beam, radar, cogradio, jam, mimo, adaptive, netanom, arrays
from lib.dsp import cn, ch_psd


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name, info)
    if not cond:
        check.failed += 1
check.failed = 0

t0 = time.time()
a = patch.analyse(2.4e9, 4.4, 1.6e-3)
check("patch: 2.4 GHz FR-4 -> W~38.0 mm, L~29.4 mm", abs(a["d"]["W"] * 1e3 - 38.0) < 0.3 and abs(a["d"]["L"] * 1e3 - 29.4) < 0.5,
      f"W={a['d']['W'] * 1e3:.2f} L={a['d']['L'] * 1e3:.2f}")
check("patch: directivity 5-9 dBi", 5 < a["D_dbi"] < 9, f"{a['D_dbi']:.2f}")

p = beam.ura_positions(4, 4)
check("beam: 16-element conventional gain = 16", abs(abs(beam.conventional(p, 120, 50).conj() @ beam.steer(p, 120, 50)) ** 2 - 16) < 1e-9)

pos = arrays.geometry("Linear array (ULA)", 8, 1, 0.5, 0.5, 1)
r = arrays.analyse(pos, np.ones(8), np.zeros(8), 0, 0, "Isotropic", 1)
check("arrays: 8-element ULA directivity ~9.03 dBi", abs(r["ch"]["D_dbi"] - 9.03) < 0.1, f"{r['ch']['D_dbi']:.2f}")
check("arrays: 8-element ULA first sidelobe ~12.8 dB, HPBW ~12.7 deg", abs(r["ch"]["sll_1"] - 12.8) < 0.3 and abs(r["ch"]["hpbw_1"] - 12.7) < 0.5)

rng = np.random.default_rng(0)
fa = np.mean([cogradio.ed_decide(ch_psd(cn(4096, 1.0, rng), nfft=512), 1.0, 0.05)[0].mean() for _ in range(200)])
check("cognitive radio: measured Pfa ~ 5 %", 0.03 < fa < 0.07, f"{fa * 100:.1f} %")

res = radar.train(n_per_class=80)
check("radar: classifier accuracy > 90 %", res["acc"] > 0.9, f"{res['acc'] * 100:.1f} %")
res = jam.train(n_per_class=60)
check("jamming: classifier accuracy > 90 %", res["acc"] > 0.9, f"{res['acc'] * 100:.1f} %")
d = adaptive.train_doa(n=3000)
out = adaptive.compare(10, -35, 10, 20, 64, rng, d)[0]
check("adaptive: MVDR beats conventional beam and omni", out["MVDR (true angle)"] > out["Omni (1 element)"] + 10, str({k: round(v, 1) for k, v in out.items()}))
e = mimo.evaluate("S-curve road", mimo.LAYOUTS[0], 15, 2, 1.0)
check("mimo: oracle >= other strategies", e["table"][3]["mean_snr_db"] >= max(r_["mean_snr_db"] for r_ in e["table"][:3]) - 1e-9)
df, lab = netanom.simulate(24, 0)
fl, sc = netanom.detect(df, 0.08)
m = netanom.metrics(fl, lab)
check("network anomalies: F1 > 0.7", m["f1"] > 0.7, f"F1={m['f1']:.2f}")
print(f"\n{check.failed} failure(s), {time.time() - t0:.0f} s")
sys.exit(1 if check.failed else 0)
