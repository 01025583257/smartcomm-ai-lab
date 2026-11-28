# SmartComm AI Lab

Interactive simulation suite for antennas, radar and wireless AI, built with Python + Streamlit.
Animated 3D antenna start screen -> icon grid -> ten independent simulation modules where you type your own parameters.

## Run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python selftest.py          # optional numerical check of every library (a few seconds)
streamlit run app.py
```

Needs Python 3.10+ and an internet connection the first time the page loads (the 3D engine, three.js, is loaded from cdnjs).

## Modules

| # | Module | What it does |
|---|--------|--------------|
| 1 | 5G Patch Antenna Optimizer | W, L, inset feed, S11, bandwidth, E/H cuts, 3D pattern, ML design model, height sweep, import your own MATLAB/CST dataset |
| 2 | Satellite Beamforming & Tracking | LEO pass geometry, URA steering with phase-shifter bits, interference nulling, MLP phase prediction |
| 3 | Micro-Drone Detection Radar | Micro-Doppler simulator, spectrograms, drone / bird / static classifier, IQ CSV upload |
| 4 | Cognitive Radio Spectrum Sensing | 8-channel monitor, energy detector (Pd/Pfa), SVM, free-channel recommendation |
| 5 | Array Analyzer | ULA / URA / circular / manual element table, tapers, steering, 2D + 3D patterns, HPBW, SLL, directivity, scan sweep |
| 6 | IQ Signal Analyzer | Spectrum, spectrogram, I/Q plane, power vs time for generated or uploaded IQ |
| 7 | MIMO & V2X Antenna Switching | ECC, mutual-coupling estimate, moving-vehicle selection strategies |
| 8 | Jamming Detection & Prevention | CW / barrage / pulsed / sweep jammers (simulation only), classifier, packet loss, channel switch |
| 9 | Adaptive Smart Antenna | Conventional, MVDR, LMS and ML-assisted beamforming |
| 10 | Network Anomaly Detection | KPI simulator or CSV upload, Isolation Forest, events, probable cause |

## Structure

```
app.py            router: start screen -> home grid -> modules
hero3d.py         animated 3D antenna (three.js)   assets/hero.js
common.py         theme, header, helpers           .streamlit/config.toml
modules/          one file per page (UI)
lib/              all calculations (no UI), tested by selftest.py
```

## Notes on accuracy

* The engineering models are analytical / Monte-Carlo simulations. They are design aids, not full-wave solvers: confirm final antenna
  designs in MATLAB Antenna Toolbox, CST or HFSS.
* Machine-learning accuracies come from simulated data, where classes are cleaner than in real measurements. Retrain on your own data
  (modules 1, 3, 10 accept uploads) before drawing conclusions.
* Jamming is simulated in software only. Never transmit jamming signals.

## بالعربي (تشغيل سريع)

1. ثبّتي Python 3.10 أو أحدث.
2. افتحي الـ Terminal داخل فولدر المشروع ونفّذي: `pip install -r requirements.txt` ثم `streamlit run app.py`
3. هتفتح صفحة Start فيها الهوائي ثلاثي الأبعاد، اضغطي START، واختاري أي أيقونة.
4. اسم المشروع بيتغير من الثابت `APP_NAME` في ملف `common.py`.
5. تجربة سريعة للحسابات من غير واجهة: `python selftest.py`
