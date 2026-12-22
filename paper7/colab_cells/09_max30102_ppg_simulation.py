# %% Paper 7 · Cell 9 (version 2: breathing wobble capped, see Cell 9b) — from ECG to the band's MAX30102 PPG sensor
# Needs Drive mounted and Cells 1-4 finished. CPU runtime is fine. About 40-60 minutes; resumable per infant.
# The band measures pulse with a MAX30102 optical sensor (photoplethysmography, PPG), not ECG. PICS has no PPG,
# so we synthesise a MAX30102-like signal for every infant from its real beat times and breathing:
#   pulse arrival = R-peak + pulse transit time (about 120 ms, slowly drifting, small beat-to-beat jitter);
#   100 samples/s (a common MAX30102 setting); pulse shape with a dicrotic notch; perfusion amplitude that drifts;
#   breathing-induced baseline wander (from the infant's own breathing signal); sensor noise; and motion artefacts
#   (bursts of large low-frequency noise) at three activity levels.
# The band then runs a simple causal beat detector (band-pass 0.5-5 Hz, adaptive peak threshold, motion gating),
# and we measure: beat detection quality, bradycardia detection by the two rules and by a detector trained on
# PPG-derived heart rate (leave-one-infant-out), and the 10-s warning model of Cell 4 on PPG-derived heart rate.
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'wfdb'], check=True)
import os, json, time, warnings, urllib.request, joblib, pickle
import numpy as np, wfdb
from scipy.signal import butter, sosfilt, find_peaks
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
from numpy.lib.stride_tricks import sliding_window_view as swv
BASE = 'https://raw.githubusercontent.com/shalinibca94-sketch/agent-infant-security'
for c, f in [('93a8a35', '02_build_series.py'), ('4bdb74e', '03_windows_and_features.py'),
             ('5122989', '08_robust_detector_and_int8.py'), ('d644727', '07_watch_check_breathing_band_noise.py')]:
    urllib.request.urlretrieve(f'{BASE}/{c}/paper7/colab_cells/{f}', f'/content/{f}')
os.environ['P7_TEST'] = '1'
exec(open('/content/02_build_series.py').read()); exec(open('/content/03_windows_and_features.py').read())
os.environ['P7_TEST'] = '0'
_c8 = open('/content/08_robust_detector_and_int8.py').read()
exec(_c8[_c8.index('def roll_mean'):_c8.index('# ---------------- Part A')])       # det_features, detections, score_det
_c7 = open('/content/07_watch_check_breathing_band_noise.py').read()
exec(_c7[_c7.index('def detect_robust'):_c7.index('def score_det')])                # stricter rule
DRIVE = '/content/drive/MyDrive/paper7_data'; MOD = f'{DRIVE}/models'; DB = f'{DRIVE}/picsdb'
FSP = 100; FS4 = 4; WIN = 240; t0 = time.time()
D = np.load(f'{DRIVE}/p7_windows.npz'); META = D['meta']
winf, wt, wtto = META[:, 0].astype(int), META[:, 1], META[:, 2]; Ww = np.where(wtto <= 120, 1.0, 5.0)
LEVELS = {'still': dict(snr_db=20, motion_per_h=0, mdur=(2, 15), mamp=(3, 6)),
          'typical': dict(snr_db=10, motion_per_h=6, mdur=(2, 15), mamp=(3, 6)),
          'active': dict(snr_db=5, motion_per_h=20, mdur=(2, 30), mamp=(3, 10))}


def synth_ppg(tb, dur, ramp4, lvl, rng):
    """MAX30102-like PPG at 100 Hz from R-peak times tb (s); returns signal and true pulse-arrival times."""
    n = int(dur * FSP); P = LEVELS[lvl]
    drift = np.cumsum(rng.normal(0, 0.0005, len(tb))); drift -= np.convolve(drift, np.ones(501) / 501, 'same')
    tp = tb + 0.12 + np.clip(drift, -0.02, 0.02) + rng.normal(0, 0.003, len(tb))
    x = np.zeros(n, np.float32)
    k = np.arange(0, int(0.6 * FSP)) / FSP                                  # one pulse, 0.6 s
    shape = (np.exp(-((k - 0.08) / 0.035) ** 2) + 0.35 * np.exp(-((k - 0.25) / 0.05) ** 2)).astype(np.float32)
    amp = np.exp(np.cumsum(rng.normal(0, 0.01, len(tp)))).clip(0.5, 1.5)    # perfusion drifts slowly
    for t, a in zip(tp, amp):
        i = int(t * FSP)
        if 0 <= i < n - len(shape): x[i:i + len(shape)] += a * shape
    amp_r = np.interp(np.arange(n) / FSP, np.arange(len(ramp4)) / FS4, np.nan_to_num(ramp4))
    amp_r = np.clip(amp_r / (np.median(amp_r[amp_r > 0]) + 1e-9), 0, 1.5)       # 1 = normal breathing, 0 = pause;
    # capped at 1.5 x normal: larger values in the breathing channel are movement, which is modelled separately (Cell 9b)
    rate = 0.8 + 0.15 * np.sin(2 * np.pi * np.arange(n) / FSP / 600 + rng.uniform(0, 6.3))   # 40-57 breaths/min
    x += (0.15 * amp_r * np.sin(2 * np.pi * np.cumsum(rate) / FSP)).astype(np.float32)        # breathing-induced wander
    x += rng.normal(0, np.sqrt(np.mean(x ** 2) / 10 ** (P['snr_db'] / 10)), n).astype(np.float32)
    nb = rng.poisson(P['motion_per_h'] * dur / 3600)
    sos = butter(2, [0.3, 5], btype='band', fs=FSP, output='sos')
    for _ in range(nb):
        L = int(rng.uniform(*P['mdur']) * FSP); s0 = int(rng.uniform(0, n - L - 1))
        m = sosfilt(sos, rng.normal(0, 1, L)); m = m / (m.std() + 1e-9) * rng.uniform(*P['mamp']) * shape.max() / 2
        x[s0:s0 + L] += m.astype(np.float32)
    return x, tp


def band_beats(x):
    """Causal on-band beat detector: band-pass, adaptive threshold from the last 5 s, motion gating."""
    sos = butter(2, [0.5, 5], btype='band', fs=FSP, output='sos'); y = sosfilt(sos, x).astype(np.float32)
    w = 5 * FSP; c = np.concatenate([[0], np.cumsum(y.astype(np.float64) ** 2)])
    rms = np.sqrt(np.maximum((c[w:] - c[:-w]) / w, 1e-12)); rms = np.concatenate([np.full(w - 1, rms[0]), rms])
    w60 = 60 * FSP; c2 = np.concatenate([[0], np.cumsum(rms)]); base = (c2[w60:] - c2[:-w60]) / w60
    base = np.concatenate([np.full(w60 - 1, base[0]), base])
    pk, _ = find_peaks(y, distance=int(0.25 * FSP), height=0.3 * rms, prominence=0.15 * rms)
    motion = rms[pk] > 2.5 * base[pk]                                       # beats inside a motion burst are dropped
    return pk[~motion] / FSP


def match(tp, td, tol=0.15):
    """Share of true pulses found (sensitivity) and of detected beats that are true (PPV), after removing the
    constant delay between pulse onset and the detected peak (pulse upstroke + filter delay)."""
    j = np.clip(np.searchsorted(tp, td), 1, len(tp) - 1); near = np.where(td - tp[j - 1] < tp[j] - td, j - 1, j)
    lag = td - tp[near]; off = np.median(lag[np.abs(lag) < 0.4]); td = td - off
    j = np.clip(np.searchsorted(tp, td), 1, len(tp) - 1); d = np.minimum(np.abs(td - tp[j - 1]), np.abs(tp[j] - td))
    k = np.clip(np.searchsorted(td, tp), 1, max(len(td) - 1, 1)); e = np.minimum(np.abs(tp - td[k - 1]), np.abs(td[k] - tp))
    return float(np.mean(e <= tol)), float(np.mean(d <= tol))


PART = {}
for n in range(1, 11):
    f = f'{DRIVE}/p7_cell9v2_infant{n}.pkl'
    if os.path.exists(f): PART[n] = pickle.load(open(f, 'rb')); print(f'infant {n:2d}: loaded from Drive'); continue
    he = wfdb.rdheader(f'{DB}/infant{n}_ecg'); fs = float(he.fs); dur = he.sig_len / fs
    tb = wfdb.rdann(f'{DB}/infant{n}_ecg', 'qrsc').sample / fs
    S = np.load(f'{DRIVE}/p7_series_infant{n}.npz'); onset, ramp = np.sort(S['onset']), S['ramp']; N = len(ramp)
    P = {}
    for lvl in LEVELS:
        rng = np.random.default_rng(900 + 10 * n + list(LEVELS).index(lvl))
        x, tp = synth_ppg(tb, dur, ramp, lvl, rng); td = band_beats(x); del x
        se, ppv = match(tp, td)
        hr = beats_to_hr(td, N); T, Fd = det_features(hr)
        k = np.searchsorted(onset, T, side='right'); prev = np.where(k > 0, onset[np.maximum(k - 1, 0)], -1e9)
        nxt = np.where(k < len(onset), onset[np.minimum(k, len(onset) - 1)], np.inf)
        sel = np.where(winf == n)[0]; Fn = np.zeros((len(sel), len(FEATS)), np.float32)
        for r, i in enumerate(sel):
            t = wt[i]; i1 = int(t * FS4); h_ = hr[i1 - WIN:i1]; a = ramp[i1 - WIN:i1]
            kk = np.searchsorted(onset, t, side='right'); since = t - onset[kk - 1] if kk else 3600.0
            if np.mean(np.isnan(h_)) <= 0.5: Fn[r] = np.nan_to_num(features(h_, a, since))
        warn = joblib.load(f'{MOD}/gboost_h10_test{n}.joblib').predict_proba(Fn)[:, 1]
        auc = roc_auc_score((wtto[sel] <= 10).astype(int), warn, sample_weight=Ww[sel])
        P[lvl] = {'beat_sens': se, 'beat_ppv': ppv, 'missing_pct': 100 * float(np.mean(np.isnan(hr))),
                  'rule': score_det(own_onsets(td), onset, len(T) / 3600), 'robust': score_det(detect_robust(hr), onset, len(T) / 3600),
                  'T': T, 'F': Fd, 'pos': (T - prev >= 0.5) & (T - prev <= 6), 'neg': (T - prev > 180) & (nxt - T > 10),
                  'onset': onset, 'hours': len(T) / 3600, 'warn_auc': auc}
        print(f'infant {n:2d} {lvl:8s}: beats found {100*se:5.1f}%, PPV {100*ppv:5.1f}%, missing HR {P[lvl]["missing_pct"]:5.1f}%, '
              f'warning AUC {auc:.3f} ({time.time()-t0:.0f} s)')
    pickle.dump(P, open(f, 'wb')); PART[n] = P

# noise-trained detector on PPG-derived heart rate, leave-one-infant-out over all three activity levels
QS = [0.999, 0.9995, 0.9998, 0.9999]; DET = {l: {q: [] for q in QS} for l in LEVELS}
for test in range(1, 11):
    rng = np.random.default_rng(test); X, Y = [], []
    for n in range(1, 11):
        if n == test: continue
        for lvl in LEVELS:
            d = PART[n][lvl]; ni = np.where(d['neg'])[0]; ni = rng.choice(ni, len(ni) // 10, replace=False); pi = np.where(d['pos'])[0]
            X += [d['F'][pi], d['F'][ni]]; Y += [np.ones(len(pi)), np.zeros(len(ni))]
    X, Y = np.concatenate(X), np.concatenate(Y)
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                        class_weight='balanced', random_state=0).fit(X, Y)
    TH = {q: float(np.quantile(gb.predict_proba(X[Y == 0])[:, 1], q)) for q in QS}
    for lvl in LEVELS:
        d = PART[test][lvl]; s = gb.predict_proba(d['F'])[:, 1]
        for q in QS: DET[lvl][q].append((score_det(detections(s, d['T'], TH[q]), d['onset'], d['hours']), len(d['onset']), d['hours']))
    print(f'detector fold {test:2d} done ({time.time()-t0:.0f} s)')

def pool(rows):
    ev = sum(e for _, e, _ in rows); hrs = sum(h for _, _, h in rows)
    return {'sensitivity': sum(r[0] * e for r, e, _ in rows) / ev, 'median_delay_s': float(np.nanmedian([r[1] for r, _, _ in rows])),
            'false_per_h': sum(r[2] * h for r, _, h in rows) / hrs}
RES = {}
print('\nMAX30102-like PPG on the band (10 unseen infants, 622 events)')
print('activity   beats found  PPV    missing HR | dataset rule      | stricter rule     | PPG-trained detector q=0.9998 | 10-s warning AUC')
for lvl in LEVELS:
    rows = [PART[n][lvl] for n in range(1, 11)]
    R = {'beat_sens': float(np.mean([r['beat_sens'] for r in rows])), 'beat_ppv': float(np.mean([r['beat_ppv'] for r in rows])),
         'missing_pct': float(np.mean([r['missing_pct'] for r in rows])),
         'rule': pool([(r['rule'], len(r['onset']), r['hours']) for r in rows]),
         'robust': pool([(r['robust'], len(r['onset']), r['hours']) for r in rows]),
         'detector': {str(q): pool(DET[lvl][q]) for q in QS},
         'warn_auc': [round(float(r['warn_auc']), 4) for r in rows]}
    RES[lvl] = R; dd = R['detector']['0.9998']
    print(f"{lvl:9s}  {100*R['beat_sens']:6.1f}%   {100*R['beat_ppv']:5.1f}%  {R['missing_pct']:5.1f}%   | "
          f"{100*R['rule']['sensitivity']:5.1f}% {R['rule']['false_per_h']:6.2f}/h | {100*R['robust']['sensitivity']:5.1f}% {R['robust']['false_per_h']:5.2f}/h | "
          f"{100*dd['sensitivity']:5.1f}% {dd['false_per_h']:5.2f}/h, delay {dd['median_delay_s']:.1f} s     | {np.mean(R['warn_auc']):.3f}")
for lvl in LEVELS:
    print(f'  {lvl}: detector at other thresholds ' + '; '.join(
        f"q={q}: {100*RES[lvl]['detector'][str(q)]['sensitivity']:.1f}% at {RES[lvl]['detector'][str(q)]['false_per_h']:.2f}/h" for q in QS))
json.dump({'levels': LEVELS, 'results': RES}, open(f'{DRIVE}/p7_results_cell9_v2.json', 'w'), default=float)
print(f'\nSaved p7_results_cell9_v2.json to Drive ({time.time()-t0:.0f} s). Please paste the output here and upload the file.')
