# %% Paper 7 · Cell 7 — watch-tier check, breathing ablation (RQ4), band-quality noise (RQ3)
# Needs Drive mounted and Cells 2-6 finished. CPU runtime is fine. About 30-45 minutes.
# Part 1: is the watch tier a real minutes-ahead forecast? We read each infant's score 0, 60, 120 and 300 s BEFORE
#         every onset. Cell 6 used the score just before onset, which already contains the last-seconds drop.
# Part 2: does breathing help? Gradient boosting with heart-rate features only vs all features, leave-one-infant-out.
# Part 3: band-quality heart rate. The test infant's beats are corrupted (missed beats, extra beats, timing jitter,
#         motion gaps) at four levels. We measure (a) bradycardia DETECTION by the dataset rule (two slow beats)
#         and by a robust rule (heart rate below 100 bpm for 2.5 s with few missing beats), and (b) the 10-s
#         warning model trained on clean data.
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'wfdb'], check=True)
import os, json, time, warnings, urllib.request, joblib
import numpy as np, wfdb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
BASE = 'https://raw.githubusercontent.com/shalinibca94-sketch/agent-infant-security'
urllib.request.urlretrieve(f'{BASE}/93a8a35/paper7/colab_cells/02_build_series.py', '/content/cell2.py')
urllib.request.urlretrieve(f'{BASE}/4bdb74e/paper7/colab_cells/03_windows_and_features.py', '/content/cell3.py')
os.environ['P7_TEST'] = '1'; exec(open('/content/cell2.py').read()); exec(open('/content/cell3.py').read()); os.environ['P7_TEST'] = '0'
DRIVE = '/content/drive/MyDrive/paper7_data'; MOD = f'{DRIVE}/models'; DB = f'{DRIVE}/picsdb'
FS4 = 4; WIN = 240; AFTER = 180.0
D = np.load(f'{DRIVE}/p7_windows.npz'); Fw, META = np.nan_to_num(D['F']), D['meta']
winf, wt, wtto = META[:, 0].astype(int), META[:, 1], META[:, 2]; Ww = np.where(wtto <= 120, 1.0, 5.0)
t0 = time.time(); OUT = {}

# ---------------- Part 1: watch-tier check
ZC = {n: dict(np.load(f'{DRIVE}/p7_scores_infant{n}.npz')) for n in range(1, 11)}
OUT['watch'] = {}
print('Part 1: share of events whose score was already in "watch" L seconds before onset')
print('model         watch time   L=0 s   L=60 s  L=120 s  L=300 s')
for m in ['gboost_h10', 'gboost_h300', 'gboost_h600']:
    OUT['watch'][m] = {}
    for share in [0.05, 0.10, 0.20, 0.30]:
        row = []
        for L in [0, 60, 120, 300]:
            hit = []
            for n in range(1, 11):
                Z = ZC[n]; T, s, on, ok = Z['T'], Z[m], Z['onset'], Z['ok']
                thr = np.nanquantile(s[ok], 1 - share)
                idx = np.searchsorted(T, on - L) - 1; good = idx >= 0
                hit += list((s[idx[good]] >= thr) & np.isfinite(s[idx[good]]))
            row.append(float(np.mean(hit)))
        OUT['watch'][m][share] = row
        print(f'{m:12s}  {100*share:5.0f}%     ' + '  '.join(f'{100*v:6.1f}' for v in row))
print(f'(chance = the watch-time share itself)  ({time.time()-t0:.0f} s)')

# ---------------- Part 2: breathing ablation
HR_ONLY = [i for i, f in enumerate(FEATS) if not f.startswith('ramp_')]
OUT['breathing'] = {}
print('\nPart 2: AUC on unseen infants, heart-rate features only vs heart rate + breathing')
for h in [10, 30]:
    y = (wtto <= h).astype(int); res = {'hr_only': [], 'all': []}
    for test in range(1, 11):
        tr, te = winf != test, winf == test
        for name, cols in [('hr_only', HR_ONLY), ('all', list(range(len(FEATS))))]:
            gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                                class_weight='balanced', random_state=0)
            gb.fit(Fw[tr][:, cols], y[tr])
            res[name].append(roc_auc_score(y[te], gb.predict_proba(Fw[te][:, cols])[:, 1], sample_weight=Ww[te]))
    d = np.array(res['all']) - np.array(res['hr_only'])
    OUT['breathing'][h] = {k: [round(float(v), 4) for v in vals] for k, vals in res.items()}
    print(f'  h = {h:2d} s: HR only {np.mean(res["hr_only"]):.3f} +/- {np.std(res["hr_only"]):.3f} | HR + breathing '
          f'{np.mean(res["all"]):.3f} +/- {np.std(res["all"]):.3f} | gain {d.mean():+.3f}, better in {int((d > 0).sum())}/10 infants')
print(f'({time.time()-t0:.0f} s)')

# ---------------- Part 3: band-quality noise
LEVELS = {0: (0.00, 0.00, 0.000, 0.00), 1: (0.02, 0.01, 0.010, 0.02), 2: (0.05, 0.02, 0.020, 0.05), 3: (0.10, 0.05, 0.040, 0.10)}
# (missed-beat probability, extra-beat probability per beat, timing jitter SD in s, share of time lost to motion gaps)


def corrupt(tb, lvl, rng):
    miss, extra, jit, gap = LEVELS[lvl]
    tb = tb[rng.random(len(tb)) >= miss]
    ex = rng.random(len(tb) - 1) < extra
    tb = np.sort(np.concatenate([tb, tb[:-1][ex] + rng.uniform(0.15, 0.85, ex.sum()) * np.diff(tb)[ex]]))
    tb = np.sort(tb + rng.normal(0, jit, len(tb))) if jit > 0 else tb
    if gap > 0:
        dur = tb[-1]; keep = np.ones(len(tb), bool); lost = 0.0
        while lost < gap * dur:
            g = rng.uniform(5, 30); s0 = rng.uniform(0, dur - g); keep &= ~((tb >= s0) & (tb < s0 + g)); lost += g
        tb = tb[keep]
    return tb


def detect_robust(hr):
    """Heart rate below 100 bpm for >= 2.5 s (10 samples at 4 Hz) with at most 20% missing in the last 5 s."""
    low = (hr < 100).astype(int); run = np.convolve(low, np.ones(10, int), 'full')[:len(low)] >= 10
    miss = np.convolve(np.isnan(hr).astype(int), np.ones(20, int), 'full')[:len(hr)] <= 4
    idx = np.where(run & miss)[0] / FS4; out = []
    for t in idx:
        if not out or t - out[-1] > 180: out.append(float(t))
    return np.array(out)


def score_det(det, onset, hours):
    hit, delay = [], []
    for o in onset:
        d = det[(det >= o - 5) & (det <= o + 10)]
        hit.append(len(d) > 0)
        if len(d): delay.append(d.min() - o)
    fa = sum(1 for d in det if not np.any((d >= onset - 5) & (d <= onset + 30)))
    return float(np.mean(hit)), float(np.median(delay)) if delay else np.nan, fa / hours


OUT['noise'] = {}
print('\nPart 3: band-quality noise. Detection: events found within 10 s | median delay s | false detections/h;'
      ' warning: AUC of the clean-trained 10-s model')
print('level  dataset rule (2 slow beats)      robust rule (<100 bpm for 2.5 s)   10-s warning AUC')
for lvl in LEVELS:
    rng = np.random.default_rng(100 + lvl); R = {'rule': [0, [], 0.0, 0], 'robust': [0, [], 0.0, 0]}; aucs = []
    agg = {'rule': [], 'robust': []}; hrs = 0.0
    for n in range(1, 11):
        he = wfdb.rdheader(f'{DB}/infant{n}_ecg'); fs = float(he.fs)
        tb = corrupt(wfdb.rdann(f'{DB}/infant{n}_ecg', 'qrsc').sample / fs, lvl, rng)
        S = np.load(f'{DRIVE}/p7_series_infant{n}.npz'); onset, ramp = np.sort(S['onset']), S['ramp']
        hr = beats_to_hr(tb, len(ramp)); hours = len(hr) / FS4 / 3600; hrs += hours
        for name, det in [('rule', own_onsets(tb)), ('robust', detect_robust(hr))]:
            agg[name].append((score_det(det, onset, hours), len(onset), hours))
        sel = np.where(winf == n)[0]; Fn = np.zeros((len(sel), len(FEATS)), np.float32)
        for r, i in enumerate(sel):
            t = wt[i]; i1 = int(t * FS4); h_ = hr[i1 - WIN:i1]; a = ramp[i1 - WIN:i1]
            k = np.searchsorted(onset, t, side='right'); since = t - onset[k - 1] if k else 3600.0
            Fn[r] = np.nan_to_num(features(h_, a, since)) if np.mean(np.isnan(h_)) <= 0.5 else 0
        y = (wtto[sel] <= 10).astype(int)
        gb = joblib.load(f'{MOD}/gboost_h10_test{n}.joblib')
        aucs.append(roc_auc_score(y, gb.predict_proba(Fn)[:, 1], sample_weight=Ww[sel]))
    row = {}
    for name in agg:
        ev = sum(e for _, e, _ in agg[name])
        sens = sum(r[0] * e for r, e, _ in agg[name]) / ev
        dl = np.nanmedian([r[1] for r, _, _ in agg[name]])
        fah = sum(r[2] * h for r, _, h in agg[name]) / hrs
        row[name] = {'sensitivity': sens, 'median_delay_s': float(dl), 'false_per_h': fah}
    row['warning_auc'] = {'mean': float(np.mean(aucs)), 'sd': float(np.std(aucs)), 'per_infant': [round(float(a), 4) for a in aucs]}
    OUT['noise'][lvl] = row
    print(f'  {lvl}    {100*row["rule"]["sensitivity"]:5.1f}% | {row["rule"]["median_delay_s"]:4.1f} | {row["rule"]["false_per_h"]:6.2f}'
          f'        {100*row["robust"]["sensitivity"]:5.1f}% | {row["robust"]["median_delay_s"]:4.1f} | {row["robust"]["false_per_h"]:6.2f}'
          f'          {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}   ({time.time()-t0:.0f} s)')
OUT['levels'] = {str(k): dict(zip(['missed', 'extra', 'jitter_s', 'gap_share'], v)) for k, v in LEVELS.items()}
json.dump(OUT, open(f'{DRIVE}/p7_results_cell7.json', 'w'), default=float)
print(f'\nSaved p7_results_cell7.json to Drive ({time.time()-t0:.0f} s). Please paste the output here.')
