# %% Paper 7 · Cell 8 — a noise-robust bradycardia detector for the band, and the 8-bit band model (RQ3, E6)
# Needs Drive mounted and Cells 2-7 finished. CPU runtime is fine. About 30-45 minutes.
# Cell 7 showed that band-quality beats break the dataset's two-slow-beats rule (false detections rise from
# 0.18 to 14.8 per hour) and that a stricter rule loses sensitivity even on clean data (69%).
# Part A trains a small gradient-boosting detector on heart-rate patterns with band noise added during training
# (all four noise levels, leave-one-infant-out). Every second of the unseen infant is scored at each noise level.
# Part B converts the warning CNN to full-integer 8-bit form and checks its size and accuracy on unseen infants.
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'wfdb'], check=True)
import os, json, time, warnings, urllib.request
import numpy as np, wfdb
from numpy.lib.stride_tricks import sliding_window_view as swv
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
BASE = 'https://raw.githubusercontent.com/shalinibca94-sketch/agent-infant-security'
urllib.request.urlretrieve(f'{BASE}/93a8a35/paper7/colab_cells/02_build_series.py', '/content/cell2.py')
os.environ['P7_TEST'] = '1'; exec(open('/content/cell2.py').read()); os.environ['P7_TEST'] = '0'
DRIVE = '/content/drive/MyDrive/paper7_data'; MOD = f'{DRIVE}/models'; DB = f'{DRIVE}/picsdb'
FS4 = 4; t0 = time.time()
LEVELS = {0: (0.00, 0.00, 0.000, 0.00), 1: (0.02, 0.01, 0.010, 0.02), 2: (0.05, 0.02, 0.020, 0.05), 3: (0.10, 0.05, 0.040, 0.10)}
DFEATS = ['low_frac_2s5', 'low_frac_5s', 'min_median_hr_5s', 'baseline_60s', 'drop_3s', 'missing_5s',
          'halving_rate_60s', 'longest_low_run_10s', 'hr_last', 'hr_mean_1s']


def corrupt(tb, lvl, rng):   # identical to Cell 7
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


def roll_mean(x, w):        # causal mean of the last w samples, NaN-aware
    v = np.nan_to_num(x); c = np.concatenate([[0], np.cumsum(v)]); k = np.concatenate([[0], np.cumsum(~np.isnan(x))])
    s = c[w:] - c[:-w]; n = k[w:] - k[:-w]; out = np.full(len(x), np.nan); out[w - 1:] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return out


def roll_frac(b, w):
    c = np.concatenate([[0], np.cumsum(b.astype(np.int32))]); out = np.zeros(len(b)); out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def det_features(hr):
    """Per-second features (window ending at each whole second, causal) from the 4-Hz heart-rate series."""
    N = len(hr); low = np.nan_to_num(hr, nan=200.0) < 100
    med1 = np.full(N, np.nan); med1[3:] = np.nanmedian(swv(hr, 4), axis=1)
    mn5 = np.full(N, np.nan); mn5[19:] = np.nanmin(swv(np.nan_to_num(med1, nan=300.0), 20), axis=1)
    base = roll_mean(hr, 240); rl = np.zeros(N, np.int32)
    for i in np.where(low)[0]: rl[i] = rl[i - 1] + 1 if i else 1
    lr = np.zeros(N); lr[39:] = swv(rl, 40).max(1)
    halv = roll_frac(np.nan_to_num(hr, nan=999) < 0.6 * np.nan_to_num(base, nan=140), 240)
    Fd = np.stack([roll_frac(low, 10), roll_frac(low, 20), mn5, base, base - roll_mean(hr, 12), roll_frac(np.isnan(hr), 20),
                   halv, lr / FS4, hr, roll_mean(hr, 4)], 1)
    T = np.arange(60, N // FS4); return T, np.nan_to_num(Fd[T * FS4 - 1], nan=0.0).astype(np.float32)


def detections(score, T, thr):
    idx = T[np.nan_to_num(score, nan=-1) >= thr].astype(float); out = []
    for t in idx:
        if not out or t - out[-1] > 180: out.append(t)
    return np.array(out)


def score_det(det, onset, hours):   # identical to Cell 7
    hit, delay = [], []
    for o in onset:
        d = det[(det >= o - 5) & (det <= o + 10)]
        hit.append(len(d) > 0)
        if len(d): delay.append(d.min() - o)
    fa = sum(1 for d in det if not np.any((d >= onset - 5) & (d <= onset + 30)))
    return float(np.mean(hit)), (float(np.median(delay)) if delay else np.nan), fa / hours


# ---------------- Part A: build per-second detection features for every infant at every noise level
FD = {}
for n in range(1, 11):
    he = wfdb.rdheader(f'{DB}/infant{n}_ecg'); fs = float(he.fs); tb0 = wfdb.rdann(f'{DB}/infant{n}_ecg', 'qrsc').sample / fs
    onset = np.sort(np.load(f'{DRIVE}/p7_series_infant{n}.npz')['onset']); N = int(he.sig_len / fs * FS4)
    for lvl in LEVELS:
        tb = corrupt(tb0, lvl, np.random.default_rng(1000 + 10 * n + lvl))
        T, Fd = det_features(beats_to_hr(tb, N))
        k = np.searchsorted(onset, T, side='right'); prev = np.where(k > 0, onset[np.maximum(k - 1, 0)], -1e9)
        nxt = np.where(k < len(onset), onset[np.minimum(k, len(onset) - 1)], np.inf)
        pos = (T - prev >= 0.5) & (T - prev <= 6); neg = (T - prev > 180) & (nxt - T > 10)
        FD[(n, lvl)] = {'T': T, 'F': Fd, 'pos': pos, 'neg': neg, 'onset': onset, 'hours': len(T) / 3600}
    print(f'infant {n:2d}: features at 4 noise levels ({time.time()-t0:.0f} s)')

QS = [0.999, 0.9995, 0.9998, 0.9999, 0.99995]
AGG = {lvl: {q: [] for q in QS} for lvl in LEVELS}
for test in range(1, 11):
    rng = np.random.default_rng(test); Xtr, ytr = [], []
    for (n, lvl), d in FD.items():
        if n == test: continue
        ni = np.where(d['neg'])[0]; ni = rng.choice(ni, len(ni) // 10, replace=False)   # 10% of negative seconds
        pi = np.where(d['pos'])[0]; Xtr += [d['F'][pi], d['F'][ni]]; ytr += [np.ones(len(pi)), np.zeros(len(ni))]
    Xtr, ytr = np.concatenate(Xtr), np.concatenate(ytr)
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                        class_weight='balanced', random_state=0).fit(Xtr, ytr)
    neg_scores = gb.predict_proba(Xtr[ytr == 0])[:, 1]; THR = {q: float(np.quantile(neg_scores, q)) for q in QS}
    for lvl in LEVELS:
        d = FD[(test, lvl)]; s = gb.predict_proba(d['F'])[:, 1]
        for q in QS: AGG[lvl][q].append((score_det(detections(s, d['T'], THR[q]), d['onset'], d['hours']), len(d['onset']), d['hours']))
    print(f'detector fold {test:2d} done ({time.time()-t0:.0f} s)')

RES_A = {}
print('\nPart A: learned noise-robust detector on unseen infants. events found within 10 s | median delay s | false detections/h')
print('level   ' + '   '.join(f'q={q}'.ljust(24) for q in QS))
for lvl in LEVELS:
    RES_A[lvl] = {}; cells = []
    for q in QS:
        rows = AGG[lvl][q]; ev = sum(e for _, e, _ in rows); hrs = sum(h for _, _, h in rows)
        sens = sum(r[0] * e for r, e, _ in rows) / ev; dl = float(np.nanmedian([r[1] for r, _, _ in rows])); fah = sum(r[2] * h for r, _, h in rows) / hrs
        RES_A[lvl][q] = {'sensitivity': sens, 'median_delay_s': dl, 'false_per_h': fah}
        cells.append(f'{100*sens:5.1f}% | {dl:4.1f} | {fah:5.2f}'.ljust(24))
    print(f'  {lvl}     ' + '   '.join(cells))
print('(Cell 7 for comparison: dataset rule 93.7/80.4/42.4/22.0% at 0.18/2.64/9.24/14.77 false per h; '
      'robust rule 69.1/65.6/60.0/46.0% at 0.11/0.19/0.72/2.90)')

# ---------------- Part B: 8-bit band model
import tensorflow as tf, contextlib, io
tf.get_logger().setLevel('ERROR')
D = np.load(f'{DRIVE}/p7_windows.npz'); Xw, META = D['X'].astype(np.float32), D['meta']
winf, wtto = META[:, 0].astype(int), META[:, 2]; Ww = np.where(wtto <= 120, 1.0, 5.0); y10 = (wtto <= 10).astype(int)
RES_B = []
print('\nPart B: 8-bit conversion of the band CNN (10-s output), per unseen infant')
for n in range(1, 11):
    m = tf.keras.models.load_model(f'{MOD}/cnn_test{n}.keras', compile=False)
    rep = Xw[np.random.default_rng(n).choice(np.where(winf != n)[0], 500, replace=False)]
    conv = tf.lite.TFLiteConverter.from_keras_model(m); conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([r[None]] for r in rep)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8; conv.inference_output_type = tf.int8
    with contextlib.redirect_stdout(io.StringIO()):           # the converter prints long internal listings
        q8 = conv.convert(); fl = tf.lite.TFLiteConverter.from_keras_model(m).convert()
    open(f'{MOD}/cnn_int8_test{n}.tflite', 'wb').write(q8)
    it = tf.lite.Interpreter(model_content=q8); it.allocate_tensors()
    ii, oo = it.get_input_details()[0], it.get_output_details()[0]; (si, zi), (so, zo) = ii['quantization'], oo['quantization']
    te = np.where(winf == n)[0]; p8 = np.zeros(len(te), np.float32)
    for r, i in enumerate(te):
        it.set_tensor(ii['index'], np.clip(np.round(Xw[i][None] / si + zi), -128, 127).astype(np.int8)); it.invoke()
        p8[r] = (it.get_tensor(oo['index'])[0, 1].astype(np.float32) - zo) * so
    pf = m.predict(Xw[te], batch_size=8192, verbose=0)[:, 1]
    a_f = roc_auc_score(y10[te], pf, sample_weight=Ww[te]); a_8 = roc_auc_score(y10[te], p8, sample_weight=Ww[te])
    RES_B.append({'infant': n, 'float_kB': len(fl) / 1024, 'int8_kB': len(q8) / 1024, 'auc_float': a_f, 'auc_int8': a_8,
                  'corr': float(np.corrcoef(pf, p8)[0, 1])})
    print(f'  infant {n:2d}: float {len(fl)/1024:5.1f} kB -> int8 {len(q8)/1024:5.1f} kB | AUC {a_f:.3f} -> {a_8:.3f} | '
          f'score correlation {RES_B[-1]["corr"]:.4f}  ({time.time()-t0:.0f} s)')
af = np.mean([r['auc_float'] for r in RES_B]); a8 = np.mean([r['auc_int8'] for r in RES_B])
print(f'  mean AUC float {af:.3f}, int8 {a8:.3f}; int8 size {np.mean([r["int8_kB"] for r in RES_B]):.1f} kB; parameters {m.count_params():,}')
json.dump({'A': {str(l): {str(q): v for q, v in d.items()} for l, d in RES_A.items()}, 'B': RES_B, 'features': DFEATS},
          open(f'{DRIVE}/p7_results_cell8.json', 'w'), default=float)
print(f'\nSaved p7_results_cell8.json to Drive ({time.time()-t0:.0f} s). Please paste the output here.')
