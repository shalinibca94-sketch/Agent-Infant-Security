# %% Paper 7 · Cell 6 — two alarm designs suggested by Cell 5 (RQ2 continued)
# Needs Drive mounted and Cells 2-5 finished. GPU runtime. About 30-40 minutes; resumable (finished infants kept).
# Cell 5 showed that a population threshold gives short warnings (median 3-5 s) and few warned events.
# A) Self-calibration: the band learns its own threshold from the first 6 h on each infant, without any labels
#    (the score level that a fraction q of that infant's own seconds exceed). Compared on the same hours (after 6 h)
#    with the population thresholds of Cell 5.
# B) Watch tier: instead of a seconds-ahead alarm, a "watch" state that says a bradycardia is likely in the next
#    5 or 10 minutes. Gradient boosting is trained for 300-s and 600-s horizons (leave-one-infant-out); we report how
#    much of the time is spent in watch and how many events start during watch.
# Per-second scores of every infant are saved to Drive (p7_scores_infantN.npz) for the figures.
import os, json, time, warnings, urllib.request, joblib, pickle
import numpy as np, tensorflow as tf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore'); tf.get_logger().setLevel('ERROR')
urllib.request.urlretrieve('https://raw.githubusercontent.com/shalinibca94-sketch/agent-infant-security/4bdb74e/paper7/colab_cells/03_windows_and_features.py', '/content/cell3.py')
os.environ['P7_TEST'] = '1'; exec(open('/content/cell3.py').read()); os.environ['P7_TEST'] = '0'
DRIVE = '/content/drive/MyDrive/paper7_data'; MOD = f'{DRIVE}/models'
FS4 = 4; WIN = 240; PRE = 60.0; AFTER = 180.0; REFRACT = 180.0; CAL = 6 * 3600.0
Q = [0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995]; KS = [1, 3, 5]; LONG = [300, 600]
D = np.load(f'{DRIVE}/p7_windows.npz'); Xw, Fw, META = D['X'], np.nan_to_num(D['F']), D['meta']
winf, wtto = META[:, 0].astype(int), META[:, 2]; Ww = np.where(wtto <= 120, 1.0, 5.0)
t0 = time.time()


def wquant(s, w, q):
    o = np.argsort(s); c = np.cumsum(w[o]); return float(s[o][np.searchsorted(c, q * c[-1])])


def alarms(score, T, k, thr, onset):
    above = np.nan_to_num(score, nan=-np.inf) >= thr
    run = np.convolve(above.astype(np.int32), np.ones(k, np.int32), 'full')[:len(above)] >= k
    cand = T[np.where(run)[0]].astype(float)
    if len(onset):
        j = np.searchsorted(onset, cand, side='right') - 1
        cand = cand[~((j >= 0) & (cand - onset[np.maximum(j, 0)] <= AFTER))]
    out, last = [], -1e9
    for c in cand:
        if c - last >= REFRACT: out.append(c); last = c
    return np.array(out)


def evaluate(al, onset, free_hours):
    lead = [float(o - al[(al >= o - PRE) & (al <= o)].min()) if np.any((al >= o - PRE) & (al <= o)) else -1.0 for o in onset]
    tp = sum(1 for a in al if np.any((onset >= a) & (onset - a <= PRE)))
    return lead, int(len(al) - tp)


# ---------- train the watch-tier models (5 and 10 min) once, leave-one-infant-out
for test in range(1, 11):
    for h in LONG:
        p = f'{MOD}/gboost_h{h}_test{test}.joblib'
        if os.path.exists(p): continue
        tr = winf != test
        gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                            class_weight='balanced', random_state=0)
        gb.fit(Fw[tr], (wtto[tr] <= h).astype(int), sample_weight=Ww[tr]); joblib.dump(gb, p)
print(f'Watch-tier models ready ({time.time()-t0:.0f} s)')

# ---------- score every second of every infant (resumable)
for n in range(1, 11):
    out = f'{DRIVE}/p7_scores_infant{n}.npz'
    if os.path.exists(out): print(f'infant {n:2d}: scores already on Drive'); continue
    S = np.load(f'{DRIVE}/p7_series_infant{n}.npz'); hr, ramp, onset = S['hr'], S['ramp'], np.sort(S['onset'])
    T = np.arange(WIN // FS4, len(hr) // FS4); F = np.zeros((len(T), len(FEATS)), np.float32)
    X = np.zeros((len(T), 120, 3), np.float16); ok = np.zeros(len(T), bool)
    for i, t in enumerate(T):
        i1 = t * FS4; h_ = hr[i1 - WIN:i1]; a = ramp[i1 - WIN:i1]
        if np.mean(np.isnan(h_)) > 0.2: continue
        k = np.searchsorted(onset, t, side='right'); since = t - onset[k - 1] if k else 3600.0
        F[i] = np.nan_to_num(features(h_, a, since)); X[i] = cnn_input(h_, a); ok[i] = True
    cnn = tf.keras.models.load_model(f'{MOD}/cnn_test{n}.keras', compile=False).predict(X.astype(np.float32), batch_size=8192, verbose=0)
    sc = {'gboost_h10': joblib.load(f'{MOD}/gboost_h10_test{n}.joblib').predict_proba(F)[:, 1], 'cnn_h10': cnn[:, 1]}
    for h in LONG: sc[f'gboost_h{h}'] = joblib.load(f'{MOD}/gboost_h{h}_test{n}.joblib').predict_proba(F)[:, 1]
    np.savez_compressed(out, T=T, ok=ok, onset=onset, **{k: np.where(ok, v, np.nan).astype(np.float32) for k, v in sc.items()})
    print(f'infant {n:2d}: scored {len(T):,} s ({time.time()-t0:.0f} s)')

# ---------- A) self-calibration vs population threshold, evaluated after the first 6 h
ZC = {n: dict(np.load(f'{DRIVE}/p7_scores_infant{n}.npz')) for n in range(1, 11)}
RES_A = {}
for m in ['gboost_h10', 'cnn_h10']:
    for mode in ['population', 'self']:
        for q in Q:
            for k in KS:
                L, FA, HRS = [], 0, 0.0
                for n in range(1, 11):
                    Z = ZC[n]; T, s, onset = Z['T'], Z[m], Z['onset']
                    if mode == 'self':
                        thr = float(np.nanquantile(s[T < CAL], q))
                    else:   # population threshold from the 9 training infants' event-free windows (as in Cell 5)
                        mdl = joblib.load(f'{MOD}/gboost_h10_test{n}.joblib') if m == 'gboost_h10' else None
                        key = (m, n, q)
                        if key not in RES_A.setdefault('_thr', {}):
                            tr = (winf != n) & (wtto > PRE)
                            if m == 'gboost_h10': v = mdl.predict_proba(Fw[tr])[:, 1]
                            else:
                                v = tf.keras.models.load_model(f'{MOD}/cnn_test{n}.keras', compile=False).predict(
                                    Xw[tr].astype(np.float32), batch_size=8192, verbose=0)[:, 1]
                            for qq in Q: RES_A['_thr'][(m, n, qq)] = wquant(v, Ww[tr], qq)
                        thr = RES_A['_thr'][key]
                    ev = T >= CAL; on = onset[onset >= CAL]
                    al = alarms(s[ev], T[ev], k, thr, onset); al = al[al >= CAL]
                    free = Z['ok'][ev].copy(); Te = T[ev]
                    for o in onset: free[(Te >= o - PRE) & (Te <= o + AFTER)] = False
                    lead, fa = evaluate(al, on, 0); L += lead; FA += fa; HRS += free.sum() / 3600.0
                Lr = np.array(L); w = Lr >= 0
                RES_A.setdefault(m, {}).setdefault(mode, {})[f'{q}_{k}'] = {
                    'warned': float(w.mean()), 'median_lead': float(np.median(Lr[w])) if w.any() else 0.0,
                    'fa_per_h': FA / HRS, 'leads': Lr.round(1).tolist(), 'hours': HRS, 'events': int(len(Lr))}
    print(f'Self-calibration analysis for {m} done ({time.time()-t0:.0f} s)')
RES_A.pop('_thr')
print('\nA) Alarms after the first 6 h: population threshold vs self-calibrated threshold (best at each budget)')
print('model       threshold    budget  warned %  median warning s  false alarms/h')
for m in RES_A:
    for mode in ['population', 'self']:
        for b in [0.5, 1.0, 2.0]:
            ok = [(v['warned'], v['median_lead'], -v['fa_per_h'], key) for key, v in RES_A[m][mode].items() if v['fa_per_h'] <= b]
            if ok:
                v = RES_A[m][mode][max(ok)[-1]]
                print(f'{m:11s} {mode:11s}  <={b:3.1f}   {100*v["warned"]:6.1f}        {v["median_lead"]:6.1f}            {v["fa_per_h"]:.2f}')

# ---------- B) watch tier: time in watch vs events that start during watch
RES_B = {}
print('\nB) Watch tier (unseen infants): AUC per infant, and events caught at a given share of time in watch')
for h in LONG:
    m = f'gboost_h{h}'; aucs = []; PER = []
    for n in range(1, 11):
        Z = ZC[n]; T, s, onset, ok = Z['T'], Z[m], Z['onset'], Z['ok']
        k = np.searchsorted(onset, T, side='right'); prev = np.where(k > 0, onset[np.maximum(k - 1, 0)], -1e9)
        nxt = np.where(k < len(onset), onset[np.minimum(k, len(onset) - 1)], np.inf)
        use = ok & (T - prev > AFTER); y = (nxt - T <= h)[use]
        if 0 < y.sum() < len(y): aucs.append(roc_auc_score(y, s[use]))
        idx = np.clip(np.searchsorted(T, onset) - 1, 0, len(T) - 1)        # score just before each event starts
        PER.append((s[use], s[idx]))
    RES_B[m] = {'auc_per_infant': [round(float(a), 4) for a in aucs], 'auc_mean': float(np.mean(aucs)), 'auc_sd': float(np.std(aucs)), 'curve': []}
    print(f'{m}: AUC {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}')
    for share in [0.05, 0.10, 0.20, 0.30, 0.50]:
        # each infant spends the same share of its time in watch (its own score quantile, no labels used)
        caught = np.concatenate([e >= np.nanquantile(a, 1 - share) for a, e in PER])
        RES_B[m]['curve'].append({'time_in_watch': share, 'events_in_watch': float(np.mean(caught))})
        print(f'   watch {100*share:4.0f}% of the time -> {100*np.mean(caught):5.1f}% of events start during watch')
json.dump({'A': RES_A, 'B': RES_B}, open(f'{DRIVE}/p7_results_cell6.json', 'w'))
print(f'\nSaved p7_results_cell6.json and per-second scores to Drive ({time.time()-t0:.0f} s). Please paste the output here.')
