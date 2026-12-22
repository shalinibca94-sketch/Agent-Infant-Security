# %% Paper 7 · Cell 5 — alarm rule on the full recordings: warning time vs false alarms per hour (RQ2)
# Needs Drive mounted and Cells 2-4 finished. GPU runtime recommended (for the CNN). About 25-35 minutes.
# Each unseen infant is scored every second of its whole recording by the models trained without it (Cell 4).
# Alarm: score >= threshold for k consecutive seconds, then a 3-min pause. Thresholds come from the TRAINING
# infants only: the score that a fraction q of their event-free windows exceed.
# An alarm in the 60 s before an onset is an early warning (warning time = onset - alarm). Alarms during a
# bradycardia and in the 3 min after it are ignored; every other alarm is a false alarm.
import os, json, time, warnings, urllib.request, joblib
import numpy as np, tensorflow as tf
warnings.filterwarnings('ignore'); tf.get_logger().setLevel('ERROR')
urllib.request.urlretrieve('https://raw.githubusercontent.com/shalinibca94-sketch/agent-infant-security/4bdb74e/paper7/colab_cells/03_windows_and_features.py', '/content/cell3.py')
os.environ['P7_TEST'] = '1'; exec(open('/content/cell3.py').read()); os.environ['P7_TEST'] = '0'
DRIVE = '/content/drive/MyDrive/paper7_data'; MOD = f'{DRIVE}/models'
FS4 = 4; WIN = 240; PRE = 60.0; AFTER = 180.0; REFRACT = 180.0
Q = [0.90, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999]; KS = [1, 3, 5, 10]; HS = [10, 30]; HIDX = {5: 0, 10: 1, 20: 2, 30: 3, 60: 4}
D = np.load(f'{DRIVE}/p7_windows.npz'); Xw, Fw, META = D['X'], np.nan_to_num(D['F']), D['meta']
winf, wtto = META[:, 0].astype(int), META[:, 2]; Ww = np.where(wtto <= 120, 1.0, 5.0)
HR_LAST = FEATS.index('hr_last'); t0 = time.time()


def wquant(s, w, q):
    o = np.argsort(s); c = np.cumsum(w[o]); return float(s[o][np.searchsorted(c, q * c[-1])])


def alarms(score, T, k, thr, onset):
    """Times (s) of alarms: k consecutive seconds >= thr, ignoring [onset, onset+3 min], then a 3-min pause."""
    above = np.nan_to_num(score, nan=-np.inf) >= thr
    run = np.convolve(above.astype(np.int32), np.ones(k, np.int32), 'full')[:len(above)] >= k
    cand = T[np.where(run)[0]].astype(float)                         # window end times (s) of qualifying seconds
    if len(onset):
        j = np.searchsorted(onset, cand, side='right') - 1
        cand = cand[~((j >= 0) & (cand - onset[np.maximum(j, 0)] <= AFTER))]
    out, last = [], -1e9
    for c in cand:
        if c - last >= REFRACT: out.append(c); last = c
    return np.array(out)


def score_infant(n, models):
    S = np.load(f'{DRIVE}/p7_series_infant{n}.npz'); hr, ramp, onset = S['hr'], S['ramp'], np.sort(S['onset'])
    T = np.arange(WIN // FS4, len(hr) // FS4)                          # window end times, every second
    F = np.full((len(T), len(FEATS)), np.nan, np.float32); X = np.zeros((len(T), 120, 3), np.float16)
    ok = np.zeros(len(T), bool)
    for i, t in enumerate(T):
        i1 = t * FS4; h = hr[i1 - WIN:i1]; a = ramp[i1 - WIN:i1]
        if np.mean(np.isnan(h)) > 0.2: continue
        k = np.searchsorted(onset, t, side='right'); since = t - onset[k - 1] if k else 3600.0
        F[i] = features(h, a, since); X[i] = cnn_input(h, a); ok[i] = True
    F = np.nan_to_num(F); out = {'rule': np.where(ok, -F[:, HR_LAST], np.nan)}
    cnn = models['cnn'].predict(X.astype(np.float32), batch_size=8192, verbose=0)
    for h in HS:
        out[f'logreg_h{h}'] = np.where(ok, models[f'logreg_h{h}'].predict_proba(F)[:, 1], np.nan)
        out[f'gboost_h{h}'] = np.where(ok, models[f'gboost_h{h}'].predict_proba(F)[:, 1], np.nan)
        out[f'cnn_h{h}'] = np.where(ok, cnn[:, HIDX[h]], np.nan)
    # event-free valid seconds (not within 60 s before or 3 min after an onset) -> hours for the false-alarm rate
    free = ok.copy()
    for o in onset: free[(T >= o - PRE) & (T <= o + AFTER)] = False
    return T, out, onset, free.sum() / 3600.0


def train_thresholds(test, models):
    tr = (winf != test) & (wtto > PRE)                                 # event-free windows of the 9 training infants
    s = {'rule': -Fw[tr, HR_LAST]}
    cnn = models['cnn'].predict(Xw[tr].astype(np.float32), batch_size=8192, verbose=0)
    for h in HS:
        s[f'logreg_h{h}'] = models[f'logreg_h{h}'].predict_proba(Fw[tr])[:, 1]
        s[f'gboost_h{h}'] = models[f'gboost_h{h}'].predict_proba(Fw[tr])[:, 1]
        s[f'cnn_h{h}'] = cnn[:, HIDX[h]]
    return {m: {q: wquant(v, Ww[tr], q) for q in Q} for m, v in s.items()}


import pickle
GRID = {}; HOURS = {}; NEV = {}
for n in range(1, 11):
    part = f'{DRIVE}/p7_cell5_infant{n}.pkl'                         # resumable: finished infants are kept on Drive
    if os.path.exists(part):
        P = pickle.load(open(part, 'rb')); print(f'infant {n:2d}: loaded from Drive (already done)')
    else:
        models = {'cnn': tf.keras.models.load_model(f'{MOD}/cnn_test{n}.keras', compile=False)}
        for h in HS:
            models[f'logreg_h{h}'] = joblib.load(f'{MOD}/logreg_h{h}_test{n}.joblib')
            models[f'gboost_h{h}'] = joblib.load(f'{MOD}/gboost_h{h}_test{n}.joblib')
        TH = train_thresholds(n, models); T, SC, onset, hours = score_infant(n, models)
        P = {'hours': hours, 'events': len(onset), 'grid': {}}
        for m, sc in SC.items():
            for q in Q:
                for k in KS:
                    al = alarms(sc, T, k, TH[m][q], onset)
                    lead = []
                    for o in onset:
                        a = al[(al >= o - PRE) & (al <= o)]
                        lead.append(float(o - a.min()) if len(a) else -1.0)  # -1 = no early warning
                    # every alarm that is not the early warning of some onset is a false alarm
                    tp_alarms = sum(1 for a in al if np.any((onset >= a) & (onset - a <= PRE)))
                    P['grid'].setdefault(m, {})[f'{q}_{k}'] = {'lead': lead, 'fa': int(len(al) - tp_alarms)}
        pickle.dump(P, open(part, 'wb'))
        print(f'infant {n:2d}: {P["events"]} events, {P["hours"]:.1f} event-free hours scored ({time.time()-t0:.0f} s)')
    HOURS[n] = P['hours']; NEV[n] = P['events']
    for m, g in P['grid'].items():
        for key, v in g.items():
            GRID.setdefault(m, {}).setdefault(key, {'lead': [], 'fa': 0})
            GRID[m][key]['lead'] += v['lead']; GRID[m][key]['fa'] += v['fa']

TOT_H = sum(HOURS.values()); RES = {}
print(f'\nAll infants: {sum(NEV.values())} events, {TOT_H:.1f} event-free hours')
print('model         q      k   warned %  median warning s  false alarms/h')
for m in GRID:
    RES[m] = {}
    for key, g in GRID[m].items():
        L = np.array(g['lead']); w = L >= 0
        RES[m][key] = {'warned': float(w.mean()), 'median_lead': float(np.median(L[w])) if w.any() else 0.0,
                       'fa': g['fa'], 'fa_per_h': g['fa'] / TOT_H, 'leads': L.round(1).tolist()}
best = {}
for m in RES:   # best rule at three false-alarm budgets
    for budget in [0.5, 1.0, 2.0]:
        ok = [(v['warned'], v['median_lead'], -v['fa_per_h'], key) for key, v in RES[m].items() if v['fa_per_h'] <= budget]
        if ok:
            key = max(ok)[-1]; v = RES[m][key]; best[(m, budget)] = key
            q, k = key.split('_')
            print(f'{m:12s} {float(q):.3f}  {int(k):3d}   {100*v["warned"]:6.1f}        {v["median_lead"]:6.1f}            '
                  f'{v["fa_per_h"]:.2f}   (best at <= {budget} false alarm/h)')
json.dump({'Q': Q, 'K': KS, 'hours': HOURS, 'events': NEV, 'total_hours': TOT_H, 'results': RES,
           'best': {f'{m}|{b}': k for (m, b), k in best.items()}}, open(f'{DRIVE}/p7_results_cell5.json', 'w'))
print(f'\nSaved p7_results_cell5.json to Drive ({time.time()-t0:.0f} s). Please paste the output here and upload that file.')
