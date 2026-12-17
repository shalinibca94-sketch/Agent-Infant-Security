# %% Paper 6 · Cell 7 — continuous ward audio: alert rule, false alerts per hour, time to alert, neighbour cries (RQ3)
# Needs Drive mounted, p6_pools.pkl, p6_features.npz, models/dscnn.keras. Takes about 15-25 minutes (GPU recommended).
import numpy as np, os, sys, time, json, pickle, urllib.request, importlib, tensorflow as tf
urllib.request.urlretrieve('https://raw.githubusercontent.com/shalinibca94-sketch/agent-infant-security/main/paper6/p6lib.py', '/content/p6lib.py')
sys.path.insert(0, '/content'); import p6lib as L; importlib.reload(L)
DRIVE = '/content/drive/MyDrive/paper6_data'; t0 = time.time()
P = pickle.load(open('/content/data/p6_pools.pkl', 'rb')) if os.path.exists('/content/data/p6_pools.pkl') \
    else pickle.load(open(f'{DRIVE}/p6_pools.pkl', 'rb'))
F = np.load('/content/data/p6_features.npz' if os.path.exists('/content/data/p6_features.npz') else f'{DRIVE}/p6_features.npz')
Xtr0 = F['Xtr'].astype('float32'); Xtr0 -= Xtr0.mean(axis=(1, 2), keepdims=True); SC = float(Xtr0.std()); del Xtr0
def prep(X):
    X = X.astype('float32'); return (X - X.mean(axis=(1, 2), keepdims=True)) / SC
model = tf.keras.models.load_model(f'{DRIVE}/models/dscnn.keras')
pva = model.predict(prep(F['Xva'])[..., None], batch_size=1024, verbose=0).ravel(); yva = F['yva']

# ---------- 1) 120 ten-minute streams (20 h) from TEST infants and TEST backgrounds only
cry_by_baby = {}
for seg, b in zip(P['cry_test'], P['cry_test_baby']): cry_by_baby.setdefault(b, []).append(seg)
pools = {'speech': P['sp_test'], 'env': P['bg_test']}
rng = np.random.default_rng(7); S = []
for i in range(120):
    y, mask, own, nb = L.ward_stream(cry_by_baby, pools, rng, seconds=600)
    X, E, lab = L.stream_windows(y, mask)
    p = model.predict(prep(X)[..., None], batch_size=1024, verbose=0).ravel()
    bgE = np.array([np.percentile(E[max(0, j - 60):j + 1], 20) for j in range(len(E))])
    S.append({'p': p, 'E': E, 'bgE': bgE, 'lab': lab, 'own': own, 'nb': nb})
    if (i + 1) % 20 == 0: print(f'{i+1}/120 streams ({time.time()-t0:.0f} s)')
pickle.dump(S, open(f'{DRIVE}/p6_streams.pkl', 'wb'))

# ---------- 2) alert rule: k consecutive windows with p >= thr, optional loudness gate G dB over the
#               20th-percentile window level of the previous 30 s; one alert per 30 s (refractory)
HOP = 0.5
def run_rule(s, thr, k, G):
    n = len(s['E']); ok = (s['p'] >= thr) & ((s['E'] - s['bgE']) >= G)
    alerts, run, last = [], 0, -1e9
    for i in range(n):
        run = run + 1 if ok[i] else 0
        t = i * HOP + 1.0                                   # alert time = end of the window that completes the run
        if run >= k and t - last >= 30: alerts.append(t); last = t
    return alerts

def evaluate(thr, k, G):
    fa_nb = fa_other = 0; delays = []; hit = []; snrs = []; cryfree = 0.0
    for s in S:
        al = run_rule(s, thr, k, G); dur = len(s['E']) * HOP + 0.5
        own = [(a / L.SR, b / L.SR, z) for a, b, z in s['own']]; nb = [(a / L.SR, b / L.SR, z) for a, b, z in s['nb']]
        cryfree += dur - sum(b - a for a, b, _ in own)
        for t in al:
            if any(a <= t <= b + 1.5 for a, b, _ in own): continue
            if any(a <= t <= b + 1.5 for a, b, _ in nb): fa_nb += 1
            else: fa_other += 1
        for a, b, z in own:
            first = [t for t in al if a <= t <= b + 1.5]
            hit.append(bool(first)); delays.append(first[0] - a if first else np.inf); snrs.append(z)
    h = cryfree / 3600
    return {'thr': thr, 'k': k, 'G': G, 'bout_recall': float(np.mean(hit)), 'fa_per_h': (fa_nb + fa_other) / h,
            'fa_nb_per_h': fa_nb / h, 'fa_other_per_h': fa_other / h,
            'median_delay_s': float(np.median([d for d in delays if np.isfinite(d)])) if any(hit) else None,
            'delays': delays, 'snrs': snrs}

THR = {f'{100*(1-q):g}%': float(np.quantile(pva[yva == 0], q)) for q in [0.90, 0.95, 0.98, 0.99, 0.995]}
grid = []
for G in [0, 3, 6, 10]:
    for tn, thr in THR.items():
        for k in [1, 2, 3, 4, 6, 8]:
            r = evaluate(thr, k, G); r['thr_name'] = tn; grid.append(r)
print(f'\nrule sweep done ({time.time()-t0:.0f} s); {sum(len(s["own"]) for s in S)} own-cry bouts, '
      f'{sum(len(s["nb"]) for s in S)} neighbour bouts, {len(S)*10/60:.0f} h of ward audio')

print('\nbout recall % / false alerts per hour (all, of which neighbour) — window threshold set at the validation FPR shown')
for G in [0, 3, 6, 10]:
    print(f'loudness gate G = {G} dB')
    print('   thr \\ k ' + ''.join(f'{k:>20d}' for k in [1, 2, 3, 4, 6, 8]))
    for tn in THR:
        rr = [r for r in grid if r['G'] == G and r['thr_name'] == tn]
        print(f'   {tn:>7s}  ' + ''.join(f"{100*r['bout_recall']:7.1f}/{r['fa_per_h']:5.2f} ({r['fa_nb_per_h']:4.2f})" for r in rr))

best = {}
for budget in [1.0, 0.5, 0.125]:
    ok = [r for r in grid if r['fa_per_h'] <= budget]
    if ok:
        b = max(ok, key=lambda r: (r['bout_recall'], -r['fa_per_h']))
        best[str(budget)] = {k: v for k, v in b.items() if k not in ('delays', 'snrs')}
        print(f"\nbudget <= {budget} false alerts per hour: k={b['k']}, threshold at {b['thr_name']} validation FPR, G={b['G']} dB "
              f"-> bout recall {100*b['bout_recall']:.1f}%, false alerts {b['fa_per_h']:.2f}/h (neighbour {b['fa_nb_per_h']:.2f}/h), "
              f"median time to alert {b['median_delay_s']} s")
json.dump({'grid': [{k: v for k, v in r.items() if k not in ('delays', 'snrs')} for r in grid], 'best': best,
           'curves': {f"{r['thr_name']}|{r['k']}|{r['G']}": {'delays': [float(d) if np.isfinite(d) else None for d in r['delays']],
                                                              'snrs': r['snrs']} for r in grid}},
          open(f'{DRIVE}/p6_results_cell7.json', 'w'))
print(f'\nSaved to Drive — {time.time()-t0:.0f} s')
