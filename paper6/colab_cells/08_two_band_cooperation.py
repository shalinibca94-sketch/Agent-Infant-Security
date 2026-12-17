# %% Paper 6 · Cell 8 — two neighbouring bands: cooperative cry attribution measured directly (RQ3)
# Needs Drive mounted, p6_pools.pkl, p6_features.npz, models/dscnn.keras. Takes about 20-30 minutes (GPU recommended).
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

cry_by_baby = {}
for seg, b in zip(P['cry_test'], P['cry_test_baby']): cry_by_baby.setdefault(b, []).append(seg)
pools = {'speech': P['sp_test'], 'env': P['bg_test']}
rng = np.random.default_rng(11); PAIRS = []
for i in range(60):                                        # 60 pairs x 10 min = 20 h per band, 40 band-hours
    yA, yB, mA, mB, bA, bB = L.ward_pair(cry_by_baby, pools, rng, seconds=600)
    band = {}
    for nm, y, m in [('A', yA, mA), ('B', yB, mB)]:
        X, E, lab = L.stream_windows(y, m)
        band[nm] = {'p': model.predict(prep(X)[..., None], batch_size=1024, verbose=0).ravel(), 'E': E}
    PAIRS.append({'A': band['A'], 'B': band['B'], 'bA': bA, 'bB': bB})
    if (i + 1) % 10 == 0: print(f'{i+1}/60 pairs ({time.time()-t0:.0f} s)')
pickle.dump(PAIRS, open(f'{DRIVE}/p6_pairs.pkl', 'wb'))

HOP = 0.5
def alerts(me, other, thr, k, coop):
    """k consecutive cry windows; with cooperation a window counts only if the neighbour band, when it also
    hears a cry (p >= thr), does not hear it louder (the band nearest the crying infant owns the alert)."""
    ok = me['p'] >= thr
    if coop: ok &= ~((other['p'] >= thr) & (other['E'] > me['E']))
    al, run, last = [], 0, -1e9
    for i, v in enumerate(ok):
        run = run + 1 if v else 0; t = i * HOP + 1.0
        if run >= k and t - last >= 30: al.append(t); last = t
    return al

THR = {f'{100*(1-q):g}%': float(np.quantile(pva[yva == 0], q)) for q in [0.98, 0.99, 0.995]}
OUT = []
for coop in [False, True]:
    for tn, thr in THR.items():
        for k in [2, 3, 4, 6]:
            rec, fa_nb, fa_bg, hours = [], 0, 0, 0.0
            for pr in PAIRS:
                for me, ot, own, nbr in [('A', 'B', pr['bA'], pr['bB']), ('B', 'A', pr['bB'], pr['bA'])]:
                    al = alerts(pr[me], pr[ot], thr, k, coop)
                    own_s = [(a / L.SR, b / L.SR, z, at) for a, b, z, at in own]; nb_s = [(a / L.SR, b / L.SR) for a, b, *_ in nbr]
                    hours += (len(pr[me]['E']) * HOP + 0.5 - sum(b - a for a, b, *_ in own_s)) / 3600
                    for t in al:
                        if any(a <= t <= b + 1.5 for a, b, *_ in own_s): continue
                        if any(a <= t <= b + 1.5 for a, b in nb_s): fa_nb += 1
                        else: fa_bg += 1
                    for a, b, z, at in own_s:
                        f = [t for t in al if a <= t <= b + 1.5]; rec.append((z, at, f[0] - a if f else None))
            OUT.append({'coop': coop, 'thr': tn, 'k': k, 'recall': float(np.mean([d is not None for *_, d in rec])),
                        'recall_snr>=5': float(np.mean([d is not None for z, _, d in rec if z >= 5])),
                        'fa_nb_per_h': fa_nb / hours, 'fa_bg_per_h': fa_bg / hours, 'fa_per_h': (fa_nb + fa_bg) / hours,
                        'median_s': float(np.median([d for *_, d in rec if d is not None])), 'bouts': rec})
print(f'\n{len(OUT[0]["bouts"])} own-cry bouts across both bands, {len(PAIRS)*20/60:.0f} band-hours ({time.time()-t0:.0f} s)')
print('cooperation  thr    k   recall%  (SNR>=5 dB)  false alerts/h: neighbour + background = total   median s')
for r in OUT:
    print(f"  {'yes' if r['coop'] else 'no ':>3s}      {r['thr']:>5s}  {r['k']}   {100*r['recall']:6.1f}   ({100*r['recall_snr>=5']:5.1f})        "
          f"{r['fa_nb_per_h']:5.2f} + {r['fa_bg_per_h']:5.2f} = {r['fa_per_h']:5.2f}          {r['median_s']:5.1f}")
for budget in [1.0, 0.125]:
    for coop in [False, True]:
        ok = [r for r in OUT if r['coop'] == coop and r['fa_per_h'] <= budget]
        if ok:
            b = max(ok, key=lambda r: (r['recall'], -r['fa_per_h']))
            print(f"budget <= {budget}/h, cooperation {'yes' if coop else 'no'}: thr {b['thr']} k={b['k']} -> recall {100*b['recall']:.1f}% "
                  f"(SNR>=5 dB {100*b['recall_snr>=5']:.1f}%), {b['fa_per_h']:.2f} false alerts/h, median {b['median_s']:.1f} s")
json.dump(OUT, open(f'{DRIVE}/p6_results_cell8.json', 'w'))
print(f'\nSaved to Drive — {time.time()-t0:.0f} s')
