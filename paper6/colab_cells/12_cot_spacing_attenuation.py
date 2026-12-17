# %% Paper 6 · Cell 12 — how close can two cots be? Cooperative attribution vs inter-band attenuation (RQ3)
# Needs Drive mounted, p6_pools.pkl, p6_features.npz, models/dscnn.keras. About 30-40 minutes (GPU recommended).
# Same simulator as Cell 8, but the neighbour band hears each cry 0-30 dB quieter (Cell 8 used 10-30 dB),
# so the analysis reaches cots that are very close together (0-10 dB), where attribution should start to fail.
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
rng = np.random.default_rng(12); PAIRS = []
N_PAIRS = 80
for i in range(N_PAIRS):
    yA, yB, mA, mB, bA, bB = L.ward_pair(cry_by_baby, pools, rng, seconds=600, atten=(0, 30))
    band = {}
    for nm, y, m in [('A', yA, mA), ('B', yB, mB)]:
        X, E, lab = L.stream_windows(y, m)
        band[nm] = {'p': model.predict(prep(X)[..., None], batch_size=1024, verbose=0).ravel(), 'E': E}
    PAIRS.append({'A': band['A'], 'B': band['B'], 'bA': bA, 'bB': bB})
    if (i + 1) % 10 == 0: print(f'{i+1}/{N_PAIRS} pairs ({time.time()-t0:.0f} s)')
pickle.dump(PAIRS, open(f'{DRIVE}/p6_pairs_spacing.pkl', 'wb'))

HOP = 0.5
def alerts(me, other, thr, k, coop):
    ok = me['p'] >= thr
    if coop: ok &= ~((other['p'] >= thr) & (other['E'] > me['E']))
    al, run, last = [], 0, -1e9
    for i, v in enumerate(ok):
        run = run + 1 if v else 0; t = i * HOP + 1.0
        if run >= k and t - last >= 30: al.append(t); last = t
    return al

THR = {f'{100*(1-q):g}%': float(np.quantile(pva[yva == 0], q)) for q in [0.99, 0.995]}
RULES = [('1%', 4), ('0.5%', 4)]
BOUTS = []                                   # one row per crying bout: who alerted, with and without cooperation
for pr in PAIRS:
    al = {(tn, k, coop, me): alerts(pr[me], pr[ot], THR[tn], k, coop)
          for tn, k in RULES for coop in [False, True] for me, ot in [('A', 'B'), ('B', 'A')]}
    for owner, other, bouts in [('A', 'B', pr['bA']), ('B', 'A', pr['bB'])]:
        for st, en, snr, att in bouts:
            a, b = st / L.SR, en / L.SR + 1.5
            row = {'snr': float(snr), 'att': float(att)}
            for tn, k in RULES:
                for coop in [False, True]:
                    tag = f"{tn}_k{k}_{'coop' if coop else 'solo'}"
                    row[tag + '_owner'] = any(a <= t <= b for t in al[(tn, k, coop, owner)])
                    row[tag + '_neighbour'] = any(a <= t <= b for t in al[(tn, k, coop, other)])
            BOUTS.append(row)

EDGES = [0, 5, 10, 15, 20, 25, 30]
print(f'\n{len(BOUTS)} crying bouts, {N_PAIRS} pairs ({time.time()-t0:.0f} s)')
for tn, k in RULES:
    print(f'\nRule: threshold {tn} FPR, k={k}.  owner% = crying baby\'s own band alerted;  neighbour% = the OTHER band also alerted (wrong bed)')
    print('  attenuation dB   n    owner% solo  neighbour% solo  |  owner% coop  neighbour% coop')
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        rs = [r for r in BOUTS if lo <= r['att'] < hi]
        if not rs: continue
        s = f"{tn}_k{k}_solo"; c = f"{tn}_k{k}_coop"
        m = lambda key: 100 * np.mean([r[key] for r in rs])
        print(f'   {lo:2d}-{hi:2d}          {len(rs):3d}   {m(s+"_owner"):6.1f}       {m(s+"_neighbour"):6.1f}         |  '
              f'{m(c+"_owner"):6.1f}        {m(c+"_neighbour"):6.1f}')
json.dump({'thresholds': THR, 'rules': RULES, 'bouts': BOUTS}, open(f'{DRIVE}/p6_results_cell12.json', 'w'))
print(f'\nSaved p6_results_cell12.json to Drive — {time.time()-t0:.0f} s. Please upload that file here.')
