# %% Paper 8 · Cell 7 — detecting attacks on the band's Wi-Fi tracking: jamming, shielding, spoofing (RQ4)
# Needs Drive mounted and Cells 3-6 finished. CPU runtime. About 15-25 minutes.
# Each recording session is replayed as a stream: one band scan every 3 s, in recording order, with band conditions
# (6 dB body/cot loss, 20% missed access points, 10 strongest only). One attack of 30-120 s is injected per stream:
#   jam_full     all access points lost (strong jammer)
#   jam_partial  70% of access points lost, the rest 10 dB weaker
#   shield       metal foil or bag: all signals 20-40 dB weaker
#   spoof_blend  fake access points replay cot-area scans recorded earlier; the band hears real and fake signals
#   spoof_replay perfect replay of cot-area scans with the real signals shielded (strongest attack)
# A small gradient-boosting detector uses 11 features of each scan compared with the band's own last minute.
# It is trained on month-1 sessions with simulated attacks and tested on months 2-25 (new attack draws).
# Measures: attacks detected, seconds to detection, false attack alarms per hour on attack-free streams.
import os, json, time, pickle, numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import NearestNeighbors
DRIVE = '/content/drive/MyDrive/paper8_data'; t0 = time.time(); STEP = 3.0
D = np.load(f'{DRIVE}/p8_all.npz'); R = D['R'].astype(np.int16)
month, tst, camp, tms = D['month'], D['kind'].astype(bool), D['camp'], D['tms']
Z = np.load(f'{DRIVE}/p8_zone.npy').astype(int); keep = pickle.load(open(f'{DRIVE}/p8_keep_aps.pkl', 'rb'))['keep']
ATT = ['jam_full', 'jam_partial', 'shield', 'spoof_blend', 'spoof_replay']

def degrade(v, rng, att=6, drop=0.2, topn=10):         # v: dBm with -200 = not heard
    v = v - att; v[v < -100] = -200
    v[(rng.random(v.shape) < drop) & (v > -200)] = -200
    thr = -np.sort(-v, 1)[:, topn - 1:topn]; v[v < thr] = -200; return v
def raw(idx): return np.where(R[idx][:, keep] == 100, -200, R[idx][:, keep]).astype(np.float32)
def rel(v):
    h = v > -200; mx = np.where(h.any(1, keepdims=True), np.where(h, v, -999).max(1, keepdims=True), 0)
    return np.where(h, np.clip((v - mx + 60) / 60, 0, 1), 0).astype(np.float32)

# zone model (band-aware random forest, as Cell 6) and month-1 reference fingerprints
rng = np.random.default_rng(0); tr = (month == 1) & ~tst; itr = np.where(tr)[0]
Xa = np.concatenate([rel(raw(itr))] + [rel(degrade(raw(itr), rng, att=rng.choice([0, 3, 6, 10]), drop=rng.choice([0, .1, .2, .3]),
                                                   topn=rng.choice([8, 10, 15]))) for _ in range(3)])
zm = RandomForestClassifier(100, max_depth=12, n_jobs=-1, random_state=0).fit(Xa, np.tile(Z[tr], 4))
nn_ref = NearestNeighbors(n_neighbors=1).fit(rel(raw(itr)))
print(f'zone model and reference ready ({time.time()-t0:.0f} s)')

def sessions(m_sel, kind_tst):
    out = []
    for mo in m_sel:
        for c in np.unique(camp[(month == mo) & (tst == kind_tst)]):
            idx = np.where((month == mo) & (tst == kind_tst) & (camp == c))[0]; out.append(idx[np.argsort(tms[idx])])
    return out
def inject(v, idx, kind, rng, mo):
    n = len(v); L = int(rng.uniform(30, 120) / STEP); s = int(rng.integers(40, n - L - 5)); v = v.copy(); a = slice(s, s + L)
    if kind == 'jam_full': v[a] = -200
    elif kind == 'jam_partial':
        w = v[a] - 10; w[rng.random(w.shape) < 0.7] = -200; w[w < -100] = -200; v[a] = w
    elif kind == 'shield':
        w = v[a] - rng.uniform(20, 40); w[w < -100] = -200; v[a] = w
    else:
        src = np.where((month == mo) & ~tst & (camp == 1) & (Z == 3))[0]          # cot-area scans recorded earlier
        rep = degrade(raw(rng.choice(src, L)), rng)
        v[a] = np.maximum(v[a], rep - rng.uniform(0, 6)) if kind == 'spoof_blend' else rep
    lab = np.zeros(n, int); lab[a] = 1; return v, lab, s, L

def features(v):
    n = len(v); h = v > -200; nh = h.sum(1).astype(float); mx = np.where(h.any(1), np.where(h, v, -999).max(1), -110.0)
    X = rel(v); P = zm.predict_proba(X); z = P.argmax(1); ent = -(P * np.log(P + 1e-9)).sum(1)
    nov = nn_ref.kneighbors(X)[0][:, 0]; F = np.zeros((n, 11), np.float32)
    for t in range(n):
        lo = max(0, t - 20); prev = slice(lo, t) if t > 0 else slice(0, 1)
        mn = np.median(nh[prev]); mm = np.median(mx[prev]); mnov = np.median(nov[prev]); seen = h[prev].any(0)
        F[t] = [nh[t] / max(mn, 1), nh[t], mx[t], mx[t] - mm, nov[t] / max(mnov, 1e-3), nov[t], ent[t],
                abs(z[t] - z[t - 1]) + 4 * ((z[t] >= 4) != (z[t - 1] >= 4)) if t else 0,
                (h[t] & ~seen).sum() / max(h[t].sum(), 1), (seen & ~h[t]).sum() / max(seen.sum(), 1), P[t, 4:].sum()]
    return F, z

def build(sess, seed, with_attacks=True):
    rng = np.random.default_rng(seed); rows = []
    for i, idx in enumerate(sess):
        base = degrade(raw(idx), rng); mo = int(month[idx[0]])
        Fn, zn = features(base); rows.append(('none', Fn, np.zeros(len(idx), int), None, zn, Z[idx]))
        if with_attacks:
            k = ATT[(i + seed) % len(ATT)]
            va, la, s, L = inject(base, idx, k, rng, mo); Fa, za = features(va); rows.append((k, Fa, la, (s, L), za, Z[idx]))
    return rows
train = []
for rep in range(2): train += build(sessions([1], False), seed=100 + rep)
print(f'training streams built ({time.time()-t0:.0f} s)')
Xt = np.concatenate([r[1] for r in train]); yt = np.concatenate([r[2] for r in train])
det = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, class_weight='balanced', random_state=0).fit(Xt, yt)
neg = det.predict_proba(Xt[yt == 0])[:, 1]
TEST = []
for mo in range(2, 26): TEST += build(sessions([mo], True), seed=1000 + mo)
print(f'test streams built: {len(TEST)} ({time.time()-t0:.0f} s)')

def alarms(score, thr, k=2, refr=int(60 / STEP)):
    out, run, last = [], 0, -10 ** 9
    for t, s_ in enumerate(score):
        run = run + 1 if s_ >= thr else 0
        if run >= k and t - last > refr: out.append(t); last = t
    return out
OUT = {'per_threshold': {}}
QS = [0.995, 0.999, 0.9995]
for q in QS:
    thr = float(np.quantile(neg, q)); fa, hrs = 0, 0.0; res = {a: {'found': [], 'delay': []} for a in ATT}
    for kind, F, lab, win, za, ztrue in TEST:
        al = alarms(det.predict_proba(F)[:, 1], thr)
        if kind == 'none': fa += len(al); hrs += len(F) * STEP / 3600; continue
        s, L = win; hit = [t for t in al if s <= t <= s + L + 3]
        res[kind]['found'].append(bool(hit))
        if hit: res[kind]['delay'].append((hit[0] - s) * STEP)
    OUT['per_threshold'][str(q)] = {'false_alarms_per_h': fa / hrs, 'hours': hrs,
                                    **{a: {'detected': float(np.mean(res[a]['found'])) if res[a]['found'] else None, 'n': len(res[a]['found']),
                                           'median_delay_s': float(np.median(res[a]['delay'])) if res[a]['delay'] else None,
                                           'delays_s': res[a]['delay']} for a in ATT}}
    print(f'\nthreshold q = {q}: false attack alarms {fa/hrs:.2f} per hour over {hrs:.1f} attack-free hours')
    for a in ATT:
        r = OUT['per_threshold'][str(q)][a]
        if r['n']: print(f'  {a:13s}: detected {100*r["detected"]:5.1f}% of {r["n"]}, median {r["median_delay_s"]} s after the attack began')

# what the zone model itself reports during attacks (does the attack fool it?)
print('\nZone reported during the attack (share of attack scans):')
OUT['zone_during_attack'] = {}
for a in ATT:
    zs = [r[4][r[2] == 1] for r in TEST if r[0] == a]
    if not zs: continue
    z = np.concatenate(zs); OUT['zone_during_attack'][a] = np.bincount(z, minlength=8).tolist()
    print(f'  {a:13s}: cot area {100*np.mean(z == 3):5.1f}% | exit {100*np.mean(z == 0):5.1f}% | other {100*np.mean((z != 3) & (z != 0)):5.1f}%')
imp = dict(zip(['heard_ratio', 'heard', 'max_rss', 'max_rss_change', 'novelty_ratio', 'novelty', 'zone_entropy', 'zone_jump',
                'new_ap_share', 'lost_ap_share', 'p_other_floor'], np.round(Xt.std(0), 3).tolist()))
OUT['feature_sd'] = imp
json.dump(OUT, open(f'{DRIVE}/p8_results_cell7.json', 'w'))
print(f'\nSaved p8_results_cell7.json ({time.time()-t0:.0f} s). Please paste the output here and upload the JSON.')
