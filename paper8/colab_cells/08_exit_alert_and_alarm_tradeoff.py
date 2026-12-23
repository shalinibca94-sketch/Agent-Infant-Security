# %% Paper 8 · Cell 8 — exit alerts on carry paths, and the false-alarm trade-off of the attack detector (RQ5, RQ4)
# Needs Drive mounted and Cells 3-7 finished (uses p8_zone_int8.tflite from Cell 6). CPU runtime. About 15-25 minutes.
# Part A: the on-band 8-bit network (Cell 6) runs on simulated carry paths in months 2-25: the infant rests 30 s in the
#   cot area, then is carried along floor 3 towards the exit (about 1 m/s, one scan every 3 s, band conditions).
#   Exit alert: mean probability of "exit zone or other floor" over the last w scans >= theta.
#   The path ends with 15 s at the exit door or lift. Alert time is measured from the first scan inside the exit zone
#   (negative = alert while still in the corridor); a path counts as alerted if the alert comes before the path ends.
#   False exit alerts are counted on attack-free streams of scans recorded in the cot area, nursery and corridor.
# Part B: Cell 7's attack detector with a longer confirmation (k scans in a row) to cut false attack alarms.
import os, json, time, pickle, urllib.request, contextlib, io, numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import NearestNeighbors
DRIVE = '/content/drive/MyDrive/paper8_data'; t0 = time.time(); STEP = 3.0
D = np.load(f'{DRIVE}/p8_all.npz'); R = D['R'].astype(np.int16)
month, tst, camp, x, y, floor, tms = D['month'], D['kind'].astype(bool), D['camp'], D['x'], D['y'], D['floor'], D['tms']
Z = np.load(f'{DRIVE}/p8_zone.npy').astype(int); keep = pickle.load(open(f'{DRIVE}/p8_keep_aps.pkl', 'rb'))['keep']
def degrade(v, rng, att=6, drop=0.2, topn=10):
    v = v - att; v[v < -100] = -200; v[(rng.random(v.shape) < drop) & (v > -200)] = -200
    thr = -np.sort(-v, 1)[:, topn - 1:topn]; v[v < thr] = -200; return v
def raw(idx): return np.where(R[idx][:, keep] == 100, -200, R[idx][:, keep]).astype(np.float32)
def rel(v):
    h = v > -200; mx = np.where(h.any(1, keepdims=True), np.where(h, v, -999).max(1, keepdims=True), 0)
    return np.where(h, np.clip((v - mx + 60) / 60, 0, 1), 0).astype(np.float32)
import tensorflow as tf
with contextlib.redirect_stderr(io.StringIO()): it = tf.lite.Interpreter(model_path=f'{DRIVE}/p8_zone_int8.tflite')
inp, out = it.get_input_details()[0], it.get_output_details()[0]
def prob(X):
    s, zp = inp['quantization']; Xq = np.clip(np.round(X / s + zp), -128, 127).astype(np.int8)
    it.resize_tensor_input(inp['index'], Xq.shape); it.allocate_tensors(); it.set_tensor(inp['index'], Xq); it.invoke()
    so, zo = out['quantization']; return (it.get_tensor(out['index']).astype(np.float32) - zo) * so
def p_out(P): return P[:, 0] + P[:, 4:].sum(1)                       # exit zone or any zone on the other floor
def smooth(p, w): c = np.concatenate([[0], np.cumsum(p)]); i = np.arange(1, len(p) + 1); return (c[i] - c[np.maximum(i - w, 0)]) / np.minimum(i, w)

# ---------------- Part A
rng = np.random.default_rng(7); PATHS = []
for mo in range(2, 26):
    te = np.where((month == mo) & tst & (floor == 3))[0]
    pos = np.unique(np.stack([np.round(x[te], 2), np.round(y[te], 2)], 1), axis=0)
    for r in range(20):
        start = pos[(pos[:, 1] > np.quantile(pos[:, 1], 0.8))]; cur = start[rng.integers(len(start))]; seq = [cur] * 10
        while True:
            nxt = pos[(pos[:, 1] < cur[1] - 2) & (pos[:, 1] >= cur[1] - 4.5)]
            if not len(nxt): break
            cur = nxt[rng.integers(len(nxt))]; seq.append(cur)
        door = pos[pos[:, 1] <= np.quantile(pos[:, 1], 0.08)]                 # waiting at the exit door / lift
        seq += [door[rng.integers(len(door))] for _ in range(5)]
        idx = [rng.choice(te[(np.round(x[te], 2) == p[0]) & (np.round(y[te], 2) == p[1])]) for p in seq]
        PATHS.append((np.array(idx), p_out(prob(rel(degrade(raw(np.array(idx)), rng))))))
REST = {'cot area and nursery': [], 'corridor': []}
for mo in range(2, 26):
    for c in np.unique(camp[(month == mo) & tst]):
        idx = np.where((month == mo) & tst & (camp == c) & (floor == 3))[0]; idx = idx[np.argsort(tms[idx])]
        for nm, zs in [('cot area and nursery', (2, 3)), ('corridor', (1,))]:
            sel = idx[np.isin(Z[idx], zs)]
            if len(sel): REST[nm].append(p_out(prob(rel(degrade(raw(sel), rng)))))
print(f'{len(PATHS)} carry paths; attack-free hours: ' + ', '.join(f'{k} {sum(map(len, v))*STEP/3600:.1f} h' for k, v in REST.items()) + f' ({time.time()-t0:.0f} s)')

def first_alarm(p, w, th): s = smooth(p, w); h = np.where(s >= th)[0]; return h[0] if len(h) else None
def false_alarms(streams, w, th, refr=int(60 / STEP)):
    n, hrs = 0, 0.0
    for p in streams:
        s = smooth(p, w); last = -10 ** 9
        for t in np.where(s >= th)[0]:
            if t - last > refr: n += 1; last = t
        hrs += len(p) * STEP / 3600
    return n / hrs
A = []
print('\nPart A. Exit alert (on-band 8-bit network, band conditions, months 2-25)')
print('window  theta | paths alerted before leaving | median alert time vs entering exit zone | false exit alerts per hour: cot/nursery, corridor')
for w in (1, 3, 5):
    for th in (0.5, 0.6, 0.7, 0.8, 0.9):
        times = []
        for idx, p in PATHS:
            ent = np.where(Z[idx] == 0)[0]; e0 = ent[0] if len(ent) else len(idx) - 1
            a = first_alarm(p[10:], w, th)                                 # after the 30-s rest
            times.append(None if a is None else (a + 10 - e0) * STEP)
        got = [t for t in times if t is not None]
        row = {'w': w, 'theta': th, 'alerted': len(got) / len(times), 'median_time_s': float(np.median(got)) if got else None,
               'fa_cot_nursery': false_alarms(REST['cot area and nursery'], w, th), 'fa_corridor': false_alarms(REST['corridor'], w, th), 'times_s': got}
        A.append(row)
        print(f'  {w}     {th:.1f}  |          {100*row["alerted"]:5.1f}%            |      {row["median_time_s"]} s'
              f'                          |   {row["fa_cot_nursery"]:6.2f}, {row["fa_corridor"]:6.2f}')
print(f'({time.time()-t0:.0f} s)')

# ---------------- Part B: attack detector with longer confirmation (re-uses Cell 7 code)
src = urllib.request.urlopen('https://raw.githubusercontent.com/shalinibca94-sketch/agent-infant-security/4cf5174/paper8/colab_cells/07_attack_detection.py').read().decode()
exec(src[src.index('ATT = ['):src.index("OUT = {'per_threshold': {}}")])
B = []
print('\nPart B. Attack detector: confirmation length k (scans in a row) and threshold q')
for k in (2, 3, 5):
    for q in (0.999, 0.9995, 0.9999):
        thr = float(np.quantile(neg, q)); fa, hrs, fa_early, h_early = 0, 0.0, 0, 0.0; res = {a: [] for a in ATT}; dl = {a: [] for a in ATT}
        for kind, F, lab, win, za, ztrue in TEST:
            al = alarms(det.predict_proba(F)[:, 1], thr, k=k)
            if kind == 'none': fa += len(al); hrs += len(F) * STEP / 3600; continue
            s, L = win; hit = [t for t in al if s <= t <= s + L + 3]; res[kind].append(bool(hit))
            if hit: dl[kind].append((hit[0] - s) * STEP)
        row = {'k': k, 'q': q, 'fa_per_h': fa / hrs, **{a: float(np.mean(res[a])) for a in ATT},
               **{a + '_delay': (float(np.median(dl[a])) if dl[a] else None) for a in ATT}}
        B.append(row)
        print(f'  k={k} q={q}: false {fa/hrs:5.2f}/h | ' + ' | '.join(f'{a} {100*row[a]:5.1f}% ({row[a+"_delay"]} s)' for a in ATT))
json.dump({'exit': A, 'attack': B}, open(f'{DRIVE}/p8_results_cell8.json', 'w'))
print(f'\nSaved p8_results_cell8.json ({time.time()-t0:.0f} s). Please paste the output here and upload the JSON.')
