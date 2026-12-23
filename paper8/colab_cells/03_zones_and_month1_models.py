# %% Paper 8 · Cell 3 — virtual neonatal ward zones, and zone models trained and tested in month 1 (RQ1)
# Needs Drive mounted and Cell 2 finished (p8_all.npz). CPU runtime. About 3-6 minutes.
# Zones: each floor (about 11 x 14 m) is cut into 4 bands along the long (y) axis at the quartiles of its positions.
#   Floor 3 = the neonatal unit: Z1 Exit (y lowest, stair/lift side), Z2 Corridor, Z3 Nursery, Z4 Cot area.
#   Floor 5 = another ward: Z5-Z8. Reaching Z1, or any zone on floor 5, means the infant has left the cot area.
import os, json, time, pickle, numpy as np
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix
DRIVE = '/content/drive/MyDrive/paper8_data'; t0 = time.time()
D = np.load(f'{DRIVE}/p8_all.npz'); R = D['R'].astype(np.int16)
month, tst, camp, x, y, floor = D['month'], D['kind'].astype(bool), D['camp'], D['x'], D['y'], D['floor']
NAMES = ['Z1 Exit', 'Z2 Corridor', 'Z3 Nursery', 'Z4 Cot area', 'Z5 Ward-B 1', 'Z6 Ward-B 2', 'Z7 Ward-B 3', 'Z8 Ward-B 4']

# ---- zones
pos = np.unique(np.stack([np.round(x, 2), np.round(y, 2), floor], 1), axis=0)
CUT = {f: np.quantile(pos[pos[:, 2] == f][:, 1], [0.25, 0.5, 0.75]) for f in (3, 5)}
def zone_of(yy, ff):
    z = np.zeros(len(yy), int)
    for f, off in ((3, 0), (5, 4)):
        m = ff == f; z[m] = off + np.searchsorted(CUT[f], yy[m], side='right')
    return z
Z = zone_of(y, floor); pz = zone_of(pos[:, 1], pos[:, 2].astype(int))
print('Zone boundaries along y (m):', {f: np.round(c, 2).tolist() for f, c in CUT.items()})
for k in range(8): print(f'  {NAMES[k]:13s}: {np.sum(pz == k):3d} positions, {np.sum(Z == k):6d} scans')
np.save(f'{DRIVE}/p8_zone.npy', Z.astype(np.int8)); json.dump({'cuts': {str(k): v.tolist() for k, v in CUT.items()}, 'names': NAMES}, open(f'{DRIVE}/p8_zones.json', 'w'))

# ---- features: not heard (100) -> -105 dBm; scaled 0..1; access points heard in >= 1% of month-1 training scans
def feats(Rx, keep): v = np.where(Rx[:, keep] == 100, -105, Rx[:, keep]).astype(np.float32); return np.clip((v + 105) / 75, 0, 1)
tr = (month == 1) & ~tst; te = (month == 1) & tst
keep = np.where(((R[tr] != 100).mean(0)) >= 0.01)[0]
print(f'\nAccess points kept (heard in >= 1% of month-1 training scans): {len(keep)} of 620')
Xtr, Xte = feats(R[tr], keep), feats(R[te], keep)
train_pos = set(map(tuple, np.stack([np.round(x[tr], 2), np.round(y[tr], 2), floor[tr]], 1)))
seen = np.array([tuple(p) in train_pos for p in np.stack([np.round(x[te], 2), np.round(y[te], 2), floor[te]], 1)])
print(f'Month 1: {tr.sum()} training scans; {te.sum()} test scans ({seen.sum()} at training positions, {(~seen).sum()} at new positions)')

MODELS = {'kNN (k=5, standard)': KNeighborsClassifier(5, weights='distance'),
          'Random forest (100 trees, depth 12)': RandomForestClassifier(100, max_depth=12, n_jobs=-1, random_state=0),
          'Gradient boosting (100 it.)': HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=15, random_state=0),
          'Small neural network (64-32)': MLPClassifier((64, 32), max_iter=300, early_stopping=True, random_state=0)}
OUT = {'n_aps': int(len(keep)), 'models': {}}
def ci(k, n):
    from scipy.stats import beta
    return [float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0]
print('\nmodel                                  zone acc (all / training pos / new pos) | floor acc | exit-zone recall, precision | size')
for name, m in MODELS.items():
    m.fit(Xtr, Z[tr]); p = m.predict(Xte); ok = p == Z[te]; fl_ok = (p >= 4) == (Z[te] >= 4)
    adj = np.mean(np.abs(p[~ok] - Z[te][~ok]) == 1) if (~ok).any() else 0
    ex_t, ex_p = Z[te] == 0, p == 0
    size = len(pickle.dumps(m)) / 1024
    r = {'acc': float(ok.mean()), 'acc_ci': ci(int(ok.sum()), int(ok.size)), 'acc_seen': float(ok[seen].mean()), 'acc_new': float(ok[~seen].mean()),
         'floor_acc': float(fl_ok.mean()), 'errors_to_neighbour_zone': float(adj),
         'exit_recall': float((ex_p & ex_t).sum() / ex_t.sum()), 'exit_precision': float((ex_p & ex_t).sum() / max(ex_p.sum(), 1)),
         'size_kb': round(size, 1), 'confusion': confusion_matrix(Z[te], p, labels=range(8)).tolist()}
    OUT['models'][name] = r
    print(f'{name:38s} {100*r["acc"]:5.1f}% ({100*r["acc_ci"][0]:.1f}-{100*r["acc_ci"][1]:.1f}) / {100*r["acc_seen"]:5.1f}% / {100*r["acc_new"]:5.1f}% | '
          f'{100*r["floor_acc"]:5.1f}% | {100*r["exit_recall"]:5.1f}%, {100*r["exit_precision"]:5.1f}% | {size:7.1f} kB   ({time.time()-t0:.0f} s)')
    print(f'{"":38s} wrong answers that were the neighbouring zone: {100*adj:.0f}%')

# ---- positioning error in metres (secondary measure, standard kNN regression on the same floor)
kr = KNeighborsRegressor(5, weights='distance').fit(Xtr, np.stack([x[tr], y[tr]], 1)); xy = kr.predict(Xte)
err = np.hypot(xy[:, 0] - x[te], xy[:, 1] - y[te]); OUT['knn_error_m'] = {'median': float(np.median(err)), 'p75': float(np.percentile(err, 75)), 'mean': float(err.mean())}
print(f'\nkNN position error (same month): median {np.median(err):.2f} m, 75th percentile {np.percentile(err, 75):.2f} m')
pickle.dump({'keep': keep}, open(f'{DRIVE}/p8_keep_aps.pkl', 'wb'))
json.dump(OUT, open(f'{DRIVE}/p8_results_cell3.json', 'w'))
print(f'\nSaved p8_results_cell3.json ({time.time()-t0:.0f} s). Please paste the output here and upload the JSON.')
