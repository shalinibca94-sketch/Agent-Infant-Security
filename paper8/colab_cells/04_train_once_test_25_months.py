# %% Paper 8 · Cell 4 — train once in month 1, test on every month up to 25 (RQ2, the long-term question)
# Needs Drive mounted and Cell 3 finished. CPU runtime. About 5-8 minutes.
# Reference ("re-survey every month"): the same model retrained each month on that month's own training set (trn01),
# which shows what is lost by never updating the band.
import os, json, time, pickle, joblib, numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
DRIVE = '/content/drive/MyDrive/paper8_data'; t0 = time.time()
D = np.load(f'{DRIVE}/p8_all.npz'); R = D['R'].astype(np.int16)
month, tst, camp, x, y, floor = D['month'], D['kind'].astype(bool), D['camp'], D['x'], D['y'], D['floor']
Z = np.load(f'{DRIVE}/p8_zone.npy').astype(int); keep = pickle.load(open(f'{DRIVE}/p8_keep_aps.pkl', 'rb'))['keep']
def feats(Rx): v = np.where(Rx[:, keep] == 100, -105, Rx[:, keep]).astype(np.float32); return np.clip((v + 105) / 75, 0, 1)
X = feats(R); tr = (month == 1) & ~tst
train_pos = set(map(tuple, np.stack([np.round(x[tr], 2), np.round(y[tr], 2), floor[tr]], 1)))
seen = np.array([tuple(p) in train_pos for p in np.stack([np.round(x, 2), np.round(y, 2), floor], 1)])
MK = {'kNN': lambda: KNeighborsClassifier(5, weights='distance'),
      'Random forest': lambda: RandomForestClassifier(100, max_depth=12, n_jobs=-1, random_state=0),
      'Gradient boosting': lambda: HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=15, random_state=0),
      'Neural network': lambda: MLPClassifier((64, 32), max_iter=300, early_stopping=True, random_state=0)}
OUT = {'months': list(range(1, 26)), 'train_once': {}, 'resurvey': {}}
print('Train once on month 1, test on each month (zone accuracy, %; all test scans of that month)')
for name, mk in MK.items():
    m = mk().fit(X[tr], Z[tr]); joblib.dump(m, f'{DRIVE}/p8_model_{name.replace(" ", "_")}.joblib')
    acc, acc_new, fl, exr, exp_ = [], [], [], [], []
    for mo in range(1, 26):
        te = (month == mo) & tst; p = m.predict(X[te]); ok = p == Z[te]
        acc.append(float(ok.mean())); acc_new.append(float(ok[~seen[te]].mean())); fl.append(float(((p >= 4) == (Z[te] >= 4)).mean()))
        et, ep = Z[te] == 0, p == 0; exr.append(float((et & ep).sum() / et.sum())); exp_.append(float((et & ep).sum() / max(ep.sum(), 1)))
    OUT['train_once'][name] = {'acc': acc, 'acc_new': acc_new, 'floor_acc': fl, 'exit_recall': exr, 'exit_precision': exp_}
    print(f'  {name:18s} m1 {100*acc[0]:5.1f} | m3 {100*acc[2]:5.1f} | m6 {100*acc[5]:5.1f} | m12 {100*acc[11]:5.1f} | m18 {100*acc[17]:5.1f} | '
          f'm25 {100*acc[24]:5.1f} | mean 2-25 {100*np.mean(acc[1:]):5.1f} | worst {100*min(acc):5.1f} (month {1+int(np.argmin(acc))}) | '
          f'floor min {100*min(fl):5.1f} | exit recall mean {100*np.mean(exr[1:]):5.1f}   ({time.time()-t0:.0f} s)')

print('\nReference: retrained every month on that month\'s own training set trn01 (576 scans)')
for name in ('kNN', 'Gradient boosting'):
    acc = []
    for mo in range(1, 26):
        trm = (month == mo) & ~tst & (camp == 1); te = (month == mo) & tst
        acc.append(float((MK[name]().fit(X[trm], Z[trm]).predict(X[te]) == Z[te]).mean()))
    OUT['resurvey'][name] = acc
    print(f'  {name:18s} m1 {100*acc[0]:5.1f} | m6 {100*acc[5]:5.1f} | m12 {100*acc[11]:5.1f} | m25 {100*acc[24]:5.1f} | mean 2-25 {100*np.mean(acc[1:]):5.1f}   ({time.time()-t0:.0f} s)')

print('\nAccess points: share of month-1 access points still heard, and new ones, by month')
base = set(np.where((R[(month == 1)] != 100).mean(0) >= 0.01)[0]); OUT['ap_turnover'] = []
for mo in (1, 3, 6, 9, 12, 15, 18, 21, 25):
    cur = set(np.where((R[month == mo] != 100).mean(0) >= 0.01)[0])
    OUT['ap_turnover'].append({'month': mo, 'still_heard': len(base & cur) / len(base), 'new': len(cur - base)})
    print(f'  month {mo:2d}: {100*len(base & cur)/len(base):5.1f}% of month-1 access points still heard; {len(cur - base):3d} new access points')
json.dump(OUT, open(f'{DRIVE}/p8_results_cell4.json', 'w'))
print(f'\nSaved p8_results_cell4.json and the 4 models ({time.time()-t0:.0f} s). Please paste the output here and upload the JSON.')
