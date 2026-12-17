# %% Paper 6 · Cell 11 — why published cry-reason accuracies are high: the same data under leaky protocols
# A: random split of 1-s windows (windows of one recording on both sides) + minority oversampling before the split
# B: random split of whole recordings (one family's other recordings may be on both sides)
# C: device-grouped split (Cell 10 protocol, no leakage)
# Run in the same session right after Cell 10 (uses FEATS, Ed, hc, cid, dev, reason, TASKS from Cell 10).
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.ensemble import RandomForestClassifier

W = {'hand-crafted': hc, 'DS-CNN embedding (band model)': Ed}          # window-level features from Cell 10
yw_all = {t: y[cid] for t, y in TASKS.items()}; devw = dev[cid]
def score(y, p): return accuracy_score(y, p), balanced_accuracy_score(y, p)
rng = np.random.default_rng(0); OUT = {}
for task in TASKS:
    print(f'\n=== {task}')
    for fn, Xw_ in W.items():
        yw = yw_all[task]
        # A: oversample minority windows to balance, THEN random 5-fold split of windows (common in published work)
        idx = np.arange(len(yw)); cls, cnt = np.unique(yw, return_counts=True)
        over = np.concatenate([rng.choice(idx[yw == c], cnt.max(), replace=True) for c in cls])
        XA, yA = Xw_[over], yw[over]; pA = np.zeros(len(yA), int)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(XA, yA):
            pA[te] = RandomForestClassifier(300, random_state=0, n_jobs=-1).fit(XA[tr], yA[tr]).predict(XA[te])
        # B: random 5-fold split of recordings (clip-level mean features), no device grouping
        Xc = np.array([Xw_[cid == i].mean(0) for i in range(len(reason))]); yc = TASKS[task]; pB = np.zeros(len(yc), int)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xc, yc):
            pB[te] = RandomForestClassifier(300, random_state=0, n_jobs=-1, class_weight='balanced').fit(Xc[tr], yc[tr]).predict(Xc[te])
        # C: device-grouped 5-fold split (same classifier, no leakage)
        pC = np.zeros(len(yc), int)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Xc, yc, dev):
            pC[te] = RandomForestClassifier(300, random_state=0, n_jobs=-1, class_weight='balanced').fit(Xc[tr], yc[tr]).predict(Xc[te])
        r = {'A_windows_oversampled': score(yA, pA), 'B_recordings_random': score(yc, pB), 'C_device_grouped': score(yc, pC)}
        OUT[f'{task}|{fn}'] = r
        print(f'  {fn:32s} accuracy / balanced accuracy:  A leaky windows {r["A_windows_oversampled"][0]:.3f} / {r["A_windows_oversampled"][1]:.3f}'
              f' | B random recordings {r["B_recordings_random"][0]:.3f} / {r["B_recordings_random"][1]:.3f}'
              f' | C device-grouped {r["C_device_grouped"][0]:.3f} / {r["C_device_grouped"][1]:.3f}')
import json; json.dump(OUT, open(f'{DRIVE}/p6_results_cell11.json', 'w'), indent=1); print('\nSaved to Drive')
