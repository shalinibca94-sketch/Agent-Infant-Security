# %% Paper 8 · Cell 5 — can the band stay accurate for 25 months without re-measuring the ward? (RQ2)
# Needs Drive mounted and Cells 3-4 finished. CPU runtime. About 10-15 minutes.
# Cell 4: around month 11-12 almost half of the access points disappeared and zone accuracy fell from ~84% to ~50%.
# Fixes compared (random forest, the best long-term model in Cell 4; all trained with month-1 labels only):
#   A  baseline: all 87 month-1 access points (as Cell 4)
#   B  ward-owned access points only: the 16 columns of the 4 Wi-Fi devices installed in the area (nearAPs.csv).
#      A hospital controls its own access points and can tell the band their names, which also helps against fake ones.
#   C  relative signal: each scan's values minus its strongest value (removes device and power offsets)
#   D  self-updating: each month the band scores its own unlabelled scans (that month's training set, labels hidden),
#      keeps confident ones (probability >= 0.7) and retrains on month 1 + the last 3 months of such scans;
#      access points first heard in unlabelled scans are added to the model's input.
#   E  D plus a light check: each month, 12 labelled scans at one position per zone (96 scans, a few minutes of staff time)
import os, json, time, glob, pickle, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
DRIVE = '/content/drive/MyDrive/paper8_data'; t0 = time.time()
D = np.load(f'{DRIVE}/p8_all.npz'); R = D['R'].astype(np.int16)
month, tst, camp, x, y, floor = D['month'], D['kind'].astype(bool), D['camp'], D['x'], D['y'], D['floor']
Z = np.load(f'{DRIVE}/p8_zone.npy').astype(int); keep = pickle.load(open(f'{DRIVE}/p8_keep_aps.pkl', 'rb'))['keep']
near = pd.read_csv(glob.glob(f'{DRIVE}/uji/**/nearAPs.csv', recursive=True)[0]); OWN = np.sort(near.DBColumn.values - 1)
RF = lambda: RandomForestClassifier(100, max_depth=12, n_jobs=-1, random_state=0)
def feats(Rx, cols, relative=False):
    v = np.where(Rx[:, cols] == 100, -105, Rx[:, cols]).astype(np.float32)
    if relative: v = np.where(v > -105, v - v.max(1, keepdims=True), -60)
    return np.clip((v + 105) / 75, 0, 1) if not relative else np.clip((v + 60) / 60, 0, 1)
tr = (month == 1) & ~tst; MONTHS = range(1, 26)
def evaluate(pred_fn):
    acc, exr, fl = [], [], []
    for mo in MONTHS:
        te = (month == mo) & tst; p = pred_fn(mo, te); ok = p == Z[te]
        acc.append(float(ok.mean())); fl.append(float(((p >= 4) == (Z[te] >= 4)).mean()))
        et = Z[te] == 0; exr.append(float(((p == 0) & et).sum() / et.sum()))
    return {'acc': acc, 'exit_recall': exr, 'floor_acc': fl}
def show(tag, r): print(f'  {tag:44s} m1 {100*r["acc"][0]:5.1f} | m6 {100*r["acc"][5]:5.1f} | m12 {100*r["acc"][11]:5.1f} | m18 {100*r["acc"][17]:5.1f} | '
                       f'm25 {100*r["acc"][24]:5.1f} | mean 2-25 {100*np.mean(r["acc"][1:]):5.1f} | exit recall 2-25 {100*np.mean(r["exit_recall"][1:]):5.1f} | '
                       f'floor min {100*min(r["floor_acc"]):5.1f}   ({time.time()-t0:.0f} s)')
OUT = {}
print('Ward-owned access points heard per scan, by month (of 16):',
      {mo: round(float((R[month == mo][:, OWN] != 100).sum(1).mean()), 1) for mo in (1, 6, 12, 18, 25)})
print('\nZone accuracy (%) when trained on month-1 labels only:')
for tag, cols, rel in [('A  all month-1 access points (Cell 4)', keep, False), ('B  ward-owned access points only (16)', OWN, False),
                       ('C  relative signal, all month-1 access points', keep, True), ('B+C ward-owned, relative signal', OWN, True)]:
    m = RF().fit(feats(R[tr], cols, rel), Z[tr]); OUT[tag] = evaluate(lambda mo, te: m.predict(feats(R[te], cols, rel))); show(tag, OUT[tag])

def self_update(anchors, cols0, rel, conf=0.7, window=3):
    cols = np.array(sorted(cols0)); pool = []; preds = {}
    m = RF().fit(feats(R[tr], cols, rel), Z[tr]); preds[1] = m
    for mo in range(2, 26):
        u = (month == mo) & ~tst & (camp == 1)                              # this month's scans; labels are NOT used
        pr = m.predict_proba(feats(R[u], cols, rel)); lab = m.classes_[pr.argmax(1)]; ok = pr.max(1) >= conf
        idx = np.where(u)[0]; new = [(idx[ok], lab[ok])]
        if anchors:                                                         # one labelled position per zone
            sel = []
            for zz in range(8):
                cand = idx[Z[idx] == zz]
                if len(cand): p0 = (x[cand[0]], y[cand[0]]); sel += list(cand[(x[cand] == p0[0]) & (y[cand] == p0[1])])
            sel = np.array(sel, int); new.append((sel, Z[sel]))
        pool.append(new); pool = pool[-window:]
        heard = np.where((R[u] != 100).mean(0) >= 0.01)[0]                  # access points this band now hears
        cols = np.array(sorted(set(cols) | set(heard)))
        Xi = [feats(R[tr], cols, rel)]; Yi = [Z[tr]]
        for mth in pool:
            for ii, ll in mth:
                if len(ii): Xi.append(feats(R[ii], cols, rel)); Yi.append(ll)
        m = RF().fit(np.concatenate(Xi), np.concatenate(Yi)); preds[mo] = (m, cols)
        if mo % 6 == 0: print(f'      ... month {mo}: {ok.mean()*100:.0f}% of unlabelled scans confident, {len(cols)} access points in use ({time.time()-t0:.0f} s)')
    def fn(mo, te):
        if mo == 1: return preds[1].predict(feats(R[te], np.array(sorted(cols0)), rel))
        mm, cc = preds[mo]; return mm.predict(feats(R[te], cc, rel))
    return fn
print('\nSelf-updating (month-1 labels; later months unlabelled):')
for tag, anc, cols, rel in [('D  self-updating, all access points', False, keep, False),
                            ('D+C self-updating, relative signal', False, keep, True),
                            ('E  self-updating + 96 labelled check scans/month', True, keep, False)]:
    OUT[tag] = evaluate(self_update(anc, cols, rel)); show(tag, OUT[tag])
c4 = json.load(open(f'{DRIVE}/p8_results_cell4.json'))
print(f'\nFor comparison (Cell 4): random forest retrained every month needs a full re-survey; '
      f'kNN re-survey mean 2-25 = {100*np.mean(c4["resurvey"]["kNN"][1:]):.1f}%, gradient boosting = {100*np.mean(c4["resurvey"]["Gradient boosting"][1:]):.1f}%')
json.dump(OUT, open(f'{DRIVE}/p8_results_cell5.json', 'w'))
print(f'\nSaved p8_results_cell5.json ({time.time()-t0:.0f} s). Please paste the output here and upload the JSON.')
