# Real-signal validation of the live-agent fingerprint localiser (Paper 4, Section 6.9, Table 14)
# Data: Mohammadi M, Al-Fuqaha A. BLE RSSI Dataset for Indoor Localization and Navigation. UCI ML Repository,
#       doi:10.24432/C54G80 (13 iBeacons, Waldo Library, Western Michigan University; 1,420 labelled scans).
# Run in Colab or locally; the data are downloaded from UCI (not redistributed here).
import subprocess, glob
subprocess.run('wget -q -O ble.zip "https://archive.ics.uci.edu/static/public/435/ble+rssi+dataset+for+indoor+localization+and+navigation.zip" && unzip -o -q ble.zip -d ble_data', shell=True, check=True)
# %% Cell R1 — Real-signal validation of the fault-tolerant localiser (UCI BLE RSSI dataset, 13 beacons)
import numpy as np, pandas as pd, json, time, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
t_ = time.time()
csv = [f for f in glob.glob('ble_data/**/*.csv', recursive=True) if 'unlabeled' not in f.lower()][0]
df = pd.read_csv(csv)                                        # Mohammadi & Al-Fuqaha, Waldo Library, WMU
B = [c for c in df.columns if str(c).lower().startswith('b30')]          # the 13 beacon columns
loc = [c for c in df.columns if 'location' in str(c).lower()][0]
df = df.dropna(subset=[loc]).reset_index(drop=True)
R = df[B].astype(float).values; R[R <= -150] = np.nan                    # -200 = not heard
lab = df[loc].astype(str).values
print(f'{len(df)} labelled scans, {len(B)} beacons, {len(set(lab))} grid cells')

# grid coordinates from labels like 'O02' (column letter, row number); 4 zones = quarters along the long axis
col = np.array([ord(s[0].upper()) - 65 for s in lab]); row = np.array([int(s[1:]) for s in lab])
ax = col if np.ptp(col) >= np.ptp(row) else row
edges = np.quantile(ax, [0.25, 0.5, 0.75]); zone = np.digitize(ax, edges)
cells = np.array(sorted(set(lab))); cix = {c: i for i, c in enumerate(cells)}
cxy = np.array([[ord(c[0].upper()) - 65, int(c[1:])] for c in cells], float)
czone = np.array([zone[lab == c][0] for c in cells])

SENS, SIG = -100.0, 6.0
def fit(Rtr, ltr):
    MU = np.full((len(cells), len(B)), np.nan); HEAR = np.zeros((len(cells), len(B)))
    for c in cells:
        k = ltr == c
        if k.any():
            v = Rtr[k]; HEAR[cix[c]] = np.mean(~np.isnan(v), 0)
            with np.errstate(all='ignore'): MU[cix[c]] = np.nanmean(v, 0)
    return MU, HEAR

def proposed(r, live, MU, HEAR):
    """Missing-aware MAP over grid cells using only LIVE beacons (Eq. 3 of the paper)."""
    s = np.zeros(len(cells))
    for b in np.where(live)[0]:
        heard_p = np.clip(HEAR[:, b], 0.02, 0.98)
        if np.isnan(r[b]):                                      # live beacon not heard
            s += np.log(1 - heard_p)
        else:
            mu = np.where(np.isnan(MU[:, b]), SENS, MU[:, b])
            s += np.log(heard_p) - (r[b] - mu) ** 2 / (2 * SIG ** 2)
    return int(np.argmax(s))

def run(fail, reps, seed=0):
    rng = np.random.default_rng(seed); out = {'proposed': [], 'knn': []}
    for rep in range(reps):
        tr, te = train_test_split(np.arange(len(lab)), test_size=0.3, random_state=rep, stratify=zone)
        MU, HEAR = fit(R[tr], lab[tr])
        Xtr = np.nan_to_num(R[tr], nan=-200.0)
        knn = KNeighborsClassifier(n_neighbors=3).fit(Xtr, lab[tr])
        for i in te:
            live = np.ones(len(B), bool); live[rng.choice(len(B), fail, replace=False)] = False
            r = R[i].copy(); r[~live] = np.nan                  # dead beacons are silent
            truth = cix[lab[i]]
            p = proposed(r, live, MU, HEAR)
            k = cix[knn.predict(np.nan_to_num(r, nan=-200.0)[None])[0]]
            for name, g in [('proposed', p), ('knn', k)]:
                out[name].append((g == truth, czone[g] == czone[truth], np.abs(cxy[g] - cxy[truth]).max()))
    return {m: np.array(v, float) for m, v in out.items()}

RES = []
print(f"{'dead':>4} {'method':>9} {'cell acc':>9} {'zone acc':>9} {'within 1 cell':>14} {'mean err (cells)':>17}")
for f in [0, 1, 2, 3, 4, 5, 6]:
    o = run(f, reps=5)
    for m in ['proposed', 'knn']:
        a = o[m]; r_ = dict(dead=f, method=m, cell_acc=a[:, 0].mean(), zone_acc=a[:, 1].mean(),
                            within1=(a[:, 2] <= 1).mean(), mean_err=a[:, 2].mean())
        RES.append(r_); print(f"{f:>4} {m:>9} {r_['cell_acc']:9.3f} {r_['zone_acc']:9.3f} {r_['within1']:14.3f} {r_['mean_err']:17.2f}")
pd.DataFrame(RES).to_csv('paper4_real_rssi_localisation.csv', index=False)
print(f'Cell R1 done ({time.time()-t_:.0f} s): saved paper4_real_rssi_localisation.csv')

# %% Cell R2 — Same data, evaluated the way the paper's localiser works (pre-specified, not tuned):
#  (a) a 3-s window: 3 scans from the same position are combined (a beacon counts as heard if heard in any scan,
#      its RSSI is the mean of the scans that heard it), as in Section 4.3 (EMA, heard within the last 3 s);
#  (b) the zone decision uses the whole posterior (sum of posterior over the cells of each zone), as e_loc does.
# kNN gets exactly the same combined input, and its zone is taken from its class probabilities.
def scores(r, live, MU, HEAR):
    s = np.zeros(len(cells))
    for b in np.where(live)[0]:
        hp = np.clip(HEAR[:, b], 0.02, 0.98)
        if np.isnan(r[b]): s += np.log(1 - hp)
        else:
            mu = np.where(np.isnan(MU[:, b]), SENS, MU[:, b])
            s += np.log(hp) - (r[b] - mu) ** 2 / (2 * SIG ** 2)
    p = np.exp(s - s.max()); return p / p.sum()

ZONES = np.unique(czone)
def run2(fail, reps, W=3, seed=1):
    rng = np.random.default_rng(seed); out = {'proposed': [], 'knn': []}
    for rep in range(reps):
        tr, te = train_test_split(np.arange(len(lab)), test_size=0.3, random_state=rep, stratify=zone)
        MU, HEAR = fit(R[tr], lab[tr])
        knn = KNeighborsClassifier(n_neighbors=3).fit(np.nan_to_num(R[tr], nan=-200.0), lab[tr])
        kcls = np.array([cix[c] for c in knn.classes_])
        te_by_cell = {}
        for i in te: te_by_cell.setdefault(lab[i], []).append(i)
        for c, idx in te_by_cell.items():
            if len(idx) < W: continue
            for _ in range(len(idx)):                          # one window per test scan of this cell
                pick = rng.choice(idx, W, replace=False)
                live = np.ones(len(B), bool); live[rng.choice(len(B), fail, replace=False)] = False
                win = R[pick].copy(); win[:, ~live] = np.nan
                with np.errstate(all='ignore'): r = np.nanmean(win, 0)
                truth = cix[c]
                post = scores(r, live, MU, HEAR); g = int(np.argmax(post))
                zp = max(ZONES, key=lambda z: post[czone == z].sum())
                kp = np.zeros(len(cells)); kp[kcls] = knn.predict_proba(np.nan_to_num(r, nan=-200.0)[None])[0]
                gk = int(np.argmax(kp)); zk = max(ZONES, key=lambda z: kp[czone == z].sum())
                for name, gg, zz in [('proposed', g, zp), ('knn', gk, zk)]:
                    out[name].append((gg == truth, zz == czone[truth], np.abs(cxy[gg] - cxy[truth]).max()))
    return {m: np.array(v, float) for m, v in out.items()}

RES2 = []
print(f"{'dead':>4} {'method':>9} {'cell acc':>9} {'zone acc':>9} {'within 1 cell':>14} {'mean err (cells)':>17}")
for f in [0, 1, 2, 3, 4, 5, 6]:
    o = run2(f, reps=5)
    for m in ['proposed', 'knn']:
        a = o[m]; r_ = dict(dead=f, method=m, cell_acc=a[:, 0].mean(), zone_acc=a[:, 1].mean(),
                            within1=(a[:, 2] <= 1).mean(), mean_err=a[:, 2].mean(), n=len(a))
        RES2.append(r_); print(f"{f:>4} {m:>9} {r_['cell_acc']:9.3f} {r_['zone_acc']:9.3f} {r_['within1']:14.3f} {r_['mean_err']:17.2f}")
print('test windows per method and setting:', RES2[0]['n'])
pd.DataFrame(RES2).to_csv('paper4_real_rssi_localisation_3s.csv', index=False)
print('Cell R2 done: saved paper4_real_rssi_localisation_3s.csv')
