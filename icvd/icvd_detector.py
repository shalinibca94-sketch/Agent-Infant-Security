# ICVD crib-take detector (Paper 4, Section 5.6 and Tables 10-11)
# Requires access to the Infant Care Video Dataset (ICVD) under its data-use agreement:
#   Bogdanov I, Green J. IEEE COMPSAC 2025, doi:10.1109/COMPSAC65507.2025.00299
# No ICVD clips, frames or derived features are included in this repository.
# Run in Google Colab with a T4 GPU after downloading and extracting the 456x256 version
# (videos in /content/icvd-456/456x256, metadata.csv in /content/drive/MyDrive/ICVD/456x256).
# Cell 7 writes icvd_scores_unseen_camera.csv, which Cells 14-16 of paper4_simulation.py use.

# %% Cells 1-3 — Mount Drive, download ICVD with your own Hugging Face token (getpass), run the
# dataset's extract.py --resolution 456x256 --output /content/icvd-456  (see the dataset README)
from google.colab import drive
drive.mount('/content/drive')

# %% Cell 4 (v2) — Extract clip features with MobileNetV3-Small; frames decoded with ffmpeg
import os, time, subprocess, numpy as np, pandas as pd, torch, torchvision
ROOT = '/content/icvd-456/456x256'                       # extracted videos
TAB  = '/content/drive/MyDrive/ICVD/456x256'             # metadata.csv in Drive
OUT  = '/content/drive/MyDrive/ICVD/features_mnv3s_8f.npz'
N, W, H = 8, 456, 256
assert os.path.isdir(ROOT), 'Videos not found: run the extract cell first, then run this cell again.'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', dev)

cnn = torchvision.models.mobilenet_v3_small(weights=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
cnn.classifier = torch.nn.Identity()                     # 576-d pooled embedding
cnn = cnn.eval().to(dev)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

def duration(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                        '-of', 'default=nw=1:nk=1', path], capture_output=True, text=True)
    try: return float(r.stdout.strip())
    except ValueError: return 0.0

def read_frames(path):
    d = duration(path)
    if d <= 0: return []
    cmd = ['ffmpeg', '-v', 'error', '-i', path, '-vf', f'fps={N/d:.6f},scale={W}:{H}',
           '-frames:v', str(N), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    raw = subprocess.run(cmd, capture_output=True).stdout
    k = len(raw) // (W * H * 3)
    if k == 0: return []
    fr = list(np.frombuffer(raw[:k * W * H * 3], np.uint8).reshape(k, H, W, 3))
    while len(fr) < N: fr.append(fr[-1])                 # pad very short clips
    return fr[:N]

def motion(frames):
    g = [f.astype(np.float32).mean(2) / 255 for f in frames]
    h = H // 2
    up = [np.abs(g[i+1][:h] - g[i][:h]).mean() for i in range(N - 1)]
    lo = [np.abs(g[i+1][h:] - g[i][h:]).mean() for i in range(N - 1)]
    return np.array(up + lo, np.float32)

meta = pd.read_csv(f'{TAB}/metadata.csv')
X, keep, bad, t0 = [], [], 0, time.time()
with torch.no_grad():
    for i, r in meta.iterrows():
        fr = read_frames(os.path.join(ROOT, r['path']))
        if len(fr) < N:
            bad += 1; print('unreadable:', r['path'])
            if bad >= 20: raise SystemExit('Stopped: 20 unreadable clips. Send me this output.')
            continue
        x = torch.from_numpy(np.stack(fr)).permute(0, 3, 1, 2).float().to(dev) / 255
        emb = cnn((x - MEAN) / STD).cpu().numpy()        # (8, 576)
        X.append(np.concatenate([emb.mean(0), emb.std(0), emb[-1] - emb[0], motion(fr)]))
        keep.append(i)
        if len(keep) % 250 == 0:
            el = time.time() - t0
            print(f'{len(keep)}/{len(meta)} clips ({el/60:.1f} min, about {el/len(keep)*(len(meta)-len(keep))/60:.0f} min left)')
X = np.stack(X).astype(np.float32); m = meta.loc[keep].reset_index(drop=True)
np.savez_compressed(OUT, X=X, video_id=m['video_id'].values, split=m['split'].values,
                    y=m['class_index'].values, camera=m['camera_id'].values,
                    background=m['background'].values, hand=m['hand_covering'].values)
print(f'Cell 4 done: {X.shape[0]} clips x {X.shape[1]} features, {bad} unreadable, saved to {OUT} ({(time.time()-t0)/60:.1f} min)')

# %% Cell 5 — Crib-take detector on ICVD features (crib-take = class 1 vs all other 11 classes)
import os, json, numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, confusion_matrix
FEAT = '/content/drive/MyDrive/ICVD/features_mnv3s_8f.npz'
OUTD = os.path.dirname(FEAT)
TAKE, PUT = 1, 8

d = np.load(FEAT, allow_pickle=True)
X, cls = d['X'], d['y'].astype(int)
split = np.array([str(s).strip().lower() for s in d['split']])
cam = np.array([str(c) for c in d['camera']])
y = (cls == TAKE).astype(int)
tr, va, te = split == 'train', split == 'val', split == 'test'
print(f'Clips: train {tr.sum()}, val {va.sum()}, test {te.sum()} | crib-take: {y[tr].sum()} / {y[va].sum()} / {y[te].sum()}')

def model(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight='balanced', max_iter=3000))

# 1) choose C on the validation split (PR-AUC)
best = None
for C in [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]:
    m = model(C).fit(X[tr], y[tr]); ap = average_precision_score(y[va], m.predict_proba(X[va])[:, 1])
    print(f'  C={C:<7} val PR-AUC={ap:.3f}')
    if best is None or ap > best[1]: best = (C, ap, m)
C, _, clf = best
# 2) choose the alarm threshold on validation (max F1)
pv = clf.predict_proba(X[va])[:, 1]
ths = np.unique(np.round(pv, 4))
thr = max(ths, key=lambda t: f1_score(y[va], pv >= t))
# 3) evaluate once on the held-out test split
pt = clf.predict_proba(X[te])[:, 1]; yh = (pt >= thr).astype(int)
tn, fp, fn, tp = confusion_matrix(y[te], yh).ravel()
res = dict(C=C, threshold=float(thr), test_AUC=roc_auc_score(y[te], pt), test_PR_AUC=average_precision_score(y[te], pt),
           test_F1=f1_score(y[te], yh), precision=precision_score(y[te], yh), recall=recall_score(y[te], yh),
           TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn))
print(f'\nChosen C={C}, threshold={thr:.3f}')
print(f"TEST  AUC={res['test_AUC']:.3f}  PR-AUC={res['test_PR_AUC']:.3f}  F1={res['test_F1']:.3f}  "
      f"precision={res['precision']:.3f}  recall={res['recall']:.3f}")
print(f'Confusion (test): TP={tp} FN={fn} FP={fp} TN={tn}')

# 4) which routine-care classes are mistaken for crib-take (test)
ct = pd.DataFrame({'class': cls[te], 'alarm': yh}).groupby('class')['alarm'].agg(['count', 'mean'])
ct.columns = ['clips', 'alarm_rate']; print('\nAlarm rate per class on test (class 1 = crib-take, 8 = crib-put):'); print(ct.round(3).to_string())
tp_mask = np.isin(cls[te], [TAKE, PUT])
res['take_vs_put_AUC'] = roc_auc_score(cls[te][tp_mask] == TAKE, pt[tp_mask])
print(f"Crib-take vs crib-put AUC (test): {res['take_vs_put_AUC']:.3f}")

# 5) leave-one-camera-out: train on the other cameras (train+val), test on the unseen camera
print('\nLeave-one-camera-out (unseen camera):')
loco = []
for c in sorted(set(cam)):
    tst = cam == c; trn = ~tst & (tr | va)
    if y[tst].sum() == 0 or y[tst].sum() == tst.sum(): continue
    p = model(C).fit(X[trn], y[trn]).predict_proba(X[tst])[:, 1]
    loco.append(dict(camera=c, clips=int(tst.sum()), take=int(y[tst].sum()),
                     AUC=roc_auc_score(y[tst], p), PR_AUC=average_precision_score(y[tst], p)))
loco = pd.DataFrame(loco); print(loco.round(3).to_string(index=False))
print(f"Mean over cameras: AUC={loco.AUC.mean():.3f} ± {loco.AUC.std():.3f}, PR-AUC={loco.PR_AUC.mean():.3f}")
res['LOCO_AUC_mean'] = loco.AUC.mean(); res['LOCO_AUC_sd'] = loco.AUC.std()

# 6) save per-clip test scores (used as real camera evidence e_cam in the Paper 4 simulation)
pd.DataFrame({'video_id': d['video_id'][te], 'class': cls[te], 'camera': cam[te], 'is_take': y[te], 'score': pt}) \
  .to_csv(f'{OUTD}/icvd_test_scores.csv', index=False)
loco.to_csv(f'{OUTD}/icvd_loco.csv', index=False)
json.dump({k: (float(v) if not isinstance(v, int) else v) for k, v in res.items()}, open(f'{OUTD}/icvd_detector_results.json', 'w'), indent=2)
print(f'\nCell 5 done: saved icvd_test_scores.csv, icvd_loco.csv, icvd_detector_results.json to {OUTD}')

# %% Cell 6 — Sanity checks: is the near-perfect result real, or a shortcut?
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
FEAT = '/content/drive/MyDrive/ICVD/features_mnv3s_8f.npz'
META = '/content/drive/MyDrive/ICVD/456x256/metadata.csv'
d = np.load(FEAT, allow_pickle=True)
X, cls = d['X'], d['y'].astype(int); y = (cls == 1).astype(int)
split = np.array([str(s).strip().lower() for s in d['split']]); tr, te = split == 'train', split == 'test'
hand = np.array([str(h) for h in d['hand']]); bg = np.array([str(b) for b in d['background']])
def auc(cols, yy=y, mask_te=te, mask_tr=tr, Xm=X):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.0003 if len(cols) > 100 else 1.0, class_weight='balanced', max_iter=3000))
    m.fit(Xm[mask_tr][:, cols], yy[mask_tr]); return roc_auc_score(yy[mask_te], m.predict_proba(Xm[mask_te][:, cols])[:, 1])
MEAN, SD, DIFF, MOT = range(0, 576), range(576, 1152), range(1152, 1728), range(1728, 1742)
ALL = list(range(X.shape[1]))
print('A) Feature-group ablation (test AUC, crib-take vs all):')
for name, cols in [('All 1742 features', ALL), ('Appearance only (mean+std)', list(MEAN) + list(SD)),
                   ('Change only (last-first)', list(DIFF)), ('Motion only (14 values)', list(MOT))]:
    print(f'   {name:<30} {auc(cols):.3f}')
tp = np.isin(cls, [1, 8]); yt = (cls == 1).astype(int)
print('\nB) Crib-take vs crib-put only (test AUC):')
for name, cols in [('All features', ALL), ('Appearance only (mean+std)', list(MEAN) + list(SD)), ('Change only (last-first)', list(DIFF))]:
    print(f'   {name:<30} {auc(cols, yt, te & tp, tr & tp):.3f}')
rng = np.random.default_rng(0); ys = y.copy(); ys[tr] = rng.permutation(y[tr])
print(f'\nC) Shuffled-label control (should be about 0.5): {auc(ALL, ys):.3f}')
print('\nD) Test AUC by subgroup:')
m = make_pipeline(StandardScaler(), LogisticRegression(C=0.0003, class_weight='balanced', max_iter=3000)).fit(X[tr], y[tr])
p = m.predict_proba(X[te])[:, 1]
for col, v in [('hand_covering', hand[te]), ('background', bg[te])]:
    for g in sorted(set(v)):
        k = v == g
        if 0 < y[te][k].sum() < k.sum(): print(f'   {col}={g:<12} clips={k.sum():<4} take={y[te][k].sum():<3} AUC={roc_auc_score(y[te][k], p[k]):.3f}')
meta = pd.read_csv(META)
print('\nE) metadata.csv columns:', list(meta.columns))
print(meta.head(3).to_string())

# %% Cell 7 — Final checks + unseen-camera scores for every clip (input for the Paper 4 simulation)
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
FEAT = '/content/drive/MyDrive/ICVD/features_mnv3s_8f.npz'
META = '/content/drive/MyDrive/ICVD/456x256/metadata.csv'
OUT  = '/content/drive/MyDrive/ICVD/icvd_scores_unseen_camera.csv'
d = np.load(FEAT, allow_pickle=True)
df = pd.DataFrame({'video_id': d['video_id'].astype(str), 'split': [str(s).strip().lower() for s in d['split']]})
meta = pd.read_csv(META); meta['video_id'] = meta['video_id'].astype(str)
df = df.merge(meta[['video_id', 'class_index', 'class', 'camera_id', 'duration_s']], on='video_id', how='left')
X = d['X']; y = (df['class_index'].values == 1).astype(int)
tr, te = (df.split == 'train').values, (df.split == 'test').values
mdl = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.0003, class_weight='balanced', max_iter=3000))

print('Classes:'); print(df.groupby(['class_index', 'class']).size().rename('clips').to_string())
dur = df['duration_s'].values
print(f'\nF) Clip duration alone, test AUC (crib-take vs all): {roc_auc_score(y[te], dur[te]):.3f}  (0.5 = no duration shortcut)')
tp = np.isin(df['class_index'].values, [1, 8])
print(f'   Clip duration alone, test AUC (crib-take vs crib-put): {roc_auc_score(y[te & tp], dur[te & tp]):.3f}')
print('   Median duration (s): crib-take %.1f, crib-put %.1f, all others %.1f' % (
      np.median(dur[y == 1]), np.median(dur[df['class_index'].values == 8]), np.median(dur[(y == 0)])))

rng = np.random.default_rng(1); sh = []
for s in range(20):
    ys = y.copy(); ys[tr] = rng.permutation(y[tr])
    sh.append(roc_auc_score(y[te], mdl().fit(X[tr], ys[tr]).predict_proba(X[te])[:, 1]))
print(f'\nG) Shuffled labels, 20 repeats: AUC {np.mean(sh):.3f} ± {np.std(sh):.3f}  (should be about 0.5)')

# H) unseen-camera score for EVERY clip: model trained only on the other 7 cameras
score = np.zeros(len(df)); cams = df['camera_id'].values
for c in np.unique(cams):
    k = cams == c
    score[k] = mdl().fit(X[~k], y[~k]).predict_proba(X[k])[:, 1]
df['score'] = score
print(f'\nH) Unseen-camera scores for all {len(df)} clips: AUC={roc_auc_score(y, score):.3f}')
s = df.groupby(['class_index', 'class'])['score'].agg(mean='mean', p95=lambda v: np.quantile(v, .95),
                                                     alarm_rate=lambda v: (v >= 0.239).mean())
print(s.round(3).to_string())
df[['video_id', 'class_index', 'class', 'camera_id', 'duration_s', 'score']].to_csv(OUT, index=False)
print(f'\nCell 7 done: saved {OUT}')

# %% Cell 8 — Duration-matched check: does the detector still work when clip length gives no clue?
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
S = pd.read_csv('/content/drive/MyDrive/ICVD/icvd_scores_unseen_camera.csv')
y = (S.class_index == 1).values; dur = S.duration_s.values
lo, hi = np.quantile(dur[y], [0.05, 0.95])
k = (dur >= lo) & (dur <= hi)                                 # keep clips in the crib-take duration range
bins = np.arange(np.floor(lo), np.ceil(hi) + 0.5, 0.5)
b = np.digitize(dur, bins)
w = np.ones(len(S))                                            # reweight non-take clips so their duration histogram = crib-take's
for j in np.unique(b[k]):
    pos, neg = (b == j) & k & y, (b == j) & k & ~y
    w[neg] = pos.sum() / max(neg.sum(), 1) if neg.sum() else 0
    if neg.sum() == 0: w[pos] = 0
print(f'Duration window {lo:.1f}-{hi:.1f} s: {int((k & y).sum())} crib-take, {int((k & ~y).sum())} other clips')
print(f'Duration alone, matched (should be about 0.5): AUC={roc_auc_score(y[k], dur[k], sample_weight=w[k]):.3f}')
print(f'Detector score, matched:                       AUC={roc_auc_score(y[k], S.score[k], sample_weight=w[k]):.3f}')
for c in ['crib-put', 'blanket-cover', 'feeding', 'diaper-change']:
    m = k & ((S['class'] == c).values | y)
    if (m & ~y).sum(): print(f'   crib-take vs {c:<14} (same duration range): AUC={roc_auc_score(y[m], S.score[m]):.3f}, n_other={(m & ~y).sum()}')

