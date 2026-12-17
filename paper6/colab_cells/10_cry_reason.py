# %% Paper 6 · Cell 10 — cry reason from audio (RQ4), Donate-a-Cry, device-grouped cross-validation
# Every recording of one device (family) stays in one fold; no augmentation; chance level and a permutation test.
# Needs Drive mounted, p6_pools.pkl, p6_features.npz, models/dscnn.keras. Takes about 5-10 minutes.
import numpy as np, os, sys, time, json, pickle, urllib.request, importlib, subprocess
import tensorflow as tf
try:
    import tensorflow_hub as hub
except ImportError:
    subprocess.run(['pip', 'install', '-q', 'tensorflow_hub'], check=True); import tensorflow_hub as hub
from scipy.signal import resample_poly
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, recall_score
urllib.request.urlretrieve('https://raw.githubusercontent.com/shalinibca94-sketch/agent-infant-security/main/paper6/p6lib.py', '/content/p6lib.py')
sys.path.insert(0, '/content'); import p6lib as L; importlib.reload(L)
DRIVE = '/content/drive/MyDrive/paper6_data'; t0 = time.time()
P = pickle.load(open('/content/data/p6_pools.pkl', 'rb')) if os.path.exists('/content/data/p6_pools.pkl') \
    else pickle.load(open(f'{DRIVE}/p6_pools.pkl', 'rb'))
F = np.load('/content/data/p6_features.npz' if os.path.exists('/content/data/p6_features.npz') else f'{DRIVE}/p6_features.npz')
meta = P['dac_meta'].reset_index(drop=True); reason = meta.reason.values; dev = meta.device.values
print('clips per reason:', dict(zip(*np.unique(reason, return_counts=True))))

# ---------- clip-level features: three kinds, each the mean (and std) over the clip's 1-s windows
Xtr0 = F['Xtr'].astype('float32'); Xtr0 -= Xtr0.mean(axis=(1, 2), keepdims=True); SC = float(Xtr0.std()); del Xtr0
Xw = F['Xdac'].astype('float32'); Xw = (Xw - Xw.mean(axis=(1, 2), keepdims=True)) / SC; cid = F['cdac']
model = tf.keras.models.load_model(f'{DRIVE}/models/dscnn.keras')
emb_layer = [l for l in model.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D)][0]
embed = tf.keras.Model(model.input, emb_layer.output)
Ed = embed.predict(Xw[..., None], batch_size=1024, verbose=0)
hc = np.concatenate([Xw.mean(2), Xw.std(2), np.abs(np.diff(Xw, axis=2)).mean(2)], axis=1)
yam = hub.load('https://tfhub.dev/google/yamnet/1')
@tf.function(input_signature=[tf.TensorSpec([16000], tf.float32)])
def yemb(w): return tf.reduce_mean(yam(w)[1], axis=0)
Ey = []
for c in P['dac']:
    for w in L.windows(c):
        Ey.append(yemb(tf.constant(resample_poly(w, 2, 1).astype('float32')[:16000])).numpy())
Ey = np.array(Ey)
def pool(W): return np.array([np.r_[W[cid == i].mean(0), W[cid == i].std(0)] for i in range(len(meta))])
FEATS = {'hand-crafted': pool(hc), 'DS-CNN embedding (band model)': pool(Ed), 'YAMNet embedding': pool(Ey)}
print(f'features ready ({time.time()-t0:.0f} s)')

# ---------- tasks
TASKS = {'hungry vs other': (reason == 'hungry').astype(int),
         'pain/discomfort vs other': np.isin(reason, ['belly_pain', 'discomfort']).astype(int),
         '5 reasons': np.searchsorted(np.unique(reason), reason)}
def cv_predict(X, y, seed=0):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed); out = np.zeros((len(y), len(np.unique(y))))
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=3000))
    for tr, te in cv.split(X, y, dev):
        clf.fit(X[tr], y[tr]); pr = clf.predict_proba(X[te]); out[np.ix_(te, clf.classes_)] = pr
    return out / np.clip(out.sum(1, keepdims=True), 1e-9, None)
R = {}
rng = np.random.default_rng(0)
for task, y in TASKS.items():
    print(f'\n=== {task}  (n = {len(y)}; class counts {np.bincount(y).tolist()})')
    for fn, X in FEATS.items():
        pr = cv_predict(X, y); pred = pr.argmax(1)
        bacc = balanced_accuracy_score(y, pred); per = recall_score(y, pred, average=None)
        auc = roc_auc_score(y, pr[:, 1]) if pr.shape[1] == 2 else roc_auc_score(y, pr, multi_class='ovr', average='macro')
        # permutation test: labels shuffled, the same device-grouped cross-validation repeated 50 times
        null = np.array([balanced_accuracy_score(ys, cv_predict(X, ys, seed=1).argmax(1))
                         for ys in (rng.permutation(y) for _ in range(50))])
        pval = (1 + np.sum(null >= bacc)) / (1 + len(null))
        R[f'{task}|{fn}'] = {'balanced_acc': bacc, 'auc': auc, 'per_class_recall': per.tolist(), 'perm_p': float(pval),
                             'null_mean': float(null.mean())}
        print(f'  {fn:32s} balanced acc {bacc:.3f} (chance {1/len(np.unique(y)):.3f}, permutation mean {null.mean():.3f}, p = {pval:.3f}) | '
              f'AUC {auc:.3f} | recall per class {np.round(per, 2).tolist()}')
json.dump(R, open(f'{DRIVE}/p6_results_cell10.json', 'w'), indent=1)
print(f'\nSaved to Drive — {time.time()-t0:.0f} s')
