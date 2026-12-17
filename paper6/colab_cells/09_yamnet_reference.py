# %% Paper 6 · Cell 9 — large pretrained reference: YAMNet (AudioSet, about 3.7M parameters), zero-shot and as a
# frozen embedding + logistic regression, on exactly the same clips as Cells 4-5 (regenerated with the same seeds).
# Needs Drive mounted and p6_pools.pkl. Takes about 20-30 minutes (GPU recommended).
import numpy as np, os, sys, time, json, pickle, urllib.request, importlib, csv, io
import tensorflow as tf, subprocess
try:
    import tensorflow_hub as hub
except ImportError:
    subprocess.run(['pip', 'install', '-q', 'tensorflow_hub'], check=True); import tensorflow_hub as hub
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
urllib.request.urlretrieve('https://raw.githubusercontent.com/shalinibca94-sketch/agent-infant-security/main/paper6/p6lib.py', '/content/p6lib.py')
sys.path.insert(0, '/content'); import p6lib as L; importlib.reload(L)
DRIVE = '/content/drive/MyDrive/paper6_data'; t0 = time.time()
P = pickle.load(open('/content/data/p6_pools.pkl', 'rb')) if os.path.exists('/content/data/p6_pools.pkl') \
    else pickle.load(open(f'{DRIVE}/p6_pools.pkl', 'rb'))
pools = {s: {'speech': P[f'sp_{s}'], 'env': P[f'bg_{s}']} for s in ['train', 'val', 'test']}

yam = hub.load('https://tfhub.dev/google/yamnet/1')
names = [r['display_name'] for r in csv.DictReader(io.StringIO(tf.io.read_file(yam.class_map_path()).numpy().decode()))]
CRY = names.index('Baby cry, infant cry')
_ck = os.path.join(hub.resolve('https://tfhub.dev/google/yamnet/1'), 'variables', 'variables')
nparams = int(sum(np.prod(sh) for nm, sh in tf.train.list_variables(_ck) if 'save_counter' not in nm and len(sh) > 0))
print(f'YAMNet loaded: {nparams:,} parameters; class {CRY} = "{names[CRY]}"')

@tf.function(input_signature=[tf.TensorSpec([16000], tf.float32)])
def yam1(w):
    s, e, _ = yam(w); return tf.reduce_max(s[:, CRY]), tf.reduce_mean(e, axis=0)
def run(waves):                                           # 8 kHz 1-s clips -> 16 kHz -> cry score + 1024-d embedding
    S, E = np.zeros(len(waves), 'float32'), np.zeros((len(waves), 1024), 'float32')
    for i, w in enumerate(waves):
        x = resample_poly(np.asarray(w, 'float32') / (32768.0 if w.dtype == np.int16 else 1.0), 2, 1).astype('float32')[:16000]
        s, e = yam1(tf.constant(x)); S[i] = s.numpy(); E[i] = e.numpy()
    return S, E

# same clips as Cell 4 (deterministic): validation seed 2, test grid seed 3; new training sample (seed 21) for the probe
_, yva, _, Wva = L.make_set(P['cry_dev'], pools['val'], 2000, 2000, seed=2, keep_wave=True)
_, yte, mte, Wte = L.make_set(P['cry_test'], pools['test'], 500, 500, seed=3, grid=True, keep_wave=True)
_, ytr, _, Wtr = L.make_set(P['cry_train'], pools['train'], 5000, 5000, seed=21, keep_wave=True)
print(f'clips regenerated ({time.time()-t0:.0f} s)')
Str, Etr = run(Wtr); print(f'train done ({time.time()-t0:.0f} s)')
Sva, Eva = run(Wva); Ste, Ete = run(Wte); print(f'val + test done ({time.time()-t0:.0f} s)')
def clipwin(clips):
    W, cid = [], []
    for i, c in enumerate(clips):
        w = L.windows(c); W += w; cid += [i] * len(w)
    return W, np.array(cid)
Wd, cd = clipwin(P['dac']); We, ce = clipwin(P['esc_cry']); Wn, cn = clipwin(P['bg_test'] + [s[:7 * L.SR] for s in P['sp_test']])
Sd, Ed = run(Wd); Se, Ee = run(We); Sn, En = run(Wn); print(f'cross-dataset done ({time.time()-t0:.0f} s)')

sc = StandardScaler().fit(Etr); lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(Etr), ytr)
probe = lambda E: lr.predict_proba(sc.transform(E))[:, 1]
models = {'yamnet_zeroshot': {'va': Sva, 'te': Ste, 'dac': Sd, 'esc': Se, 'neg': Sn},
          'yamnet_probe': {'va': probe(Eva), 'te': probe(Ete), 'dac': probe(Ed), 'esc': probe(Ee), 'neg': probe(En)}}
def clipmax(p, cid): return np.array([p[cid == i].max() for i in np.unique(cid)])
R = {}
for nm, p in models.items():
    th = float(np.quantile(p['va'][yva == 0], 0.95)); negc = clipmax(p['neg'], cn)
    r = {'val_auc': roc_auc_score(yva, p['va']), 'test_auc': roc_auc_score(yte, p['te']),
         'recall@5%': float((p['te'][yte == 1] >= th).mean()), 'fpr': float((p['te'][yte == 0] >= th).mean())}
    for k2, cid in [('dac', cd), ('esc', ce)]:
        pos = clipmax(p[k2], cid); r[f'{k2}_clip_auc'] = roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(negc))], np.r_[pos, negc])
    r['grid'] = {}
    for k in L.NOISE_TYPES:
        for s in L.SNR_GRID:
            sel = np.array([(a == k and b == s) for a, b, _ in mte])
            r['grid'][f'{k}|{s}'] = round(float((p['te'][sel & (yte == 1)] >= th).mean()), 4)
    R[nm] = r
    print(f"\n=== {nm}: val AUC {r['val_auc']:.4f} | test AUC {r['test_auc']:.4f} | recall {100*r['recall@5%']:.1f}% at {100*r['fpr']:.1f}% FP | "
          f"Donate-a-Cry clip AUC {r['dac_clip_auc']:.4f} | ESC crying_baby clip AUC {r['esc_clip_auc']:.4f}")
    print('recall by noise type (rows) and SNR dB (columns):  20    15    10     5     0    -5')
    for k in L.NOISE_TYPES:
        print(f'  {k:12s}' + ''.join(f"{100*r['grid'][f'{k}|{s}']:6.1f}" for s in L.SNR_GRID))
json.dump({'results': R, 'yamnet_params': nparams}, open(f'{DRIVE}/p6_results_cell9.json', 'w'), indent=1)
print(f'\nSaved to Drive — {time.time()-t0:.0f} s')
