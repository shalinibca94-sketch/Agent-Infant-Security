# %% Paper 6 · Cell 6 — 8-bit model for the band (RQ3) and which non-cry sounds trigger the detector
# Needs Drive mounted, p6_features.npz, p6_pools.pkl and models/dscnn.keras (Cells 3-5). Takes about 3-5 minutes.
import numpy as np, os, time, json, pickle, collections, tensorflow as tf
from sklearn.metrics import roc_auc_score
DRIVE = '/content/drive/MyDrive/paper6_data'; t0 = time.time()
F = np.load('/content/data/p6_features.npz' if os.path.exists('/content/data/p6_features.npz') else f'{DRIVE}/p6_features.npz')
def prep(X):
    X = X.astype('float32'); return X - X.mean(axis=(1, 2), keepdims=True)
Xtr0 = prep(F['Xtr']); SC = float(Xtr0.std())
D = {k: prep(F[k]) / SC for k in ['Xva', 'Xte', 'Xdac', 'Xesc', 'Xneg']}
yva, yte, mte = F['yva'], F['yte'], F['mte']
model = tf.keras.models.load_model(f'{DRIVE}/models/dscnn.keras')
pf = {k: model.predict(X[..., None], batch_size=1024, verbose=0).ravel() for k, X in D.items()}
th = float(np.quantile(pf['Xva'][yva == 0], 0.95))          # same validation threshold as Cell 5

# ---------- 1) full-integer 8-bit model (weights and activations), calibrated on 1,000 training clips
rep = Xtr0[np.random.default_rng(0).choice(len(Xtr0), 1000, replace=False)] / SC
def rep_data():
    for x in rep: yield [x[None, ..., None].astype('float32')]
conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]; conv.representative_dataset = rep_data
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.int8; conv.inference_output_type = tf.int8
tfl = conv.convert(); open(f'{DRIVE}/models/dscnn_int8.tflite', 'wb').write(tfl)
f32 = tf.lite.TFLiteConverter.from_keras_model(model).convert()
it = tf.lite.Interpreter(model_content=tfl); it.allocate_tensors()
inp, out = it.get_input_details()[0], it.get_output_details()[0]
(si, zi), (so, zo) = inp['quantization'], out['quantization']
def run_int8(X):
    q = np.clip(np.round(X / si + zi), -128, 127).astype(np.int8); r = np.zeros(len(X), 'float32')
    for i in range(len(X)):
        it.set_tensor(inp['index'], q[i][None, ..., None]); it.invoke()
        r[i] = (it.get_tensor(out['index']).astype('float32').ravel()[0] - zo) * so
    return r
pq = {k: run_int8(X) for k, X in D.items()}
thq = float(np.quantile(pq['Xva'][yva == 0], 0.95))
def clipmax(p, cid): return np.array([p[cid == i].max() for i in np.unique(cid)])
def summary(p, t):
    negc = clipmax(p['Xneg'], F['cneg'])
    out_ = {'test_auc': roc_auc_score(yte, p['Xte']), 'recall': float((p['Xte'][yte == 1] >= t).mean()),
            'fpr': float((p['Xte'][yte == 0] >= t).mean())}
    for nm, X, c in [('dac', 'Xdac', 'cdac'), ('esc', 'Xesc', 'cesc')]:
        pos = clipmax(p[X], F[c])
        out_[f'{nm}_clip_auc'] = roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(negc))], np.r_[pos, negc])
    return out_
Sf, Sq = summary(pf, th), summary(pq, thq)
print(f'float32: {len(f32)/1024:.1f} kB | int8: {len(tfl)/1024:.1f} kB  ({time.time()-t0:.0f} s)')
for nm, S in [('float32', Sf), ('int8', Sq)]:
    print(f"  {nm:8s} test AUC {S['test_auc']:.4f} | recall {100*S['recall']:.1f}% at {100*S['fpr']:.1f}% FP | "
          f"Donate-a-Cry clip AUC {S['dac_clip_auc']:.4f} | ESC crying_baby clip AUC {S['esc_clip_auc']:.4f}")
print(f"  agreement float vs int8 decisions on the test grid: {100*np.mean((pf['Xte']>=th)==(pq['Xte']>=thq)):.2f}%")

# ---------- 2) which non-cry sounds are flagged (1-s windows and whole clips)
P = pickle.load(open('/content/data/p6_pools.pkl', 'rb')) if os.path.exists('/content/data/p6_pools.pkl') \
    else pickle.load(open(f'{DRIVE}/p6_pools.pkl', 'rb'))
cats = P['bg_test_cat'] + ['speech (LibriSpeech)'] * len(P['sp_test'])
cneg = F['cneg']; flag_w = pf['Xneg'] >= th
per = collections.defaultdict(lambda: [0, 0, 0, 0])            # windows, flagged windows, clips, flagged clips
for i in np.unique(cneg):
    w = flag_w[cneg == i]; c = cats[i]
    per[c][0] += len(w); per[c][1] += int(w.sum()); per[c][2] += 1; per[c][3] += int(w.any())
rows = sorted(per.items(), key=lambda kv: -kv[1][1] / kv[1][0])
print(f"\nnon-cry 1-s windows flagged: {100*flag_w.mean():.1f}% overall; clips with >=1 flagged window: "
      f"{100*sum(v[3] for v in per.values())/sum(v[2] for v in per.values()):.1f}%")
print('top 12 sound categories by flagged windows (flagged windows %, flagged clips / clips):')
for c, (nw, fw, nc, fc) in rows[:12]:
    print(f'  {c:22s} {100*fw/nw:5.1f}%   {fc}/{nc}')
# longest run of consecutive flagged windows in non-cry clips vs cry clips (guides the alert rule)
def longest(b):
    best = cur = 0
    for v in b: cur = cur + 1 if v else 0; best = max(best, cur)
    return best
runs_neg = [longest(flag_w[cneg == i]) for i in np.unique(cneg)]
runs_dac = [longest(pf['Xdac'][F['cdac'] == i] >= th) for i in np.unique(F['cdac'])]
for k in [1, 2, 3, 4]:
    print(f'  alert after {k} consecutive cry windows: non-cry clips alerted {100*np.mean(np.array(runs_neg)>=k):5.1f}% | Donate-a-Cry clips alerted {100*np.mean(np.array(runs_dac)>=k):5.1f}%')

json.dump({'float': Sf, 'int8': Sq, 'size_kB': {'float32': len(f32) / 1024, 'int8': len(tfl) / 1024},
           'noncry_categories': {c: v for c, v in per.items()}}, open(f'{DRIVE}/p6_results_cell6.json', 'w'), indent=1)
np.savez_compressed(f'{DRIVE}/p6_preds_cell6_int8.npz', **pq)
print(f'\nSaved to Drive — {time.time()-t0:.0f} s')
