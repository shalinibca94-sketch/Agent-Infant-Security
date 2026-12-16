# %% Paper 6 · Cell 5 — band-sized DS-CNN and a hand-crafted baseline (RQ1, RQ2)
# Needs p6_features.npz from Cell 4. GPU optional (Runtime > Change runtime type > T4 GPU makes it ~3x faster).
import numpy as np, os, time, json, tensorflow as tf
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
DRIVE = '/content/drive/MyDrive/paper6_data'; t0 = time.time()
src = '/content/data/p6_features.npz' if os.path.exists('/content/data/p6_features.npz') else f'{DRIVE}/p6_features.npz'
F = np.load(src)

def prep(X):                                   # gain-invariant input: remove each clip's mean log energy
    X = X.astype('float32'); return X - X.mean(axis=(1, 2), keepdims=True)
Xtr, Xva, Xte = prep(F['Xtr']), prep(F['Xva']), prep(F['Xte'])
SC = float(Xtr.std()); Xtr, Xva, Xte = Xtr / SC, Xva / SC, Xte / SC
Xdac, Xesc, Xneg = prep(F['Xdac']) / SC, prep(F['Xesc']) / SC, prep(F['Xneg']) / SC
ytr, yva, yte = F['ytr'], F['yva'], F['yte']; mte = F['mte']
print(f'data ready ({time.time()-t0:.0f} s)')

# ---------- baseline: hand-crafted summary features + gradient boosting
def handcrafted(X):
    d = np.diff(X, axis=2)
    return np.concatenate([X.mean(2), X.std(2), np.abs(d).mean(2)], axis=1)   # 120 features
hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0).fit(handcrafted(Xtr), ytr)
P = {'hgb': {k: hgb.predict_proba(handcrafted(X))[:, 1] for k, X in
             [('va', Xva), ('te', Xte), ('dac', Xdac), ('esc', Xesc), ('neg', Xneg)]}}
print(f'baseline trained ({time.time()-t0:.0f} s)')

# ---------- DS-CNN (depthwise-separable CNN), about 25k parameters
L_ = tf.keras.layers
def dscnn(ch=(48, 64, 96, 128), strides=(1, 2, 2, 1), seed=0):
    tf.keras.utils.set_random_seed(seed)
    i = tf.keras.Input((40, 32, 1))
    x = L_.Conv2D(ch[0], 3, strides=2, padding='same', use_bias=False)(i); x = L_.ReLU()(L_.BatchNormalization()(x))
    for c, s in zip(ch, strides):
        x = L_.DepthwiseConv2D(3, strides=s, padding='same', use_bias=False)(x); x = L_.ReLU()(L_.BatchNormalization()(x))
        x = L_.Conv2D(c, 1, use_bias=False)(x); x = L_.ReLU()(L_.BatchNormalization()(x))
    x = L_.Dropout(0.2)(L_.GlobalAveragePooling2D()(x))
    return tf.keras.Model(i, L_.Dense(1, activation='sigmoid')(x))

def macs(model):
    total = 0
    for l in model.layers:
        if isinstance(l, L_.DepthwiseConv2D):
            _, h, w, c = l.output.shape; total += h * w * c * l.kernel_size[0] * l.kernel_size[1]
        elif isinstance(l, L_.Conv2D):
            _, h, w, c = l.output.shape; total += h * w * c * l.kernel_size[0] * l.kernel_size[1] * l.input.shape[-1]
        elif isinstance(l, L_.Dense):
            total += l.input.shape[-1] * l.units
    return int(total)

def specaug(x, y):                              # light SpecAugment: one frequency and one time mask
    f0 = tf.random.uniform([], 0, 34, tf.int32); fw = tf.random.uniform([], 0, 6, tf.int32)
    t0_ = tf.random.uniform([], 0, 26, tf.int32); tw = tf.random.uniform([], 0, 6, tf.int32)
    fm = tf.logical_or(tf.range(40) < f0, tf.range(40) >= f0 + fw)
    tm = tf.logical_or(tf.range(32) < t0_, tf.range(32) >= t0_ + tw)
    m = tf.cast(tf.logical_and(fm[:, None], tm[None, :]), x.dtype)
    return x * m[..., None], y

ds = (tf.data.Dataset.from_tensor_slices((Xtr[..., None], ytr.astype('float32'))).shuffle(60000, seed=0)
      .map(specaug, num_parallel_calls=tf.data.AUTOTUNE).batch(256).prefetch(tf.data.AUTOTUNE))
model = dscnn()
model.compile(tf.keras.optimizers.Adam(2e-3), 'binary_crossentropy', metrics=[tf.keras.metrics.AUC(name='auc')])
cb = [tf.keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=4, restore_best_weights=True),
      tf.keras.callbacks.ReduceLROnPlateau(monitor='val_auc', mode='max', factor=0.5, patience=2)]
h = model.fit(ds, validation_data=(Xva[..., None], yva), epochs=25, callbacks=cb, verbose=2)
os.makedirs(f'{DRIVE}/models', exist_ok=True); model.save(f'{DRIVE}/models/dscnn.keras')   # private, not for release
P['dscnn'] = {k: model.predict(X[..., None], batch_size=1024, verbose=0).ravel() for k, X in
              [('va', Xva), ('te', Xte), ('dac', Xdac), ('esc', Xesc), ('neg', Xneg)]}
print(f'DS-CNN: {model.count_params():,} parameters, {macs(model)/1e6:.2f} M multiply-adds per 1-s window ({time.time()-t0:.0f} s)')

# ---------- evaluation
def thr_at_fpr(p, y, fpr=0.05):                 # threshold fixed on VALIDATION non-cry clips
    return float(np.quantile(p[y == 0], 1 - fpr))
def clip_scores(p, cid):
    return np.array([p[cid == i].max() for i in np.unique(cid)])
R = {}
for name, p in P.items():
    th = thr_at_fpr(p['va'], yva)
    r = {'val_auc': roc_auc_score(yva, p['va']), 'test_auc': roc_auc_score(yte, p['te']),
         'test_recall@5%': float((p['te'][yte == 1] >= th).mean()), 'test_fpr': float((p['te'][yte == 0] >= th).mean())}
    grid = {}
    for k in ['quiet', 'speech', 'alarm', 'environment', 'mixed']:
        for s in ['20', '15', '10', '5', '0', '-5']:
            sel = (mte[:, 0] == k) & (mte[:, 1].astype(float).astype(int).astype(str) == s)
            grid[f'{k}|{s}'] = (round(roc_auc_score(yte[sel], p['te'][sel]), 4), round(float((p['te'][sel & (yte == 1)] >= th).mean()), 4))
    r['grid'] = grid
    neg = clip_scores(p['neg'], F['cneg'])
    for nm, cid in [('dac', F['cdac']), ('esc', F['cesc'])]:
        pos = clip_scores(p[nm], cid)
        r[f'{nm}_clip_auc'] = roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
        r[f'{nm}_clip_recall'] = float((pos >= th).mean())
    r['noncry_clip_fpr'] = float((neg >= th).mean()); r['thr'] = th
    R[name] = r

for name, r in R.items():
    print(f"\n=== {name}: val AUC {r['val_auc']:.4f} | test AUC {r['test_auc']:.4f} | recall {100*r['test_recall@5%']:.1f}% at "
          f"{100*r['test_fpr']:.1f}% false positives | Donate-a-Cry clip AUC {r['dac_clip_auc']:.4f} (recall {100*r['dac_clip_recall']:.1f}%) | "
          f"ESC crying_baby clip AUC {r['esc_clip_auc']:.4f} (recall {100*r['esc_clip_recall']:.1f}%) | non-cry clips flagged {100*r['noncry_clip_fpr']:.1f}%")
    print('recall by noise type (rows) and SNR dB (columns):  20    15    10     5     0    -5')
    for k in ['quiet', 'speech', 'alarm', 'environment', 'mixed']:
        print(f'  {k:12s}' + ''.join(f"{100*r['grid'][f'{k}|{s}'][1]:6.1f}" for s in ['20', '15', '10', '5', '0', '-5']))

np.savez_compressed(f'{DRIVE}/p6_preds_cell5.npz', **{f'{m}_{k}': v for m, d in P.items() for k, v in d.items()})
json.dump({'results': R, 'dscnn_params': int(model.count_params()), 'dscnn_macs': macs(model),
           'history': {k: [float(x) for x in v] for k, v in h.history.items()}},
          open(f'{DRIVE}/p6_results_cell5.json', 'w'), indent=1)
print(f'\nSaved predictions and results to Drive — {time.time()-t0:.0f} s')
