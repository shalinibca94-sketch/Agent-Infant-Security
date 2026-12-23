# %% Paper 8 · Cell 6 — band conditions and the 8-bit model for an ESP32-class chip (RQ3)
# Needs Drive mounted and Cells 3-5 finished. CPU runtime. About 10-15 minutes.
# Cell 5 chose the RELATIVE signal (each value minus the scan's strongest): best long-term accuracy and exit recall
# with month-1 labels only. Here, the test scans of all 25 months are degraded the way a band on an infant would see them:
#   body/cot attenuation of 6 or 10 dB (signals below -100 dBm are then lost), 20% of access points randomly missed,
#   only the 10 strongest access points reported, and all three together ("band").
# Models: random forest and a small neural network, each trained plainly or with the same degradations added to the
# month-1 training scans ("band-aware training"). The network is then converted to full-integer 8 bits (TFLite).
import os, json, time, pickle, contextlib, io, numpy as np
from sklearn.ensemble import RandomForestClassifier
DRIVE = '/content/drive/MyDrive/paper8_data'; t0 = time.time()
D = np.load(f'{DRIVE}/p8_all.npz'); R = D['R'].astype(np.int16); month, tst = D['month'], D['kind'].astype(bool)
Z = np.load(f'{DRIVE}/p8_zone.npy').astype(int); keep = pickle.load(open(f'{DRIVE}/p8_keep_aps.pkl', 'rb'))['keep']
tr = (month == 1) & ~tst; te = tst

def degrade(Rx, att=0, drop=0.0, topn=None, rng=None):
    v = np.where(Rx == 100, -200, Rx).astype(np.float32) - att
    v[v < -100] = -200                                            # too weak for the chip
    if drop: v[(rng.random(v.shape) < drop) & (v > -200)] = -200
    if topn:
        thr = -np.sort(-v, 1)[:, topn - 1:topn]; v[v < thr] = -200
    return v
def rel(v):                                                       # relative signal, scaled 0..1 (not heard = 0)
    h = v > -200; mx = np.where(h.any(1, keepdims=True), np.where(h, v, -999).max(1, keepdims=True), 0)
    return np.where(h, np.clip((v - mx + 60) / 60, 0, 1), 0).astype(np.float32)
COND = {'clean': {}, '6 dB body/cot': {'att': 6}, '10 dB body/cot': {'att': 10}, '20% missed': {'drop': 0.2},
        '10 strongest only': {'topn': 10}, 'band (6 dB + 20% + top 10)': {'att': 6, 'drop': 0.2, 'topn': 10}}
rng = np.random.default_rng(0)
XT = {c: rel(degrade(R[te][:, keep], rng=rng, **k)) for c, k in COND.items()}
Rtr = R[tr][:, keep]; Xtr = rel(degrade(Rtr))
aug = [Xtr] + [rel(degrade(Rtr, rng=rng, att=rng.choice([0, 3, 6, 10]), drop=rng.choice([0, 0.1, 0.2, 0.3]),
                            topn=rng.choice([None, 8, 10, 15]))) for _ in range(3)]
Xaug, Yaug = np.concatenate(aug), np.tile(Z[tr], 4)
mte = month[te]; zte = Z[te]
def summary(p):
    ok = p == zte; m1 = ok[mte == 1].mean(); later = np.mean([ok[mte == mo].mean() for mo in range(2, 26)])
    ex = (zte == 0); exr = np.mean([((p == 0) & ex)[mte == mo].sum() / ex[mte == mo].sum() for mo in range(2, 26)])
    return {'m1': float(m1), 'mean_2_25': float(later), 'exit_recall_2_25': float(exr), 'floor': float(((p >= 4) == (zte >= 4)).mean())}
OUT = {'conditions': list(COND), 'models': {}}
def run(name, predict):
    OUT['models'][name] = {c: summary(predict(X)) for c, X in XT.items()}
    print(f'  {name:34s} ' + ' | '.join(f'{100*OUT["models"][name][c]["mean_2_25"]:5.1f}' for c in COND) + f'   ({time.time()-t0:.0f} s)')
print('Zone accuracy, mean of months 2-25 (%), by test condition:')
print(f'  {"model":34s} ' + ' | '.join(c[:12] for c in COND))
for nm, X_, Y_ in [('Random forest, plain', Xtr, Z[tr]), ('Random forest, band-aware', Xaug, Yaug)]:
    rf = RandomForestClassifier(100, max_depth=12, n_jobs=-1, random_state=0).fit(X_, Y_); run(nm, rf.predict)

import tensorflow as tf
tf.random.set_seed(0)
def net():
    m = tf.keras.Sequential([tf.keras.layers.Input((len(keep),)), tf.keras.layers.Dense(64, activation='relu'),
                             tf.keras.layers.Dropout(0.2), tf.keras.layers.Dense(32, activation='relu'), tf.keras.layers.Dense(8, activation='softmax')])
    m.compile('adam', 'sparse_categorical_crossentropy'); return m
NETS = {}
for nm, X_, Y_ in [('Neural network, plain', Xtr, Z[tr]), ('Neural network, band-aware', Xaug, Yaug)]:
    m = net(); m.fit(X_, Y_, epochs=40, batch_size=128, verbose=0, validation_split=0.1,
                     callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    NETS[nm] = m; run(nm, lambda X, m=m: m.predict(X, verbose=0, batch_size=4096).argmax(1))

# ---- 8-bit conversion of the band-aware network
m = NETS['Neural network, band-aware']; f32 = tf.lite.TFLiteConverter.from_keras_model(m)
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    b32 = f32.convert()
    cv = tf.lite.TFLiteConverter.from_keras_model(m); cv.optimizations = [tf.lite.Optimize.DEFAULT]
    cv.representative_dataset = lambda: ([Xaug[i:i + 1]] for i in rng.choice(len(Xaug), 500, replace=False))
    cv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]; cv.inference_input_type = tf.int8; cv.inference_output_type = tf.int8
    b8 = cv.convert()
open(f'{DRIVE}/p8_zone_int8.tflite', 'wb').write(b8)
it = tf.lite.Interpreter(model_content=b8); inp, out = it.get_input_details()[0], it.get_output_details()[0]
def q8(X):
    s, zp = inp['quantization']; Xq = np.clip(np.round(X / s + zp), -128, 127).astype(np.int8)
    it.resize_tensor_input(inp['index'], Xq.shape); it.allocate_tensors(); it.set_tensor(inp['index'], Xq); it.invoke()
    return it.get_tensor(out['index']).argmax(1)
run('Neural network, band-aware, 8-bit', q8)
OUT['size_kb'] = {'float32_tflite': len(b32) / 1024, 'int8_tflite': len(b8) / 1024, 'params': int(m.count_params())}
print(f'\nNetwork: {m.count_params()} parameters; TFLite float {len(b32)/1024:.1f} kB -> 8-bit {len(b8)/1024:.1f} kB (saved p8_zone_int8.tflite)')
for nm in OUT['models']:
    b = OUT['models'][nm]['band (6 dB + 20% + top 10)']
    print(f'  {nm:34s} band condition: month 1 {100*b["m1"]:5.1f}%, months 2-25 {100*b["mean_2_25"]:5.1f}%, exit recall {100*b["exit_recall_2_25"]:5.1f}%, floor {100*b["floor"]:5.1f}%')
json.dump(OUT, open(f'{DRIVE}/p8_results_cell6.json', 'w'))
print(f'\nSaved p8_results_cell6.json ({time.time()-t0:.0f} s). Please paste the output here and upload the JSON.')
