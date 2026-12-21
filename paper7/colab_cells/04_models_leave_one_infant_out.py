# %% Paper 7 · Cell 4 — four models, leave-one-infant-out, warning horizons 5-60 s (RQ1, RQ2)
# Needs Drive mounted and Cell 3 finished. Use a GPU runtime (Runtime > Change runtime type > T4 GPU). About 20-30 min.
# Models: (1) monitor-style rule (lower current heart rate = higher risk), (2) logistic regression on the 17
# features, (3) gradient boosting on the same features, (4) tiny 1-D CNN for the band, one network with five
# outputs (one per horizon). Each infant is tested by models trained on the other nine.
# Far-from-event windows were kept every 5 s and the rest every 1 s, so scores are weighted 5:1 to stand for
# real time. Trained models are saved for the alarm analysis in Cell 5.
import os, json, time, warnings, joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings('ignore')
DRIVE = '/content/drive/MyDrive/paper7_data'; MOD = f'{DRIVE}/models'; os.makedirs(MOD, exist_ok=True)
H = [5, 10, 20, 30, 60]
D = np.load(f'{DRIVE}/p7_windows.npz'); X, F, META, FEATS = D['X'], D['F'], D['meta'], list(D['feats'])
inf, tto = META[:, 0].astype(int), META[:, 2]
F = np.nan_to_num(F, nan=0.0); W = np.where(tto <= 120, 1.0, 5.0)
Y = np.stack([(tto <= h).astype(np.float32) for h in H], 1)
HR_LAST = FEATS.index('hr_last'); t0 = time.time()


def build_cnn(pos_w):
    import tensorflow as tf
    from tensorflow.keras import layers as L
    i = L.Input((120, 3))
    x = L.Conv1D(16, 5, strides=2, padding='same', use_bias=False)(i); x = L.BatchNormalization()(x); x = L.ReLU()(x)
    for ch in (24, 32, 32):
        x = L.SeparableConv1D(ch, 5, strides=2, padding='same', use_bias=False)(x); x = L.BatchNormalization()(x); x = L.ReLU()(x)
    x = L.GlobalAveragePooling1D()(x); x = L.Dropout(0.2)(x); o = L.Dense(len(H), activation='sigmoid')(x)
    m = tf.keras.Model(i, o); pw = tf.constant(pos_w, tf.float32)

    def wbce(y, p):
        p = tf.clip_by_value(p, 1e-6, 1 - 1e-6)
        return -tf.reduce_mean(pw * y * tf.math.log(p) + (1 - y) * tf.math.log(1 - p))
    m.compile(tf.keras.optimizers.Adam(2e-3), loss=wbce)
    return m


OOF = {k: np.zeros((len(X), len(H)), np.float32) for k in ['rule', 'logreg', 'gboost', 'cnn']}
COEF = []
for test in range(1, 11):
    tr, te = inf != test, inf == test
    OOF['rule'][te] = -F[te, HR_LAST][:, None]
    for j, h in enumerate(H):
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=2000))
        lr.fit(F[tr], Y[tr, j]); OOF['logreg'][te, j] = lr.predict_proba(F[te])[:, 1]
        gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                            class_weight='balanced', random_state=0)
        gb.fit(F[tr], Y[tr, j]); OOF['gboost'][te, j] = gb.predict_proba(F[te])[:, 1]
        if h == 30: COEF.append(lr[-1].coef_[0])
        joblib.dump(lr, f'{MOD}/logreg_h{h}_test{test}.joblib'); joblib.dump(gb, f'{MOD}/gboost_h{h}_test{test}.joblib')
    pos = Y[tr].mean(0); m = build_cnn((1 - pos) / pos)
    m.fit(X[tr].astype(np.float32), Y[tr], batch_size=512, epochs=6, verbose=0, shuffle=True)
    OOF['cnn'][te] = m.predict(X[te].astype(np.float32), batch_size=4096, verbose=0)
    m.save(f'{MOD}/cnn_test{test}.keras')
    print(f'infant {test:2d} done ({time.time()-t0:.0f} s)')
print(f'CNN parameters: {m.count_params():,}')


def auc_w(y, s, w):
    return roc_auc_score(y, s, sample_weight=w) if 0 < y.sum() < len(y) else np.nan


RES = {}
print('\nmodel    horizon  AUC unseen infants (mean +/- SD)  pooled AUC  avg precision  event rate')
for k in OOF:
    RES[k] = {}
    for j, h in enumerate(H):
        per = [auc_w(Y[inf == i, j], OOF[k][inf == i, j], W[inf == i]) for i in range(1, 11)]
        pooled = auc_w(Y[:, j], OOF[k][:, j], W); ap = average_precision_score(Y[:, j], OOF[k][:, j], sample_weight=W)
        base = float(np.average(Y[:, j], weights=W))
        RES[k][h] = {'per_infant': [round(float(a), 4) for a in per], 'mean': float(np.nanmean(per)), 'sd': float(np.nanstd(per)),
                     'pooled': float(pooled), 'ap': float(ap), 'base_rate': base}
        print(f'{k:8s} {h:4d} s        {RES[k][h]["mean"]:.3f} +/- {RES[k][h]["sd"]:.3f}             {pooled:.3f}       {ap:.3f}        {base:.4f}')
coef = np.mean(COEF, 0); order = np.argsort(-np.abs(coef))
print('\nLogistic regression, h = 30 s: standardised weights (mean of 10 folds), largest first')
for i in order: print(f'  {FEATS[i]:20s} {coef[i]:+.3f}')
np.savez_compressed(f'{DRIVE}/p7_oof_cell4.npz', **{k: v for k, v in OOF.items()}, Y=Y, W=W, inf=inf, tto=tto)
json.dump({'horizons': H, 'results': RES, 'logreg_coef_h30': dict(zip(FEATS, map(float, coef)))},
          open(f'{DRIVE}/p7_results_cell4.json', 'w'), indent=1)
print(f'\nSaved models, p7_oof_cell4.npz and p7_results_cell4.json to Drive ({time.time()-t0:.0f} s). Please paste the output here.')
