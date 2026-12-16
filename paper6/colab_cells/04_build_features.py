# %% Paper 6 · Cell 4 — mixtures at controlled SNR and log-mel features (8 kHz, 1-s windows)
# Needs p6_pools.pkl from Cell 3 (on Drive). Takes about 3-5 minutes.
import numpy as np, pickle, os, time, sys, urllib.request
os.makedirs('/content/p6', exist_ok=True)
urllib.request.urlretrieve('https://raw.githubusercontent.com/shalinibca94-sketch/agent-infant-security/main/paper6/p6lib.py', '/content/p6/p6lib.py')
sys.path.insert(0, '/content/p6'); import importlib, p6lib as L; importlib.reload(L)
DRIVE = '/content/drive/MyDrive/paper6_data'; t0 = time.time()
P = pickle.load(open('/content/data/p6_pools.pkl', 'rb')) if os.path.exists('/content/data/p6_pools.pkl') \
    else pickle.load(open(f'{DRIVE}/p6_pools.pkl', 'rb'))
pools = {s: {'speech': P[f'sp_{s}'], 'env': P[f'bg_{s}']} for s in ['train', 'val', 'test']}

# 1) training set: 30,000 cry + 30,000 non-cry clips, random noise type and SNR (-5..20 dB)
Xtr, ytr, mtr = L.make_set(P['cry_train'], pools['train'], 30000, 30000, seed=1)
print(f'train {Xtr.shape} ({time.time()-t0:.0f} s)')
# 2) validation: dev infants, validation backgrounds
Xva, yva, mva = L.make_set(P['cry_dev'], pools['val'], 2000, 2000, seed=2)
print(f'val   {Xva.shape} ({time.time()-t0:.0f} s)')
# 3) test grid: test infants, test backgrounds, 500 cry + 500 non-cry for every noise type x SNR
Xte, yte, mte = L.make_set(P['cry_test'], pools['test'], 500, 500, seed=3, grid=True)
print(f'test  {Xte.shape} ({time.time()-t0:.0f} s)')

# 4) cross-dataset clips at their recorded level (1-s windows, 0.5-s hop): cries and non-cry clips
def clip_windows(clips):
    X, cid = [], []
    for i, c in enumerate(clips):
        w = L.windows(c); X += [L.logmel(x) for x in w]; cid += [i] * len(w)
    return np.array(X, np.float16), np.array(cid)
Xdac, cdac = clip_windows(P['dac'])
Xesc, cesc = clip_windows(P['esc_cry'])
neg_clips = P['bg_test'] + [s[:7 * L.SR] for s in P['sp_test']]
Xneg, cneg = clip_windows(neg_clips)
print(f'Donate-a-Cry windows {Xdac.shape}, ESC crying_baby {Xesc.shape}, non-cry test clips {len(neg_clips)} -> {Xneg.shape} ({time.time()-t0:.0f} s)')

np.savez_compressed('/content/data/p6_features.npz', Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte,
                    mte=np.array([(k, s) for k, s, _ in mte]), cte=np.array([c for _, _, c in mte]),
                    Xdac=Xdac, cdac=cdac, Xesc=Xesc, cesc=cesc, Xneg=Xneg, cneg=cneg)
import shutil; shutil.copy('/content/data/p6_features.npz', f'{DRIVE}/p6_features.npz')
print(f'Saved p6_features.npz ({os.path.getsize("/content/data/p6_features.npz")/1e6:.0f} MB) to Drive — {time.time()-t0:.0f} s')
print('cry share train/val/test:', ytr.mean().round(2), yva.mean().round(2), yte.mean().round(2))
