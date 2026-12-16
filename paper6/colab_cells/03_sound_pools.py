# %% Paper 6 · Cell 3 — sound pools at 8 kHz, every source split before any mixing
import numpy as np, soundfile as sf, glob, os, pandas as pd, math, time, pickle, shutil
from scipy.signal import resample_poly
from concurrent.futures import ThreadPoolExecutor
SR = 8000; L = '/content/data'; DRIVE = '/content/drive/MyDrive/paper6_data'; t0 = time.time()

def load(p):
    x, sr = sf.read(p, dtype='float32', always_2d=True); x = x.mean(1)
    if sr != SR:
        g = math.gcd(sr, SR); x = resample_poly(x, SR // g, sr // g).astype('float32')
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)

def load_many(paths):
    with ThreadPoolExecutor(8) as ex: return list(ex.map(load, paths))

P = {}
m = pd.read_csv(f'{L}/cryceleb/metadata.csv', dtype={'baby_id': str})
for s in ['train', 'dev', 'test']:
    ms = m[m.split == s]
    P[f'cry_{s}'] = load_many([f'{L}/cryceleb/{f}' for f in ms.file_name]); P[f'cry_{s}_baby'] = ms.baby_id.tolist()
dac = f'{L}/donateacry/donateacry_corpus_cleaned_and_updated_data'
rows = []
for f in sorted(glob.glob(f'{dac}/*/*.wav')):
    parts = os.path.basename(f).split('-')
    rows.append({'path': f, 'reason': f.split('/')[-2], 'device': '-'.join(parts[:5]),
                 'sex': parts[-3] if len(parts) > 7 else '', 'age': parts[-2] if len(parts) > 7 else ''})
dmeta = pd.DataFrame(rows)
P['dac'] = load_many(dmeta.path.tolist()); P['dac_meta'] = dmeta.drop(columns='path')
e = pd.read_csv(glob.glob(f'{L}/esc50/**/esc50.csv', recursive=True)[0])
ad = os.path.dirname(glob.glob(f'{L}/esc50/**/audio/*.wav', recursive=True)[0])
nb = e[e.category != 'crying_baby']
for name, folds in [('train', [1, 2, 3]), ('val', [4]), ('test', [5])]:
    sub = nb[nb.fold.isin(folds)]
    P[f'bg_{name}'] = load_many([f'{ad}/{f}' for f in sub.filename]); P[f'bg_{name}_cat'] = sub.category.tolist()
cb = e[e.category == 'crying_baby']
P['esc_cry'] = load_many([f'{ad}/{f}' for f in cb.filename]); P['esc_cry_fold'] = cb.fold.tolist()
sp = sorted(glob.glob(f'{L}/speech/**/*.flac', recursive=True)); spk = sorted({p.split('/')[-3] for p in sp})
for name, ids in [('train', spk[:30]), ('val', spk[30:35]), ('test', spk[35:])]:
    P[f'sp_{name}'] = load_many([p for p in sp if p.split('/')[-3] in ids])
pickle.dump(P, open(f'{L}/p6_pools.pkl', 'wb'), protocol=4); shutil.copy(f'{L}/p6_pools.pkl', f'{DRIVE}/p6_pools.pkl')
print(f'Saved p6_pools.pkl — {time.time()-t0:.0f} s')
