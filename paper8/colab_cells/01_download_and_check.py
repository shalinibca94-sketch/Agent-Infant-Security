# %% Paper 8 · Cell 1 — download the UJI Long-Term Wi-Fi fingerprinting dataset and check it
# Needs Google Drive mounted (run first:  from google.colab import drive; drive.mount('/content/drive')).
# CPU runtime is fine. About 1-2 minutes. Dataset: Mendoza-Silva et al., Data 2018; Zenodo record 3748719 (MIT License).
import os, re, glob, json, zipfile, urllib.request, collections
import numpy as np, pandas as pd

DRIVE = '/content/drive/MyDrive/paper8_data'; os.makedirs(DRIVE, exist_ok=True)
ZIP = f'{DRIVE}/UJI_LIB_DB_v2.2.zip'; ROOT = f'{DRIVE}/uji'
if not os.path.exists(ZIP):
    urllib.request.urlretrieve('https://zenodo.org/records/3748719/files/UJI_LIB_DB_v2.2.zip?download=1', ZIP)
print(f'zip: {os.path.getsize(ZIP)/1e6:.1f} MB')
if not os.path.isdir(ROOT):
    zipfile.ZipFile(ZIP).extractall(ROOT)

# ---- 1. what is inside (folders and file types)
files = sorted(glob.glob(f'{ROOT}/**/*', recursive=True)); files = [f for f in files if os.path.isfile(f)]
print(f'\n{len(files)} files. Folders and counts:')
for d, n in sorted(collections.Counter(os.path.relpath(os.path.dirname(f), ROOT) for f in files).items())[:40]:
    print(f'  {d}: {n} files')
kinds = collections.Counter(re.sub(r'\d+', '#', os.path.basename(f)) for f in files)
print('\nFile-name patterns (# = digits):')
for k, n in kinds.most_common(30): print(f'  {k}: {n}')

# ---- 2. first lines of one file of each kind, so we can see the format
print('\nExamples:')
shown = set()
for f in files:
    k = re.sub(r'\d+', '#', os.path.basename(f))
    if k in shown or not f.endswith(('.csv', '.txt')): continue
    shown.add(k)
    with open(f, errors='replace') as fh: lines = [next(fh, '').rstrip()[:160] for _ in range(2)]
    print(f'  {os.path.relpath(f, ROOT)}  ->  {lines}')

# ---- 3. if the usual layout is found (…rss.csv with matching …crd.csv), summarise every campaign
rss = sorted(f for f in files if f.endswith('rss.csv'))
rows = []
for f in rss:
    crd = f.replace('rss.csv', 'crd.csv')
    R = pd.read_csv(f, header=None).values
    C = pd.read_csv(crd, header=None).values if os.path.exists(crd) else None
    heard = (R != 100) & (R > -110)            # in this dataset 100 usually means "access point not heard"
    rows.append({'file': os.path.relpath(f, ROOT), 'scans': R.shape[0], 'aps': R.shape[1],
                 'aps_heard_per_scan': round(float(heard.sum(1).mean()), 1),
                 'rss_min': float(R[heard].min()) if heard.any() else None, 'rss_max': float(R[heard].max()) if heard.any() else None,
                 'coord_cols': None if C is None else C.shape[1],
                 'floors': None if C is None else sorted(set(np.round(C[:, -1]).astype(int).tolist())),
                 'positions': None if C is None else int(len(np.unique(np.round(C[:, :2], 2), axis=0)))})
S = pd.DataFrame(rows)
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 200)
print(f'\n{len(S)} RSS files found:'); print(S.to_string(index=False))
if len(S):
    print(f'\nTotal scans: {S.scans.sum()}  |  access points per file: {sorted(S.aps.unique())}  |  '
          f'mean access points heard per scan: {S.aps_heard_per_scan.mean():.1f}')
json.dump({'files': len(files), 'patterns': dict(kinds), 'campaigns': rows}, open(f'{DRIVE}/p8_results_cell1.json', 'w'), default=str)
print('\nSaved p8_results_cell1.json to Drive. Please paste the whole output here.')
