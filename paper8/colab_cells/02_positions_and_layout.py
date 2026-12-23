# %% Paper 8 · Cell 2 — load every scan once, and look at the measurement positions (to design the ward zones)
# Needs Drive mounted and Cell 1 finished. CPU runtime. About 1-2 minutes.
import os, re, glob, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

DRIVE = '/content/drive/MyDrive/paper8_data'; ROOT = f'{DRIVE}/uji'
print(open(glob.glob(f'{ROOT}/**/Readme.txt', recursive=True)[0], errors='replace').read()[:1500])

# ---- 1. load all 170 campaigns into one table (RSS stored as int8; 100 = access point not heard)
R, META = [], []
for f in sorted(glob.glob(f'{ROOT}/db/*/*rss.csv')):
    month = int(f.split('/')[-2]); m = re.match(r'(trn|tst)(\d+)rss\.csv', os.path.basename(f)); kind, camp = m.group(1), int(m.group(2))
    rss = pd.read_csv(f, header=None).values[:, :620].astype(np.int16)
    crd = pd.read_csv(f.replace('rss.csv', 'crd.csv'), header=None).values
    tms = pd.read_csv(f.replace('rss.csv', 'tms.csv'), header=None, dtype=str).values[:, 0]
    R.append(rss.astype(np.int8))
    META.append(pd.DataFrame({'month': month, 'kind': kind, 'camp': camp, 'x': crd[:, 0], 'y': crd[:, 1],
                              'floor': np.round(crd[:, 2]).astype(int), 'tms': tms}))
R = np.concatenate(R); M = pd.concat(META, ignore_index=True)
M['pos'] = M.x.round(2).astype(str) + '_' + M.y.round(2).astype(str) + '_' + M.floor.astype(str)
np.savez_compressed(f'{DRIVE}/p8_all.npz', R=R, month=M.month.values, kind=(M.kind == 'tst').astype(np.int8),
                    camp=M.camp.values, x=M.x.values, y=M.y.values, floor=M.floor.values, tms=M.tms.values.astype('U17'))
print(f'\nLoaded {len(M)} scans x {R.shape[1]} access points -> p8_all.npz')

# ---- 2. positions: how many, where, and do training and test positions overlap?
P = M.groupby('pos').agg(x=('x', 'first'), y=('y', 'first'), floor=('floor', 'first'), scans=('x', 'size'),
                         in_trn=('kind', lambda k: (k == 'trn').any()), in_tst=('kind', lambda k: (k == 'tst').any())).reset_index()
print(f'\nUnique positions: {len(P)}  (floor 3: {(P.floor == 3).sum()}, floor 5: {(P.floor == 5).sum()})')
print(f'  training only: {(P.in_trn & ~P.in_tst).sum()}, test only: {(~P.in_trn & P.in_tst).sum()}, both: {(P.in_trn & P.in_tst).sum()}')
print(f'  x range {P.x.min():.1f}-{P.x.max():.1f} m, y range {P.y.min():.1f}-{P.y.max():.1f} m')
print('\nPositions used by each campaign type (month 1 and month 2):')
for (mo, k, c), g in M[M.month <= 2].groupby(['month', 'kind', 'camp']):
    print(f'  month {mo} {k}{c:02d}: {g.pos.nunique()} positions, {len(g)} scans, {len(g)//g.pos.nunique()} scans per position, floors {sorted(g.floor.unique())}')
same = {}
for k, c in [('trn', 1), ('tst', 1), ('tst', 2), ('tst', 3), ('tst', 4), ('tst', 5)]:
    s = [frozenset(M[(M.month == mo) & (M.kind == k) & (M.camp == c)].pos) for mo in range(2, 26)]
    same[f'{k}{c:02d}'] = all(x == s[0] for x in s)
print('\nSame positions every month (months 2-25):', same)

# ---- 3. plot the positions (one panel per floor) and save
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
for a, fl in zip(ax, (3, 5)):
    q = P[P.floor == fl]
    a.scatter(q[q.in_trn & ~q.in_tst].x, q[q.in_trn & ~q.in_tst].y, c='tab:blue', s=25, label='training only')
    a.scatter(q[~q.in_trn & q.in_tst].x, q[~q.in_trn & q.in_tst].y, c='tab:orange', s=25, label='test only')
    a.scatter(q[q.in_trn & q.in_tst].x, q[q.in_trn & q.in_tst].y, c='tab:green', s=25, label='both')
    sh = glob.glob(f'{ROOT}/**/shelves.csv', recursive=True)
    if sh:
        S = pd.read_csv(sh[0]); a.scatter(S.x, S.y, marker='s', c='lightgrey', s=8, label='bookshelves', zorder=0)
    a.set_title(f'Floor {fl}'); a.set_xlabel('x (m)'); a.set_ylabel('y (m)'); a.set_aspect('equal'); a.grid(alpha=.3)
ax[0].legend(); plt.tight_layout(); plt.savefig(f'{DRIVE}/p8_positions.png', dpi=110); plt.show()

ap = glob.glob(f'{ROOT}/**/nearAPs.csv', recursive=True)
if ap: print('\nAccess points with known location (nearAPs.csv):'); print(pd.read_csv(ap[0]).to_string(index=False))
json.dump({'positions': P.round(3).to_dict('records'), 'same_positions_every_month': same},
          open(f'{DRIVE}/p8_results_cell2.json', 'w'), default=str)
print('\nSaved p8_results_cell2.json and p8_positions.png to Drive. Please paste the output, upload the JSON, and share a screenshot of the plot.')
