# %% Paper 7 · Cell 1 — download the PICS database (PhysioNet) and check every infant's record
# Mount Google Drive first in every new session:  from google.colab import drive; drive.mount('/content/drive')
# Downloads only what the paper needs: R-peak, bradycardia and respiration annotations, ECG headers,
# and the respiration signals (about 0.5 GB). The raw ECG waveform is not needed: heart rate comes from the
# checked R-peak annotations. Files go to Drive once; later sessions reuse them. About 5-10 minutes.
import subprocess, sys, os, json, time
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'wfdb'], check=True)
import numpy as np, wfdb

DRIVE = '/content/drive/MyDrive/paper7_data'; DB = f'{DRIVE}/picsdb'
os.makedirs(DB, exist_ok=True); t0 = time.time()
INFANTS = list(range(1, 11))
FILES = []
for n in INFANTS:
    FILES += [f'infant{n}_ecg.hea', f'infant{n}_ecg.qrsc', f'infant{n}_ecg.atr',
              f'infant{n}_resp.hea', f'infant{n}_resp.dat', f'infant{n}_resp.resp']
missing = [f for f in FILES if not os.path.exists(f'{DB}/{f}')]
if missing:
    print(f'Downloading {len(missing)} files from PhysioNet ...')
    wfdb.dl_files('picsdb', DB, missing)
print(f'Files ready ({time.time()-t0:.0f} s)\n')

rows = []
print('infant  ECG Hz  ECG h   resp Hz  resp h   beats     brady  brady/h  median HR  onsets with RR>0.6 s')
for n in INFANTS:
    he = wfdb.rdheader(f'{DB}/infant{n}_ecg'); hr_ = wfdb.rdheader(f'{DB}/infant{n}_resp')
    q = wfdb.rdann(f'{DB}/infant{n}_ecg', 'qrsc').sample
    b = wfdb.rdann(f'{DB}/infant{n}_ecg', 'atr').sample
    fs = float(he.fs); rr = np.diff(q) / fs
    ok = rr[(rr > 0.2) & (rr < 2.0)]                           # plausible beats only, for the median
    # check the dataset's definition: at each annotated onset the next beats are slower than 100 bpm (RR > 0.6 s)
    idx = np.searchsorted(q, b); chk = [bool(np.all(np.diff(q[i:i + 3]) / fs > 0.6)) for i in idx if i + 3 <= len(q)]
    ecg_h = he.sig_len / fs / 3600; resp_h = hr_.sig_len / float(hr_.fs) / 3600
    r = {'infant': n, 'ecg_fs': fs, 'ecg_hours': round(ecg_h, 2), 'resp_fs': float(hr_.fs), 'resp_hours': round(resp_h, 2),
         'beats': int(len(q)), 'brady_events': int(len(b)), 'brady_per_hour': round(len(b) / ecg_h, 2),
         'median_hr_bpm': round(60 / float(np.median(ok)), 1), 'onset_check': round(float(np.mean(chk)), 3) if chk else None}
    rows.append(r)
    print(f"{n:5d}  {fs:6.0f}  {ecg_h:5.1f}   {r['resp_fs']:6.0f}  {resp_h:6.1f}  {len(q):8d}  {len(b):6d}  {r['brady_per_hour']:6.2f}"
          f"   {r['median_hr_bpm']:7.1f}     {r['onset_check']}")
tot_h = sum(r['ecg_hours'] for r in rows); tot_b = sum(r['brady_events'] for r in rows)
print(f'\nTotal: {tot_h:.1f} h of ECG, {sum(r["beats"] for r in rows):,} beats, {tot_b} bradycardia events '
      f'({tot_b / tot_h:.2f} per hour)')
json.dump({'infants': rows, 'total_hours': tot_h, 'total_brady': tot_b}, open(f'{DRIVE}/p7_results_cell1.json', 'w'), indent=1)
print(f'Saved p7_results_cell1.json to Drive ({time.time()-t0:.0f} s). Please paste the printed table here.')
