# %% Paper 7 · Cell 9b — quick check of the MAX30102 simulation (about 3-5 minutes, CPU)
# Cell 9 found only 90% of pulses even for a STILL baby. A real MAX30102 on a still limb finds nearly all beats,
# so the simulation itself is suspected. This cell tests 3 infants (first 3 hours each) with small changes to the
# simulation and prints which part causes the missed beats. Needs Drive mounted and Cells 1-2 finished.
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'wfdb'], check=True)
import urllib.request, numpy as np, wfdb
from scipy.signal import butter, sosfilt, find_peaks
BASE = 'https://raw.githubusercontent.com/shalinibca94-sketch/agent-infant-security'
src = urllib.request.urlopen(f'{BASE}/5441797/paper7/colab_cells/09_max30102_ppg_simulation.py').read().decode()
DRIVE = '/content/drive/MyDrive/paper7_data'; DB = f'{DRIVE}/picsdb'; FSP = 100; FS4 = 4; H = 3 * 3600
exec(src[src.index("LEVELS = {'still'"):src.index('PART = {}')])        # synth_ppg, band_beats, match (as in Cell 9)


def synth(tb, dur, ramp4, rng, breath='raw'):
    """Same as Cell 9 'still' level, with the breathing wobble as in Cell 9 ('raw'), limited ('clip') or removed ('off')."""
    n = int(dur * FSP)
    drift = np.cumsum(rng.normal(0, 0.0005, len(tb))); drift -= np.convolve(drift, np.ones(501) / 501, 'same')
    tp = tb + 0.12 + np.clip(drift, -0.02, 0.02) + rng.normal(0, 0.003, len(tb))
    x = np.zeros(n, np.float32); k = np.arange(0, 60) / FSP
    shape = (np.exp(-((k - 0.08) / 0.035) ** 2) + 0.35 * np.exp(-((k - 0.25) / 0.05) ** 2)).astype(np.float32)
    amp = np.exp(np.cumsum(rng.normal(0, 0.01, len(tp)))).clip(0.5, 1.5)
    for t, a in zip(tp, amp):
        i = int(t * FSP)
        if 0 <= i < n - 60: x[i:i + 60] += a * shape
    ar = np.interp(np.arange(n) / FSP, np.arange(len(ramp4)) / FS4, np.nan_to_num(ramp4)); ar = ar / (np.median(ar[ar > 0]) + 1e-9)
    if breath == 'clip': ar = np.clip(ar, 0, 1.5)
    if breath != 'off':
        x += (0.15 * ar * np.sin(2 * np.pi * 0.8 * np.arange(n) / FSP)).astype(np.float32)
    x += rng.normal(0, np.sqrt(np.mean(x ** 2) / 100), n).astype(np.float32)
    return x, tp, ar


def beats(x, gate=True):
    sos = butter(2, [0.5, 5], btype='band', fs=FSP, output='sos'); y = sosfilt(sos, x).astype(np.float32)
    w = 5 * FSP; c = np.concatenate([[0], np.cumsum(y.astype(np.float64) ** 2)])
    rms = np.sqrt(np.maximum((c[w:] - c[:-w]) / w, 1e-12)); rms = np.concatenate([np.full(w - 1, rms[0]), rms])
    w60 = 60 * FSP; c2 = np.concatenate([[0], np.cumsum(rms)]); base = (c2[w60:] - c2[:-w60]) / w60
    base = np.concatenate([np.full(w60 - 1, base[0]), base])
    pk, _ = find_peaks(y, distance=25, height=0.3 * rms, prominence=0.15 * rms)
    return (pk[rms[pk] <= 2.5 * base[pk]] if gate else pk) / FSP


print('infant | heart rate range (5th-95th pct) | breathing strength x median (50/95/99 pct) | pulses found % (PPV %) for:')
print('       |                                  |                                            | Cell 9 as run | breathing limited | no breathing | limited + no motion gate')
for n in (1, 2, 3):
    fs = float(wfdb.rdheader(f'{DB}/infant{n}_ecg').fs); tb = wfdb.rdann(f'{DB}/infant{n}_ecg', 'qrsc').sample / fs
    tb = tb[tb < H]; ramp = np.load(f'{DRIVE}/p7_series_infant{n}.npz')['ramp'][:H * FS4]
    rr = np.diff(tb); hr5, hr95 = np.percentile(60 / rr[(rr > 0.25) & (rr < 3)], [5, 95])
    out = []
    for breath, gate in [('raw', True), ('clip', True), ('off', True), ('clip', False)]:
        x, tp, ar = synth(tb, H, ramp, np.random.default_rng(n), breath)
        if breath == 'raw': pct = np.percentile(ar, [50, 95, 99])
        se, ppv = match(tp, beats(x, gate)); out.append(f'{100*se:5.1f} ({100*ppv:4.1f})')
    print(f'  {n}    | {hr5:5.0f}-{hr95:3.0f} bpm                    | {pct[0]:4.2f} / {pct[1]:5.2f} / {pct[2]:6.2f}                      | ' + ' | '.join(out))
print('\nPlease paste this table here.')
