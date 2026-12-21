# %% Paper 7 · Cell 3 — 60-s windows, warning labels for each horizon, hand-crafted features
# Needs Drive mounted and Cell 2 finished. About 5-10 minutes, CPU is fine.
# A window ends at time t and sees only the past 60 s. Its label is the time to the next bradycardia onset.
# Windows during a bradycardia and in the 3 min after it are left out (the task is warning, not detection).
# Training windows: every 1 s in the 2 min before each onset, every 5 s elsewhere. Full-length scoring of the
# test infant (for false alarms per hour) is done later, in Cell 5, directly on the series.
import os, json, time, warnings
import numpy as np
warnings.filterwarnings('ignore')
DRIVE = '/content/drive/MyDrive/paper7_data'
FS4 = 4; WIN = 60 * FS4; AFTER = 180.0; NEAR = 120.0
FEATS = ['hr_mean60', 'hr_sd60', 'hr_min60', 'hr_last', 'hr_mean10', 'hr_drop10', 'hr_slope10', 'hr_sd10',
         'hr_diff_rms', 'hr_lowfreq_var', 'n_below120_10', 'ramp_mean60', 'ramp_min10', 'ramp_pause_frac60',
         'ramp_pause_longest', 'log_time_since_last', 'nan_frac']


def features(h, a, since):
    """17 causal features from one 60-s window (h = heart rate bpm, a = breathing amplitude, 4 Hz)."""
    h10, a10 = h[-40:], a[-40:]; ok = ~np.isnan(h)
    hf = np.where(ok, h, np.nanmedian(h))
    x = np.arange(40) / FS4; y = np.where(np.isnan(h10), np.nanmean(h10), h10)
    slope = np.polyfit(x, y, 1)[0] if np.isfinite(y).all() else 0.0
    sm = np.convolve(hf, np.ones(20) / 20, 'same')                     # 5-s smoothing -> slow (low-frequency) part
    pause = a < 0.3; runs, cur = 0, 0
    for p in pause:
        cur = cur + 1 if p else 0; runs = max(runs, cur)
    return [np.nanmean(h), np.nanstd(h), np.nanmin(h), hf[-1], np.nanmean(h10), np.nanmean(h) - np.nanmean(h10), slope,
            np.nanstd(h10), np.sqrt(np.nanmean(np.diff(hf) ** 2)), np.var(sm[10:-10]), float(np.sum(h10 < 120)),
            np.mean(a), np.min(a10), np.mean(pause), runs / FS4, np.log1p(min(since, 3600.0)), 1 - ok.mean()]


def cnn_input(h, a):
    """3 x 120 input for the band model: normalised heart rate, log breathing amplitude, missing-beat mask; 2 Hz."""
    m = np.isnan(h).astype(np.float32); hz = np.nan_to_num((h - 140.0) / 30.0)
    az = np.log(a + 0.05)
    X = np.stack([hz, az, m], -1).reshape(120, 2, 3).mean(1)
    return X.astype(np.float16)


def windows_for(hr, ramp, onset):
    N = len(hr); onset = np.sort(onset)
    t = np.arange(WIN / FS4, N / FS4, 1.0)
    k = np.searchsorted(onset, t, side='right')                      # onsets at or before t: onset[:k]
    prev = np.where(k > 0, onset[np.maximum(k - 1, 0)], -np.inf)
    nxt = np.where(k < len(onset), onset[np.minimum(k, len(onset) - 1)], np.inf)
    tto = nxt - t; since = np.where(np.isfinite(prev), t - prev, 3600.0)
    keep = (t - prev > AFTER) & ((tto <= NEAR) | (t.astype(int) % 5 == 0))
    return list(zip(t[keep], tto[keep], since[keep]))

if os.environ.get('P7_TEST') != '1':
    t0 = time.time(); X, F, META = [], [], []
    for n in range(1, 11):
        S = np.load(f'{DRIVE}/p7_series_infant{n}.npz'); hr, ramp, onset = S['hr'], S['ramp'], S['onset']
        kept = 0
        for t, tto, since in windows_for(hr, ramp, onset):
            i1 = int(t * FS4); h = hr[i1 - WIN:i1]; a = ramp[i1 - WIN:i1]
            if np.mean(np.isnan(h)) > 0.2: continue                       # too many missing beats
            X.append(cnn_input(h, a)); F.append(features(h, a, since)); META.append((n, t, tto)); kept += 1
        print(f'infant {n:2d}: {kept:6d} windows ({time.time()-t0:.0f} s)')
    X = np.stack(X); F = np.asarray(F, np.float32); META = np.asarray(META, np.float64)
    tto = META[:, 2]
    print(f'\nTotal windows: {len(X):,}   features: {F.shape[1]}   CNN input: {X.shape[1:]}')
    print('Positive windows per warning horizon (onset within the next h seconds):')
    for h in [5, 10, 20, 30, 60]:
        print(f'  h = {h:2d} s: {int(np.sum(tto <= h)):6d}  ({100*np.mean(tto <= h):.2f}%)')
    # how the features move as the onset approaches: mean of each feature by time-to-onset band
    bands = [(60, 120), (30, 60), (10, 30), (5, 10), (0, 5)]; far = tto > 600
    print('\nFeature mean far from events (>10 min) vs in each band before onset:')
    print('feature              ' + ''.join(f'{"far":>9s}') + ''.join(f'{f"{a}-{b}s":>9s}' for a, b in bands))
    for j, nm in enumerate(FEATS):
        row = [np.nanmean(F[far, j])] + [np.nanmean(F[(tto > a) & (tto <= b), j]) for a, b in bands]
        print(f'{nm:20s} ' + ''.join(f'{v:9.3f}' for v in row))
    np.savez_compressed(f'{DRIVE}/p7_windows.npz', X=X, F=F, meta=META, feats=np.array(FEATS))
    print(f'\nSaved p7_windows.npz to Drive ({time.time()-t0:.0f} s). Please paste the printed output here.')
