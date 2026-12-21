# %% Paper 7 · Cell 2 — heart-rate and breathing series at 4 Hz, verified bradycardia onsets
# Needs Drive mounted and Cell 1 finished (files in MyDrive/paper7_data/picsdb). About 5-10 minutes, CPU is fine.
# Cell 1's onset check was strict (it looked only at the 2 beats right after the annotation). Here every annotated
# onset is matched to the first moment, within +/-10 s, when two consecutive beats are slower than 100 bpm
# (R-R > 0.6 s), the dataset's own definition. All series are causal: at time t only beats up to t are used.
import os, json, time, warnings
import numpy as np, wfdb
from scipy.signal import butter, sosfiltfilt, resample_poly
from fractions import Fraction
warnings.filterwarnings('ignore')
DRIVE = '/content/drive/MyDrive/paper7_data'; DB = f'{DRIVE}/picsdb'
FS4 = 4.0; RR_MIN, RR_MAX = 0.25, 3.0; BRADY_RR = 0.6; MERGE = 180.0; SEARCH = 10.0
t0 = time.time()


def beats_to_hr(tb, n):
    """Causal 4-Hz heart rate: value at grid time g = 60 / (last completed R-R at or before g); NaN in gaps."""
    rr = np.diff(tb); tend = tb[1:]
    ok = (rr >= RR_MIN) & (rr <= RR_MAX)
    g = np.arange(n) / FS4
    j = np.searchsorted(tend, g, side='right') - 1                # index of the last beat-pair finished by g
    hr = np.full(n, np.nan, np.float32); have = j >= 0
    jj = j[have]; val = np.where(ok[jj], 60.0 / rr[jj], np.nan)
    stale = (g[have] - tend[jj]) > RR_MAX                        # no beat for > 3 s: lead-off or artifact
    val[stale] = np.nan; hr[have] = val
    return hr


def own_onsets(tb):
    """Bradycardia by the dataset rule: two consecutive R-R > 0.6 s; onset = start of the first slow interval."""
    rr = np.diff(tb); slow = (rr > BRADY_RR) & (rr <= RR_MAX)
    idx = np.where(slow[:-1] & slow[1:])[0]
    on = []
    for i in idx:
        t = tb[i]
        if not on or t - on[-1] > MERGE: on.append(t)
    return np.array(on)


def refine(ann, own_all):
    """Match each annotated onset to the first rule-based slow-beat start within +/-SEARCH s."""
    out, off = [], []
    for a in ann:
        c = own_all[(own_all >= a - SEARCH) & (own_all <= a + SEARCH)]
        if len(c): out.append(c.min()); off.append(c.min() - a)
        else: out.append(a); off.append(np.nan)
    return np.array(out), np.array(off)


def all_slow_starts(tb):
    rr = np.diff(tb); slow = (rr > BRADY_RR) & (rr <= RR_MAX)
    return tb[np.where(slow[:-1] & slow[1:])[0]]


def event_stats(hr, onset):
    """Duration until HR is back to >= 100 bpm for 2 s, and the lowest HR, from the 4-Hz series."""
    i0 = int(onset * FS4); seg = hr[i0:i0 + int(120 * FS4)]
    if len(seg) == 0 or np.all(np.isnan(seg)): return np.nan, np.nan
    back = np.where(np.convolve((seg >= 100).astype(int), np.ones(8, int), 'valid') == 8)[0]
    dur = back[0] / FS4 if len(back) else np.nan
    return dur, float(np.nanmin(seg[:back[0] + 1] if len(back) else seg))


def breathing(sig, fs, n):
    """Band-pass 0.1-1.5 Hz, resample to 4 Hz, robust z-score; amplitude = 2-s moving RMS."""
    sig = np.nan_to_num(sig.astype(np.float64))
    sos = butter(2, [0.1, 1.5], btype='band', fs=fs, output='sos'); x = sosfiltfilt(sos, sig)
    fr = Fraction(4, int(round(fs))).limit_denominator(1000); x = resample_poly(x, fr.numerator, fr.denominator)
    x = x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)), constant_values=np.nan)
    med = np.nanmedian(np.abs(x)) + 1e-9; x = x / med
    amp = np.sqrt(np.convolve(np.nan_to_num(x) ** 2, np.ones(8) / 8, 'same'))
    return x.astype(np.float32), amp.astype(np.float32)


if os.environ.get('P7_TEST') != '1':
    out = {}; summary = []; around = {}
    print('infant  matched  median offset s  own-rule events  artifact %  median dur s  median min HR')
    for n in range(1, 11):
        he = wfdb.rdheader(f'{DB}/infant{n}_ecg'); fs = float(he.fs)
        tb = wfdb.rdann(f'{DB}/infant{n}_ecg', 'qrsc').sample / fs
        ann = wfdb.rdann(f'{DB}/infant{n}_ecg', 'atr').sample / fs
        N = int(he.sig_len / fs * FS4)
        hr = beats_to_hr(tb, N)
        rec = wfdb.rdrecord(f'{DB}/infant{n}_resp'); rfs = float(rec.fs)
        resp, ramp = breathing(rec.p_signal[:, 0], rfs, N); del rec
        starts = all_slow_starts(tb); on, off = refine(ann, starts); own = own_onsets(tb)
        st = [event_stats(hr, o) for o in on]; dur = np.array([s[0] for s in st]); mn = np.array([s[1] for s in st])
        art = 100 * float(np.mean(np.isnan(hr)))
        np.savez_compressed(f'{DRIVE}/p7_series_infant{n}.npz', hr=hr, resp=resp, ramp=ramp, onset=on.astype(np.float64),
                            onset_ann=ann, matched=~np.isnan(off))
        # mean trajectories from 120 s before to 30 s after each onset (for the figure of what precedes bradycardia)
        L = np.arange(-120 * 4, 30 * 4); H, A = [], []
        for o in on:
            i = int(o * FS4) + L
            if i[0] >= 0 and i[-1] < N: H.append(hr[i]); A.append(ramp[i])
        around[n] = {'hr': np.nanmean(H, 0).round(2).tolist(), 'ramp': np.nanmean(A, 0).round(3).tolist(), 'n': len(H)}
        r = {'infant': n, 'events': int(len(ann)), 'matched': int(np.sum(~np.isnan(off))),
             'median_offset_s': round(float(np.nanmedian(off)), 2) if np.any(~np.isnan(off)) else None,
             'own_rule_events': int(len(own)), 'artifact_pct': round(art, 2),
             'median_duration_s': round(float(np.nanmedian(dur)), 1), 'median_min_hr': round(float(np.nanmedian(mn)), 1),
             'resp_fs': rfs}
        summary.append(r)
        print(f"{n:5d}   {r['matched']:3d}/{r['events']:<3d}     {str(r['median_offset_s']):>7}         {len(own):5d}"
              f"          {art:5.2f}       {r['median_duration_s']:6.1f}       {r['median_min_hr']:6.1f}")
    tot = sum(r['events'] for r in summary); mt = sum(r['matched'] for r in summary)
    print(f'\nMatched {mt}/{tot} annotated onsets ({100*mt/tot:.1f}%) to the slow-beat rule within +/-{SEARCH:.0f} s')
    allH = np.nanmean([np.array(around[k]['hr']) for k in around if around[k]['n']], 0)
    print('Mean heart rate before onset (bpm): ' + ', '.join(f'{s} s: {allH[(s + 120) * 4]:.1f}' for s in [-120, -60, -30, -10, -5, 0, 10]))
    json.dump({'summary': summary, 'around_onset': around}, open(f'{DRIVE}/p7_results_cell2.json', 'w'))
    print(f'Saved series and p7_results_cell2.json to Drive ({time.time()-t0:.0f} s). Please paste the printed output here.')
