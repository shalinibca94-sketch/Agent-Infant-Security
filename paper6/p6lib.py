"""Paper 6 library: 1-s mixtures at controlled SNR, synthetic monitor alarms, log-mel features (8 kHz).
Every split uses only its own sources (infants, ESC-50 folds, speakers), so no sound is shared across splits."""
import numpy as np, librosa

SR = 8000
N = SR                      # 1-s analysis window
MIN_CRY = int(0.3 * SR)     # cry segments shorter than 0.3 s are not used as positives
NOISE_TYPES = ['quiet', 'speech', 'alarm', 'environment', 'mixed']
SNR_GRID = [20, 15, 10, 5, 0, -5]
MEL = dict(sr=SR, n_fft=512, hop_length=256, n_mels=40, fmin=50, fmax=4000, center=True)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def crop(x, rng, n=N):
    """Random n-sample crop (int16 -> float); shorter sounds are placed at a random offset in silence."""
    x = x.astype(np.float32) / 32768.0
    if len(x) >= n:
        s = int(rng.integers(0, len(x) - n + 1)); return x[s:s + n].copy()
    out = np.zeros(n, np.float32); s = int(rng.integers(0, n - len(x) + 1)); out[s:s + len(x)] = x
    return out


def pink(rng, n=N):
    w = rng.standard_normal(n)
    X = np.fft.rfft(w); f = np.arange(len(X)); X[1:] /= np.sqrt(f[1:]); X[0] = 0
    x = np.fft.irfft(X, n).astype(np.float32)
    return x / rms(x)


def alarm(rng, n=N):
    """Periodic monitor-style alarm: 400-1000 Hz tone with two harmonics, random pulse and gap lengths."""
    t = np.arange(n) / SR
    f = rng.uniform(400, 1000); pulse = rng.uniform(0.10, 0.25); period = pulse + rng.uniform(0.05, 0.30)
    on = ((t + rng.uniform(0, period)) % period) < pulse
    tone = np.sin(2 * np.pi * f * t) + 0.5 * np.sin(4 * np.pi * f * t) + 0.25 * np.sin(6 * np.pi * f * t)
    x = (tone * on).astype(np.float32)
    return x / rms(x)


def background(kind, pools, rng):
    """kind in NOISE_TYPES; pools = {'speech': [...], 'env': [...]} int16 arrays of ONE split. Returns rms-1 signal."""
    floor = pink(rng) * 10 ** (-30 / 20)                      # low noise floor in every background
    if kind == 'quiet':
        b = pink(rng)
    elif kind == 'speech':
        b = crop(pools['speech'][rng.integers(len(pools['speech']))], rng)
    elif kind == 'alarm':
        b = alarm(rng)
    elif kind == 'environment':
        b = crop(pools['env'][rng.integers(len(pools['env']))], rng)
    elif kind == 'mixed':
        parts = [crop(pools['speech'][rng.integers(len(pools['speech']))], rng), alarm(rng),
                 crop(pools['env'][rng.integers(len(pools['env']))], rng)]
        b = sum(p / rms(p) * 10 ** (rng.uniform(-6, 6) / 20) for p in parts)
    else:
        raise ValueError(kind)
    b = b / rms(b) + floor
    return (b / rms(b)).astype(np.float32)


def mix(cry, kind, snr, pools, rng):
    """1-s clip: background of `kind`, plus the cry at `snr` dB (cry rms measured over the cry itself).
    The final level is randomised (-40 to -15 dBFS) for cry and non-cry clips alike, so loudness carries no label."""
    y = background(kind, pools, rng)
    if cry is not None:
        seg = cry.astype(np.float32) / 32768.0
        c = crop(cry, rng)
        y = y + c * (10 ** (snr / 20) / rms(seg[:N] if len(seg) > N else seg))
    y = y * (10 ** (rng.uniform(-40, -15) / 20) / rms(y))
    return np.clip(y, -1, 1).astype(np.float32)


def logmel(y):
    S = librosa.feature.melspectrogram(y=y, **MEL)
    return np.log(S + 1e-6).astype(np.float16)                 # (40, 32)


def make_set(cries, pools, n_pos, n_neg, seed, kinds=None, snrs=None, grid=False, keep_wave=False):
    """Random set (kinds/snrs drawn per clip) or, with grid=True, n_pos and n_neg clips for every (kind, snr).
    Returns X (n, 40, 32) float16, y (n,), meta list of (kind, snr, cry_index or -1), and optionally waveforms."""
    rng = np.random.default_rng(seed)
    kinds = kinds or NOISE_TYPES; snrs = snrs or SNR_GRID
    usable = [i for i, c in enumerate(cries) if len(c) >= MIN_CRY]
    jobs = []
    if grid:
        for k in kinds:
            for s in snrs:
                jobs += [(k, s, 1)] * n_pos + [(k, s, 0)] * n_neg
    else:
        jobs = [(kinds[rng.integers(len(kinds))], float(rng.uniform(-5, 20)), 1) for _ in range(n_pos)] + \
               [(kinds[rng.integers(len(kinds))], float(rng.uniform(-5, 20)), 0) for _ in range(n_neg)]
    X = np.zeros((len(jobs), 40, 32), np.float16); Y = np.zeros(len(jobs), np.int8); meta = []
    W = np.zeros((len(jobs), N), np.int16) if keep_wave else None
    for j, (k, s, lab) in enumerate(jobs):
        ci = int(usable[rng.integers(len(usable))]) if lab else -1
        y = mix(cries[ci] if lab else None, k, s, pools, rng)
        X[j] = logmel(y); Y[j] = lab; meta.append((k, s, ci))
        if keep_wave: W[j] = (y * 32767).astype(np.int16)
    return (X, Y, meta, W) if keep_wave else (X, Y, meta)


def windows(x, hop=N // 2):
    """1-s windows with 0.5-s hop over a whole recording (int16), at its recorded level."""
    x = x.astype(np.float32) / 32768.0
    if len(x) < N: x = np.pad(x, (0, N - len(x)))
    return [x[s:s + N] for s in range(0, len(x) - N + 1, hop)]
