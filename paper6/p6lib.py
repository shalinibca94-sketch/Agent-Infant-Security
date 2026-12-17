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


# ---------------------------------------------------------------- continuous ward streams (Cell 7)
def _concat(pool, n, rng, gap=(0.0, 0.0)):
    out, L = [], 0
    while L < n:
        x = pool[rng.integers(len(pool))].astype(np.float32) / 32768.0
        if rms(x) > 1e-4: x = x / rms(x)
        g = np.zeros(int(rng.uniform(*gap) * SR), np.float32)
        out += [x, g]; L += len(x) + len(g)
    return np.concatenate(out)[:n]


def bg_segment(kind, pools, rng, n):
    """Background of one kind lasting n samples (rms 1), with a low noise floor."""
    if kind == 'quiet':
        b = pink(rng, n)
    elif kind == 'speech':
        b = _concat(pools['speech'], n, rng, gap=(0.2, 2.0))
    elif kind == 'alarm':
        env = np.zeros(n, np.float32); s = 0
        while s < n:                                     # alarm bursts of 3-10 s separated by 2-10 s of quiet
            on = int(rng.uniform(3, 10) * SR); env[s:s + on] = 1; s += on + int(rng.uniform(2, 10) * SR)
        b = alarm(rng, n) * env + pink(rng, n) * 0.05
    elif kind == 'environment':
        b = _concat(pools['env'], n, rng)
    elif kind == 'mixed':
        parts = [bg_segment(k, pools, rng, n) for k in ('speech', 'alarm', 'environment')]
        b = sum(p * 10 ** (rng.uniform(-6, 6) / 20) for p in parts)
    b = b / rms(b) + pink(rng, n) * 10 ** (-30 / 20)
    return (b / rms(b)).astype(np.float32)


def cry_bout(segs, rng, dur):
    """One crying bout of about `dur` seconds from one infant: its expirations in random order, 0.2-0.8 s pauses."""
    out, L = [], 0
    while L < dur * SR:
        x = segs[rng.integers(len(segs))].astype(np.float32) / 32768.0
        g = np.zeros(int(rng.uniform(0.2, 0.8) * SR), np.float32)
        out += [x, g]; L += len(x) + len(g)
    y = np.concatenate(out); act = np.concatenate([np.ones(len(o), bool) if i % 2 == 0 else np.zeros(len(o), bool)
                                                   for i, o in enumerate(out)])
    return y, act


def ward_stream(cry_by_baby, pools, rng, seconds=600, n_bouts=(1, 3), neighbour=True):
    """Continuous ward audio for one band. Returns signal, own-cry sample mask, own bouts, neighbour bouts.
    Own cries: SNR -5..20 dB over the local background. Neighbour cries (another infant about 2 m away):
    the same SNR range lowered by 20 dB, labelled non-cry for this band."""
    n = seconds * SR; y = np.zeros(n, np.float32); bgl = np.zeros(n, np.float32); s = 0
    while s < n:                                          # background segments of 5-30 s, level varies +-6 dB
        m = min(int(rng.uniform(5, 30) * SR), n - s); k = NOISE_TYPES[rng.integers(len(NOISE_TYPES))]
        g = 10 ** (rng.uniform(-6, 6) / 20)
        y[s:s + m] = bg_segment(k, pools, rng, m) * g; bgl[s:s + m] = g; s += m
    babies = list(cry_by_baby); mask = np.zeros(n, bool); own, nb = [], []
    def place(lst, nb_flag):
        for _ in range(100):
            d = rng.uniform(10, 60); st = int(rng.uniform(5, seconds - d - 5) * SR); en = st + int(d * SR)
            if all(en + 30 * SR < a or st > b + 30 * SR for a, b, *_ in own + nb): break
        else: return
        bb = babies[rng.integers(len(babies))]
        c, act = cry_bout(cry_by_baby[bb], rng, d); c = c[:en - st]; act = act[:en - st]
        snr = rng.uniform(-5, 20) - (20 if nb_flag else 0)
        ref = np.median(bgl[st:en])
        y[st:st + len(c)] += c * (ref * 10 ** (snr / 20) / rms(c[act]))
        if not nb_flag: mask[st:st + len(c)] |= act
        lst.append((st, st + len(c), snr))
    for _ in range(int(rng.integers(n_bouts[0], n_bouts[1] + 1))): place(own, False)
    if neighbour:
        for _ in range(int(rng.integers(0, 3))): place(nb, True)
    y = y * (10 ** (rng.uniform(-35, -25) / 20) / rms(y))
    return np.clip(y, -1, 1).astype(np.float32), mask, own, nb


def stream_windows(y, mask, hop=N // 2):
    """Log-mel of every 1-s window (0.5-s hop), window level in dB, and own-cry label (>= 0.3 s of cry)."""
    X, E, lab = [], [], []
    for s in range(0, len(y) - N + 1, hop):
        w = y[s:s + N]; X.append(logmel(w)); E.append(20 * np.log10(rms(w))); lab.append(mask[s:s + N].sum() >= MIN_CRY)
    return np.array(X, np.float16), np.array(E, np.float32), np.array(lab)


def ward_pair(cry_by_baby, pools, rng, seconds=600, n_bouts=(1, 3), atten=(10, 30)):
    """Two neighbouring bands (A, B) in the same ward. Shared background (each band +-3 dB), baby A cries
    into band A at SNR -5..20 dB and into band B `atten` dB quieter (10-30 dB, drawn per bout), and vice versa.
    Returns (yA, yB, maskA, maskB, boutsA, boutsB); bouts are (start, end, snr_at_own_band, atten)."""
    n = seconds * SR; bg = np.zeros(n, np.float32); lvl = np.zeros(n, np.float32); s = 0
    while s < n:
        m = min(int(rng.uniform(5, 30) * SR), n - s); k = NOISE_TYPES[rng.integers(len(NOISE_TYPES))]
        g = 10 ** (rng.uniform(-6, 6) / 20); bg[s:s + m] = bg_segment(k, pools, rng, m) * g; lvl[s:s + m] = g; s += m
    gA, gB = 10 ** (rng.uniform(-3, 3) / 20), 10 ** (rng.uniform(-3, 3) / 20)
    yA = bg * gA + pink(rng, n) * 0.02; yB = bg * gB + pink(rng, n) * 0.02
    mA = np.zeros(n, bool); mB = np.zeros(n, bool); bA, bB = [], []
    babies = list(cry_by_baby); taken = []
    for owner in ['A'] * int(rng.integers(n_bouts[0], n_bouts[1] + 1)) + ['B'] * int(rng.integers(n_bouts[0], n_bouts[1] + 1)):
        for _ in range(100):
            d = rng.uniform(10, 60); st = int(rng.uniform(5, seconds - d - 5) * SR); en = st + int(d * SR)
            if all(en + 30 * SR < a or st > b + 30 * SR for a, b in taken): break
        else: continue
        taken.append((st, en))
        c, act = cry_bout(cry_by_baby[babies[rng.integers(len(babies))]], rng, d); c = c[:en - st]; act = act[:en - st]
        snr = rng.uniform(-5, 20); att = rng.uniform(*atten); ref = np.median(lvl[st:en])
        amp = c * (ref * 10 ** (snr / 20) / rms(c[act]))
        if owner == 'A':
            yA[st:st + len(c)] += amp * gA; yB[st:st + len(c)] += amp * gA * 10 ** (-att / 20)
            mA[st:st + len(c)] |= act; bA.append((st, st + len(c), snr, att))
        else:
            yB[st:st + len(c)] += amp * gB; yA[st:st + len(c)] += amp * gB * 10 ** (-att / 20)
            mB[st:st + len(c)] |= act; bB.append((st, st + len(c), snr, att))
    gain = 10 ** (rng.uniform(-35, -25) / 20) / rms(bg)
    return (np.clip(yA * gain, -1, 1).astype(np.float32), np.clip(yB * gain, -1, 1).astype(np.float32), mA, mB, bA, bB)
