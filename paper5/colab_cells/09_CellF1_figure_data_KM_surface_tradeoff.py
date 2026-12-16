# %% Paper 5 · Cell F1 — Data for three figures: Kaplan–Meier, 3D surface, dual-axis trade-off
# Run in a fresh Colab session AFTER Cell R0 (the cell that loads the Paper 4 code from GitHub).
import numpy as np, json, time
from google.colab import drive
drive.mount('/content/drive')
t0 = time.time()

# ---- Role-check scores (cleaned crops, minimum rule) — same as Cell R1 v2
d = np.load('/content/drive/MyDrive/paper5_attire_fusion_v2.npz')
PA, PB, yy, tk = d['PA'], d['PB'], d['y'], d['take']
rr = np.random.default_rng(7); ar = np.arange(len(yy))
GEN = np.minimum(PA[ar, yy], PB[ar, yy]); IMP = []
for i in range(len(yy)):
    for c in range(4):
        if c == yy[i]: continue
        IMP.append(min(PA[i, c], PB[i, c]))
        j = rr.choice(np.where((yy == c) & (tk == tk[i]))[0]); IMP.append(min(PA[j, c], PB[i, c]))
IMP = np.array(IMP)

WARDZ = {'Ward', 'Camera'}
def add_role(eps, impostor, seed):
    g = np.random.default_rng(seed)
    for e in eps:
        e['role_score'] = float(g.choice(IMP if impostor else GEN))
        e['role_seen'] = e['badge'] & np.array([z in WARDZ for z in e['nn']])

def make_A4(n, seed, p_fail=0.0, p_srv=0.0):
    eps = make({'A3': n}, seed, p_fail, p_srv)
    for e in eps: e['kind'] = 'A4'; e['t_remove'] = int(np.argmax(e['badge']))
    add_role(eps, True, seed + 1); return eps

def alarms_role(ep, tau, theta, win=5):
    seen = np.cumsum(ep['role_seen']) >= win
    fail = seen & (ep['role_score'] < theta)
    tok = ep['token'] & ~fail
    R = fused(ep, ['e_cam', 'e_mot', 'e_loc'], [P['w_cam'], P['w_mot'], P['w_loc']])
    return persist((R >= tau) & ~tok, P['k']) | ep['gate'].any(1) | ep['cut'] | fail

def in_ward(e, a):
    hit = np.flatnonzero(a[e['t_remove']:])
    leave = e['t_remove'] + int(np.argmax(~np.array([z in WARDZ for z in e['nn'][e['t_remove']:]])))
    return hit.size > 0 and e['t_remove'] + hit[0] <= leave

def fa_shift(f, eps):
    return sum(n_alarms(f(e)) for e in eps) / (sum(e['T'] for e in eps) / 3600) * 8

def km(times, events):
    """Kaplan–Meier: returns step points (t, S) for 'probability still undetected'."""
    t = np.asarray(times, float); ev = np.asarray(events, bool)
    T, S = [0.0], [1.0]; s = 1.0
    for u in np.unique(t[ev]):
        n_risk = (t >= u).sum(); dth = ((t == u) & ev).sum()
        s *= 1 - dth / n_risk; T.append(float(u)); S.append(round(float(s), 4))
    T.append(float(t.max())); S.append(S[-1])
    return T, S

add_role(CAL, False, SEED + 501); add_role(TEST, False, SEED + 502)
A4 = make_A4(200, SEED + 503)
A4F = make_A4(200, SEED + 514, 0.4, 0.4)
OUT = {}

# ---- 1) Kaplan–Meier: time from pick-up to first alert, stolen-badge abductions
SET = [('Paper 4 alone', None)] + [(f'Role check q = {q}%', q / 100) for q in (1, 2, 5)]
TAUS = {}
for name, q in SET:
    if q is None: TAUS[name] = (TAU['agent'], None); continue
    th = float(np.quantile(GEN, q))
    for tau in GRID:
        if sum(n_alarms(alarms_role(e, tau, th)) for e in CAL) / hours <= BUDGET: break
    TAUS[name] = (float(tau), th)
OUT['km'] = {}
for panel, eps in (('devices_ok', A4), ('devices_40pct_failed', A4F)):
    OUT['km'][panel] = {}
    for name, (tau, th) in TAUS.items():
        f = (lambda e: alarms(e, 'agent', tau)) if th is None else (lambda e: alarms_role(e, tau, th))
        o = [outcome(e, f(e)) for e in eps]
        OUT['km'][panel][name] = km([x[0] for x in o], [x[1] for x in o])
print(f'1/3 Kaplan–Meier done ({time.time() - t0:.0f} s)')

# ---- 2) Surface: % flagged in the ward vs role-check strictness q and decision window (s)
QS = [0.5, 1, 2, 3, 5, 10]; WINS = [1, 2, 3, 5, 8, 10, 15]
tau1 = TAUS['Role check q = 1%'][0]
OUT['surface'] = {'q_pct': QS, 'window_s': WINS, 'tau': tau1, 'in_ward_pct': [], 'fa_shift_cal': []}
for q in QS:
    th = float(np.quantile(GEN, q / 100)); row, rowf = [], []
    for w in WINS:
        row.append(round(100 * np.mean([in_ward(e, alarms_role(e, tau1, th, w)) for e in A4]), 1))
        rowf.append(round(fa_shift(lambda e: alarms_role(e, tau1, th, w), CAL), 2))
    OUT['surface']['in_ward_pct'].append(row); OUT['surface']['fa_shift_cal'].append(rowf)
print(f'2/3 surface done ({time.time() - t0:.0f} s)')

# ---- 3) Trade-off along q at a fixed tau: false alarms (bias) vs stolen badges caught in the ward (coverage)
QT = [0, 0.5, 1, 1.5, 2, 3, 4, 5, 7.5, 10]
OUT['tradeoff'] = {'tau': tau1, 'q_pct': QT, 'fa_shift': [], 'in_ward_pct': [], 'transfer_fa_pct': []}
for q in QT:
    th = -1.0 if q == 0 else float(np.quantile(GEN, q / 100))
    f = lambda e: alarms_role(e, tau1, th)
    OUT['tradeoff']['fa_shift'].append(round(fa_shift(f, normal), 3))
    OUT['tradeoff']['transfer_fa_pct'].append(round(100 * np.mean([n_alarms(f(e)) > 0 for e in normal if e['kind'] == 'T']), 1))
    OUT['tradeoff']['in_ward_pct'].append(round(100 * np.mean([in_ward(e, f(e)) for e in A4]), 1))
print(f'3/3 trade-off done ({time.time() - t0:.0f} s)')

OUT['taus'] = TAUS
json.dump(OUT, open('/content/drive/MyDrive/paper5_fig_data.json', 'w'), default=float)
print('\nSaved to Drive: paper5_fig_data.json')
print('Surface (rows q%, cols window s):', OUT['surface']['in_ward_pct'])
print('Trade-off FA/shift:', OUT['tradeoff']['fa_shift'])
print('Trade-off in-ward %:', OUT['tradeoff']['in_ward_pct'])
