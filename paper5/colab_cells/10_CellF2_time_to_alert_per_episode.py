# %% Paper 5 · Cell F2 — Time from pick-up to first alert, one row per stolen-badge abduction
# For the competing-risk survival curves (Fig. 7): escape without an alert is a competing event,
# so every episode's outcome (alert time, or escape time) is needed, not only the Kaplan–Meier steps.
# Run AFTER Cell R0 (loads the Paper 4 simulator). Takes about 2–4 minutes.
import numpy as np, json
from google.colab import drive
drive.mount('/content/drive')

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

# Same episodes and seeds as Cells R1 and F1; thresholds tau from Cell F1 (paper5_fig_data.json)
A4 = make_A4(200, SEED + 503)
A4F = make_A4(200, SEED + 514, 0.4, 0.4)
SET = {'Paper 4 alone': (TAU['agent'], None), 'Role check q = 1%': (0.48, 0.01),
       'Role check q = 2%': (0.95, 0.02), 'Role check q = 5%': (0.95, 0.05)}
OUT = {}
for panel, eps in (('devices_ok', A4), ('devices_40pct_failed', A4F)):
    OUT[panel] = {}
    for name, (tau, q) in SET.items():
        th = None if q is None else float(np.quantile(GEN, q))
        f = (lambda e: alarms(e, 'agent', tau)) if th is None else (lambda e: alarms_role(e, tau, th))
        o = [outcome(e, f(e)) for e in eps]                  # (seconds from pick-up, alerted before escape?)
        OUT[panel][name] = {'t': [float(x[0]) for x in o], 'alert': [bool(x[1]) for x in o]}
        print(f"{panel:22s} {name:20s} alerted {100*np.mean(OUT[panel][name]['alert']):5.1f}%")
json.dump(OUT, open('/content/drive/MyDrive/paper5_time_to_alert.json', 'w'))
print('\nSaved to Drive: paper5_time_to_alert.json')
