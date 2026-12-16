# %% Paper 5 · Cell R1 — Role check inside the Paper 4 agents: stolen-badge abductions (RQ3)
# Run AFTER Cells 1–7 of the Paper 4 notebook (same session).
import numpy as np, json
from google.colab import drive
drive.mount('/content/drive')

# ---- 1) Role-check scores measured in Paper 5 (out-of-fold, leave-one-surgery-out; min rule)
d = np.load('/content/drive/MyDrive/paper5_attire_fusion.npz')
PA, PB, yy, tk = d['PA'], d['PB'], d['y'], d['take']
rr = np.random.default_rng(7)
ar = np.arange(len(yy))
GEN = np.minimum(PA[ar, yy], PB[ar, yy])                       # genuine: badge role = true role
IMP = []                                                       # impostors: stolen badge + costume
for i in range(len(yy)):
    for c in range(4):
        if c == yy[i]: continue
        IMP.append(min(PA[i, c], PB[i, c]))                                    # stolen badge, own clothes
        j = rr.choice(np.where((yy == c) & (tk == tk[i]))[0])
        IMP.append(min(PA[j, c], PB[i, c]))                                    # costume of the badge role
IMP = np.array(IMP)
print(f'Role-check scores: {len(GEN)} genuine, {len(IMP)} impostor trials')

# ---- 2) Attach a role-check score to every episode (separate RNG: Paper 4 episodes are unchanged)
WARDZ = {'Ward', 'Camera'}
def add_role(eps, impostor, seed):
    g = np.random.default_rng(seed)
    for e in eps:
        e['role_score'] = float(g.choice(IMP if impostor else GEN))   # one person-level score per episode
        e['role_seen'] = e['badge'] & np.array([z in WARDZ for z in e['nn']])   # badge holder in camera view

def make_A4(n, seed, p_fail=0.0, p_srv=0.0):
    """Stolen-badge abduction: a transfer with a stolen badge that leaves its route for an exit.
       Timed from the moment the impostor picks the baby up (not from the diversion)."""
    eps = make({'A3': n}, seed, p_fail, p_srv)
    for e in eps: e['kind'] = 'A4'; e['t_remove'] = int(np.argmax(e['badge']))
    add_role(eps, True, seed + 1)
    return eps

def alarms_role(ep, tau, theta):
    """Paper 4 agent rule plus the Paper 5 role check: when the badge holder at the cradle fails the
       role check, the token is not trusted and one role alert is raised (latched until staff respond)."""
    seen = np.cumsum(ep['role_seen']) >= 5          # role decided after 5 s in camera view (Paper 5 window)
    fail = seen & (ep['role_score'] < theta)
    tok = ep['token'] & ~fail
    R = fused(ep, ['e_cam', 'e_mot', 'e_loc'], [P['w_cam'], P['w_mot'], P['w_loc']])
    return persist((R >= tau) & ~tok, P['k']) | ep['gate'].any(1) | ep['cut'] | fail

# CAL / TEST are the Paper 4 sets from Cells 6–7. A3 carriers are genuine staff (insider), so they pass.
add_role(CAL, False, SEED + 501); add_role(TEST, False, SEED + 502)
A4_TEST = make_A4(200, SEED + 503)

def evaluate(tag, tau, theta, eps_norm, eps_ab, a4):
    f = (lambda e: alarms(e, 'agent', tau)) if theta is None else (lambda e: alarms_role(e, tau, theta))
    hN = sum(e['T'] for e in eps_norm) / 3600
    fa = sum(n_alarms(f(e)) for e in eps_norm) / hN * 8
    trf = 100 * np.mean([n_alarms(f(e)) > 0 for e in eps_norm if e['kind'] == 'T'])
    r = {'tag': tag, 'tau': tau, 'FA_shift': fa, 'transfer_FA_%': trf}
    for k in ['A1', 'A2', 'A3']:
        r[k] = 100 * np.mean([outcome(e, f(e))[1] for e in eps_ab if e['kind'] == k])
    o = [outcome(e, f(e)) for e in a4]
    r['A4'] = 100 * np.mean([x[1] for x in o])
    r['A4_med_s'] = float(np.median([x[0] for x in o if x[1]])) if any(x[1] for x in o) else np.nan
    # caught while still in the ward (alarm before the carrier first leaves camera view)
    inward = []
    for e in a4:
        a = f(e); hit = np.flatnonzero(a[e['t_remove']:])
        leave = e['t_remove'] + int(np.argmax(~np.array([z in WARDZ for z in e['nn'][e['t_remove']:]])))
        inward.append(hit.size > 0 and e['t_remove'] + hit[0] <= leave)
    r['A4_in_ward_%'] = 100 * np.mean(inward)
    return r

# ---- 3) Calibrate: for each role-check strictness, re-tune tau so the total budget stays 1 false alarm/shift
rows = [evaluate('Paper 4 (no role check)', TAU['agent'], None, normal, abduct, A4_TEST)]
for q in [0.01, 0.02, 0.05]:                    # fraction of genuine badge holders that fail the role check
    theta = float(np.quantile(GEN, q))
    met = False
    for tau in GRID:
        if sum(n_alarms(alarms_role(e, tau, theta)) for e in CAL) / hours <= BUDGET: met = True; break
    r = evaluate(f'+ role check ({int(q*100)}% genuine fail)', float(tau), theta, normal, abduct, A4_TEST)
    r['budget_met'] = met; rows.append(r)

print(f"\n{'Method':34s}{'tau':>5s}{'FA/shift':>9s}{'Trf FA%':>8s}{'A1%':>6s}{'A2%':>6s}{'A3%':>6s}"
      f"{'A4%':>6s}{'A4 med s':>9s}{'A4 in ward%':>12s}")
for r in rows:
    if not r.get('budget_met', True): print(f"{r['tag']:34s}  (cannot meet 1 false alarm/shift at any tau: shown at tau={r['tau']:.2f})")
    print(f"{r['tag']:34s}{r['tau']:5.2f}{r['FA_shift']:9.2f}{r['transfer_FA_%']:8.1f}{r['A1']:6.1f}{r['A2']:6.1f}"
          f"{r['A3']:6.1f}{r['A4']:6.1f}{r['A4_med_s']:9.1f}{r['A4_in_ward_%']:12.1f}")
print('A4 = stolen-badge abduction, timed from pick-up; "in ward" = alarm before the carrier leaves camera view')

# ---- 4) Same comparison with 40% of devices failed (localisation degraded)
NF = make({'N': 100, 'T': 100}, SEED + 510, 0.4, 0.4); add_role(NF, False, SEED + 511)
ABF = make({'A1': 100, 'A2': 100, 'A3': 100}, SEED + 512, 0.4, 0.4); add_role(ABF, False, SEED + 513)
A4F = make_A4(200, SEED + 514, 0.4, 0.4)
print('\nWith 40% of devices failed:')
for r in rows:
    th = None if r['tag'].startswith('Paper 4') else float(np.quantile(GEN, int(r['tag'].split('(')[1].split('%')[0]) / 100))
    x = evaluate(r['tag'], r['tau'], th, NF, ABF, A4F)
    print(f"  {x['tag']:34s} A4 detected {x['A4']:5.1f}%   in ward {x['A4_in_ward_%']:5.1f}%   FA/shift {x['FA_shift']:.2f}")
json.dump(rows, open('/content/drive/MyDrive/paper5_rq3_results.json', 'w'), indent=1, default=float)
print('\nSaved to Drive: paper5_rq3_results.json')
