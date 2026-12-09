# %% [markdown]
# # Agent-based, server-free infant abduction detection — simulation
# Reproduces every number, table and figure of the paper. Run each cell in order (Shift+Enter).
# Run each cell in order (Shift+Enter). Each cell prints what it did.

# %% Cell 1 — Setup
import numpy as np, heapq, json, time
import matplotlib.pyplot as plt
from collections import defaultdict
try:
    from lifelines import KaplanMeierFitter
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'lifelines'], check=True)
    from lifelines import KaplanMeierFitter
SEED = 20261202
plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.dpi': 120, 'savefig.dpi': 600})
COL = {'agent': '#257de0', 'central': '#f47230', 'cradle': '#00b894', 'rfid': '#f2a600'}
LS = {'agent': '-', 'central': (0, (4, 3)), 'cradle': '-', 'rfid': '-'}
NAME = {'agent': 'Agent-based (proposed)', 'central': 'Central server (same sensors)', 'cradle': 'Cradle-only (SFURA)',
        'rfid': 'Exit-only RFID'}
print('Cell 1 done: libraries loaded')

# %% Cell 2 — Hospital floor and agents
# Rooms and corridors are graph nodes (x, y in metres); edges are walkable links.
NODES = {'Ward': (0, 0), 'C1': (15, 0), 'C2': (30, 0), 'C3': (45, 0), 'NICU': (15, 13),
         'Lab': (30, 13), 'Incubator': (45, 13), 'ExitA': (60, 0), 'ExitB': (30, -14)}
EDGES = [('Ward', 'C1'), ('C1', 'C2'), ('C2', 'C3'), ('C3', 'ExitA'), ('C1', 'NICU'),
         ('C2', 'Lab'), ('C3', 'Incubator'), ('C2', 'ExitB')]
KIND = {'Ward': 'ward', 'NICU': 'clinical', 'Lab': 'clinical', 'Incubator': 'clinical',
        'C1': 'corridor', 'C2': 'corridor', 'C3': 'corridor', 'ExitA': 'exit', 'ExitB': 'exit'}
EXITS = ['ExitA', 'ExitB']
CLINICAL = ['NICU', 'Lab', 'Incubator']
ROOM_AGENTS = ['Ward', 'C1', 'C2', 'C3', 'NICU', 'Lab', 'Incubator']   # one ESP32 per room/corridor
GATE_AGENTS = EXITS                                                  # one ESP32 + siren per exit
ALL_FIXED = ROOM_AGENTS + GATE_AGENTS + ['Camera']                # the cradle camera also listens to the band
ANCHOR = dict(NODES, Camera=(0.0, 1.0))                             # radio position of every listening agent
ADJ = defaultdict(list)
for a, b in EDGES:
    d = float(np.hypot(*np.subtract(NODES[a], NODES[b])))
    ADJ[a].append((b, d)); ADJ[b].append((a, d))

def shortest(src, dst):
    q, seen = [(0.0, src, [src])], set()
    while q:
        d, u, p = heapq.heappop(q)
        if u == dst: return p, d
        if u in seen: continue
        seen.add(u)
        for v, w in ADJ[u]:
            if v not in seen: heapq.heappush(q, (d + w, v, p + [v]))

DIST_EXIT = {n: min(shortest(n, e)[1] for e in EXITS) for n in NODES}
DMAX = max(DIST_EXIT.values())

fig, ax = plt.subplots(figsize=(6.2, 3.4))
for a, b in EDGES:
    ax.plot(*zip(NODES[a], NODES[b]), color='#bbbbbb', lw=6, zorder=1, solid_capstyle='round')
mk = {'ward': ('s', '#257de0'), 'clinical': ('s', '#00b894'), 'corridor': ('o', '#888888'), 'exit': ('D', '#e5484d')}
for n, (x, y) in NODES.items():
    m, c = mk[KIND[n]]
    ax.scatter(x, y, s=170, marker=m, color=c, zorder=3, edgecolor='white', lw=1.5)
    off = (14, -4) if n == 'ExitB' else (0, 13)
    ax.annotate(n, (x, y), xytext=off, textcoords='offset points', ha='left' if n == 'ExitB' else 'center', fontsize=9)
ax.scatter(*ANCHOR['Camera'], s=60, marker='^', color='#f47230', zorder=4, edgecolor='white', lw=1)
ax.annotate('Camera', ANCHOR['Camera'], xytext=(0, -20), textcoords='offset points', ha='center', fontsize=8, color='#f47230')
ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.set_aspect('equal'); ax.set_ylim(-20, 20)
ax.set_title('Simulated floor plan and agent placement', fontsize=10, loc='left')
plt.tight_layout(); plt.savefig('fig_floor.png'); plt.show()
print('Cell 2 done:', len(ROOM_AGENTS), 'room/corridor agents,', len(GATE_AGENTS), 'exit-gate agents, 1 cradle camera agent')

# %% Cell 3 — Radio and localisation model (Wi-Fi/BLE signal strength)
P = dict(P0=-45.0, n_pl=2.7, sigma=5.0, sens=-88.0, loss=0.10,   # path loss model, packet loss
         gate_rssi=-60.0, ema=0.5,                                # exit proximity threshold, smoothing
         w_cam=0.30, w_mot=0.30, w_loc=0.40, k=3, k_exit=2,      # fusion weights and persistence
         dev_s=6, llr=3.0, cut_detect=0.995, t_max=600)

# Candidate positions for localisation: every room plus points every 2.5 m along each walkway,
# each labelled with the room it is closest to along the walkway.
CXY, CANDS = [], []
for n in NODES: CXY.append(NODES[n]); CANDS.append(n)
for a, b in EDGES:
    pa, pb = np.array(NODES[a], float), np.array(NODES[b], float); L = np.linalg.norm(pb - pa)
    for f in np.arange(2.5, L, 2.5) / L:
        CXY.append(tuple(pa + f * (pb - pa))); CANDS.append(a if f < 0.5 else b)
CXY = np.array(CXY)
LOCRISK = np.array([{'ward': 0.05, 'clinical': 0.30, 'exit': 1.0}.get(KIND[c], 0.5 + 0.5 * (1 - DIST_EXIT[c] / DMAX)) for c in CANDS])
MU = np.array([[P['P0'] - 10 * P['n_pl'] * np.log10(max(np.hypot(cx - ANCHOR[a][0], cy - ANCHOR[a][1]), 1.0))
                for a in ALL_FIXED] for cx, cy in CXY])   # expected RSSI of each agent for a band at each candidate

def rssi(pos, agent_xy, rng):
    d = max(np.hypot(pos[0] - agent_xy[0], pos[1] - agent_xy[1]), 1.0)
    return P['P0'] - 10 * P['n_pl'] * np.log10(d) + rng.normal(0, P['sigma'])

def walk(path, speed):
    """Positions every second along a node path at a given walking speed."""
    pts = [np.array(NODES[n], float) for n in path]
    out, rooms = [pts[0]], [path[0]]
    for i in range(len(pts) - 1):
        seg = pts[i + 1] - pts[i]; L = np.linalg.norm(seg); steps = max(int(np.ceil(L / speed)), 1)
        for s in range(1, steps + 1):
            out.append(pts[i] + seg * s / steps)
            rooms.append(path[i] if s < steps / 2 else path[i + 1])
    return out, rooms

rng = np.random.default_rng(SEED)
tst = [rssi(NODES['Ward'], ANCHOR[a], rng) for a in ALL_FIXED]
print('Cell 3 done: example RSSI (dBm) from the Ward cradle ->', dict(zip(ALL_FIXED, np.round(tst, 1))))

# %% Cell 4 — Scenarios: one episode = one event involving one baby
OUTSIDE = {'ExitA': (72, 0), 'ExitB': (30, -26)}   # where an abductor goes after the exit

def beta(a, b, rng): return rng.beta(a, b)

def episode(kind, rng, p_fail=0.0, p_srv=0.0):
    """kind: 'N' routine care, 'T' authorised transfer, 'A1' walk-out, 'A2' band cut, 'A3' route deviation.
    Returns the per-second signals every detector needs, plus ground truth."""
    t0 = int(rng.integers(30, 120))
    pos, room, act, badge = [], [], [], []
    def stay(n, where, a, b_):
        for _ in range(n):
            pos.append(np.array(NODES[where], float) + rng.normal(0, 1.2, 2)); room.append(where); act.append(a); badge.append(b_)
    def go(path, speed, a, b_, extra=None):
        pts, rms = walk(path, speed)
        for p_, r_ in zip(pts[1:], rms[1:]): pos.append(p_); room.append(r_); act.append(a); badge.append(b_)
        if extra:
            q0, q1 = np.array(NODES[path[-1]], float), np.array(extra, float)
            L = np.linalg.norm(q1 - q0); n = int(np.ceil(L / speed))
            for s in range(1, n + 1): pos.append(q0 + (q1 - q0) * s / n); room.append('Out'); act.append(a); badge.append(b_)
    stay(t0, 'Ward', 'cradle', False)
    routes, t_remove, t_escape, cut_t, exit_used = [], None, None, None, None
    if kind == 'N':
        stay(int(rng.integers(60, 400)), 'Ward', 'care', False); stay(60, 'Ward', 'cradle', False)
    elif kind == 'T':
        dest = CLINICAL[rng.integers(3)]; sp = rng.uniform(0.8, 1.3)
        stay(int(rng.integers(5, 20)), 'Ward', 'care', True)
        p1, _ = shortest('Ward', dest); routes.append((len(act), set(p1), dest))
        go(p1, sp, 'carry', True); stay(int(rng.integers(60, 240)), dest, 'held', True)
        p2, _ = shortest(dest, 'Ward'); routes.append((len(act), set(p2), 'Ward'))
        go(p2, sp, 'carry', True); stay(30, 'Ward', 'cradle', False)
    else:
        sp = rng.uniform(1.1, 1.6); t_remove = len(act)
        if kind in ('A1', 'A2'):
            stay(int(rng.integers(5, 20)), 'Ward', 'care', False)
            if kind == 'A2': cut_t = t_remove + int(rng.integers(2, 10))
            ex = EXITS[rng.integers(2)]; path, _ = shortest('Ward', ex)
            go(path, sp, 'carry', False, extra=OUTSIDE[ex]); exit_used = ex
        else:  # A3: starts as an authorised transfer, then leaves the route for an exit
            dest = CLINICAL[rng.integers(3)]; p1, _ = shortest('Ward', dest)
            stay(int(rng.integers(5, 20)), 'Ward', 'care', True); routes.append((len(act), set(p1), dest))
            cors = [n for n in p1 if KIND[n] == 'corridor']; div = cors[rng.integers(len(cors))]
            go(p1[:p1.index(div) + 1], sp, 'carry', True)
            t_remove = len(act)                      # the malicious part starts at the diversion
            ex = EXITS[rng.integers(2)]; path, _ = shortest(div, ex)
            go(path, sp, 'carry', True, extra=OUTSIDE[ex]); exit_used = ex
        # escaped = more than 5 m outside the exit
        ex_xy = np.array(NODES[exit_used]);
        t_escape = next(i for i, p_ in enumerate(pos) if room[i] == 'Out' and np.linalg.norm(p_ - ex_xy) > 5)
        stay(0, 'Ward', 'cradle', False)
    T = len(act)
    # ---- failures (drawn once per episode)
    alive = {a: rng.random() >= p_fail for a in ALL_FIXED}
    server_up = rng.random() >= p_srv
    # ---- band position: a cut band stays in the cradle
    band_xy = [pos[i] if (cut_t is None or i < cut_t) else np.array(NODES['Ward'], float) for i in range(T)]
    band_act = [act[i] if (cut_t is None or i < cut_t) else 'cradle' for i in range(T)]
    # ---- signal strength heard by each live agent; room = best fingerprint match over ALL rooms
    #      (a room whose own agent is dead can still be recognised from its neighbours)
    names = ALL_FIXED; xy = np.array([ANCHOR[a] for a in names], float)
    live = np.array([alive[a] for a in names])
    ema = np.full(len(names), -100.0); last = np.full(len(names), -99); est = []
    gate_hit = np.zeros((T, len(EXITS)), bool); run_gate = np.zeros(len(EXITS), int)
    nn_list = []                                 # strongest live agent each second (used by the RTLS geofence baseline)
    se = P['sigma'] * 0.8
    for i in range(T):
        d = np.maximum(np.hypot(*(band_xy[i] - xy).T), 1.0)
        r = P['P0'] - 10 * P['n_pl'] * np.log10(d) + rng.normal(0, P['sigma'], len(names))
        ok = (r > P['sens']) & (rng.random(len(names)) >= P['loss']) & live
        ema = np.where(ok, np.where(last >= i - 3, P['ema'] * r + (1 - P['ema']) * ema, r), ema)
        last = np.where(ok, i, last)
        heard = live & (last >= i - 3)
        nn_list.append(names[int(np.argmax(np.where(heard, ema, -1e9)))] if heard.any() else None)
        if heard.any():
            sc = -(((ema - MU) ** 2) * heard).sum(1) / (2 * se ** 2)
            miss = live & ~heard
            sc -= ((np.maximum(MU - P['sens'] - 5, 0) ** 2) * miss).sum(1) / (2 * se ** 2)
            est.append(sc)
        else:
            est.append(None)
        for g, ex in enumerate(EXITS):
            j = names.index(ex)
            run_gate[g] = run_gate[g] + 1 if (ok[j] and r[j] >= P['gate_rssi']) else 0
            gate_hit[i, g] = run_gate[g] >= P['k_exit']
    # ---- evidence from each agent (NaN = not available)
    e_cam = np.full(T, np.nan); e_mot = np.zeros(T); e_loc = np.full(T, np.nan)
    for i in range(T):
        if alive['Camera']:
            in_cradle_area = room[i] == 'Ward'
            if act[i] == 'care' and in_cradle_area: e_cam[i] = beta(5, 3, rng)
            elif act[i] == 'cradle' and in_cradle_area: e_cam[i] = beta(1, 8, rng)
            else: e_cam[i] = beta(5, 2, rng)                                   # cradle empty
        e_mot[i] = {'cradle': beta(1, 9, rng), 'care': beta(3, 4, rng), 'held': beta(2, 5, rng),
                    'carry': beta(6, 2, rng)}[band_act[i]]
        if est[i] is not None:                       # expected location risk under the room posterior
            pr = np.exp(est[i] - est[i].max()); pr /= pr.sum()
            e_loc[i] = float(pr @ LOCRISK)
    # ---- transfer token: valid while the band stays on the route (deviation > dev_s s revokes it)
    token = np.zeros(T, bool); tok_dest = [None] * T
    for start, rset, dest in routes:
        off, valid = 0, True
        end = next((s for s, _, _ in routes if s > start), T)
        for i in range(start, end):
            if not badge[i]: break
            if est[i] is not None:                     # off route only if clearly more likely than every on-route room
                on = max(est[i][c] for c, n in enumerate(CANDS) if n in rset)
                off = off + 1 if est[i].max() - on > P['llr'] else 0
            if off > P['dev_s']: valid = False
            if not valid: break
            token[i] = True; tok_dest[i] = dest
    # ---- hard trigger: cut message delivered (retransmitted until acknowledged)
    cut = np.zeros(T, bool)
    if cut_t is not None:
        i = cut_t
        while i < T and rng.random() > P['cut_detect']: i += 1
        cut[i:] = True
    # ---- ground truth for the RFID baseline: tag attached and within 3 m of an exit reader
    rfid = np.array([(cut_t is None or i < cut_t) and any(np.linalg.norm(band_xy[i] - np.array(NODES[e])) < 3 for e in EXITS)
                     for i in range(T)])
    return dict(kind=kind, T=T, e_cam=e_cam, e_mot=e_mot, e_loc=e_loc, gate=gate_hit, token=token,
                cut=cut, rfid=rfid, server_up=server_up, badge=np.array(badge), nn=nn_list, t_remove=t_remove, t_escape=t_escape)

rng = np.random.default_rng(SEED)
for k in ['N', 'T', 'A1', 'A2', 'A3']:
    ep = episode(k, rng)
    print(f'{k}: {ep["T"]} s', '' if ep['t_remove'] is None else f'(removal at {ep["t_remove"]} s, escape at {ep["t_escape"]} s)')
print('Cell 4 done: scenario generator works')

# %% Cell 5 — Detectors: proposed agent-based system and three baselines
def persist(x, k):
    """True where x has been True for the last k seconds."""
    out = np.zeros_like(x); run = 0
    for i, v in enumerate(x):
        run = run + 1 if v else 0; out[i] = run >= k
    return out

def fused(ep, keys, w):
    E = np.vstack([ep[k] for k in keys]); W = np.array(w)[:, None] * ~np.isnan(E)
    return np.nansum(np.nan_to_num(E) * W, 0) / np.maximum(W.sum(0), 1e-9)

def alarms(ep, method, tau):
    if method in ('agent', 'central'):
        R = fused(ep, ['e_cam', 'e_mot', 'e_loc'], [P['w_cam'], P['w_mot'], P['w_loc']])
        soft = persist((R >= tau) & ~ep['token'], P['k'])
        a = soft | ep['gate'].any(1) | ep['cut']
        if method == 'central' and not ep['server_up']: a = np.zeros_like(a)
        return a
    if method == 'cradle':
        R = fused(ep, ['e_cam', 'e_mot'], [P['w_cam'], P['w_mot']])
        return persist(R >= tau, P['k'])
    if method == 'rfid':
        return ep['rfid'].copy()

def n_alarms(a):            # rising edges = separate alarms
    return int(a[0]) + int(((~a[:-1]) & a[1:]).sum())

def outcome(ep, a):
    """Seconds from removal to alarm, and whether the alarm came before the baby left the building."""
    hit = np.flatnonzero(a[ep['t_remove']:])
    if hit.size and ep['t_remove'] + hit[0] <= ep['t_escape']:
        return hit[0], True
    return ep['t_escape'] - ep['t_remove'], False

def make(kinds_n, seed, p_fail=0.0, p_srv=0.0):
    rng = np.random.default_rng(seed)
    return [episode(k, rng, p_fail, p_srv) for k, n in kinds_n.items() for _ in range(n)]
print('Cell 5 done: detectors ready (agent, central, cradle, rfid)')

# %% Cell 6 — Calibrate each threshold to the same false-alarm budget (1 per 8-hour shift)
BUDGET = 1 / 8                               # false alarms per hour of normal activity
t_ = time.time()
CAL = make({'N': 300, 'T': 300}, SEED + 1)
hours = sum(e['T'] for e in CAL) / 3600
GRID = np.round(np.arange(0.30, 0.96, 0.01), 2)
TAU = {}
for m in ['agent', 'central', 'cradle']:
    for tau in GRID:
        fa = sum(n_alarms(alarms(e, m, tau)) for e in CAL) / hours
        if fa <= BUDGET: TAU[m] = float(tau); break
    else: TAU[m] = 1.01                         # cannot meet the budget at any threshold
TAU['rfid'] = None
print(f'Calibration: {len(CAL)} episodes, {hours:.1f} h of normal activity ({time.time()-t_:.0f} s)')
print('Cell 6 done: thresholds at 1 false alarm per shift ->', TAU)

# %% Cell 7 — Experiment 1: main comparison on a fresh test set
t_ = time.time()
TEST = make({'N': 300, 'T': 300, 'A1': 200, 'A2': 200, 'A3': 200}, SEED + 2)
METHODS = ['agent', 'central', 'cradle', 'rfid']
normal = [e for e in TEST if e['t_remove'] is None]; abduct = [e for e in TEST if e['t_remove'] is not None]
h_norm = sum(e['T'] for e in normal) / 3600
res = {}
for m in METHODS:
    fa = sum(n_alarms(alarms(e, m, TAU[m])) for e in normal) / h_norm * 8
    fa_tr = np.mean([n_alarms(alarms(e, m, TAU[m])) > 0 for e in normal if e['kind'] == 'T'])
    r = {'false_alarms_per_shift': fa, 'transfers_with_alarm_%': 100 * fa_tr}
    for k in ['A1', 'A2', 'A3']:
        out = [outcome(e, alarms(e, m, TAU[m])) for e in abduct if e['kind'] == k]
        det = [o[1] for o in out]; tt = [o[0] for o in out if o[1]]
        r[f'{k}_detected_%'] = 100 * np.mean(det)
        r[f'{k}_median_s'] = float(np.median(tt)) if tt else np.nan
    res[m] = r
print(f'Test set: {len(TEST)} episodes ({time.time()-t_:.0f} s)\n')
hdr = f"{'Method':26s}{'FA/shift':>9s}{'Transfer FA%':>13s}" + ''.join(f'{k+" det%":>10s}{k+" med s":>10s}' for k in ['A1', 'A2', 'A3'])
print(hdr); print('-' * len(hdr))
for m in METHODS:
    r = res[m]
    print(f"{NAME[m]:26s}{r['false_alarms_per_shift']:9.2f}{r['transfers_with_alarm_%']:13.1f}" +
          ''.join(f"{r[k+'_detected_%']:10.1f}{r[k+'_median_s']:10.1f}" for k in ['A1', 'A2', 'A3']))
print('\nA1 = walk-out, A2 = band cut, A3 = authorised transfer that leaves its route (timed from the diversion)')
print('Cell 7 done')

# %% Cell 7b — Two patent-based baselines (tag + tamper; RTLS geofence with badge pairing)
# Tag and tamper (Stokes, US 5,512,879): exit reader + strap-cut alarm, on a central server.
# RTLS geofence (Chaco, US 7,012,534): band located at the strongest live agent; alarm when it is outside
# the ward with no staff badge beside it for k s, plus tamper and exit alarms; central server.
# k is calibrated to the same budget of 1 false alarm per 8-h shift. No extra random draws are used,
# so every other result in this notebook is unchanged.
from scipy.stats import chi2
WARDZ = {'Ward', 'Camera'}
def alarms_b(ep, m, k):
    if m == 'tamper':
        a = ep['rfid'] | ep['cut']
    else:
        out = np.array([(z is not None and z not in WARDZ) for z in ep['nn']]) & ~ep['badge']
        a = persist(out, k) | ep['cut'] | ep['rfid']
    if not ep['server_up']: a = np.zeros_like(a)
    return a
KB = {'tamper': None}
KB['geofence'] = next(k for k in range(1, 121) if sum(n_alarms(alarms_b(e, 'geofence', k)) for e in CAL) / hours <= BUDGET)
def pois(n, h): return ((chi2.ppf(.025, 2 * n) / 2 if n else 0) / h * 8, chi2.ppf(.975, 2 * n + 2) / 2 / h * 8)
def wil(x, n, z=1.96):
    p = x / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - w), 100 * (c + w)
brng = np.random.default_rng(1)
def bmed(t): return np.percentile([np.median(brng.choice(t, len(t))) for _ in range(2000)], [2.5, 97.5])
res_b = {}
for m in ['tamper', 'geofence']:
    nfa = sum(n_alarms(alarms_b(e, m, KB[m])) for e in normal)
    tr = [n_alarms(alarms_b(e, m, KB[m])) > 0 for e in normal if e['kind'] == 'T']
    r = {'k': KB[m], 'false_alarms_per_shift': nfa / h_norm * 8, 'FA_CI': pois(nfa, h_norm),
         'transfers_with_alarm_%': 100 * np.mean(tr), 'TR_CI': wil(sum(tr), len(tr))}
    for kk in ['A1', 'A2', 'A3']:
        out = [outcome(e, alarms_b(e, m, KB[m])) for e in abduct if e['kind'] == kk]
        d = sum(o[1] for o in out); tt = [o[0] for o in out if o[1]]
        r[f'{kk}_detected_%'] = 100 * d / len(out); r[f'{kk}_det_CI'] = wil(d, len(out))
        r[f'{kk}_median_s'] = float(np.median(tt)); r[f'{kk}_median_CI'] = bmed(np.array(tt))
    r['A1_warning_before_escape_s'] = float(np.median([e['t_escape'] - e['t_remove'] - outcome(e, alarms_b(e, m, KB[m]))[0]
                                                       for e in abduct if e['kind'] == 'A1']))
    rob_b = []
    for j, pf in enumerate([0.0, 0.1, 0.2, 0.3, 0.4]):     # same episodes as Cell 9
        eps = make({'N': 100, 'T': 100, 'A1': 100, 'A2': 100, 'A3': 100}, SEED + 10 + j, p_fail=pf, p_srv=pf)
        ab = [e for e in eps if e['t_remove'] is not None]; nm = [e for e in eps if e['t_remove'] is None]
        rob_b.append((100 * np.mean([outcome(e, alarms_b(e, m, KB[m]))[1] for e in ab]),
                      sum(n_alarms(alarms_b(e, m, KB[m])) for e in nm) / (sum(e['T'] for e in nm) / 3600) * 8))
    r['robustness_pf_0_to_0.4'] = rob_b
    res_b[m] = r
    print(m, {k: (np.round(v, 2).tolist() if not isinstance(v, (int, type(None))) else v) for k, v in r.items()})
json.dump(res_b, open('paper4_patent_baselines.json', 'w'), indent=1, default=lambda o: np.asarray(o).tolist())
print('Cell 7b done: saved paper4_patent_baselines.json')

# %% Cell 8 — Experiment 2: time to detection (Kaplan-Meier survival curves)
fig, axs = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
TITLE = {'A1': '(a) Walk-out', 'A2': '(b) Band cut', 'A3': '(c) Transfer leaves its route'}
km_summary = {}
for ax, k in zip(axs, ['A1', 'A2', 'A3']):
    eps = [e for e in abduct if e['kind'] == k]
    for m in METHODS:
        out = [outcome(e, alarms(e, m, TAU[m])) for e in eps]
        kmf = KaplanMeierFitter().fit([o[0] for o in out], [o[1] for o in out], label=NAME[m])
        kmf.plot_survival_function(ax=ax, ci_show=True, color=COL[m], lw=1.8, ci_alpha=0.12, ls=LS[m])
        km_summary[f'{k}_{m}'] = float(kmf.median_survival_time_)
    ax.set_title(TITLE[k], loc='left', fontsize=10); ax.set_xlabel('Seconds since removal began')
    ax.set_xlim(0, 90); ax.get_legend().remove()
axs[0].set_ylabel('Probability still undetected')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
plt.tight_layout(rect=(0, 0.08, 1, 1)); plt.savefig('fig_km.png', bbox_inches='tight'); plt.show()
print('Median time to detection (s; inf = most never detected):', {k: round(v, 1) for k, v in km_summary.items()})
print('Cell 8 done')

# %% Cell 9 — Experiment 3: robustness to failed agents and noisier radio
t_ = time.time()
def score(eps, m):
    ab = [e for e in eps if e['t_remove'] is not None]; nm = [e for e in eps if e['t_remove'] is None]
    det = 100 * np.mean([outcome(e, alarms(e, m, TAU[m]))[1] for e in ab])
    fa = sum(n_alarms(alarms(e, m, TAU[m])) for e in nm) / (sum(e['T'] for e in nm) / 3600) * 8
    return det, fa
MIX = {'N': 100, 'T': 100, 'A1': 100, 'A2': 100, 'A3': 100}
FAILS = [0.0, 0.1, 0.2, 0.3, 0.4]
rob = {m: [] for m in METHODS}
for j, pf in enumerate(FAILS):
    eps = make(MIX, SEED + 10 + j, p_fail=pf, p_srv=pf)     # each agent, and the server, fail with probability pf
    for m in METHODS: rob[m].append(score(eps, m))
SIGMAS = [3.0, 5.0, 7.0, 9.0]; noise = {m: [] for m in METHODS}; s0 = P['sigma']
for j, sg in enumerate(SIGMAS):
    P['sigma'] = sg; eps = make(MIX, SEED + 20 + j)
    for m in METHODS: noise[m].append(score(eps, m))
P['sigma'] = s0
fig, axs = plt.subplots(2, 2, figsize=(9, 5.6), sharex='col')
X = {'f': [100 * f for f in FAILS], 'n': SIGMAS}
for m in METHODS:
    kw = dict(color=COL[m], lw=1.8, ms=5, ls=LS[m], marker='o', label=NAME[m])
    axs[0, 0].plot(X['f'], [r[0] for r in rob[m]], **kw); axs[0, 1].plot(X['n'], [r[0] for r in noise[m]], **kw)
    axs[1, 0].plot(X['f'], [max(r[1], 0.05) for r in rob[m]], **kw); axs[1, 1].plot(X['n'], [max(r[1], 0.05) for r in noise[m]], **kw)
axs[0, 0].set_ylabel('Abductions detected\nbefore escape (%)'); axs[1, 0].set_ylabel('False alarms per\n8-hour shift (log)')
axs[0, 0].set_title('(a) Device failures', loc='left', fontsize=10); axs[0, 1].set_title('(b) Radio noise', loc='left', fontsize=10)
axs[1, 0].set_title('(c) Device failures', loc='left', fontsize=10); axs[1, 1].set_title('(d) Radio noise', loc='left', fontsize=10)
for ax in axs[0]: ax.set_ylim(-3, 103)
for ax in axs[1]:
    ax.set_yscale('log'); ax.axhline(1, color='#888888', ls='--', lw=1)
axs[1, 0].set_xlabel('Devices failed (%)'); axs[1, 1].set_xlabel('Signal-strength noise \u03c3 (dB)')
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.savefig('fig_robustness.png', bbox_inches='tight'); plt.show()
print('Device failures (detected %, false alarms per shift):')
for m in METHODS: print(f'  {NAME[m]:26s}', [(round(d, 1), round(f, 2)) for d, f in rob[m]])
print('Radio noise (detected %, false alarms per shift):')
for m in METHODS: print(f'  {NAME[m]:26s}', [(round(d, 1), round(f, 2)) for d, f in noise[m]])
print(f'Cell 9 done ({time.time()-t_:.0f} s)')

# %% Cell 10 — Experiment 4: detection versus false-alarm budget (operating curves)
curve = {m: [] for m in ['agent', 'cradle']}
for m in curve:
    for tau in GRID:
        fa = sum(n_alarms(alarms(e, m, tau)) for e in normal) / h_norm * 8
        det = 100 * np.mean([outcome(e, alarms(e, m, tau))[1] for e in abduct])
        curve[m].append((fa, det))
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for m in curve:
    xs, ys = zip(*curve[m]); ax.plot(np.maximum(xs, 0.01), ys, '-', color=COL[m], lw=1.8, label=NAME[m], drawstyle='steps-post')
det_rfid = 100 * np.mean([outcome(e, alarms(e, 'rfid', None))[1] for e in abduct])
ax.scatter([0.01], [det_rfid], color=COL['rfid'], zorder=3, s=40, label=NAME['rfid'] + ' (0 false alarms)')
ax.axvline(1, color='#888888', ls='--', lw=1); ax.text(1.08, 5, '1 false alarm\nper shift', fontsize=8, color='#555555')
ax.set_xscale('log'); ax.set_xlim(0.008, 200); ax.set_xlabel('False alarms per 8-hour shift (0 plotted at 0.01)'); ax.set_ylabel('Abductions detected before escape (%)')
ax.legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(0.02, 0.9)); ax.set_ylim(-3, 103)
plt.tight_layout(); plt.savefig('fig_operating.png'); plt.show()
print('Cell 10 done')

# %% Cell 11 — Save every number for the paper
out = dict(seed=SEED, params=P, thresholds=TAU, main=res, km_median=km_summary,
           robustness=dict(fail_levels=FAILS, sigma_levels=SIGMAS, failures=rob, noise=noise))
json.dump(out, open('paper4_results.json', 'w'), indent=1, default=float)
print('Cell 11 done: saved paper4_results.json and figures fig_floor/fig_km/fig_robustness/fig_operating.png')


# %% Cell 12 — Weight sensitivity (Table 9) and McNemar test (Section 6.3)
from scipy.stats import binomtest
t_ = time.time()
W0 = (P['w_cam'], P['w_mot'], P['w_loc'])
SETS = [(0.3, 0.3, 0.4), (0.2, 0.2, 0.6), (0.4, 0.4, 0.2), (1/3, 1/3, 1/3), (0.2, 0.4, 0.4), (0.4, 0.2, 0.4)]
print('Table 9 — sensitivity to fusion weights')
sens = []
for w in SETS:
    P['w_cam'], P['w_mot'], P['w_loc'] = w
    tau = next((float(t) for t in GRID if sum(n_alarms(alarms(e, 'agent', t)) for e in CAL) / hours <= BUDGET), None)
    fa = sum(n_alarms(alarms(e, 'agent', tau)) for e in normal) / h_norm * 8
    tr = 100 * np.mean([n_alarms(alarms(e, 'agent', tau)) > 0 for e in normal if e['kind'] == 'T'])
    pd_, mt = [], []
    for k in ['A1', 'A2', 'A3']:
        o = [outcome(e, alarms(e, 'agent', tau)) for e in abduct if e['kind'] == k]
        pd_.append(100 * np.mean([x[1] for x in o])); mt.append(np.median([x[0] for x in o if x[1]]))
    sens.append(dict(w=w, tau=tau, far=fa, transfer_fa=tr, pd=pd_, mttd=mt))
    print(w, tau, round(fa, 2), round(tr, 1), [round(x, 1) for x in pd_], mt)
P['w_cam'], P['w_mot'], P['w_loc'] = W0
eps = make(MIX, SEED + 10 + 4, p_fail=0.4, p_srv=0.4)
ab = [e for e in eps if e['t_remove'] is not None]
a = [outcome(e, alarms(e, 'agent', TAU['agent']))[1] for e in ab]
c = [outcome(e, alarms(e, 'central', TAU['central']))[1] for e in ab]
only_agent = sum(x and not y for x, y in zip(a, c)); only_central = sum(y and not x for x, y in zip(a, c))
p_mc = binomtest(min(only_agent, only_central), only_agent + only_central, 0.5).pvalue
print(f'McNemar at 40% failure: agent {100*np.mean(a):.1f}%, central {100*np.mean(c):.1f}%, only-agent {only_agent}, only-central {only_central}, p = {p_mc:.2e}')
json.dump(dict(sensitivity=sens, mcnemar=dict(only_agent=only_agent, only_central=only_central, p=p_mc)),
          open('paper4_extra_results.json', 'w'), indent=1, default=float)
print(f'Cell 12 done ({time.time()-t_:.0f} s)')


# %% Cell 13 — Design space (3D surface, Fig. 6), bias–coverage trade-off (dual axis, Fig. 7), token sensitivity
from matplotlib import cm, colors
t_ = time.time()
A1 = [e for e in abduct if e['kind'] == 'A1']; k0 = P['k']
# ---- A) tau x k surface: median time to detect a walk-out, coloured by false alarms
TAUS = np.round(np.arange(0.30, 0.81, 0.025), 3); KS = np.arange(1, 9)
FARg = np.zeros((len(KS), len(TAUS))); MT = np.zeros_like(FARg)
for a, k in enumerate(KS):
    P['k'] = int(k)
    for b, t in enumerate(TAUS):
        FARg[a, b] = sum(n_alarms(alarms(e, 'agent', t)) for e in normal) / h_norm * 8
        o = [outcome(e, alarms(e, 'agent', t)) for e in A1]
        MT[a, b] = np.median([x[0] for x in o if x[1]])
P['k'] = k0
X, Y = np.meshgrid(TAUS, KS); lf = np.log10(np.maximum(FARg, 0.05))
norm = colors.Normalize(vmin=np.log10(0.05), vmax=lf.max())
fig = plt.figure(figsize=(6.6, 4.8)); ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(X, Y, MT, facecolors=cm.viridis(norm(lf)), rstride=1, cstride=1, linewidth=0.2, edgecolor='white', shade=False)
i, j = list(KS).index(3), int(np.argmin(abs(TAUS - 0.46))); z0 = MT[i, j]
ax.plot([TAUS[j]] * 2, [3, 3], [z0, z0 + 22], color='#e5484d', lw=1.2); ax.scatter([TAUS[j]], [3], [z0 + 22], color='#e5484d', s=40, depthshade=False)
ax.text(TAUS[j] + 0.01, 3, z0 + 25, 'operating point (τ = 0.46, k = 3)', color='#c0392b', fontsize=8)
ax.set_xlabel('Decision threshold τ', labelpad=6); ax.set_ylabel('Persistence window k (s)', labelpad=6); ax.set_zlabel('Median time to detect\nwalk-out (s)', labelpad=6)
ax.view_init(elev=24, azim=-128)
m = cm.ScalarMappable(cmap='viridis', norm=norm); m.set_array([])
cb = fig.colorbar(m, ax=ax, shrink=0.6, pad=0.1); cb.set_label('False alarms per 8-h shift')
cb.set_ticks([np.log10(0.05), 0, 1, 2, 3]); cb.set_ticklabels(['≤0.05', '1', '10', '100', '1000'])
plt.tight_layout(); plt.savefig('fig_surface3d.png', bbox_inches='tight'); plt.show()
# ---- B) bias–coverage trade-off along tau (k = 3), dual y-axes
TS = np.round(np.arange(0.36, 0.93, 0.02), 2); fa_t, warn_t = [], []
for t in TS:
    fa_t.append(sum(n_alarms(alarms(e, 'agent', t)) for e in normal) / h_norm * 8)
    w = []
    for e in A1:
        tt, ok = outcome(e, alarms(e, 'agent', t))
        if ok: w.append(e['t_escape'] - (e['t_remove'] + tt))
    warn_t.append(np.median(w))
fig, ax1 = plt.subplots(figsize=(6.2, 3.6))
ax1.axvspan(0.48, 0.66, color='#00b894', alpha=0.10, lw=0)
ax1.text(0.57, 0.15, 'zero false alarms,\n≥ 35 s warning', ha='center', fontsize=8, color='#007a5e')
l1, = ax1.plot(TS, np.maximum(fa_t, 0.05), 'o-', color='#257de0', lw=1.8, ms=4, label='False alarms per shift (bias, left)')
ax1.axhline(1, color='#888888', ls='--', lw=1); ax1.text(0.905, 1.25, 'budget', fontsize=8, color='#555555', ha='right')
ax1.set_yscale('log'); ax1.set_ylim(0.03, 2000); ax1.set_xlabel('Decision threshold τ')
ax1.set_ylabel('False alarms per 8-hour shift\n(log; 0 plotted at 0.05)', color='#257de0'); ax1.tick_params(axis='y', colors='#257de0')
ax2 = ax1.twinx(); l2, = ax2.plot(TS, warn_t, 's-', color='#f47230', lw=1.8, ms=4, label='Median warning before escape (coverage, right)')
ax2.set_ylabel('Median warning before escape (s)', color='#f47230'); ax2.tick_params(axis='y', colors='#f47230'); ax2.set_ylim(0, 55)
ax1.axvline(0.46, color='#e5484d', lw=1, ls=':'); ax1.text(0.455, 1500, 'calibrated τ = 0.46', rotation=90, fontsize=8, color='#c0392b', ha='right', va='top')
ax1.spines['top'].set_visible(False); ax2.spines['top'].set_visible(False)
ax1.legend(handles=[l1, l2], loc='upper right', frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig('fig_tradeoff_dual.png', bbox_inches='tight'); plt.show()
for t, f, w in zip(TS, fa_t, warn_t):
    if round(t * 100) % 6 == 0: print(f'tau {t:.2f}: false alarms/shift {f:8.2f}   median warning {w:4.0f} s')
# ---- C) transfer-token revocation time T_dev
d0 = P['dev_s']; print('\nToken revocation time T_dev (s): transfer alarms %, route-deviation detected %, median time (s)')
for dv in [0, 2, 4, 6, 8, 12]:
    P['dev_s'] = dv; eps = make({'T': 300, 'A3': 200}, SEED + 40)
    tr = 100 * np.mean([n_alarms(alarms(e, 'agent', TAU['agent'])) > 0 for e in eps if e['kind'] == 'T'])
    o = [outcome(e, alarms(e, 'agent', TAU['agent'])) for e in eps if e['kind'] == 'A3']
    print(f'  T_dev = {dv:2d}: {tr:4.1f}%   {100*np.mean([x[1] for x in o]):5.1f}%   {np.median([x[0] for x in o if x[1]]):4.0f}')
P['dev_s'] = d0
print(f'\nCell 13 done ({time.time()-t_:.0f} s): saved fig_surface3d.png and fig_tradeoff_dual.png')

# %% Cell 14 — Real camera evidence from ICVD (replaces the simulated camera scores)
# The camera agent reports the score of the last clip it classified. Scores come from the ICVD
# detector tested on cameras it never saw (icvd_scores_unseen_camera.csv). A clip's score is only
# available when the clip ends, so every camera decision has the real clip length as its delay.
import pandas as pd
try:                                    # Colab: scores saved to Drive by icvd/icvd_detector.py (Cell 7)
    from google.colab import drive
    drive.mount('/content/drive'); ICVD_SCORES = '/content/drive/MyDrive/ICVD/icvd_scores_unseen_camera.csv'
except ImportError:                     # local run: put the CSV next to this script
    ICVD_SCORES = 'icvd_scores_unseen_camera.csv'
ICVD = pd.read_csv(ICVD_SCORES)
POOL = {'take': ICVD[ICVD.class_index == 1][['score', 'duration_s']].values,        # crib-take clips
        'put':  ICVD[ICVD.class_index == 8][['score', 'duration_s']].values,        # crib-put clips
        'care': ICVD[~ICVD.class_index.isin([1, 8])][['score', 'duration_s']].values}  # 10 routine-care actions
print({k: len(v) for k, v in POOL.items()}, 'ICVD clips in each pool')

def draw(kind, rng):
    s, d = POOL[kind][rng.integers(len(POOL[kind]))]
    return float(s), max(int(round(d)), 1)

def camera_icvd(room, act, rng):
    """Per-second camera evidence: baby taken out of the cradle -> a crib-take clip; baby put back ->
    a crib-put clip; baby in the cradle -> a stream of routine-care clips. Each score appears when its clip ends."""
    T = len(act)
    inside = np.array([room[i] == 'Ward' and act[i] in ('cradle', 'care') for i in range(T)])
    val, _ = draw('care', rng); pend = None; nxt = 0; e = np.empty(T)
    for i in range(T):
        if i > 0 and inside[i - 1] and not inside[i]:
            s, d = draw('take', rng); pend = (i + d, s)
        elif i > 0 and not inside[i - 1] and inside[i]:
            s, d = draw('put', rng); pend = (i + d, s); nxt = i + d
        elif inside[i] and pend is None and i >= nxt:
            s, d = draw('care', rng); pend = (i + d, s); nxt = i + d
        if pend is not None and i >= pend[0]:
            val = pend[1]; pend = None
        e[i] = val
    return e

def episode(kind, rng, p_fail=0.0, p_srv=0.0):
    """kind: 'N' routine care, 'T' authorised transfer, 'A1' walk-out, 'A2' band cut, 'A3' route deviation.
    Returns the per-second signals every detector needs, plus ground truth."""
    t0 = int(rng.integers(30, 120))
    pos, room, act, badge = [], [], [], []
    def stay(n, where, a, b_):
        for _ in range(n):
            pos.append(np.array(NODES[where], float) + rng.normal(0, 1.2, 2)); room.append(where); act.append(a); badge.append(b_)
    def go(path, speed, a, b_, extra=None):
        pts, rms = walk(path, speed)
        for p_, r_ in zip(pts[1:], rms[1:]): pos.append(p_); room.append(r_); act.append(a); badge.append(b_)
        if extra:
            q0, q1 = np.array(NODES[path[-1]], float), np.array(extra, float)
            L = np.linalg.norm(q1 - q0); n = int(np.ceil(L / speed))
            for s in range(1, n + 1): pos.append(q0 + (q1 - q0) * s / n); room.append('Out'); act.append(a); badge.append(b_)
    stay(t0, 'Ward', 'cradle', False)
    routes, t_remove, t_escape, cut_t, exit_used = [], None, None, None, None
    if kind == 'N':
        stay(int(rng.integers(60, 400)), 'Ward', 'care', False); stay(60, 'Ward', 'cradle', False)
    elif kind == 'T':
        dest = CLINICAL[rng.integers(3)]; sp = rng.uniform(0.8, 1.3)
        stay(int(rng.integers(5, 20)), 'Ward', 'care', True)
        p1, _ = shortest('Ward', dest); routes.append((len(act), set(p1), dest))
        go(p1, sp, 'carry', True); stay(int(rng.integers(60, 240)), dest, 'held', True)
        p2, _ = shortest(dest, 'Ward'); routes.append((len(act), set(p2), 'Ward'))
        go(p2, sp, 'carry', True); stay(30, 'Ward', 'cradle', False)
    else:
        sp = rng.uniform(1.1, 1.6); t_remove = len(act)
        if kind in ('A1', 'A2'):
            stay(int(rng.integers(5, 20)), 'Ward', 'care', False)
            if kind == 'A2': cut_t = t_remove + int(rng.integers(2, 10))
            ex = EXITS[rng.integers(2)]; path, _ = shortest('Ward', ex)
            go(path, sp, 'carry', False, extra=OUTSIDE[ex]); exit_used = ex
        else:  # A3: starts as an authorised transfer, then leaves the route for an exit
            dest = CLINICAL[rng.integers(3)]; p1, _ = shortest('Ward', dest)
            stay(int(rng.integers(5, 20)), 'Ward', 'care', True); routes.append((len(act), set(p1), dest))
            cors = [n for n in p1 if KIND[n] == 'corridor']; div = cors[rng.integers(len(cors))]
            go(p1[:p1.index(div) + 1], sp, 'carry', True)
            t_remove = len(act)                      # the malicious part starts at the diversion
            ex = EXITS[rng.integers(2)]; path, _ = shortest(div, ex)
            go(path, sp, 'carry', True, extra=OUTSIDE[ex]); exit_used = ex
        # escaped = more than 5 m outside the exit
        ex_xy = np.array(NODES[exit_used]);
        t_escape = next(i for i, p_ in enumerate(pos) if room[i] == 'Out' and np.linalg.norm(p_ - ex_xy) > 5)
        stay(0, 'Ward', 'cradle', False)
    T = len(act)
    # ---- failures (drawn once per episode)
    alive = {a: rng.random() >= p_fail for a in ALL_FIXED}
    server_up = rng.random() >= p_srv
    # ---- band position: a cut band stays in the cradle
    band_xy = [pos[i] if (cut_t is None or i < cut_t) else np.array(NODES['Ward'], float) for i in range(T)]
    band_act = [act[i] if (cut_t is None or i < cut_t) else 'cradle' for i in range(T)]
    # ---- signal strength heard by each live agent; room = best fingerprint match over ALL rooms
    #      (a room whose own agent is dead can still be recognised from its neighbours)
    names = ALL_FIXED; xy = np.array([ANCHOR[a] for a in names], float)
    live = np.array([alive[a] for a in names])
    ema = np.full(len(names), -100.0); last = np.full(len(names), -99); est = []
    gate_hit = np.zeros((T, len(EXITS)), bool); run_gate = np.zeros(len(EXITS), int)
    se = P['sigma'] * 0.8
    for i in range(T):
        d = np.maximum(np.hypot(*(band_xy[i] - xy).T), 1.0)
        r = P['P0'] - 10 * P['n_pl'] * np.log10(d) + rng.normal(0, P['sigma'], len(names))
        ok = (r > P['sens']) & (rng.random(len(names)) >= P['loss']) & live
        ema = np.where(ok, np.where(last >= i - 3, P['ema'] * r + (1 - P['ema']) * ema, r), ema)
        last = np.where(ok, i, last)
        heard = live & (last >= i - 3)
        if heard.any():
            sc = -(((ema - MU) ** 2) * heard).sum(1) / (2 * se ** 2)
            miss = live & ~heard
            sc -= ((np.maximum(MU - P['sens'] - 5, 0) ** 2) * miss).sum(1) / (2 * se ** 2)
            est.append(sc)
        else:
            est.append(None)
        for g, ex in enumerate(EXITS):
            j = names.index(ex)
            run_gate[g] = run_gate[g] + 1 if (ok[j] and r[j] >= P['gate_rssi']) else 0
            gate_hit[i, g] = run_gate[g] >= P['k_exit']
    # ---- evidence from each agent (NaN = not available)
    e_cam = np.full(T, np.nan); e_mot = np.zeros(T); e_loc = np.full(T, np.nan)
    cam_rng = np.random.default_rng(int(rng.integers(2**62)))   # camera has its own random stream,
    if alive['Camera']:                                         # so both camera modes see identical episodes
        if CAM_MODE == 'icvd': e_cam[:] = camera_icvd(room, act, cam_rng)
        else:
            for i in range(T):
                in_cradle_area = room[i] == 'Ward'
                if act[i] == 'care' and in_cradle_area: e_cam[i] = beta(5, 3, cam_rng)
                elif act[i] == 'cradle' and in_cradle_area: e_cam[i] = beta(1, 8, cam_rng)
                else: e_cam[i] = beta(5, 2, cam_rng)                       # cradle empty
    for i in range(T):
        e_mot[i] = {'cradle': beta(1, 9, rng), 'care': beta(3, 4, rng), 'held': beta(2, 5, rng),
                    'carry': beta(6, 2, rng)}[band_act[i]]
        if est[i] is not None:                       # expected location risk under the room posterior
            pr = np.exp(est[i] - est[i].max()); pr /= pr.sum()
            e_loc[i] = float(pr @ LOCRISK)
    # ---- transfer token: valid while the band stays on the route (deviation > dev_s s revokes it)
    token = np.zeros(T, bool); tok_dest = [None] * T
    for start, rset, dest in routes:
        off, valid = 0, True
        end = next((s for s, _, _ in routes if s > start), T)
        for i in range(start, end):
            if not badge[i]: break
            if est[i] is not None:                     # off route only if clearly more likely than every on-route room
                on = max(est[i][c] for c, n in enumerate(CANDS) if n in rset)
                off = off + 1 if est[i].max() - on > P['llr'] else 0
            if off > P['dev_s']: valid = False
            if not valid: break
            token[i] = True; tok_dest[i] = dest
    # ---- hard trigger: cut message delivered (retransmitted until acknowledged)
    cut = np.zeros(T, bool)
    if cut_t is not None:
        i = cut_t
        while i < T and rng.random() > P['cut_detect']: i += 1
        cut[i:] = True
    # ---- ground truth for the RFID baseline: tag attached and within 3 m of an exit reader
    rfid = np.array([(cut_t is None or i < cut_t) and any(np.linalg.norm(band_xy[i] - np.array(NODES[e])) < 3 for e in EXITS)
                     for i in range(T)])
    return dict(kind=kind, T=T, e_cam=e_cam, e_mot=e_mot, e_loc=e_loc, gate=gate_hit, token=token,
                cut=cut, rfid=rfid, server_up=server_up, t_remove=t_remove, t_escape=t_escape)

CAM_MODE = 'icvd'
print('Cell 14 done: episode() now uses ICVD camera scores (set CAM_MODE = \'synthetic\' for the old model)')

# %% Cell 15 — Re-run the main experiments with simulated vs real (ICVD) camera evidence
t_ = time.time(); CMP = {}
TAU_SYN = dict(TAU); RES_SYN = res                       # keep the earlier results safe
MIX = {'N': 100, 'T': 100, 'A1': 100, 'A2': 100, 'A3': 100}
for mode in ['synthetic', 'icvd']:
    CAM_MODE = mode
    CAL = make({'N': 300, 'T': 300}, SEED + 1); hours = sum(e['T'] for e in CAL) / 3600
    tau_m = {}
    for m in ['agent', 'central', 'cradle']:
        tau_m[m] = next((float(t) for t in GRID if sum(n_alarms(alarms(e, m, t)) for e in CAL) / hours <= BUDGET), 1.01)
    tau_m['rfid'] = None; TAU = tau_m
    TEST = make({'N': 300, 'T': 300, 'A1': 200, 'A2': 200, 'A3': 200}, SEED + 2)
    normal = [e for e in TEST if e['t_remove'] is None]; abduct = [e for e in TEST if e['t_remove'] is not None]
    h_norm = sum(e['T'] for e in normal) / 3600; r_mode = {}
    for m in METHODS:
        r = {'tau': TAU[m], 'FA_shift': sum(n_alarms(alarms(e, m, TAU[m])) for e in normal) / h_norm * 8,
             'transfer_FA_%': 100 * np.mean([n_alarms(alarms(e, m, TAU[m])) > 0 for e in normal if e['kind'] == 'T'])}
        for k in ['A1', 'A2', 'A3']:
            out = [outcome(e, alarms(e, m, TAU[m])) for e in abduct if e['kind'] == k]
            tt = [o[0] for o in out if o[1]]
            r[f'{k}_det_%'] = 100 * np.mean([o[1] for o in out]); r[f'{k}_med_s'] = float(np.median(tt)) if tt else np.nan
        r['det_fail40_%'], r['FA_fail40'] = score(make(MIX, SEED + 14, p_fail=0.4, p_srv=0.4), m)
        r_mode[m] = r
    CMP[mode] = r_mode
TAU, res = TAU_SYN, RES_SYN; CAM_MODE = 'icvd'
cols = ['tau', 'FA_shift', 'transfer_FA_%', 'A1_det_%', 'A1_med_s', 'A2_det_%', 'A2_med_s', 'A3_det_%', 'A3_med_s', 'det_fail40_%', 'FA_fail40']
print(f"{'Camera':10s}{'Method':28s}" + ''.join(f'{c:>14s}' for c in cols))
for mode in CMP:
    for m in METHODS:
        print(f'{mode:10s}{NAME[m]:28s}' + ''.join(f"{CMP[mode][m][c]:14.2f}" if CMP[mode][m][c] is not None else f"{'-':>14s}" for c in cols))
json.dump(dict(icvd_detector=dict(test_AUC=1.0, unseen_camera_AUC=0.996, duration_matched_AUC=0.998), comparison=CMP),
          open('paper4_results_icvd.json', 'w'), indent=1, default=float)
print(f'Cell 15 done ({time.time()-t_:.0f} s): saved paper4_results_icvd.json')

# %% Cell 16 — Repeat calibration + test with 5 independent seeds (ICVD camera) to report variability
t_ = time.time(); CAM_MODE = 'icvd'; SEEDS = [101, 202, 303, 404, 505]; rows = []
TAU_KEEP = dict(TAU)
for s in SEEDS:
    CAL = make({'N': 300, 'T': 300}, SEED + s); hours = sum(e['T'] for e in CAL) / 3600
    tau = next((float(t) for t in GRID if sum(n_alarms(alarms(e, 'agent', t)) for e in CAL) / hours <= BUDGET), 1.01)
    TAU['agent'] = tau
    TE = make({'N': 300, 'T': 300, 'A1': 100, 'A2': 100, 'A3': 100}, SEED + s + 1000)
    nm = [e for e in TE if e['t_remove'] is None]; ab = [e for e in TE if e['t_remove'] is not None]
    n_fa = sum(n_alarms(alarms(e, 'agent', tau)) for e in nm); h = sum(e['T'] for e in nm) / 3600
    r = dict(seed=s, tau=tau, n_false_alarms=n_fa, hours=h, FA_shift=n_fa / h * 8,
             transfer_FA_pct=100 * np.mean([n_alarms(alarms(e, 'agent', tau)) > 0 for e in nm if e['kind'] == 'T']))
    for k in ['A1', 'A2', 'A3']:
        out = [outcome(e, alarms(e, 'agent', tau)) for e in ab if e['kind'] == k]
        r[f'{k}_det_pct'] = 100 * np.mean([o[1] for o in out])
        r[f'{k}_med_s'] = float(np.median([o[0] for o in out if o[1]]))
    rows.append(r); print(f"seed {s}: tau={tau:.2f}  FA/shift={r['FA_shift']:.2f}  transfer FA={r['transfer_FA_pct']:.1f}%  "
                         f"det A1/A2/A3={r['A1_det_pct']:.0f}/{r['A2_det_pct']:.0f}/{r['A3_det_pct']:.0f}%  "
                         f"median A1/A2/A3={r['A1_med_s']:.0f}/{r['A2_med_s']:.0f}/{r['A3_med_s']:.0f} s")
TAU = TAU_KEEP
D = pd.DataFrame(rows)
from scipy.stats import chi2
N_FA, H = D.n_false_alarms.sum(), D.hours.sum()
lo = chi2.ppf(0.025, 2 * N_FA) / 2 / H * 8 if N_FA else 0.0; hi = chi2.ppf(0.975, 2 * N_FA + 2) / 2 / H * 8
print('\nAcross 5 seeds (mean ± SD, range):')
for c in ['tau', 'FA_shift', 'transfer_FA_pct', 'A1_det_pct', 'A2_det_pct', 'A3_det_pct', 'A1_med_s', 'A2_med_s', 'A3_med_s']:
    print(f'   {c:16s} {D[c].mean():7.2f} ± {D[c].std():5.2f}   [{D[c].min():.2f}, {D[c].max():.2f}]')
print(f'Pooled false alarms: {N_FA} in {H:.0f} h = {N_FA / H * 8:.2f} per shift, 95% CI [{lo:.2f}, {hi:.2f}]')
D.to_csv('paper4_icvd_seeds.csv', index=False)
print(f'Cell 16 done ({time.time()-t_:.0f} s): saved paper4_icvd_seeds.csv')
