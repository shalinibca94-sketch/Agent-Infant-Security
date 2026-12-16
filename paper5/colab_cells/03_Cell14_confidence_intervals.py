# Cell 14 — 95% confidence intervals for every Paper 5 number (bootstrap, 1000 resamples)
from google.colab import drive
drive.mount('/content/drive')
import numpy as np, json
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

rng = np.random.default_rng(2026)
NB = 1000
def boot_f1(y, p, take):
    """Macro F1 with a 95% CI; resampling is stratified by surgery (keeps each surgery's size)."""
    groups = [np.where(take == t)[0] for t in np.unique(take)]
    vals = []
    for _ in range(NB):
        ii = np.concatenate([rng.choice(g, len(g)) for g in groups])
        vals.append(f1_score(y[ii], p[ii], average="macro"))
    return f1_score(y, p, average="macro"), *np.percentile(vals, [2.5, 97.5])

def loso(F, y, take):
    p = np.empty_like(y)
    for t in np.unique(take):
        tr, te = take != t, take == t
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced", random_state=0)
        clf.fit(F[tr], y[tr]); p[te] = clf.predict(F[te])
    return p

out = {}
# ---- RQ1 on ALL people (behaviour only needs the 3D pose)
bf = np.load("/content/drive/MyDrive/paper5_behaviour_features.npz")
yb, tb = bf["y"], bf["take"]
for name, F in [("Behaviour, single frame (all people)", bf["single"]), ("Behaviour, 5-s window (all people)", bf["win"])]:
    out[name] = boot_f1(yb, loso(F, yb, tb), tb)

# ---- RQ1 on visible people (cleaner crops, v2)
d = np.load("/content/drive/MyDrive/paper5_attire_fusion_v2.npz")
PA, PAM, PB, y, take = d["PA"], d["PAM"], d["PB"], d["y"], d["take"]
for name, P in [("Attire, full crop", PA), ("Attire, background masked", PAM), ("Behaviour (visible people)", PB),
                ("Attire + behaviour, average", (PA + PB) / 2)]:
    out[name] = boot_f1(y, P.argmax(1), take)

print("RQ1  macro F1 [95% CI]  (leave-one-surgery-out)")
for k, (v, lo, hi) in out.items(): print(f"   {k:40s} {v:.3f} [{lo:.3f}, {hi:.3f}]")

# ---- RQ2: % impostors caught at 5% genuine rejected, with 95% CI (resampling people)
ar = np.arange(len(y)); r2 = np.random.default_rng(0)
G = (PA[ar, y], PB[ar, y]); ST, CO, owner = [], [], []
for i in range(len(y)):
    for c in range(4):
        if c == y[i]: continue
        j = r2.choice(np.where((y == c) & (take == take[i]))[0])
        ST.append((PA[i, c], PB[i, c])); CO.append((PA[j, c], PB[i, c])); owner.append(i)
ST, CO, owner = np.array(ST), np.array(CO), np.array(owner)
by_owner = [np.where(owner == i)[0] for i in range(len(y))]
rules = {"Attire": lambda a, b: a, "Behaviour": lambda a, b: b, "Average": lambda a, b: (a + b) / 2, "Min rule": np.minimum}
print("\nRQ2  % impostors caught at 5% genuine rejected [95% CI]")
rq2 = {}
for nm, f in rules.items():
    g = f(*G); s_st = f(ST[:, 0], ST[:, 1]); s_co = f(CO[:, 0], CO[:, 1])
    def caught(ii):
        thr = np.quantile(g[ii], 0.05); jj = np.concatenate([by_owner[i] for i in ii])
        return 100 * (s_st[jj] < thr).mean(), 100 * (s_co[jj] < thr).mean()
    base = caught(ar); bs = np.array([caught(rng.choice(ar, len(ar))) for _ in range(300)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    rq2[nm] = dict(stolen=(base[0], lo[0], hi[0]), costume=(base[1], lo[1], hi[1]))
    print(f"   {nm:10s} stolen badge {base[0]:5.1f} [{lo[0]:.1f}, {hi[0]:.1f}]    costume {base[1]:5.1f} [{lo[1]:.1f}, {hi[1]:.1f}]")

json.dump({"rq1": out, "rq2": rq2}, open("/content/drive/MyDrive/paper5_confidence_intervals.json", "w"), indent=1, default=float)
print("\nSaved to Drive: paper5_confidence_intervals.json")
