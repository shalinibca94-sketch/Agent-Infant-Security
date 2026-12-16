# Cell M7 — MM-OR behaviour cue: leave-one-surgery-out, and the "same person, different role" test
from google.colab import drive
drive.mount('/content/drive')
import numpy as np
from collections import Counter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

d = np.load("/content/drive/MyDrive/paper5_mmor_roles.npz", allow_pickle=True)
kp, sc, role, person, take, cam = d["kp"], d["score"], d["role"], d["person"], d["take"], d["cam"]
ROLES = ["head_surgeon", "assistant_surgeon", "circulator", "nurse", "anest", "mps"]   # student/unrelated too rare
m = np.isin(role, ROLES) & (person != "?")
kp, sc, role, person, take, cam = kp[m], sc[m], role[m], person[m], take[m], cam[m]
y = np.array([ROLES.index(r) for r in role])
print("People:", len(y), " per role:", dict(Counter(role)))

# features: where the person is in the image (camera fixed), body size, posture shape, joint confidences, camera id
W, H = 2048.0, 1536.0
good = sc > 0.3
cx = np.array([k[g, 0].mean() if g.any() else k[:, 0].mean() for k, g in zip(kp, good)]) / W
cy = np.array([k[g, 1].mean() if g.any() else k[:, 1].mean() for k, g in zip(kp, good)]) / H
h  = (kp[:, :, 1].max(1) - kp[:, :, 1].min(1)) / H
rel = kp - np.stack([cx * W, cy * H], 1)[:, None, :]
posture = (rel / (np.linalg.norm(rel, axis=2).mean(1)[:, None, None] + 1e-6)).reshape(len(kp), -1)
camoh = np.stack([cam == 1, cam == 4], 1).astype(float)
POS = np.c_[cx, cy, h, camoh]
FEATS = {"Position only": POS, "Posture only": np.c_[posture, sc, camoh], "Position + posture": np.c_[POS, posture, sc]}

def fit_pred(F, ytr_idx, yte_idx, labels, seed=0):
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced", random_state=seed)
    clf.fit(F[ytr_idx], labels[ytr_idx]); return clf.predict(F[yte_idx])

# ---- A) leave-one-surgery-out
takes = sorted(set(take))
print(f"\nA) Leave-one-surgery-out ({len(takes)} surgeries)")
print(f"   {'Features':22s} {'Acc':>6s} {'MacroF1':>8s}   per-role F1 ({' '.join(r[:4] for r in ROLES)})")
P = {}
for name, F in FEATS.items():
    p = np.empty_like(y)
    for t in takes:
        tr, te = take != t, take == t; p[te] = fit_pred(F, tr, te, y)
    P[name] = p
    print(f"   {name:22s} {accuracy_score(y, p):6.3f} {f1_score(y, p, average='macro'):8.3f}   "
          + " ".join(f"{v:.2f}" for v in f1_score(y, p, average=None)))
rng = np.random.default_rng(0); ys = y.copy()
for t in takes: ii = np.where(take == t)[0]; ys[ii] = rng.permutation(ys[ii])
ps = np.empty_like(y)
for t in takes: ps[take == t] = fit_pred(FEATS["Position + posture"], take != t, take == t, ys)
print(f"   Shuffled-label control: macro F1 {f1_score(ys, ps, average='macro'):.3f}")

# ---- B) same person, different role: train on surgeries 001-035, test on 036-038
test = np.isin(take, ["036_PKA", "037_TKA", "038_TKA"]); train = ~test
F = FEATS["Position + posture"]; p = fit_pred(F, train, test, y)
seen_pairs = set(zip(person[train], role[train])); seen_people = set(person[train])
yt, rt, pt = y[test], role[test], person[test]
print("\nB) Train on surgeries 001-035, test on 036-038")
print(f"   Overall: accuracy {accuracy_score(yt, p):.3f}, macro F1 {f1_score(yt, p, average='macro'):.3f}")
print(f"   {'person':7s}{'role in test':20s}{'n':>6s}{'accuracy':>10s}   status / what the model predicted most")
for (pp, rr) in sorted(set(zip(pt, rt))):
    ii = (pt == pp) & (rt == rr)
    if pp not in seen_people: status = "NEW PERSON"
    elif (pp, rr) in seen_pairs: status = "seen person, seen role"
    else: status = "SAME PERSON, NEW ROLE (trained as " + "/".join(sorted({r for q, r in seen_pairs if q == pp})) + ")"
    top = Counter(ROLES[k] for k in p[ii]).most_common(1)[0][0]
    print(f"   {pp:7s}{rr:20s}{ii.sum():6d}{(p[ii] == yt[ii]).mean():10.3f}   {status}; most predicted: {top}")
grp = np.array(["seen" if (a, b) in seen_pairs else "new" for a, b in zip(pt, rt)])
for g in ["seen", "new"]:
    ii = grp == g
    if ii.any(): print(f"   {g:4s} person-role pairs: n={ii.sum():5d}, accuracy {(p[ii] == yt[ii]).mean():.3f}")
np.savez_compressed("/content/drive/MyDrive/paper5_mmor_results.npz", y=y, take=take, person=person,
                    loso_pred=P["Position + posture"], test_mask=test, test_pred=p)
print("\nSaved to Drive: paper5_mmor_results.npz")
