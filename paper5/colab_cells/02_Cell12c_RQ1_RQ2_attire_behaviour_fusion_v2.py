# Cell 12c — Re-run RQ1 + RQ2 on the improved crops: attire (full vs background-masked), behaviour, fusion
from google.colab import drive
drive.mount('/content/drive')
import os, zipfile, csv, numpy as np, torch, torchvision as tv
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

CR = "/content/crops_v2"
if not os.path.exists(f"{CR}/labels.csv"): zipfile.ZipFile("/content/drive/MyDrive/paper5_crops_v2.zip").extractall(CR)
rows = list(csv.DictReader(open(f"{CR}/labels.csv")))
ROLES = ["head-surgeon", "assistant-surgeon", "circulating-nurse", "anaesthetist"]
y, take = np.array([ROLES.index(r["role"]) for r in rows]), np.array([int(r["take"]) for r in rows])

dev = "cuda" if torch.cuda.is_available() else "cpu"
w = tv.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
net = tv.models.mobilenet_v3_small(weights=w); net.classifier = torch.nn.Identity(); net.eval().to(dev); tf = w.transforms()
def feats(sub):
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            b = torch.stack([tf(Image.open(f"{CR}/{sub}/{r['file']}").convert("RGB")) for r in rows[i:i+64]]).to(dev)
            out.append(net(b).cpu().numpy())
    return np.concatenate(out)
AF, AM = feats("full"), feats("masked"); print("Features:", AF.shape, "device:", dev)

bf = np.load("/content/drive/MyDrive/paper5_behaviour_features.npz")
key = {(int(t), int(f), int(r)): i for i, (t, f, r) in enumerate(zip(bf["take"], bf["frame"], bf["y"]))}
idx = np.array([key.get((int(r["take"]), int(r["frame"]), ROLES.index(r["role"])), -1) for r in rows])
ok = idx >= 0; print("Matched to behaviour features:", ok.sum(), "of", len(rows))
AF, AM, y, take, B = AF[ok], AM[ok], y[ok], take[ok], bf["win"][idx[ok]]

def loso(F, labels, kind):
    P = np.zeros((len(labels), 4))
    for t in np.unique(take):
        tr, te = take != t, take == t
        clf = (make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"))
               if kind == "attire" else
               HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced", random_state=0))
        clf.fit(F[tr], labels[tr]); P[te] = clf.predict_proba(F[te])
    return P
PAF, PAM, PB = loso(AF, y, "attire"), loso(AM, y, "attire"), loso(B, y, "behaviour")

print(f"\nRQ1  {'Cue':32s} {'Acc':>6s} {'MacroF1':>8s}   per-role F1 (HS AS CN AN)")
for name, P in [("Attire, full crop", PAF), ("Attire, background masked", PAM), ("Behaviour", PB),
                ("Attire(full) + behaviour, average", (PAF + PB) / 2), ("Attire(masked) + behaviour, average", (PAM + PB) / 2)]:
    p = P.argmax(1)
    print(f"     {name:32s} {accuracy_score(y, p):6.3f} {f1_score(y, p, average='macro'):8.3f}   "
          + " ".join(f"{v:.2f}" for v in f1_score(y, p, average=None)))

rng = np.random.default_rng(0); sh = []
for k in range(3):
    ys = y.copy()
    for t in np.unique(take): ii = np.where(take == t)[0]; ys[ii] = rng.permutation(ys[ii])
    sh.append(f1_score(ys, loso(AM, ys, "attire").argmax(1), average="macro"))
print(f"     Shuffled-label control (masked attire): {np.mean(sh):.3f} ± {np.std(sh):.3f}")

# RQ2: impersonation (same protocol as Cell 13)
def impostor_test(PA):
    ar = np.arange(len(y)); g_a, g_b = PA[ar, y], PB[ar, y]; st, co = [], []
    r2 = np.random.default_rng(0)
    for i in range(len(y)):
        for c in range(4):
            if c == y[i]: continue
            st.append((PA[i, c], PB[i, c]))
            j = r2.choice(np.where((y == c) & (take == take[i]))[0]); co.append((PA[j, c], PB[i, c]))
    st, co = np.array(st), np.array(co)
    res = {}
    for nm, fg, fi in [("Attire", lambda a, b: a, None), ("Behaviour", lambda a, b: b, None),
                       ("Average", lambda a, b: (a + b) / 2, None), ("Min rule", np.minimum, None)]:
        g = fg(g_a, g_b); thr = np.quantile(g, 0.05)
        for att, I in [("stolen badge", st), ("costume", co)]:
            s = fg(I[:, 0], I[:, 1]); lab = np.r_[np.ones(len(g)), np.zeros(len(s))]
            res[(nm, att)] = (roc_auc_score(lab, np.r_[g, s]), 100 * (s < thr).mean())
    return res
for label, PA in [("full crop", PAF), ("background masked", PAM)]:
    R = impostor_test(PA)
    print(f"\nRQ2 ({label})   AUC / % caught at 5% genuine rejected")
    for nm in ["Attire", "Behaviour", "Average", "Min rule"]:
        print(f"     {nm:10s}  stolen badge {R[(nm,'stolen badge')][0]:.3f} / {R[(nm,'stolen badge')][1]:5.1f}%"
              f"    costume {R[(nm,'costume')][0]:.3f} / {R[(nm,'costume')][1]:5.1f}%")

np.savez_compressed("/content/drive/MyDrive/paper5_attire_fusion_v2.npz",
                    PA=PAF, PAM=PAM, PB=PB, y=y, take=take, AF=AF, AM=AM, B=B)
print("\nSaved to Drive: paper5_attire_fusion_v2.npz")
