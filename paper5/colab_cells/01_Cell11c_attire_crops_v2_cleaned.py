# Cell 11c — Better crops: blur EVERY head, drop hidden people, and also save a background-masked version
from google.colab import drive
drive.mount('/content/drive')
!pip -q install remotezip
import os, io, json, csv, time, shutil, zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.spatial import ConvexHull
from remotezip import RemoteZip
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import matplotlib.pyplot as plt

URL  = "PASTE_YOUR_4D-OR_DOWNLOAD_LINK_HERE"
ROOT = "/content/4D-OR_small/4D-OR"
if not os.path.exists(ROOT):
    print("Unzipping 4D-OR_small.zip from Drive ..."); zipfile.ZipFile("/content/drive/MyDrive/4D-OR_small.zip").extractall("/content/4D-OR_small")
TAKES, CAMS, STEP, SIZE = [1, 3, 5, 7, 9, 10], [1, 5], 3, 224
OUT = "/content/crops_v2"; shutil.rmtree(OUT, ignore_errors=True)
for v in ("full", "masked"): os.makedirs(f"{OUT}/{v}")
scans = json.load(open(f"{ROOT}/OR_4D_data/relationships_train.json"))["scans"]

def kp2d(e): return [np.array(p["keypoints"], float).reshape(-1, 3)[:, :2] for p in e]
def dlt(P3, P2):
    A = []
    for (X, Y, Z), (u, v) in zip(P3, P2):
        A += [[X, Y, Z, 1, 0, 0, 0, 0, -u*X, -u*Y, -u*Z, -u], [0, 0, 0, 0, X, Y, Z, 1, -v*X, -v*Y, -v*Z, -v]]
    return np.linalg.svd(np.array(A))[2][-1].reshape(3, 4)
def project(P, X3):
    h = np.c_[X3, np.ones(len(X3))] @ P.T
    return h[:, :2] / h[:, 2:3], h[:, 2]                       # 2D points, depth (bigger = farther)

# ---- 1) camera projections (same method as Cell 10), with depth sign fixed
PROJ, GT, KP, LST = {}, {}, {}, {}
for t in TAKES:
    T = f"{ROOT}/export_holistic_take{t}_processed"
    GT[t]  = np.load(f"{ROOT}/human_name_to_3D_joints/{t}_GT_True.npz", allow_pickle=True)["arr_0"].item()
    KP[t]  = json.load(open(f"{T}/2D_keypoint_annotations.json"))
    LST[t] = json.load(open(f"{T}/timestamp_to_pcd_and_frames_list.json"))
    for c in CAMS:
        P3, P2 = [], []
        for fr, people in GT[t].items():
            e = KP[t].get(f"{fr}_{c}", [])
            if len(people) == 1 and len(e) == 1:
                P3.append(np.array(list(people.values())[0], float)); P2.append(kp2d(e)[0])
        P3, P2 = np.concatenate(P3), np.concatenate(P2)
        mu, sd = P3.mean(0), P3.std(); Tn = np.eye(4); Tn[:3, :3] /= sd; Tn[:3, 3] = -mu / sd
        P = dlt((P3 - mu) / sd, P2) @ Tn
        if project(P, P3)[1].mean() < 0: P = -P
        PROJ[(t, c)] = P
print("Projections ready:", len(PROJ))

# ---- 2) jobs: every person in each sampled frame (targets = staff with a role; others used for blur/occlusion)
jobs = []
for t in TAKES:
    for s in sorted((s for s in scans if s["take_idx"] == t), key=lambda s: s["scan"])[::STEP]:
        fr = s["scan"]
        for c in CAMS:
            e = KP[t].get(f"{fr}_{c}", [])
            if not e: continue
            P2 = kp2d(e); people = []
            for h, joints in GT[t][fr].items():
                q, dep = project(PROJ[(t, c)], np.array(joints, float))
                dist = [np.linalg.norm(q - p2, axis=1).mean() for p2 in P2]
                if min(dist) < 5:
                    people.append((h, s["human_idx_to_name"].get(h, "patient" if h == "Patient" else "none"), q, float(dep.mean())))
            if any(r not in ("none", "patient") for _, r, _, _ in people):
                name = f"4D-OR/export_holistic_take{t}_processed/colorimage/camera0{c}_colorimage-{LST[t][int(fr)][1][f'color_{c}']}.jpg"
                jobs.append((t, c, fr, name, people, P2))
print("Images to fetch:", len(jobs))

def blur_heads(img, allq):
    out = img.copy(); blurred = img.filter(ImageFilter.GaussianBlur(18))
    mask = Image.new("L", img.size, 0); d = ImageDraw.Draw(mask)
    for q in allq:
        w, h = np.ptp(q[:, 0]), np.ptp(q[:, 1])
        r = float(max(1.6 * np.hypot(*(q[0] - q[1])), 0.12 * max(w, h), 12))
        d.ellipse([q[0][0] - r, q[0][1] - r, q[0][0] + r, q[0][1] + r], fill=255)
    out.paste(blurred, (0, 0), mask); return out

def fit(cr):
    s = SIZE / max(cr.size); cr = cr.resize((max(1, int(cr.width * s)), max(1, int(cr.height * s))))
    cv = Image.new("RGB", (SIZE, SIZE)); cv.paste(cr, ((SIZE - cr.width) // 2, (SIZE - cr.height) // 2)); return cv

def area(b): return max(0, b[2] - b[0]) * max(0, b[3] - b[1])
def inter(a, b): return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])

DROP = Counter()
def work(chunk):
    out = []
    with RemoteZip(URL) as z:
        for t, c, fr, name, people, P2 in chunk:
            try: img = Image.open(io.BytesIO(z.read(name))).convert("RGB")
            except Exception: DROP["download"] += 1; continue
            W, H = img.size
            safe = blur_heads(img, P2)                               # every person's head blurred
            for h, role, q, dep in people:
                if role in ("none", "patient"): continue
                inside = ((q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)).mean()
                if inside < 0.8: DROP["outside image"] += 1; continue
                box = [q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()]
                hidden = max([inter(box, [o[:, 0].min(), o[:, 1].min(), o[:, 0].max(), o[:, 1].max()]) / max(area(box), 1)
                              for h2, _, o, d2 in people if h2 != h and d2 < 0.97 * dep] + [0])
                if hidden > 0.4: DROP["hidden behind someone"] += 1; continue
                m = 0.15 * max(box[2] - box[0], box[3] - box[1])
                cb = [int(max(box[0] - m, 0)), int(max(box[1] - m, 0)), int(min(box[2] + m, W)), int(min(box[3] + m, H))]
                full = safe.crop(cb)
                # background mask: body hull (joints, enlarged 30% around its centre)
                pts = q - [cb[0], cb[1]]; ctr = pts.mean(0)
                hull = pts[ConvexHull(pts).vertices]; hull = ctr + 1.3 * (hull - ctr)
                mk = Image.new("L", full.size, 0); ImageDraw.Draw(mk).polygon([tuple(p) for p in hull], fill=255)
                mk = mk.filter(ImageFilter.MaxFilter(15))
                masked = Image.new("RGB", full.size); masked.paste(full, (0, 0), mk)
                fn = f"t{t}_c{c}_{fr}_{h}.jpg"
                fit(full).save(f"{OUT}/full/{fn}", quality=90); fit(masked).save(f"{OUT}/masked/{fn}", quality=90)
                out.append((fn, t, c, fr, h, role))
    return out

rows = []; t0 = time.time(); Wk = 32
with ThreadPoolExecutor(Wk) as ex:
    for r in ex.map(work, [jobs[i::Wk] for i in range(Wk)]): rows += r
print(f"Crops kept: {len(rows)} in {time.time()-t0:.0f} s   dropped: {dict(DROP)}")
print("Per role:", Counter(r[5] for r in rows))
with open(f"{OUT}/labels.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["file", "take", "cam", "frame", "human", "role"]); w.writerows(rows)
shutil.make_archive("/content/paper5_crops_v2", "zip", OUT)
shutil.copy("/content/paper5_crops_v2.zip", "/content/drive/MyDrive/paper5_crops_v2.zip")
print("Saved to Drive: paper5_crops_v2.zip  %.0f MB" % (os.path.getsize("/content/paper5_crops_v2.zip") / 1e6))

ROLES = ["head-surgeon", "assistant-surgeon", "circulating-nurse", "anaesthetist"]
rng = np.random.default_rng(1); fig, ax = plt.subplots(4, 6, figsize=(12, 8.5))
for i, r in enumerate(ROLES):
    pick = [x for x in rows if x[5] == r]
    for j, k in enumerate(rng.choice(len(pick), 3, replace=False)):
        ax[i, 2*j].imshow(Image.open(f"{OUT}/full/{pick[k][0]}")); ax[i, 2*j + 1].imshow(Image.open(f"{OUT}/masked/{pick[k][0]}"))
    ax[i, 0].set_title(f"{r}  (full | masked)", fontsize=9, loc="left")
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.show()
