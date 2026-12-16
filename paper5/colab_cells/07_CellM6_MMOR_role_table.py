# Cell M6 — Build the MM-OR role table: Sapiens 2D poses labelled with role (from masks) and person (A, B, C ...)
from google.colab import drive
drive.mount('/content/drive')
!pip -q install remotezip
import io, json, time, numpy as np
from collections import Counter, defaultdict
from PIL import Image
from remotezip import RemoteZip
from concurrent.futures import ThreadPoolExecutor
BASE = "PASTE_YOUR_MM-OR_BASE_URL_HERE  (from the download script you receive after the MM-OR access form)"
NAMES = json.load(open("/content/MMOR_small/human_names_per_take.json"))
TAKES = ["001_PKA", "002_PKA", "003_TKA", "004_PKA", "006_PKA", "007_TKA", "008_PKA", "010_PKA", "011_TKA",
         "035_PKA", "036_PKA", "037_TKA", "038_TKA"]
CAMS, STEP = [1, 4], 5                      # cameras with panoptic masks; every 5th annotated frame
# mask value // 10 -> class id (MM-OR or_dataset.py); ids 1-12 are the same in both numbering schemes
ROLE = {5: "patient", 7: "anest", 8: "circulator", 9: "assistant_surgeon", 10: "head_surgeon", 11: "mps", 12: "nurse",
        20: "unrelated_person", 21: "student", 26: "unrelated_person", 27: "student"}

# ---- 1) list the frames that have a mask, per take and camera
jobs, high_vals = [], Counter()
for t in TAKES:
    with RemoteZip(f"{BASE}/{t}.zip") as z:
        names = {i.filename for i in z.infolist()}
    for c in CAMS:
        ms = sorted(n for n in names if f"/panoptic_seg_{c}/" in n and n.endswith("_interpolated.png"))
        for n in ms[::STEP]:
            F = n.split("/")[-1].replace("_interpolated.png", "")
            pj = f"MM-OR_processed/{t}/pose_03b/sapiens_0.3b/{F}.json"
            if pj in names: jobs.append((t, c, F, n, pj))
    print(f"{t}: {sum(j[0] == t for j in jobs)} frames to fetch")
print("Total frames:", len(jobs))

# ---- 2) fetch mask + pose, label each detected person by the mask class under its joints
def work(chunk):
    out, zips = [], {}
    for t, c, F, mpath, ppath in chunk:
        try:
            if t not in zips: zips[t] = RemoteZip(f"{BASE}/{t}.zip")
            z = zips[t]
            m = np.array(Image.open(io.BytesIO(z.read(mpath))))
            m = (m[..., 0] if m.ndim == 3 else m).astype(int) // 10
            P = json.loads(z.read(ppath))["instance_info"]
        except Exception:
            continue
        H, W = m.shape
        for p in P:
            kp = np.array(p["keypoints"], float); sc = np.array(p.get("keypoint_scores", [1] * len(kp)), float)
            good = sc > 0.3
            if good.sum() < 6: continue
            xs = np.clip(kp[good, 0].astype(int), 0, W - 1); ys = np.clip(kp[good, 1].astype(int), 0, H - 1)
            v, n = Counter(m[ys, xs].tolist()).most_common(1)[0]
            out.append((t, c, F, int(v), n / good.sum(), kp, sc))
    for z in zips.values(): z.close()
    return out

t0 = time.time(); rows = []; Wk = 32
by_take = defaultdict(list)
for j in jobs: by_take[j[0]].append(j)
chunks = [jobs[i::Wk] for i in range(Wk)]
with ThreadPoolExecutor(Wk) as ex:
    for r in ex.map(work, chunks): rows += r
print(f"Detected people: {len(rows)} in {time.time()-t0:.0f} s")
print("Mask class ids under people:", Counter(r[3] for r in rows).most_common(25))

# ---- 3) keep people whose joints clearly sit on one staff-role mask, attach the anonymised person letter
keep = [r for r in rows if r[3] in ROLE and ROLE[r[3]] != "patient" and r[4] >= 0.6]
role = np.array([ROLE[r[3]] for r in keep])
person = np.array([NAMES.get(r[0], {}).get(ROLE[r[3]], "?") for r in keep])
print(f"\nStaff people kept: {len(keep)}")
print("Per role:", Counter(role).most_common())
print("Per person letter:", Counter(person).most_common())
tab = Counter((r[0], ROLE[r[3]]) for r in keep)
print("\nPer take x role:")
rl = sorted(set(role))
print(f"{'take':9s}" + "".join(f"{x[:9]:>10s}" for x in rl))
for t in TAKES: print(f"{t:9s}" + "".join(f"{tab.get((t, x), 0):10d}" for x in rl))

np.savez_compressed("/content/drive/MyDrive/paper5_mmor_roles.npz",
    kp=np.stack([r[5] for r in keep]), score=np.stack([r[6] for r in keep]), role=role, person=person,
    take=np.array([r[0] for r in keep]), cam=np.array([r[1] for r in keep]), frame=np.array([r[2] for r in keep]))
print("\nSaved to Drive: paper5_mmor_roles.npz")
