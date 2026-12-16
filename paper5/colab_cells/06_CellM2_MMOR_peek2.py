# Cell M2 — Peek at the small MM-OR label files (poses, relation labels, staff names) for surgery 001
!pip -q install remotezip
import os, json, requests, numpy as np
from remotezip import RemoteZip
BASE = "PASTE_YOUR_MM-OR_BASE_URL_HERE  (from the download script you receive after the MM-OR access form)"
OUT = "/content/MMOR_small"; os.makedirs(OUT, exist_ok=True)

def show(obj, depth=0, maxk=8):
    pad = "   " * depth
    if isinstance(obj, dict):
        print(f"{pad}dict with {len(obj)} keys, e.g. {list(obj)[:maxk]}")
        for k in list(obj)[:2]: print(f"{pad} [{k!r}] ->"); show(obj[k], depth + 1)
    elif isinstance(obj, (list, tuple)):
        print(f"{pad}{type(obj).__name__} of {len(obj)}")
        if len(obj): show(obj[0], depth + 1)
    elif isinstance(obj, np.ndarray): print(f"{pad}array {obj.shape} {obj.dtype}")
    else: print(f"{pad}{type(obj).__name__}: {str(obj)[:200]}")

def load(p):
    if p.endswith(".json"): return json.load(open(p))
    if p.endswith(".npz"): d = np.load(p, allow_pickle=True); return {k: d[k] for k in d.files}
    if p.endswith(".npy"): return np.load(p, allow_pickle=True)
    if p.endswith(".pkl") or p.endswith(".pickle"): import pickle; return pickle.load(open(p, "rb"))
    return open(p, "rb").read(300)

# 1) staff names per take (anonymised) from the MM-OR GitHub code
url = "https://raw.githubusercontent.com/egeozsoy/MM-OR/master/scene_graph_generation/data/mmor_human_names_per_take_anonymized.json"
names = requests.get(url, timeout=60).json()
json.dump(names, open(f"{OUT}/human_names_per_take.json", "w"))
print("=== human names per take"); show(names)
print("   take 001:", str(names.get("001_PKA", names.get("001", list(names.values())[0])))[:500])

# 2) the small folders of surgery 001: pose (30 MB), relation_labels (1 MB), timestamps, cameras
with RemoteZip(f"{BASE}/001_PKA.zip") as z:
    want = [i for i in z.infolist() if not i.is_dir() and (
            "/pose/" in i.filename or "/relation_labels/" in i.filename or i.filename.endswith(".json") and i.filename.count("/") == 2)]
    print(f"\nExtracting {len(want)} small files ({sum(i.file_size for i in want)/1e6:.0f} MB) from 001_PKA.zip")
    for i in want: z.extract(i, OUT)
T = f"{OUT}/MM-OR_processed/001_PKA"
for sub in ["pose", "relation_labels"]:
    fs = sorted(os.listdir(f"{T}/{sub}"))
    print(f"\n=== {sub}: {len(fs)} files, e.g. {fs[:4]}")
    show(load(f"{T}/{sub}/{fs[0]}"))
    if sub == "relation_labels": print("   raw:", str(load(f"{T}/{sub}/{fs[len(fs)//2]}"))[:700])
for f in ["timestamps.json", "timestamp_to_pcd_and_frames_list.json"]:
    print(f"\n=== {f}"); show(load(f"{T}/{f}"))

# 3) take_tracks and take_jsons for 001
with RemoteZip(f"{BASE}/take_tracks.zip") as z: z.extractall(OUT)
with RemoteZip(f"{BASE}/take_jsons.zip") as z: z.extractall(OUT)
print("\n=== take_tracks/001_PKA.json"); show(load(f"{OUT}/MM-OR_processed/take_tracks/001_PKA.json"))
print("\n=== take_jsons/001_PKA.json");  show(load(f"{OUT}/MM-OR_processed/take_jsons/001_PKA.json"))
