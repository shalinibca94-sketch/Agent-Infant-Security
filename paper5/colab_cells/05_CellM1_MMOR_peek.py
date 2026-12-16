# Cell M1 — Look inside MM-OR without downloading it (sizes + contents of the key zips)
!pip -q install remotezip
import requests
from remotezip import RemoteZip
from collections import defaultdict

BASE = "PASTE_YOUR_MM-OR_BASE_URL_HERE  (from the download script you receive after the MM-OR access form)"
FILES = ["001_PKA.zip", "002_PKA.zip", "003_TKA.zip", "004_PKA.zip", "005_TKA.zip", "006_PKA.zip", "007_TKA.zip",
         "008_PKA.zip", "009_TKA.zip", "010_PKA.zip", "011_TKA.zip", "012_PKA.zip", "013_PKA.zip", "014_PKA.zip",
         "015-018_PKA.zip", "019-022_PKA.zip", "023-032_PKA.zip", "033_PKA.zip", "035_PKA.zip", "036_PKA.zip",
         "037_TKA.zip", "038_TKA.zip", "take_jsons.zip", "take_point_clouds_sparse.zip",
         "take_timestamp_to_next_action.zip", "take_timestamp_to_robot_phase.zip",
         "take_timestamp_to_sterility_breach.zip", "take_tracks.zip", "take_transcripts.zip",
         "screen_summaries.zip", "take_audios.zip", "4D-OR_pcd_sparse.zip"]

# 1) size of every zip (HEAD request only)
total = 0
print(f"{'file':40s} {'GB':>8s}")
for f in FILES:
    r = requests.head(f"{BASE}/{f}", allow_redirects=True, timeout=60)
    gb = int(r.headers.get("Content-Length", 0)) / 1e9; total += gb
    print(f"{f:40s} {gb:8.2f}")
print(f"{'TOTAL':40s} {total:8.1f}")

# 2) what is inside the small annotation zips and one surgery zip
def peek(f, depth=3, top=25):
    with RemoteZip(f"{BASE}/{f}") as z:
        info = [i for i in z.infolist() if not i.is_dir()]
    size, cnt = defaultdict(int), defaultdict(int)
    for i in info:
        k = "/".join(i.filename.split("/")[:depth]); size[k] += i.file_size; cnt[k] += 1
    print(f"\n=== {f}: {len(info)} files, {sum(i.file_size for i in info)/1e9:.2f} GB")
    for k in sorted(size, key=lambda k: -size[k])[:top]:
        print(f"   {k[:70]:70s} {cnt[k]:6d} files {size[k]/1e6:9.1f} MB")
    print("   examples:", [i.filename for i in info[:6]])

for f in ["take_jsons.zip", "take_tracks.zip", "001_PKA.zip"]:
    try: peek(f)
    except Exception as e: print(f, "-> could not read:", e)

# 3) role-mapping files in the MM-OR GitHub code
api = "https://api.github.com/repos/egeozsoy/MM-OR/git/trees/master?recursive=1"
tree = requests.get(api, timeout=60).json().get("tree", [])
hits = [t["path"] for t in tree if any(w in t["path"].lower() for w in ("role", "human_name", "track"))]
print("\nGitHub files about roles / humans / tracks:")
for h in hits[:40]: print("  ", h)
