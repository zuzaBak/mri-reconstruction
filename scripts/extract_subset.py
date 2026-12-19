"""Extract the ~50-volume subset from the LOCAL tar.xz (quota per contrast, stops early),
then write splits.json. usage: python extract_subset.py ARCHIVE OUT_DIR SPLITS_JSON"""
import sys, os, re, json, tarfile, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
arc, out, spj = sys.argv[1:4]
QUOTA = {"AXT2": 22, "AXT1POST": 22, "AXFLAIR": 6}   # AXFLAIR = held-out contrast (test only)
os.makedirs(out, exist_ok=True)
got = {k: [] for k in QUOTA}; t0 = time.time(); seen = 0
with tarfile.open(arc, "r|xz") as tf:
    for m in tf:
        if not m.isfile(): continue
        seen += 1; name = os.path.basename(m.name)
        c = re.match(r"file_brain_(AX[A-Z0-9]+?)_\d+_", name); c = c.group(1) if c else None
        if c in QUOTA and len(got[c]) < QUOTA[c]:
            with open(os.path.join(out, name), "wb") as f: f.write(tf.extractfile(m).read())
            got[c].append(name); print(f"[{time.time()-t0:.0f}s] kept {name} ({c} {len(got[c])}/{QUOTA[c]}) scanned {seen}", flush=True)
        if all(len(got[k]) >= QUOTA[k] for k in QUOTA): break
print("extracted", {k: len(v) for k, v in got.items()})
from mrrecon.data import make_splits
print("splits", make_splits(out, spj))
