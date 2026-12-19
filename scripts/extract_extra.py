"""Extract EXTRA train-only volumes (AXT2, AXT1POST) from the local tar.xz into a separate dir.
Skips volumes already in the original raw dir. Never touches splits.json; writes splits_extra.json = {"extra_train": [...]}.
usage: python extract_extra.py ARCHIVE EXTRA_DIR ORIG_RAW_DIR OUT_JSON"""
import sys, os, re, json, tarfile, time
arc, out, orig, spj = sys.argv[1:5]
QUOTA = {"AXT2": 30, "AXT1POST": 30}
os.makedirs(out, exist_ok=True)
have = set(os.listdir(orig)); got = {k: [] for k in QUOTA}; t0 = time.time(); seen = 0
with tarfile.open(arc, "r|xz") as tf:
    for m in tf:
        if not m.isfile(): continue
        seen += 1; name = os.path.basename(m.name)
        c = re.match(r"file_brain_(AX[A-Z0-9]+?)_\d+_", name); c = c.group(1) if c else None
        if c in QUOTA and name not in have and len(got[c]) < QUOTA[c]:
            with open(os.path.join(out, name), "wb") as f: f.write(tf.extractfile(m).read())
            got[c].append(name); print(f"[{time.time()-t0:.0f}s] kept {name} ({c} {len(got[c])}/{QUOTA[c]}) scanned {seen}", flush=True)
        if all(len(got[k]) >= QUOTA[k] for k in QUOTA): break
json.dump({"extra_train": sorted(sum(got.values(), []))}, open(spj, "w"), indent=1)
print("extracted", {k: len(v) for k, v in got.items()}, "scanned", seen)
