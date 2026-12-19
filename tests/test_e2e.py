"""End-to-end smoke test on tiny synthetic volumes in the real fastMRI HDF5 layout."""
import json, os, subprocess, sys, h5py, torch, pytest
from synth import make_kspace
from mrrecon.data import make_splits, load_volume

ROOT = os.path.join(os.path.dirname(__file__), "..")
PP = os.pathsep.join([ROOT, os.environ.get("PYTHONPATH", "")])

@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    n = 0
    for c in ("AXT2", "AXT1POST", "AXFLAIR"):
        for v in range(2 if c != "AXFLAIR" else 1):
            ks = torch.stack([make_kspace(C=6, H=640, W=320, seed=n * 7 + s)[0] for s in range(6)])
            with h5py.File(d / f"file_brain_{c}_200_60000{n}.h5", "w") as f:
                f["kspace"] = ks.numpy()
            n += 1
    return d

def run(args, cwd=ROOT):
    r = subprocess.run([sys.executable] + args, cwd=cwd, env={**os.environ, "PYTHONPATH": PP}, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r.stdout

def test_pipeline_end_to_end(raw, tmp_path):
    sj = tmp_path / "splits.json"
    s = make_splits(str(raw), str(sj), n_train=1, n_val=1, n_test_id=0)
    sp = json.load(open(sj))
    assert s["test_shift"] == 1 and all("AXFLAIR" not in f for f in sp["train"] + sp["val"])
    # use the AXFLAIR volume (held-out contrast) also as ID test to keep this tiny
    sp["test_id"] = sp["test_shift"]; json.dump(sp, open(sj, "w"))
    common = ["--raw", str(raw), "--splits", str(sj)]
    for mode in ("supervised", "ssdu"):
        run(["train.py", "--mode", mode, "--R", "4", "--out", str(tmp_path / mode), "--epochs", "1",
             "--workers", "0", "--unrolls", "2", "--ch", "8"] + common)
        assert (tmp_path / mode / "best.pt").exists()
    out = tmp_path / "res.csv"
    run(["evaluate.py", "--methods", "zf", "cs", f"ckpt:{tmp_path}/ssdu/best.pt", "zs", "--R", "4", "--split", "test_id",
         "--cs_iters", "10", "--zs_epochs", "2", "--out", str(out)] + common)
    rows = [l.split(",") for l in open(out).read().strip().splitlines()]
    assert len(rows) == 1 + 4                      # header + 4 methods x 1 volume x 1 R
    hdr = rows[0]; idx = hdr.index("ssim")
    assert all(0 <= float(r[idx]) <= 1 for r in rows[1:])
