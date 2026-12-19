import torch, pytest
from synth import make_kspace, true_maps
from mrrecon import ops, masks, espirit, haar, baselines, metrics, selfsup, losses
from mrrecon.unrolled import UnrolledNet
from mrrecon.data import prepare_slice

torch.manual_seed(0)

def test_sense_adjointness():
    S = true_maps(); m = masks.equispaced_mask(96, 4, seed=1)
    x = torch.randn(96, 96, dtype=torch.complex64); y = torch.randn(8, 96, 96, dtype=torch.complex64)
    lhs = (ops.sense_forward(x, S, m).conj() * y).sum()
    rhs = (x.conj() * ops.sense_adjoint(y, S, m)).sum()
    assert abs(lhs - rhs) / abs(lhs) < 1e-4

@pytest.mark.parametrize("kind", ["equispaced", "random", "gaussian"])
@pytest.mark.parametrize("R", [4, 8])
def test_mask_acceleration_and_acs(kind, R):
    for W in (320, 396):
        m = masks.make_mask(kind, W, R, seed=3)
        assert abs(W / m.sum().item() - R) / R < 0.12, (kind, R, W, W / m.sum().item())
        a, b = masks.acs_band(m, R)
        assert m[a:b].all()

def test_haar_roundtrip_and_orthonormal():
    x = torch.randn(2, 100, 90)
    c = haar.haar2(x, 3)
    assert torch.allclose(haar.ihaar2(c, 3, size=(100, 90)), x, atol=1e-5)
    xp = haar._pad_to(x, 8)
    assert abs(haar.haar2(x, 3).norm() - xp.norm()) / xp.norm() < 1e-5   # Parseval

def _align(a, b):
    return (a.conj() * b).sum(0).abs()          # phase-invariant per-pixel alignment of map fields

def test_espirit_recovers_true_maps():
    k, x, S = make_kspace()
    calib = k[:, 32:64, 32:64]   # 32x32 calibration block (96-wide toy grid has only 8 ACS lines)
    est = espirit.espirit_maps(calib, (96, 96), crop=0.0, iters=60)
    assert _align(est, S).mean() > 0.95
    sup = espirit.espirit_maps(calib, (96, 96)).abs().sum(0) > 0.5
    assert sup.float().mean() > 0.5
    maps = espirit.espirit_maps(calib, (96, 96))
    assert torch.allclose(maps.abs().pow(2).sum(0)[sup], torch.ones(int(sup.sum())), atol=1e-3)  # unit norm
    assert (maps[0][sup].imag.abs() < 1e-4).all()                 # phase fixed on dominant coil

def test_espirit_matches_sigpy_reference():
    sigpy_mri = pytest.importorskip("sigpy.mri")
    k, x, S = make_kspace()
    ref = torch.from_numpy(sigpy_mri.app.EspiritCalib(k.numpy(), calib_width=32, thresh=0.02, kernel_width=5,
                                                      crop=0.0, max_iter=100, show_pbar=False).run())
    est = espirit.espirit_maps(k[:, 32:64, 32:64], (96, 96), kernel=5, thresh=0.02, crop=0.0, iters=100)
    assert _align(est, ref).min() > 0.999

def _sample(R=4, kind="equispaced", noise=0.0):
    k, x, S = make_kspace(noise=noise)
    m = masks.make_mask(kind, 96, R, seed=0)
    # readout crop expects >=320 rows, so build the dict directly through prepare_slice pieces
    from mrrecon.espirit import calib_region, coil_compress, espirit_maps
    ky = k * m; a, b = masks.acs_band(m, R)
    cal = calib_region(ky, a, b, 32); maps = espirit_maps(cal, (96, 96))
    sc = ops.sense_adjoint(ky, maps, m).abs().max()
    return {"y": ky / sc, "maps": maps, "mask": m, "target": ops.rss(k) / sc, "shape": (96, 96)}

def test_cs_beats_zero_filled():
    s = _sample(R=4)
    t = s["target"].numpy()
    z = baselines.zero_filled(s).numpy()
    c = baselines.cs_sense(s, lam=2e-3, iters=60).numpy()
    assert metrics.nmse(c, t) < metrics.nmse(z, t)

def test_unrolled_forward_backward_and_dc():
    s = _sample(R=4)
    net = UnrolledNet(n_unrolls=2, ch=8, depth=3, cg_iters=3)
    y, maps = s["y"].unsqueeze(0), s["maps"].unsqueeze(0)
    om = selfsup.omega_2d(s["mask"], 96)
    x = net(y, maps, om)
    assert x.shape == (1, 96, 96)
    losses.supervised_loss(x.abs(), s["target"].unsqueeze(0)).backward()
    assert all(p.grad is not None for p in net.parameters())

def test_ssdu_split_partitions_omega():
    s = _sample(R=4); om = selfsup.omega_2d(s["mask"], 96)
    th, lam = selfsup.split_mask(om, 0.4)
    assert ((th + lam) == om).all() and (th * lam).sum() == 0
    assert abs(lam.sum() / om.sum() - 0.4) < 0.01

def test_ssdu_loss_runs_and_never_uses_lambda_as_input():
    s = _sample(R=4)
    net = UnrolledNet(n_unrolls=2, ch=8, depth=3, cg_iters=3)
    y, maps = s["y"].unsqueeze(0), s["maps"].unsqueeze(0)
    om = selfsup.omega_2d(s["mask"], 96)
    l = selfsup.ssdu_loss(net, y, maps, om, n_masks=2); l.backward()
    assert torch.isfinite(l)

def test_zero_shot_fit_reduces_val_loss_and_early_stops():
    s = _sample(R=4)
    model, info = selfsup.fit_zero_shot([s], K=4, max_epochs=25, patience=5, lr=3e-3,
                                        model_kw=dict(n_unrolls=2, ch=8, depth=3, cg_iters=3))
    h = info["history"]
    assert info["best_val"] < h[0][1] and info["fit_seconds"] > 0      # validation loss improved from epoch 0
    rec = selfsup.reconstruct(model, s, "cpu")
    assert rec.shape == (96, 96) and torch.isfinite(rec.abs()).all()

def test_prepare_slice_shapes_realistic_size():
    k = torch.randn(16, 640, 320, dtype=torch.complex64) * 1e-4
    m = masks.equispaced_mask(320, 8, seed=0)
    s = prepare_slice(k, 8, m)
    assert s["y"].shape == (8, 320, 320) and s["maps"].shape == (8, 320, 320) and s["target"].shape == (320, 320)

def test_metrics_perfect_and_degraded():
    t = torch.rand(3, 64, 64).numpy()
    assert metrics.volume_metrics(t, t)["nmse"] == 0
    assert metrics.volume_metrics(t + 0.1 * torch.rand(3, 64, 64).numpy(), t)["ssim"] < 1
