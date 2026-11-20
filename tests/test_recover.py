import pytest
import torch
from torch import nn

from quic_wc import QuICWCConfig, QuICWCLinear, SideConfig
from quic_wc.checkpoint import load_compact, save_compact
from quic_wc.pilot import tandem
from quic_wc.pilot.m4_lite import Swap
from quic_wc.pilot.recover import TandemTrainable, WCTrainable, split_frames, ste

peft = pytest.mark.skipif(not (tandem.ROOT / "quic_openvla" / "adapter.py").exists(), reason="quic-petf-mpv missing")


def artifact(tmp_path, name="wc"):
    cfg = QuICWCConfig(in_features=40, out_features=72, rank=12,
                       left=SideConfig(num_stages=2, permutation="stride"),
                       right=SideConfig(base_size=4, num_stages=3, permutation="random", seed=4),
                       sigma_mode="learnable")
    module = QuICWCLinear(cfg, torch.rand(12) + 0.5, torch.randn(72).to(torch.bfloat16), inference_dtype=torch.bfloat16)
    with torch.no_grad():
        module.left.theta.normal_(0, 0.3)
        module.right.theta.normal_(0, 0.3)
    save_compact(module, tmp_path / name, storage_dtype="bfloat16")
    return tmp_path / name


def deployed(path, x):
    q = load_compact(path).eval()
    q.decompress(torch.bfloat16)
    return q(x)


@pytest.mark.parametrize("train_theta", [False, True])
def test_wc_trainable_equals_deployed_layer_at_init(tmp_path, train_theta):
    path = artifact(tmp_path)
    m = WCTrainable(load_compact(path), train_theta, str(path))
    x = torch.randn(5, 40).to(torch.bfloat16)
    assert torch.equal(m(x), deployed(path, x))


def test_mode_a_trains_only_sigma_and_bias(tmp_path):
    path = artifact(tmp_path)
    m = WCTrainable(load_compact(path), False, str(path))
    params = m.trainable()
    assert len(params) == 2
    for p in params:
        p.requires_grad_(True)
    m(torch.randn(5, 40)).square().sum().backward()
    assert all(p.grad is not None for p in params)
    assert all(not p.requires_grad for p in (m.q.left.theta, m.q.right.theta))


def test_mode_b_export_roundtrip_after_training(tmp_path):
    path = artifact(tmp_path)
    m = WCTrainable(load_compact(path), True, str(path))
    params = m.trainable()
    assert len(params) == 4
    opt = torch.optim.Adam(params, lr=1e-2)
    x, y = torch.randn(64, 40), torch.randn(64, 72)
    for _ in range(5):
        opt.zero_grad()
        (m(x) - y).square().mean().backward()
        opt.step()
    m.export(tmp_path / "out", {})  # raises if the reloaded artifact differs from the trained layer
    xb = x[:4].to(torch.bfloat16)
    assert torch.equal(deployed(tmp_path / "out", xb), m(xb))
    assert not torch.equal(deployed(tmp_path / "out", xb), deployed(path, xb))


def test_ste_rounds_forward_and_passes_gradient():
    x = torch.tensor([1.0 + 2 ** -10], requires_grad=True)
    y = ste(x)
    assert float(y) == 1.0
    y.sum().backward()
    assert float(x.grad) == 1.0


@peft
def test_tandem_identity_training_and_m4_merge(tmp_path):
    path = artifact(tmp_path)
    q = load_compact(path)
    m = TandemTrainable(q)
    assert torch.equal(m.weight(), q.reconstruct_weight().float())  # exact identity at init
    x = torch.randn(5, 40).to(torch.bfloat16)
    assert torch.equal(m(x), deployed(path, x))
    (p,) = m.trainable()
    p.requires_grad_(True)
    m(torch.randn(8, 40)).square().sum().backward()
    assert p.grad is not None and p.grad.abs().sum() > 0
    with torch.no_grad():
        p.normal_(0, 0.1)
    m.export(tmp_path / "adapter", {"test": True})
    w, b = tandem.tandem_weight(path, tmp_path / "adapter", "cpu")
    assert torch.equal(w, m.weight().to(torch.bfloat16)) and torch.equal(b, q.bias)
    # the rotation keeps the singular values of the QuIC-WC weight
    assert torch.allclose(torch.linalg.svdvals(m.weight()), torch.linalg.svdvals(m.w0), atol=1e-4)
    host = nn.Sequential(nn.Linear(40, 72)).to(torch.bfloat16)
    original = host[0].weight.detach().clone()
    rep = {"layer": "0", "kind": "tandem", "artifact": str(path), "adapter": str(tmp_path / "adapter")}
    with Swap(host, [rep], {}):
        assert torch.equal(host[0].weight, w) and torch.equal(host[0].bias, b)
    assert torch.equal(host[0].weight, original)


def test_split_holds_out_whole_training_episodes():
    frames = [{"episode": e, "split": "val" if e % 5 == 0 else "train"} for e in range(50) for _ in range(3)]
    parts = split_frames(frames, 10)
    train_eps = sorted({e for e in range(50) if e % 5})
    assert parts["holdout_episodes"] == train_eps[::10]
    held = {frames[i]["episode"] for i in parts["holdout"]}
    assert held == set(parts["holdout_episodes"])
    assert not held & {frames[i]["episode"] for i in parts["train"]}
    assert all(frames[i]["split"] == "val" for i in parts["val"])


@peft
def test_rotate_weight_matches_upstream_adapter_forward():
    a = tandem.make_adapter(72, "cpu")
    with torch.no_grad():
        a.parameter.normal_(0, 0.2)
    w = torch.randn(72, 40, dtype=torch.float32)
    assert torch.allclose(tandem.rotate_weight(a, w), a(w.transpose(0, 1)).transpose(0, 1), atol=1e-5)
