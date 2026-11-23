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


def lowrank_module():
    from quic_wc.pilot.recover import LowRankTrainable

    g = torch.Generator().manual_seed(0)
    a = torch.randn(72, 6, generator=g).to(torch.bfloat16).float()
    b = torch.randn(40, 6, generator=g).to(torch.bfloat16).float()
    return LowRankTrainable(a, b, torch.randn(72, generator=g).to(torch.bfloat16).float(), "layer"), a, b


def test_lowrank_trainable_init_export_and_swap(tmp_path):
    from quic_wc.pilot.recover import lowrank_weight

    m, a, b = lowrank_module()
    assert torch.equal(m.weight(), a @ b.T)
    params = m.trainable()
    opt = torch.optim.Adam(params, lr=1e-2)
    x, y = torch.randn(64, 40), torch.randn(64, 72)
    for _ in range(5):
        opt.zero_grad()
        (m(x) - y).square().mean().backward()
        opt.step()
    m.export(tmp_path / "lr", {})  # raises if the reloaded weight differs
    w, bias = lowrank_weight(tmp_path / "lr", "cpu")
    assert torch.equal(w, m.weight().to(torch.bfloat16))
    assert torch.equal(bias, ste(m.bias).to(torch.bfloat16))
    import json
    assert json.loads((tmp_path / "lr" / "lowrank.json").read_text())["tensor_bytes"] == 2 * (6 * (72 + 40) + 72)
    lin = nn.Linear(40, 72).to(torch.bfloat16)
    parent = nn.Module()
    parent.fc = lin
    before = lin.weight.detach().clone()
    rep = {"layer": "fc", "kind": "lowrank", "artifact": str(tmp_path / "lr")}
    with Swap(parent, [rep], {}):
        assert torch.equal(lin.weight, w)
    assert torch.equal(lin.weight, before)


@pytest.mark.parametrize("kind", ["wc", "lowrank"])
def test_frozen_and_layer_checkpoint_do_not_change_results(tmp_path, kind):
    from quic_wc.pilot.recover import frozen

    if kind == "wc":
        path = artifact(tmp_path)
        m = WCTrainable(load_compact(path), True, str(path))
    else:
        m = lowrank_module()[0]
    x = torch.randn(9, 40)
    with torch.no_grad():
        y = m(x)
    with frozen([m]):
        assert torch.equal(m(x), y)
    assert m._frozen is None
    grads = []
    for ckpt in (False, True):
        m.layer_checkpoint = ckpt
        for p in m.trainable():
            p.grad = None
        out = m(x)
        assert torch.equal(out.detach(), y)
        out.square().sum().backward()
        grads.append([p.grad.clone() for p in m.trainable()])
    for g0, g1 in zip(*grads):
        assert torch.allclose(g0, g1, rtol=1e-5, atol=1e-6)


def test_action_positions_with_right_padding():
    from quic_wc.pilot.recover_kl import action_logp, make_batch

    patches, vocab = 5, 64

    class Fake(nn.Module):
        def forward(self, input_ids, attention_mask, pixel_values, use_cache):
            b, t = input_ids.shape
            pos = torch.arange(t + patches)
            logits = torch.nn.functional.one_hot(pos, vocab).float().expand(b, -1, -1) * 10
            return type("Out", (), {"logits": logits})()

    frames = [{"input_ids": torch.arange(3 + k) + 1, "ref_tokens": torch.arange(7) + 40,
               "pixel_values": torch.zeros(1, 6, 2, 2)} for k in (0, 4, 2)]
    ids, mask, _, lengths = make_batch(frames, [0, 1, 2], pad_id=0)
    assert lengths.tolist() == [9, 13, 11] and mask.sum(1).tolist() == [9, 13, 11]
    assert torch.equal(ids[0, :9], torch.cat([frames[0]["input_ids"], frames[0]["ref_tokens"][:-1]]))
    lp = action_logp(Fake(), frames, [0, 1, 2], pad_id=0, device="cpu")
    # the last 7 positions of each unpadded multimodal sequence (patches + text), as m4_lite logits[0, -7:]
    for k, n in enumerate([9, 13, 11]):
        assert lp[k].argmax(-1).tolist() == list(range(n + patches - 7, n + patches))


def test_install_asvd_replacement_as_lowrank_trainable():
    from quic_wc.pilot.recover import LowRankTrainable, install

    m, a, b = lowrank_module()
    block = nn.Module()
    block.mlp = nn.Module()
    block.mlp.fc1 = nn.Linear(40, 72)
    student = nn.Module()
    student.blocks = nn.ModuleList([block, nn.Module(), nn.Module()])
    rep = {"layer": "vision_backbone.featurizer.blocks.0.mlp.fc1", "kind": "asvd", "rank": 6}
    inits = {rep["layer"]: {"a": a, "b": b, "bias": m.bias.detach()}}
    trained = install(student, [rep], "b", 3, inits)
    assert isinstance(student.blocks[0].mlp.fc1, LowRankTrainable)
    assert torch.equal(trained[rep["layer"]].weight(), a @ b.T)
    with pytest.raises(ValueError):
        install(student, [rep], "a", 3, inits)


def test_resumed_training_equals_uninterrupted(tmp_path):
    import argparse

    from quic_wc.pilot.recover import Interrupted, train_one

    path = artifact(tmp_path)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.fc1 = nn.Linear(40, 72)

    class Feat(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([Block(), nn.Identity(), nn.Identity()])

        def get_intermediate_layers(self, x, n):
            return [self.blocks[0].mlp.fc1(x.float())]

    g = torch.Generator().manual_seed(1)
    pix = torch.randn(40, 40, generator=g)
    ref_feats = torch.randn(40, 72, generator=g)
    parts = {"train": list(range(30)), "holdout": list(range(30, 35)), "val": list(range(35, 40))}
    reps = [{"layer": "vision_backbone.featurizer.blocks.0.mlp.fc1", "kind": "quic", "artifact": str(path)}]

    def args(state_dir=None, stop=0):
        return argparse.Namespace(mode="b", checkpoint_segments=0, layer_checkpoint=False, steps=9, batch=4,
                                  eval_every=2, max_grad_norm=1.0, seed=0, state_dir=state_dir, save_every=4,
                                  stop_after_step=stop)

    full = train_one(args(), Feat(), reps, pix, ref_feats, parts, 3, 1e-2)
    state = tmp_path / "state"
    state.mkdir()
    with pytest.raises(Interrupted):
        train_one(args(state, stop=5), Feat(), reps, pix, ref_feats, parts, 3, 1e-2)
    assert (state / "state.pt").exists()
    resumed = train_one(args(state), Feat(), reps, pix, ref_feats, parts, 3, 1e-2)
    assert resumed["log"]["resumed_at"] == [5]
    strip = lambda c: [{k: v for k, v in e.items() if k != "seconds"} for e in c]  # noqa: E731
    assert strip(resumed["log"]["curve"]) == strip(full["log"]["curve"])
    assert resumed["log"]["best_step"] == full["log"]["best_step"]
    for a, b in zip(full["trained"].values(), resumed["trained"].values()):
        for p, q in zip(a.trainable(), b.trainable()):
            assert torch.equal(p, q)
    with pytest.raises(ValueError):  # a state of another run is refused
        torch.save({**torch.load(state / "state.pt"), "identity": {}}, state / "state.pt")
        train_one(args(state), Feat(), reps, pix, ref_feats, parts, 3, 1e-2)
