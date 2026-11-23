"""Recovery of compressed DINOv2 layers on the featurizer output (tandem experiment, objective 1).

Plan: ``instructions/tandem-recovery-plan.md``. A group (or a single layer) of QuIC-WC replacements from an M4-lite
plan variant is installed into a copy of the OpenVLA DINOv2 featurizer and trained to reproduce the output patch
tokens of the unchanged featurizer (``get_intermediate_layers(n={len(blocks)-2})``, what OpenVLA consumes).

Modes (trained parameters; everything else frozen):

* ``none``: no training, only the feature metrics of the initialization (variant 0);
* ``a``: sigma and bias of every QuIC-WC layer;
* ``b``: theta (both sides), sigma and bias;
* ``c``: tandem, frozen QuIC-WC + QuIC-PEFT output adapter per layer (``tandem.py``), bias unchanged.

Stored quantities are BF16 (theta, sigma, bias of QuIC-WC). Training uses FP32 master copies with straight-through
BF16 rounding in the forward pass, so the trained model equals the exported artifact. The adapter is stored in
FP32 (QuIC-PEFT construction dtype) and is not rounded.

Data: training frames of the calibration split (``collect_vla`` rule). Whole training episodes (every 10th of the
sorted training episodes) are held out for the learning-rate choice and early stopping. Validation frames are only
reported (and later evaluated by M4-lite), never used for a choice.

Usage::

    python -m quic_wc.pilot.recover train --checkpoint <snapshot> --dataset <prepared> --out <dir>
        --init-plan <m4 plan> --init-variant <name> [--select <layer> ...] --mode none|a|b|c
        [--lrs 3e-4 1e-3 3e-3 --steps 400 --batch 8 --eval-every 50] --pixel-cache <file>
    python -m quic_wc.pilot.recover plan --runs <dir> ... --out <plan.json> [--tf-only]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint

from .collect_vla import short_name

PREFIX = "vision_backbone.featurizer."
STORE = torch.bfloat16
DENSE_BYTES = 2  # BF16 dense reference of byte_ratio


def ste(x: torch.Tensor) -> torch.Tensor:
    """Straight-through BF16 rounding (value of the stored tensor, identity gradient)."""
    return x + (x.to(STORE).to(x.dtype) - x).detach()


class RoundSTE(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ste(x)


# ----------------------------------------------------------------------------------------------------------
# trainable replacements
# ----------------------------------------------------------------------------------------------------------
class Trainable(nn.Module):
    """Common forward of the trainable replacements.

    ``layer_checkpoint``: the weight construction and the matmul run under ``torch.utils.checkpoint``, so only the
    layer input is kept and each layer's construction graph exists only during its own backward (many deep QuIC-WC
    layers in one graph otherwise exceed the GPU next to the 7B LLM). ``frozen`` caches the deployed weight for
    evaluation passes (one construction per evaluation instead of one per batch); results are identical.
    """

    layer_checkpoint = False
    _frozen: tuple[torch.Tensor, torch.Tensor | None] | None = None

    def weight(self) -> torch.Tensor:
        raise NotImplementedError

    def bias_value(self) -> torch.Tensor | None:
        raise NotImplementedError

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = self.bias_value()
        return F.linear(x, self.weight().to(x.dtype), None if bias is None else bias.to(x.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._frozen is not None:
            w, b = self._frozen
            return F.linear(x, w.to(x.dtype), None if b is None else b.to(x.dtype))
        if self.layer_checkpoint and torch.is_grad_enabled():
            return checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)


class frozen:
    """Context manager: evaluate ``modules`` (Trainable) with their weights built once."""

    def __init__(self, modules) -> None:
        self.modules = [m for m in modules if isinstance(m, Trainable)]

    def __enter__(self) -> "frozen":
        with torch.no_grad():
            for m in self.modules:
                b = m.bias_value()
                m._frozen = (m.weight().detach(), None if b is None else b.detach())
        return self

    def __exit__(self, *exc) -> None:
        for m in self.modules:
            m._frozen = None


class WCTrainable(Trainable):
    """QuIC-WC layer with trainable sigma/bias (mode a) or theta/sigma/bias (mode b), BF16 straight-through."""

    def __init__(self, q, train_theta: bool, artifact: str) -> None:
        super().__init__()
        self.q, self.train_theta, self.artifact = q, train_theta, artifact
        self.in_features, self.out_features = q.in_features, q.out_features
        for side in (q.left, q.right):
            side.theta.requires_grad_(train_theta)
            if train_theta:
                parametrize.register_parametrization(side, "theta", RoundSTE())
        if not train_theta:
            with torch.no_grad():
                u, v = q.factors()
            self.register_buffer("u", u)
            self.register_buffer("v", v)
        if q.sigma_gain is not None:  # artifacts fold the gain into sigma; load_compact resets it to 1
            if not torch.equal(q.sigma_gain.detach(), torch.ones_like(q.sigma_gain)):
                raise ValueError("expected a unit sigma gain after load_compact")
            q.sigma_gain.requires_grad_(False)
        self.sigma = nn.Parameter(q.sigma0.detach().float().clone())
        self.bias = None if q.bias is None else nn.Parameter(q.bias.detach().float().clone())

    def weight(self) -> torch.Tensor:
        u, v = self.q.factors() if self.train_theta else (self.u, self.v)
        return (u * ste(self.sigma)) @ v.transpose(0, 1)

    def bias_value(self) -> torch.Tensor | None:
        return None if self.bias is None else ste(self.bias)

    def trainable(self) -> list[nn.Parameter]:
        ps = [self.sigma] + ([self.bias] if self.bias is not None else [])
        if self.train_theta:
            ps += [self.q.left.parametrizations.theta.original, self.q.right.parametrizations.theta.original]
        return ps

    @torch.no_grad()
    def export(self, directory: Path, metadata: dict[str, Any]) -> None:
        from ..checkpoint import load_compact, save_compact

        q = load_compact(self.artifact, device=self.sigma.device)  # fresh copy (parametrized modules do not copy)
        q.left.theta.copy_(self.q.left.theta)  # parametrized value = BF16-rounded master
        q.right.theta.copy_(self.q.right.theta)
        q.sigma0.copy_(ste(self.sigma).to(q.sigma0.dtype))
        if q.bias is not None:
            q.bias.copy_(ste(self.bias).to(q.bias.dtype))
        q.invalidate_cache()
        save_compact(q, directory, metadata, storage_dtype="bfloat16")
        back = load_compact(directory, device=self.sigma.device)
        w = back.decompress(STORE)
        if not torch.equal(w, self.weight().to(STORE)):
            raise RuntimeError(f"exported artifact differs from the trained layer ({directory})")
        if back.decompress_count != 1:
            raise RuntimeError("unexpected decompress count")


class LowRankTrainable(Trainable):
    """Rank-r factors ``W = A B^T`` (ASVD layout of ``run.svd_weight``: ``A = U_r diag(s_r)``, ``B = V_r``) and bias,
    all trainable, BF16 straight-through (stored as BF16, the byte accounting of the ASVD baseline)."""

    def __init__(self, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None, layer: str) -> None:
        super().__init__()
        self.layer = layer
        self.out_features, self.in_features = a.shape[0], b.shape[0]
        self.a = nn.Parameter(a.detach().float().clone())
        self.b = nn.Parameter(b.detach().float().clone())
        self.bias = None if bias is None else nn.Parameter(bias.detach().float().clone())

    def weight(self) -> torch.Tensor:
        return ste(self.a) @ ste(self.b).transpose(0, 1)

    def bias_value(self) -> torch.Tensor | None:
        return None if self.bias is None else ste(self.bias)

    def trainable(self) -> list[nn.Parameter]:
        return [self.a, self.b] + ([self.bias] if self.bias is not None else [])

    @torch.no_grad()
    def export(self, directory: Path, metadata: dict[str, Any]) -> None:
        tensors = {"a": ste(self.a).to(STORE), "b": ste(self.b).to(STORE)}
        if self.bias is not None:
            tensors["bias"] = ste(self.bias).to(STORE)
        save_lowrank(directory, tensors, {"layer": self.layer, **metadata})
        w, _ = lowrank_weight(directory, self.a.device)
        if not torch.equal(w, self.weight().to(STORE)):
            raise RuntimeError(f"exported low-rank artifact differs from the trained layer ({directory})")


def save_lowrank(directory: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, Any]) -> None:
    import hashlib

    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "lowrank.safetensors"
    if path.exists():
        raise FileExistsError(path)
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(path))
    payload = {"format": "quic-wc low-rank v1", "rank": int(tensors["a"].shape[1]),
               "shape": [int(tensors["a"].shape[0]), int(tensors["b"].shape[0])],
               "tensor_bytes": sum(v.numel() * v.element_size() for v in tensors.values()),
               "tensor_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "metadata": metadata}
    (directory / "lowrank.json").write_text(json.dumps(payload, indent=1) + "\n")


@torch.no_grad()
def lowrank_weight(directory: str | Path, device: torch.device | str,
                   dtype: torch.dtype = STORE) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Deployable dense weight ``A B^T`` (FP32 product of the BF16 factors, then ``dtype``) and the bias."""
    import hashlib

    from safetensors.torch import load_file

    directory = Path(directory)
    payload = json.loads((directory / "lowrank.json").read_text())
    path = directory / "lowrank.safetensors"
    if hashlib.sha256(path.read_bytes()).hexdigest() != payload["tensor_sha256"]:
        raise ValueError(f"low-rank tensor SHA256 mismatch in {directory}")
    t = load_file(str(path), device=str(device))
    w = (t["a"].float() @ t["b"].float().transpose(0, 1)).to(dtype).contiguous()
    return w, None if "bias" not in t else t["bias"].to(dtype)


def asvd_factors(r: dict[str, Any], device: str = "cuda") -> dict[str, Any]:
    """BF16 ASVD factors and corrected bias of an M4-lite ``asvd`` replacement, equal to what M4-lite deploys."""
    from .run import Context, bf16, svd_weight

    ctx = Context(Path(r["calibration"]), device)
    if ctx.manifest["layer"]["name"] != r["layer"]:
        raise ValueError(f"{r['calibration']} calibrates {ctx.manifest['layer']['name']}, not {r['layer']}")
    svd, rank = ctx.asvd(ctx.weight, r["policy"]), int(r["rank"])
    a, b = bf16(svd.U[:, :rank] * svd.S[:rank]), bf16(svd.V[:, :rank])
    w = a @ b.T
    if not torch.equal(w, svd_weight(svd, rank)):
        raise RuntimeError("factor product differs from run.svd_weight")
    bias = ctx.bias_hat(bf16(w), ctx.weight, r["policy"])
    out = {"a": a.cpu(), "b": b.cpu(), "bias": None if bias is None else bias.cpu()}
    del ctx
    return out


class TandemTrainable(nn.Module):
    """Frozen QuIC-WC weight (as deployed, FP32 reconstruction) with a QuIC-PEFT output adapter."""

    def __init__(self, q) -> None:
        super().__init__()
        from .tandem import make_adapter

        self.in_features, self.out_features = q.in_features, q.out_features
        with torch.no_grad():
            self.register_buffer("w0", q.reconstruct_weight().float())
        self.register_buffer("b0", None if q.bias is None else q.bias.detach().clone())
        self.adapter = make_adapter(q.out_features, q.sigma0.device)

    def weight(self) -> torch.Tensor:
        from .tandem import rotate_weight

        return rotate_weight(self.adapter, self.w0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight().to(x.dtype), None if self.b0 is None else self.b0.to(x.dtype))

    def trainable(self) -> list[nn.Parameter]:
        return [self.adapter.parameter]

    @torch.no_grad()
    def export(self, directory: Path, metadata: dict[str, Any]) -> None:
        from . import tandem

        tandem.save(self.adapter, directory, metadata)


def trainable_layer(name: str, n_blocks: int) -> bool:
    """Layers whose output reaches the featurizer output (OpenVLA uses block ``n_blocks-2``)."""
    block = int(name[len(PREFIX):].split(".")[1])
    return block <= n_blocks - 2


def install(student: nn.Module, reps: list[dict[str, Any]], mode: str, n_blocks: int,
            inits: dict[str, dict[str, Any]] | None = None) -> dict[str, nn.Module]:
    """Install replacements into ``student`` (a featurizer copy); returns the trainable modules by layer name.
    ASVD replacements (mode ``b`` only, all used layers) start from ``inits`` (``asvd_factors``)."""
    from ..checkpoint import load_compact

    trained = {}
    for r in reps:
        local = r["layer"][len(PREFIX):]
        parent_name, _, child = local.rpartition(".")
        parent = student.get_submodule(parent_name)
        original = getattr(parent, child)
        if r["kind"] == "asvd":
            if mode != "b" or not trainable_layer(r["layer"], n_blocks):
                raise ValueError("ASVD recovery supports mode b on layers reaching the featurizer output")
            f, device = inits[r["layer"]], original.weight.device
            module = LowRankTrainable(f["a"].to(device), f["b"].to(device),
                                      None if f["bias"] is None else f["bias"].to(device), r["layer"])
            setattr(parent, child, module)
            trained[r["layer"]] = module
            continue
        if r["kind"] != "quic":
            raise ValueError(f"recovery starts from QuIC-WC or ASVD replacements, got {r['kind']}")
        q = load_compact(r["artifact"], device=original.weight.device)
        if mode in ("a", "b", "c") and trainable_layer(r["layer"], n_blocks):
            module = WCTrainable(q, mode == "b", r["artifact"]) if mode in ("a", "b") else TandemTrainable(q)
            setattr(parent, child, module)
            trained[r["layer"]] = module
        else:  # frozen, exactly as M4-lite deploys it
            with torch.no_grad():
                original.weight.copy_(q.decompress(original.weight.dtype))
                if q.bias is not None:
                    original.bias.copy_(q.bias.to(original.bias.dtype))
    return trained


# ----------------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------------
def pixels(args: argparse.Namespace, processor, preprocess) -> list[dict[str, Any]]:
    from .sequential import load_pixels

    if args.pixel_cache and args.pixel_cache.exists():
        return torch.load(args.pixel_cache)
    frames = load_pixels(args, processor, preprocess)
    if args.pixel_cache:
        args.pixel_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(frames, args.pixel_cache)
    return frames


def split_frames(frames: list[dict[str, Any]], holdout_every: int) -> dict[str, list[int]]:
    train_eps = sorted({f["episode"] for f in frames if f["split"] == "train"})
    holdout = set(train_eps[::holdout_every])
    parts = {"train": [], "holdout": [], "val": []}
    for i, f in enumerate(frames):
        parts["val" if f["split"] == "val" else "holdout" if f["episode"] in holdout else "train"].append(i)
    parts["holdout_episodes"] = sorted(holdout)
    return parts


def features(featurizer: nn.Module, x: torch.Tensor, n_blocks: int) -> torch.Tensor:
    return featurizer.get_intermediate_layers(x, n={n_blocks - 2})[0]


@torch.no_grad()
def feature_error(student: nn.Module, pix: torch.Tensor, ref: torch.Tensor, idx: list[int], n_blocks: int,
                  batch: int = 16) -> float:
    err = norm = 0.0
    for s in range(0, len(idx), batch):
        i = torch.tensor(idx[s:s + batch])
        y = features(student, pix[i].to(ref.device), n_blocks).float()
        t = ref[i].float()
        err += float(((y - t) ** 2).sum())
        norm += float((t ** 2).sum())
    return math.sqrt(err / norm)


# ----------------------------------------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------------------------------------
RESUME_EXIT = 75  # Leonardo segment convention: state saved, the next segment continues
_STOP = {"flag": False}


class Interrupted(Exception):
    pass


def request_stop(signum, frame) -> None:  # SIGUSR1 from Slurm (--signal=B:USR1@600), forwarded by the batch shell
    _STOP["flag"] = True


def _save_state(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)  # atomic: a kill during the save leaves the previous state intact


def train_one(args, ref_featurizer, reps, pix, ref_feats, parts, n_blocks, lr: float, inits=None) -> dict[str, Any]:
    """One learning rate. With ``args.state_dir`` the run is resumable: the state (parameters, optimizer, scheduler,
    sampler generator, log, best state) is saved every ``args.save_every`` steps and on a stop request (SIGUSR1 or
    ``args.stop_after_step``), after which ``Interrupted`` is raised; a new call continues from the saved step."""
    student = copy.deepcopy(ref_featurizer).eval()
    student.requires_grad_(False)
    trained = install(student, reps, args.mode, n_blocks, inits)
    for m in trained.values():
        if isinstance(m, WCTrainable) and args.checkpoint_segments:
            m.q.set_checkpointing(args.checkpoint_segments)
        if isinstance(m, Trainable):
            m.layer_checkpoint = args.layer_checkpoint
    params = [p for m in trained.values() for p in m.trainable()]
    for p in params:
        p.requires_grad_(True)
    state_path = None if getattr(args, "state_dir", None) is None else Path(args.state_dir) / "state.pt"
    resume = state_path is not None and state_path.exists()
    log: dict[str, Any] = {"lr": lr, "trainable_parameters": sum(p.numel() for p in params), "curve": []}
    t0 = time.perf_counter()
    if not resume:
        with frozen(trained.values()):
            log["init"] = {k: feature_error(student, pix, ref_feats, parts[k], n_blocks) for k in ("holdout", "val")}
            log["init"]["train"] = feature_error(student, pix, ref_feats, parts["train"][::4], n_blocks)
        best = {"step": 0, "holdout": log["init"]["holdout"], "state": [p.detach().clone() for p in params]}
    if args.mode == "none":
        log.update(best_step=0, best_holdout=best["holdout"], seconds=time.perf_counter() - t0)
        return {"log": log, "student": student, "trained": trained}
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.999))
    warm = max(1, int(0.05 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, args.steps - warm))))
    gen = torch.Generator().manual_seed(args.seed)
    train_idx = torch.tensor(parts["train"])
    running, start = 0.0, 1
    identity = {"lr": lr, "steps": args.steps, "batch": args.batch, "seed": args.seed, "mode": args.mode,
                "shapes": [tuple(p.shape) for p in params], "layers": list(trained)}
    if resume:
        st = torch.load(state_path, map_location=params[0].device)
        if st["identity"] != identity:
            raise ValueError(f"saved state {state_path} belongs to another run: {st['identity']} vs {identity}")
        with torch.no_grad():
            for p, v in zip(params, st["params"]):
                p.copy_(v)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        gen.set_state(st["gen"].cpu())  # map_location moved it with the parameters; the sampler generator is CPU
        log, best, running, start = st["log"], st["best"], st["running"], st["step"] + 1
        t0 -= st["seconds"]
        log.setdefault("resumed_at", []).append(st["step"])
        print(f"  lr {lr:g}: resumed after step {st['step']} ({state_path})", flush=True)

    def save(step: int) -> None:
        _save_state(state_path, {"identity": identity, "step": step, "params": [p.detach() for p in params],
                                 "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": gen.get_state(),
                                 "log": log, "best": best, "running": running,
                                 "seconds": time.perf_counter() - t0})

    for step in range(start, args.steps + 1):
        i = train_idx[torch.randint(len(train_idx), (args.batch,), generator=gen)]
        y = features(student, pix[i].to(ref_feats.device), n_blocks).float()
        t = ref_feats[i].float()
        loss = ((y - t) ** 2).sum() / (t ** 2).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        opt.step()
        sched.step()
        running += float(loss)
        if step % args.eval_every == 0 or step == args.steps:
            with frozen(trained.values()):
                h = feature_error(student, pix, ref_feats, parts["holdout"], n_blocks)
            log["curve"].append({"step": step, "train_rel_mse": running / args.eval_every, "holdout_rel_l2": h,
                                 "seconds": time.perf_counter() - t0})
            print(f"  lr {lr:g} step {step}: train relMSE {running / args.eval_every:.5f} holdout relL2 {h:.5f} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
            running = 0.0
            if h < best["holdout"]:
                best = {"step": step, "holdout": h, "state": [p.detach().clone() for p in params]}
        if state_path is not None and step < args.steps:
            stop = _STOP["flag"] or step == getattr(args, "stop_after_step", 0)
            if stop or (args.save_every and step % args.save_every == 0):
                save(step)
            if stop:
                print(f"  lr {lr:g}: state saved after step {step}, stopping", flush=True)
                raise Interrupted(step)
    with torch.no_grad():
        for p, s in zip(params, best["state"]):
            p.copy_(s)
    log.update(best_step=best["step"], best_holdout=best["holdout"], seconds=time.perf_counter() - t0,
               max_memory_gb=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0)
    with frozen(trained.values()):
        log["final"] = {"val": feature_error(student, pix, ref_feats, parts["val"], n_blocks)}
    return {"log": log, "student": student, "trained": trained}


def train(args: argparse.Namespace) -> None:
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    from transformers import AutoTokenizer
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

    from .collect import Preprocessor
    from .m4_lite import METRIC
    from .run import Context

    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "run.json").exists():
        raise FileExistsError(f"{args.out}/run.json exists")
    if args.state_dir is not None:
        if args.mode == "none" or len(args.lrs) != 1:
            raise ValueError("--state-dir (resumable run) needs a training mode and exactly one --lrs value")
        args.state_dir.mkdir(parents=True, exist_ok=True)
        signal.signal(signal.SIGUSR1, request_stop)
    plan = json.loads(args.init_plan.read_text())
    variant = next(v for v in plan["variants"] if v["name"] == args.init_variant)
    reps = [dict(r) for r in variant["replacements"] if not args.select or r["layer"] in args.select]
    if args.select and len(reps) != len(args.select):
        raise ValueError("--select names a layer missing from the init variant")
    inits = {r["layer"]: asvd_factors(r) for r in reps if r["kind"] == "asvd"}  # before the model takes the GPU
    torch.cuda.empty_cache()

    snapshot = args.checkpoint.resolve()
    vla = OpenVLAForActionPrediction.from_pretrained(snapshot, attn_implementation=args.attn_implementation,
                                                     torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    ref = vla.vision_backbone.featurizer.to("cuda").eval()
    ref.requires_grad_(False)
    del vla
    n_blocks = len(ref.blocks)
    processor = PrismaticProcessor(PrismaticImageProcessor.from_pretrained(snapshot), AutoTokenizer.from_pretrained(snapshot))
    frames = pixels(args, processor, Preprocessor(snapshot))
    parts = split_frames(frames, args.holdout_every)
    pix = torch.cat([f["pixels"] for f in frames])
    with torch.inference_mode():
        ref_feats = torch.cat([features(ref, pix[s:s + 16].cuda(), n_blocks) for s in range(0, len(pix), 16)]).clone()
    print(f"{len(frames)} frames (train {len(parts['train'])}, holdout {len(parts['holdout'])}, val {len(parts['val'])}),"
          f" {len(reps)} replacements, mode {args.mode}", flush=True)

    lrs = [0.0] if args.mode == "none" else args.lrs
    runs, best = [], None
    for lr in lrs:
        torch.cuda.reset_peak_memory_stats()
        try:
            res = train_one(args, ref, reps, pix, ref_feats, parts, n_blocks, lr, inits)
        except Interrupted as e:
            print(f"interrupted after step {e.args[0]}; resume with the same command (exit {RESUME_EXIT})", flush=True)
            sys.exit(RESUME_EXIT)
        runs.append(res["log"])
        if best is None or res["log"]["best_holdout"] < best["log"]["best_holdout"]:
            if best is not None:
                del best
            best = res
        else:
            del res
        torch.cuda.empty_cache()
    chosen = best["log"]
    if "final" not in chosen:
        chosen["final"] = {"val": chosen["init"]["val"]}

    # export (best lr, best step) and the M4-lite replacements
    out_reps = []
    for r in reps:
        m = best["trained"].get(r["layer"])
        if m is None:
            out_reps.append(r)
            continue
        target = args.out / "layers" / short_name(r["layer"])
        init_ref = r.get("artifact") or {"asvd": r["calibration"], "rank": r["rank"]}
        meta = {"recovered_from": init_ref, "mode": args.mode, "lr": chosen["lr"], "best_step": chosen["best_step"],
                "init_plan": str(args.init_plan), "init_variant": args.init_variant}
        m.export(target, meta)
        dense = m.out_features * m.in_features * DENSE_BYTES + m.out_features * DENSE_BYTES
        new = {k: v for k, v in r.items() if k not in ("pilot_rel_l2", "sequential", "rank")}
        new["recovery"] = {"mode": args.mode, "objective": "features", "init_kind": r["kind"],
                           "init_artifact": r.get("artifact"), "init_rank": r.get("rank"),
                           "init_pilot_rel_l2": r.get("pilot_rel_l2")}
        if r["kind"] == "asvd":
            tensor_bytes = json.loads((target / "lowrank.json").read_text())["tensor_bytes"]
            if abs(tensor_bytes / dense - r["byte_ratio"]) > 1e-9:
                raise RuntimeError(f"low-rank bytes {tensor_bytes / dense} differ from the plan {r['byte_ratio']}")
            new.update(kind="lowrank", artifact=str(target))
        elif args.mode == "c":
            from .tandem import adapter_bytes

            new.update(kind="tandem", adapter=str(target))
            new["byte_ratio"] = r["byte_ratio"] + adapter_bytes(m.adapter) / dense
            new["recovery"]["adapter_bytes"] = adapter_bytes(m.adapter)
        else:
            new["artifact"] = str(target)
        # local error of the deployed weight on the calibration tokens (same metric as the pilot fits)
        ctx = Context(Path(r["calibration"]), "cuda")
        with torch.no_grad():
            w = m.weight().to(STORE).float()
        new["pilot_rel_l2"] = float(ctx.evaluate(w, ctx.weight, r["policy"])[METRIC])
        del ctx
        out_reps.append(new)
    name = args.name or f"rec:{args.mode}:{args.init_variant}" + (f":{'+'.join(short_name(s) for s in args.select)}" if args.select else "")
    payload = {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "name": name,
               "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
               "frames": {k: len(v) for k, v in parts.items() if k != "holdout_episodes"},
               "holdout_episodes": parts["holdout_episodes"], "runs": runs, "chosen_lr": chosen["lr"],
               "chosen": {k: chosen[k] for k in ("lr", "best_step", "best_holdout", "init", "final")},
               "replacements": out_reps}
    if args.mode == "c":
        from .tandem import peft_commit

        payload["quic_peft"] = peft_commit()
    (args.out / "run.json").write_text(json.dumps(payload, indent=1) + "\n")
    if args.state_dir is not None and (args.state_dir / "state.pt").exists():
        (args.state_dir / "state.pt").unlink()  # finished and exported; the state is no longer needed
    print(f"chosen lr {chosen['lr']:g}, step {chosen['best_step']}: holdout {chosen['init']['holdout']:.5f} -> "
          f"{chosen['best_holdout']:.5f}; val {chosen['init']['val']:.5f} -> {chosen['final']['val']:.5f}", flush=True)


def plan(args: argparse.Namespace) -> None:
    variants = [{"name": "reference", "replacements": []}]
    for d in args.runs:
        run = json.loads((d / "run.json").read_text())
        v = {"name": run["name"], "replacements": run["replacements"]}
        if args.tf_only:
            v["tf_only"] = True
        variants.append(v)
    variants.append({"name": "reference_end", "replacements": []})
    args.out.write_text(json.dumps({"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "variants": variants}, indent=1))
    print(f"{len(variants)} variants -> {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--checkpoint", type=Path, required=True)
    t.add_argument("--dataset", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--init-plan", type=Path, required=True)
    t.add_argument("--init-variant", required=True)
    t.add_argument("--select", nargs="*", default=[])
    t.add_argument("--mode", choices=("none", "a", "b", "c"), required=True)
    t.add_argument("--name")
    t.add_argument("--lrs", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3])
    t.add_argument("--steps", type=int, default=400)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--eval-every", type=int, default=50)
    t.add_argument("--max-grad-norm", type=float, default=1.0)
    t.add_argument("--checkpoint-segments", type=int, default=0)
    t.add_argument("--layer-checkpoint", action="store_true")
    t.add_argument("--state-dir", type=Path, help="resumable run (one LR): saved state, continue with the same command")
    t.add_argument("--save-every", type=int, default=250, help="steps between state saves (with --state-dir)")
    t.add_argument("--stop-after-step", type=int, default=0, help="test: save the state and exit 75 after this step")
    t.add_argument("--attn-implementation", default="flash_attention_2",
                   help="LLM attention when loading OpenVLA (only the DINOv2 featurizer is used here)")
    t.add_argument("--holdout-every", type=int, default=10)
    t.add_argument("--pixel-cache", type=Path)
    t.add_argument("--episodes-per-task", type=int, default=5)
    t.add_argument("--val-per-task", type=int, default=1)
    t.add_argument("--frame-stride", type=int, default=10)
    t.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("plan")
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tf-only", action="store_true")
    args = parser.parse_args()
    train(args) if args.command == "train" else plan(args)


if __name__ == "__main__":
    main()
