"""Recovery of compressed DINOv2 layers on the action-token KL of the full OpenVLA (objective 2 of the recovery plan).

Plan: ``audit/2026-11-20-kl-recovery.md``. The replacements of an M4-lite plan variant (QuIC-WC or ASVD) are
installed into the DINOv2 featurizer of the full OpenVLA as trainable modules; everything else (SigLIP, projector,
Llama 2) is frozen. The loss is the teacher-forced KL of M4-lite: ``KL(p_ref || p_student)`` over the full vocabulary
at the 7 action positions, with the prompt followed by the reference action tokens (greedy tokens of the unchanged
model from the calibration run), averaged over positions and frames.

* QuIC-WC (mode ``b``): theta (both sides), sigma, bias (``recover.WCTrainable``).
* ASVD (fairness baseline): both BF16 factors and bias (``recover.LowRankTrainable``), initialised from the
  deployed ASVD of M4-lite.

Training frames, holdout episodes (LR choice and early stopping) and validation frames follow ``recover.py``.
Reference log-probabilities are computed once with the unchanged model (cached, FP16).

Memory: the 7B LLM runs with gradient checkpointing (train mode only for the checkpointing; Llama has no dropout),
every trainable layer with ``layer_checkpoint`` (its weight construction is recomputed in its own backward).

Usage::

    python -m quic_wc.pilot.recover_kl train --checkpoint <snapshot> --dataset <prepared> --out <dir>
        --init-plan <m4 plan> --init-variant <name> --frame-cache <file> --ref-cache <file>
        [--lrs ... --steps 500 --batch 8 --eval-every 50 --checkpoint-segments 8]
    python -m quic_wc.pilot.recover plan --runs <dir> ... --out <plan.json>
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .collect_vla import PROMPT, short_name
from .recover import (DENSE_BYTES, PREFIX, STORE, LowRankTrainable, Trainable, WCTrainable, asvd_factors, frozen,
                      split_frames, trainable_layer)

ACTION_DIM = 7
EMPTY_TOKEN = 29871  # as m4_lite: appended when the prompt does not end with it


# ----------------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------------
def load_vla_frames(args: argparse.Namespace, processor, preprocess) -> list[dict[str, Any]]:
    """Frames of ``collect_vla`` (same split, order, stride) with full OpenVLA inputs (CPU; pixels BF16)."""
    import tensorflow_datasets as tfds

    from .collect import list_episodes, select_split

    (builder, _), episodes = list_episodes(args.dataset)
    split = select_split(episodes, args.episodes_per_task, args.val_per_task, args.seed)
    decoders = {"steps": {"observation": {"image": tfds.decode.SkipDecoding(),
                                          "wrist_image": tfds.decode.SkipDecoding()}}}
    ds = builder.as_dataset(split="train", shuffle_files=False, decoders=decoders)
    frames = []
    for index, episode in enumerate(ds):
        if index not in split:
            continue
        steps = next(iter(episode["steps"].batch(100_000)))
        images = steps["observation"]["image"].numpy().tolist()
        task = steps["language_instruction"].numpy()[0].decode()
        prompt = PROMPT.format(task=task.lower())
        for frame in range(0, len(images), args.frame_stride):
            inputs = processor(prompt, preprocess.pil_image(images[frame]))
            ids = inputs["input_ids"][0]
            if ids[-1] != EMPTY_TOKEN:
                ids = torch.cat([ids, torch.tensor([EMPTY_TOKEN])])
            frames.append({"episode": index, "frame": frame, "split": split[index], "input_ids": ids,
                           "pixel_values": inputs["pixel_values"].to(torch.bfloat16).contiguous()})
    return frames


def vla_frames(args: argparse.Namespace, processor, preprocess) -> list[dict[str, Any]]:
    from safetensors.torch import load_file

    if args.frame_cache and args.frame_cache.exists():
        frames = torch.load(args.frame_cache)
    else:
        frames = load_vla_frames(args, processor, preprocess)
        if args.frame_cache:
            args.frame_cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(frames, args.frame_cache)
    teacher = load_file(str(Path(args.teacher)))
    efv = teacher["episode_frame_isval"]
    got = torch.tensor([[f["episode"], f["frame"], int(f["split"] == "val")] for f in frames])
    if not torch.equal(got, efv):
        raise RuntimeError("frames differ from the calibration run (teacher_actions)")
    for f, tok in zip(frames, teacher["generated_action_tokens"]):
        f["ref_tokens"] = tok
    return frames


def make_batch(frames: list[dict[str, Any]], idx: list[int], pad_id: int):
    """Right-padded prompt + reference action tokens (without the last); causal attention makes padding exact."""
    seqs = [torch.cat([frames[i]["input_ids"], frames[i]["ref_tokens"][:-1]]) for i in idx]
    lengths = torch.tensor([len(s) for s in seqs])
    ids = torch.full((len(seqs), int(lengths.max())), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for k, s in enumerate(seqs):
        ids[k, :len(s)] = s
        mask[k, :len(s)] = 1
    pix = torch.cat([frames[i]["pixel_values"] for i in idx])
    return ids, mask, pix, lengths


def action_logp(vla, frames, idx, pad_id: int, device: str = "cuda") -> torch.Tensor:
    """Log-probabilities ``[batch, 7, vocab]`` (FP32) at the action positions under teacher forcing."""
    ids, mask, pix, lengths = make_batch(frames, idx, pad_id)
    out = vla(input_ids=ids.to(device), attention_mask=mask.to(device), pixel_values=pix.to(device), use_cache=False)
    patches = out.logits.shape[1] - ids.shape[1]
    pos = (lengths + patches - ACTION_DIM)[:, None] + torch.arange(ACTION_DIM)
    logits = out.logits[torch.arange(len(idx), device=device)[:, None], pos.to(device)]
    return torch.log_softmax(logits.float(), dim=-1)


def kl_terms(logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """``KL(p_ref || p)`` per frame and position ``[batch, 7]`` (as ``m4_lite.evaluate``)."""
    ref = ref_logp.float()
    return (ref.exp() * (ref - logp)).sum(-1)


@torch.no_grad()
def reference_logp(vla, frames, pad_id: int, batch: int) -> torch.Tensor:
    out = []
    for s in range(0, len(frames), batch):
        out.append(action_logp(vla, frames, list(range(s, min(s + batch, len(frames)))), pad_id).half().cpu())
    return torch.cat(out)


@torch.no_grad()
def evaluate_kl(vla, frames, idx, ref_logp, pad_id: int, trained: dict[str, nn.Module], batch: int) -> dict[str, float]:
    kl, top1 = [], []
    with frozen(trained.values()):
        for s in range(0, len(idx), batch):
            i = idx[s:s + batch]
            lp = action_logp(vla, frames, i, pad_id)
            kl.append(kl_terms(lp, ref_logp[i].cuda()).cpu())
            top1.append((lp.argmax(-1).cpu() == torch.stack([frames[k]["ref_tokens"] for k in i])).float())
    return {"kl": float(torch.cat(kl).mean()), "top1": float(torch.cat(top1).mean())}


# ----------------------------------------------------------------------------------------------------------
# replacements
# ----------------------------------------------------------------------------------------------------------
class Installed:
    """Installs trainable replacements into the OpenVLA featurizer and restores the original modules."""

    def __init__(self, featurizer: nn.Module, reps, inits: dict[str, dict[str, Any]], n_blocks: int) -> None:
        self.featurizer, self.reps, self.inits, self.n_blocks = featurizer, reps, inits, n_blocks
        self.originals: list[tuple[nn.Module, str, nn.Module]] = []
        self.trained: dict[str, nn.Module] = {}

    def __enter__(self) -> dict[str, nn.Module]:
        from ..checkpoint import load_compact

        for r in self.reps:
            local = r["layer"][len(PREFIX):]
            parent_name, _, child = local.rpartition(".")
            parent = self.featurizer.get_submodule(parent_name)
            original = getattr(parent, child)
            device = original.weight.device
            if r["kind"] == "quic":
                q = load_compact(r["artifact"], device=device)
                module = WCTrainable(q, True, r["artifact"])
            elif r["kind"] == "asvd":
                f = self.inits[r["layer"]]
                module = LowRankTrainable(f["a"].to(device), f["b"].to(device),
                                          None if f["bias"] is None else f["bias"].to(device), r["layer"])
            else:
                raise ValueError(f"KL recovery starts from quic or asvd replacements, got {r['kind']}")
            if not trainable_layer(r["layer"], self.n_blocks):
                raise ValueError(f"{r['layer']} does not reach the featurizer output")
            self.originals.append((parent, child, original))
            setattr(parent, child, module)
            self.trained[r["layer"]] = module
        return self.trained

    def __exit__(self, *exc) -> None:
        for parent, child, original in reversed(self.originals):
            setattr(parent, child, original)
        self.originals.clear()


# ----------------------------------------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------------------------------------
def train_one(args, vla, featurizer, reps, inits, frames, ref_logp, parts, n_blocks, pad_id, lr) -> dict[str, Any]:
    lm = vla.language_model
    with Installed(featurizer, reps, inits, n_blocks) as trained:
        for m in trained.values():
            m.layer_checkpoint = True
            if isinstance(m, WCTrainable) and args.checkpoint_segments:
                m.q.set_checkpointing(args.checkpoint_segments)
        params = [p for m in trained.values() for p in m.trainable()]
        for p in params:
            p.requires_grad_(True)
        log: dict[str, Any] = {"lr": lr, "trainable_parameters": sum(p.numel() for p in params), "curve": []}
        t0 = time.perf_counter()
        ev = lambda key: evaluate_kl(vla, frames, parts[key], ref_logp, pad_id, trained, args.eval_batch)  # noqa: E731
        log["init"] = {"holdout": ev("holdout"), "val": ev("val")}
        print(f"  lr {lr:g} init: holdout KL {log['init']['holdout']['kl']:.4f} val KL {log['init']['val']['kl']:.4f}"
              f" ({time.perf_counter() - t0:.0f}s)", flush=True)
        best = {"step": 0, "holdout": log["init"]["holdout"]["kl"], "state": [p.detach().clone() for p in params]}
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.999))
        warm = max(1, int(0.05 * args.steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, args.steps - warm))))
        gen = torch.Generator().manual_seed(args.seed)
        train_idx = torch.tensor(parts["train"])
        running, diverged = 0.0, False
        for step in range(1, args.steps + 1):
            i = train_idx[torch.randint(len(train_idx), (args.batch,), generator=gen)].tolist()
            lm.train()  # gradient checkpointing is active only in train mode; Llama has no dropout
            try:
                loss = kl_terms(action_logp(vla, frames, i, pad_id), ref_logp[i].cuda()).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
            finally:
                lm.eval()
            if not torch.isfinite(loss):
                diverged = True
                print(f"  lr {lr:g} step {step}: non-finite loss, stop", flush=True)
                break
            torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            opt.step()
            sched.step()
            running += float(loss)
            if step == 1:
                print(f"  lr {lr:g} step 1: loss {float(loss):.4f} ({time.perf_counter() - t0:.0f}s, "
                      f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)", flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                h = ev("holdout")
                n = args.eval_every if step % args.eval_every == 0 else step % args.eval_every
                log["curve"].append({"step": step, "train_kl": running / n, "holdout_kl": h["kl"],
                                     "holdout_top1": h["top1"], "seconds": time.perf_counter() - t0})
                print(f"  lr {lr:g} step {step}: train KL {running / n:.4f} holdout KL {h['kl']:.4f} "
                      f"top1 {h['top1']:.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
                running = 0.0
                if h["kl"] < best["holdout"]:
                    best = {"step": step, "holdout": h["kl"], "state": [p.detach().clone() for p in params]}
        with torch.no_grad():
            for p, s in zip(params, best["state"]):
                p.copy_(s)
        for p in params:
            p.requires_grad_(False)
        log.update(best_step=best["step"], best_holdout=best["holdout"], diverged=diverged,
                   seconds=time.perf_counter() - t0, max_memory_gb=torch.cuda.max_memory_allocated() / 2**30)
        log["final"] = {"val": ev("val")}
        for m in trained.values():
            m.layer_checkpoint = False
    return {"log": log, "trained": trained}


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
    plan = json.loads(args.init_plan.read_text())
    variant = next(v for v in plan["variants"] if v["name"] == args.init_variant)
    reps = [dict(r) for r in variant["replacements"]]
    inits = {r["layer"]: asvd_factors(r) for r in reps if r["kind"] == "asvd"}  # before the model takes the GPU
    torch.cuda.empty_cache()

    snapshot = args.checkpoint.resolve()
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    processor = PrismaticProcessor(PrismaticImageProcessor.from_pretrained(snapshot), tokenizer)
    frames = vla_frames(args, processor, Preprocessor(snapshot))
    parts = split_frames(frames, args.holdout_every)
    vla = OpenVLAForActionPrediction.from_pretrained(snapshot, attn_implementation="flash_attention_2",
                                                     torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
    vla.eval()
    vla.requires_grad_(False)
    vla.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    vla.language_model.config.use_cache = False
    featurizer = vla.vision_backbone.featurizer
    n_blocks = len(featurizer.blocks)
    pad_id = tokenizer.pad_token_id

    key = torch.tensor([[f["episode"], f["frame"]] for f in frames])
    if args.ref_cache and args.ref_cache.exists():
        cached = torch.load(args.ref_cache)
        if not torch.equal(cached["episode_frame"], key):
            raise RuntimeError("reference cache belongs to other frames")
        ref_logp = cached["logp"]
    else:
        t0 = time.perf_counter()
        ref_logp = reference_logp(vla, frames, pad_id, args.eval_batch)
        if args.ref_cache:
            torch.save({"episode_frame": key, "logp": ref_logp, "snapshot": str(snapshot)}, args.ref_cache)
        print(f"reference log-probabilities in {time.perf_counter() - t0:.0f}s", flush=True)
    ref_tokens = torch.stack([f["ref_tokens"] for f in frames])
    ref_check = {"argmax_equals_teacher_tokens": float((ref_logp.float().argmax(-1) == ref_tokens).float().mean())}
    print(f"{len(frames)} frames (train {len(parts['train'])}, holdout {len(parts['holdout'])}, val {len(parts['val'])}),"
          f" {len(reps)} replacements; reference argmax = teacher tokens {ref_check['argmax_equals_teacher_tokens']:.4f}",
          flush=True)

    runs, best = [], None
    for lr in args.lrs:
        torch.cuda.reset_peak_memory_stats()
        res = train_one(args, vla, featurizer, reps, inits, frames, ref_logp, parts, n_blocks, pad_id, lr)
        runs.append(res["log"])
        (args.out / "runs.partial.json").write_text(json.dumps(runs, indent=1) + "\n")
        if best is None or res["log"]["best_holdout"] < best["log"]["best_holdout"]:
            best = res
        del res
        torch.cuda.empty_cache()
    chosen = best["log"]
    del vla
    torch.cuda.empty_cache()

    out_reps = []
    for r in reps:
        m = best["trained"][r["layer"]]
        target = args.out / "layers" / short_name(r["layer"])
        meta = {"recovered_from": r.get("artifact") or {"asvd": r["calibration"], "rank": r["rank"]},
                "objective": "teacher-forced action KL (full OpenVLA)", "lr": chosen["lr"],
                "best_step": chosen["best_step"], "init_plan": str(args.init_plan), "init_variant": args.init_variant}
        m.export(target, meta)
        new = {k: v for k, v in r.items() if k not in ("pilot_rel_l2", "sequential", "rank")}
        new["recovery"] = {"mode": "b", "objective": "kl", "init_kind": r["kind"],
                           "init_artifact": r.get("artifact"), "init_rank": r.get("rank"),
                           "init_pilot_rel_l2": r.get("pilot_rel_l2")}
        new.update(kind="quic" if r["kind"] == "quic" else "lowrank", artifact=str(target))
        if r["kind"] == "asvd":
            dense = m.out_features * m.in_features * DENSE_BYTES + m.out_features * DENSE_BYTES
            tensor_bytes = json.loads((target / "lowrank.json").read_text())["tensor_bytes"]
            if abs(tensor_bytes / dense - r["byte_ratio"]) > 1e-9:
                raise RuntimeError(f"low-rank bytes {tensor_bytes / dense} differ from the plan {r['byte_ratio']}")
        ctx = Context(Path(r["calibration"]), "cuda")
        with torch.no_grad():
            w = m.weight().to(STORE).float()
        new["pilot_rel_l2"] = float(ctx.evaluate(w, ctx.weight, r["policy"])[METRIC])
        del ctx
        out_reps.append(new)
    name = args.name or f"rec-kl:b:{args.init_variant}"
    payload = {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "name": name,
               "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
               "frames": {k: len(v) for k, v in parts.items() if k != "holdout_episodes"},
               "holdout_episodes": parts["holdout_episodes"], "reference_check": ref_check, "runs": runs,
               "chosen_lr": chosen["lr"],
               "chosen": {k: chosen[k] for k in ("lr", "best_step", "best_holdout", "init", "final")},
               "replacements": out_reps}
    (args.out / "run.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(f"chosen lr {chosen['lr']:g}, step {chosen['best_step']}: holdout KL {chosen['init']['holdout']['kl']:.4f} -> "
          f"{chosen['best_holdout']:.4f}; val KL {chosen['init']['val']['kl']:.4f} -> {chosen['final']['val']['kl']:.4f}",
          flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--checkpoint", type=Path, required=True)
    t.add_argument("--dataset", type=Path, required=True)
    t.add_argument("--teacher", type=Path,
                   default=Path("artifacts/pilot/2026-11-18-dinov2-mlp/calibration_fc1/teacher_actions.safetensors"))
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--init-plan", type=Path, required=True)
    t.add_argument("--init-variant", required=True)
    t.add_argument("--name")
    t.add_argument("--lrs", type=float, nargs="+", required=True)
    t.add_argument("--steps", type=int, default=500)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--eval-batch", type=int, default=8)
    t.add_argument("--eval-every", type=int, default=50)
    t.add_argument("--max-grad-norm", type=float, default=1.0)
    t.add_argument("--checkpoint-segments", type=int, default=8)
    t.add_argument("--holdout-every", type=int, default=10)
    t.add_argument("--frame-cache", type=Path)
    t.add_argument("--ref-cache", type=Path)
    t.add_argument("--episodes-per-task", type=int, default=5)
    t.add_argument("--val-per-task", type=int, default=1)
    t.add_argument("--frame-stride", type=int, default=10)
    t.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
