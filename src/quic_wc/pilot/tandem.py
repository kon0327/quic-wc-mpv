"""QuIC-PEFT output adapter over a frozen QuIC-WC layer (tandem variant ``c`` of the recovery experiment).

The adapter code is imported from the sibling repository ``quic-petf-mpv`` (``quic_openvla.adapter``; path
``QUIC_PEFT_ROOT`` or ``../quic-petf-mpv``) at the recorded commit. Only ``AdapterConfig`` and
``CompoundOperator`` are used: the adapter is the output rotation ``R`` of ``QuICLinear`` with its default
configuration of the QuIC-PEFT experiments (orders [1, 2], 8 blocks, largest feasible base). It acts on the dense
weight ``W' = R W_wc`` (as ``QuICLinear.merged_linear``); the bias stays unchanged (QuIC-PEFT bias policy).

Artifact: ``adapter.safetensors`` (skew entries, float32 = construction dtype of QuIC-PEFT) + ``adapter.json``
(config, layer, base QuIC-WC artifact, QuIC-PEFT commit, tensor SHA256, bytes).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

EXPECTED_COMMIT = "f1e71f6"
ROOT = Path(os.environ.get("QUIC_PEFT_ROOT", Path(__file__).resolve().parents[4] / "quic-petf-mpv"))


def _module():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from quic_openvla import adapter  # noqa: PLC0415

    return adapter


def peft_commit() -> dict[str, Any]:
    """Commit and cleanliness of ``quic_openvla/adapter.py`` in the sibling repository."""
    def git(*a: str) -> str:
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()

    commit = git("rev-parse", "--short=7", "HEAD")
    dirty = bool(git("status", "--porcelain", "--", "quic_openvla/adapter.py"))
    return {"root": str(ROOT), "commit": commit, "adapter_py_dirty": dirty,
            "expected_commit": EXPECTED_COMMIT, "matches": commit == EXPECTED_COMMIT and not dirty}


def default_config(**overrides: Any):
    return _module().AdapterConfig(**{"orders": (1, 2), "block_count": 8, **overrides})


def make_adapter(out_features: int, device: torch.device | str, config=None) -> torch.nn.Module:
    """Output adapter, exact identity at initialization."""
    adapter = _module()
    return adapter.CompoundOperator(out_features, config or default_config(), device=torch.device(device))


def rotate_weight(adapter: torch.nn.Module, weight: torch.Tensor) -> torch.Tensor:
    """``R W`` for a dense ``(out, in)`` weight, as ``QuICLinear.merged_linear`` (rows of W^T rotated).

    Same mathematics as ``CompoundOperator.forward`` applied to ``W^T``, but as one batched matmul per compound order
    over the blocks. The upstream forward broadcasts each block matrix over all ``in`` rows (vector-matrix products
    on an expanded copy), which was ~7x slower than a whole QuIC-WC step (2026-11-19 profile).
    """
    cfg = adapter.config
    values = weight.transpose(0, 1)
    blocks = values.reshape(values.shape[0], cfg.block_count, adapter.block_size)
    pieces, start = [], 0
    for size, matrix in zip(adapter.compound_sizes, adapter.matrices()):
        matrix = matrix.to(values.dtype)
        if cfg.share_across_blocks:
            matrix = matrix.expand(cfg.block_count, -1, -1)
        part = blocks[..., start:start + size].transpose(0, 1)  # (blocks, rows, size)
        pieces.append(torch.bmm(part, matrix.transpose(-1, -2)).transpose(0, 1))
        start += size
    if adapter.padding_per_block:
        pieces.append(blocks[..., start:])
    return torch.cat(pieces, dim=-1).reshape(values.shape).transpose(0, 1)


def adapter_bytes(adapter: torch.nn.Module) -> int:
    p = adapter.parameter
    return p.numel() * p.element_size()


def save(adapter: torch.nn.Module, directory: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "adapter.safetensors").exists():
        raise FileExistsError(directory)
    path = directory / "adapter.safetensors"
    save_file({"entries": adapter.parameter.detach().cpu().contiguous()}, str(path))
    payload = {"format": "quic-wc tandem adapter v1", "config": adapter.config.to_dict(),
               "out_features": adapter.out_features, "tensor_bytes": adapter_bytes(adapter),
               "tensor_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "quic_peft": peft_commit(),
               "metadata": metadata}
    (directory / "adapter.json").write_text(json.dumps(payload, indent=1) + "\n")
    return payload


def load(directory: str | Path, device: torch.device | str) -> torch.nn.Module:
    from safetensors.torch import load_file

    directory = Path(directory)
    payload = json.loads((directory / "adapter.json").read_text())
    path = directory / "adapter.safetensors"
    if hashlib.sha256(path.read_bytes()).hexdigest() != payload["tensor_sha256"]:
        raise ValueError(f"adapter tensor SHA256 mismatch in {directory}")
    cfg = dict(payload["config"])
    cfg["orders"] = tuple(cfg["orders"])
    adapter = make_adapter(payload["out_features"], device, _module().AdapterConfig(**cfg))
    entries = load_file(str(path), device=str(device))["entries"]
    if entries.shape != adapter.parameter.shape or entries.dtype != adapter.parameter.dtype:
        raise ValueError(f"adapter entries {tuple(entries.shape)}/{entries.dtype} do not match the config")
    with torch.no_grad():
        adapter.parameter.copy_(entries)
    return adapter


@torch.no_grad()
def tandem_weight(artifact: str | Path, adapter_dir: str | Path, device: torch.device | str,
                  dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Deployable dense weight ``R W_wc`` (FP32 math, then ``dtype``) and the unchanged QuIC-WC bias."""
    from ..checkpoint import load_compact

    module = load_compact(artifact, device=device)
    w = module.reconstruct_weight().float()
    adapter = load(adapter_dir, device)
    w = rotate_weight(adapter, w).to(dtype).contiguous()
    bias = None if module.bias is None else module.bias.to(dtype)
    return w, bias
