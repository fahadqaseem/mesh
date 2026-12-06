"""Torch device selection: configurable, default "cuda" (Wayne State Grid, then the lab GPU).

Order of precedence: an explicit argument, then the P2M_DEVICE environment variable, then the config's top-level
`device` (callers pass it in), then "cuda". There is no silent fallback: asking for CUDA on a machine without it is an
error, so a job that landed on a CPU node fails at once instead of running 100x slower. Pass "cpu" explicitly for
CPU-only work (tests, small checks). MPS paths were removed on 2026-12-06 when the project moved off the Mac.
"""
from __future__ import annotations

import os

DEFAULT_DEVICE = "cuda"


def pick_device(prefer: str | None = None) -> str:
    """Return the torch device string to use ("cuda", "cuda:1", "cpu"); raise if CUDA is asked for but missing."""
    import torch

    device = prefer or os.environ.get("P2M_DEVICE") or DEFAULT_DEVICE
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device '{device}' requested but torch sees no CUDA GPU (on the Grid: submit with sbatch "
                           "and --gres=gpu:...; for a CPU-only run pass device=cpu or set P2M_DEVICE=cpu)")
    if device not in ("cpu",) and not device.startswith("cuda"):
        raise ValueError(f"unsupported device '{device}' (expected cuda, cuda:N or cpu)")
    return device
