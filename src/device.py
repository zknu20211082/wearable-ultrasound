"""Guard the single visible accelerator before allocating model tensors."""

import os

import torch


def require_device(memory_fraction):
    selected = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if not selected.startswith("GPU-") or "," in selected:
        raise RuntimeError(
            "Run the entry point with run.sh and one physical GPU index."
        )
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA accelerator.")
    torch.cuda.set_per_process_memory_fraction(memory_fraction, device=0)
    print("Model device", torch.cuda.get_device_name(0))
