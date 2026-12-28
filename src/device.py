"""
Backend-agnostic device helpers.

Resolves to CUDA when available (unchanged behavior on Linux/GPU clusters),
otherwise Apple Silicon MPS, otherwise CPU.
"""
import torch

if torch.cuda.is_available():
    DEVICE = "cuda"
    DEVICE_MAP = "cuda:0"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
    DEVICE_MAP = "mps"
else:
    DEVICE = "cpu"
    DEVICE_MAP = "cpu"


def empty_cache():
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE == "mps":
        torch.mps.empty_cache()


def memory_allocated():
    if DEVICE == "cuda":
        return torch.cuda.memory_allocated()
    if DEVICE == "mps":
        return torch.mps.current_allocated_memory()
    return 0
