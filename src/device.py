"""
Backend-agnostic device helpers.

Resolves to CUDA when available (unchanged behavior on Linux/GPU clusters),
otherwise Apple Silicon MPS, otherwise CPU.
"""
import torch

if torch.cuda.is_available():
    DEVICE = "cuda"
    DEVICE_MAP = "cuda:0"
    # Every GPU a model gets split across (limit with CUDA_VISIBLE_DEVICES)
    MODEL_DEVICES = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
elif torch.backends.mps.is_available():
    DEVICE = "mps"
    DEVICE_MAP = "mps"
    MODEL_DEVICES = ["mps"]
else:
    DEVICE = "cpu"
    DEVICE_MAP = "cpu"
    MODEL_DEVICES = ["cpu"]


def compute_device(tensor):
    """
    Device to run a layer's computations on: the GPU that already holds the layer,
    or the default accelerator if the tensor has been offloaded to CPU.
    """
    return tensor.device if tensor.device.type == DEVICE else torch.device(DEVICE)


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
