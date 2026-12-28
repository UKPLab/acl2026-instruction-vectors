import os
from pathlib import Path

# On Apple Silicon, let ops not yet implemented for MPS fall back to CPU.
# Must be set before torch is imported; no effect on CUDA/Linux.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

PROJECT_ROOT = Path(__file__).parent.parent

# Custom alternate path for saving large outputs separately
SCRATCH_ROOT = PROJECT_ROOT