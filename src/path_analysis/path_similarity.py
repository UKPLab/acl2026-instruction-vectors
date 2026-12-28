import gc
import torch
from src.device import DEVICE, empty_cache
import math
from typing import Tuple, Dict
import matplotlib.pyplot as plt
import os
import sys
from tqdm import tqdm

# Required by nnsight
sys.setrecursionlimit(10000)

# Full determinism for GPU calculations
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)
torch.set_grad_enabled(False)

from src.path_analysis.attn_tracer_helper_funcs import apply_edge_vec

def make_sketch_matrix(
    n: int,
    rank: int,
    n_oversamples: int,
    seed: int = 0,
    device: torch.device = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Gaussian test matrix Omega: (n, l) with l = min(n, rank + n_oversamples).
    Drawn on CPU from a seeded generator so it is reproducible on any device,
    and so the same Omega can be shared between the two sides of a comparison.
    """
    l = min(n, rank + n_oversamples)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    Omega = torch.randn((n, l), generator=gen, dtype=torch.float32)
    return Omega.to(device=device, dtype=dtype)


def exact_top_subspace_batch(
    mats: torch.Tensor,
    rank: int,
    chunk_size: int = 16,
) -> torch.Tensor:
    """
    mats: (batch, n, n)
    Returns Q: (batch, n, r) = top-r left singular vectors of each matrix (exact SVD).
    Processed in chunks to bound peak memory for large hidden sizes.
    """
    #print("MATS SHAPE:", mats.shape)
    r = min(rank, mats.shape[-1])
    Qs = []
    for start in range(0, mats.shape[0], chunk_size):
        U, _, _ = stable_batched_svd(mats[start:start + chunk_size])
        Qs.append(U[:, :, :r])
    return torch.cat(Qs, dim=0)


def randomized_range_finder_batch(
    mats: torch.Tensor,
    rank: int,
    n_oversamples: int = 20,
    n_iter: int = 2,
    device: torch.device = None,
    dtype: torch.dtype = torch.float32,
    Omega: torch.Tensor = None,
) -> torch.Tensor:
    """
    mats: (batch, n, n) -- input matrices
    rank: target rank r (not including oversamples)
    Omega: optional (n, l) test matrix shared by every matrix in the batch.
           Pass the same Omega for both sides of a comparison so that identical
           matrices give identical subspaces. If None, a fresh one is drawn per matrix.
    Returns: Q: (batch, n, r) orthonormal bases for range(mats)
    """
    if device is None:
        device = mats.device
    batch, n, _ = mats.shape
    l = min(n, rank + n_oversamples)
    if Omega is None:
        # independent random gaussian test matrix per matrix: (batch, n, l)
        Omega = torch.randn((batch, n, l), device=device, dtype=dtype)
    else:
        assert Omega.shape == (n, l), f"Omega must be ({n}, {l}), got {tuple(Omega.shape)}"
        Omega = Omega.to(device=device, dtype=dtype)
    # Y = A @ Omega  (Omega of shape (n, l) broadcasts over the batch)
    Y = mats.matmul(Omega)            # (batch, n, l)
    # power iterations to improve approximation (optional)
    for _ in range(n_iter):
        Y = mats.matmul(mats.transpose(-2, -1).matmul(Y))
    # QR to orthonormalize
    Q, _ = torch.linalg.qr(Y, mode='reduced')   # Q: (batch, n, l)
    # Keep the top-r left singular subspace, not just the first r QR columns.
    # The first r QR columns span random directions from the sketch, so two sketches
    # of the same matrix would give different subspaces.
    r = min(rank, Q.shape[-1])
    B = Q.transpose(-2, -1).matmul(mats)                 # (batch, l, n)
    Ub, _, _ = stable_batched_svd(B)                     # Ub: (batch, l, l)
    Q = Q.matmul(Ub[:, :, :r])                           # (batch, n, r)
    #print("Q SHAPE:", Q.shape)
    return Q

def select_path_steps(path, start_layer, end_layer=None):
    """
    Return the steps of a path whose model layer lies in [start_layer, end_layer).
    Steps are (layer_idx, heads_info, target_token). Selection uses the stored
    layer_idx rather than the position in the path, because path[0] is a
    source-token placeholder with layer_idx -1 (so layer L is at path[L+1]).
    end_layer=None or -1 means "through the last layer".
    """
    if end_layer is None or end_layer == -1:
        end_layer = float("inf")
    return [step for step in path if start_layer <= step[0] < end_layer]

# Transformation matrix similarity calculation
def get_similarity_between_paths(
                                  data_t1,
                                  data_t2,
                                  src_token_t1,
                                  src_token_t2,
                                  fig_savepath,
                                  model_base,
                                  layers=None,
                                  layers_A=None,
                                  layers_B=None,
                                  batch_size=5000,
                                  start_layer_m1 = 0,
                                  end_layer_m1 = None,
                                  start_layer_m2 = None,
                                  end_layer_m2 = None,
                                  last_normalize=False,
                                  target_rank = 50,
                                  subspace_method = "exact",
                                  sketch_seed = 0,
                                  ):
    if layers_A is None:
        layers_A = layers
    if layers_B is None:
        layers_B = layers_A

    if start_layer_m2 is None:
        start_layer_m2 = start_layer_m1
        end_layer_m2 = end_layer_m1

    # Get the transformation matrices for the comparison
    # Task A
    paths_t1 = data_t1["paths"]
    hidden_size_1 = data_t1['hidden_size']
    mlp_transformations_1 = data_t1['mlp_transformations']
    s_attn_all_1 = data_t1['s_attn_all']
    s_ff_all_1 = data_t1['s_ff_all']
    
    pathwise_transforms_A = []
    n_identity_A = 0

    if src_token_t1 in paths_t1:
        for path in tqdm(paths_t1[src_token_t1]):
            matA = torch.eye(hidden_size_1, hidden_size_1)
            # Iterate over the subtuples
            n_applied = 0
            for layer_i, heads_info, target_token_1 in select_path_steps(path, start_layer_m1, end_layer_m1):
                if heads_info is None:
                    continue
                n_applied += 1
                # Slice out the subtuples that happen before the start_layer of interest, and apply_edge_vec for these
                matA = apply_edge_vec(
                    layer_i, 
                    target_token_1, 
                    heads_info, 
                    matA, 
                    layers_A,
                    hidden_size_1,
                    mlp_transformations_1,
                    s_attn_all_1,
                    s_ff_all_1,
                    model_base,
                    ) 
            n_identity_A += int(n_applied == 0)
            pathwise_transforms_A.append(matA)
        if n_identity_A > 0:
            print(f"Warning: {n_identity_A}/{len(pathwise_transforms_A)} path transforms for side A are the identity "
                  f"(no edges in layers [{start_layer_m1}, {end_layer_m1})). Their subspaces are arbitrary.")
    else:
        raise RuntimeError(f"Task A has no paths to target token from src token {src_token_t1}.")
        
    batchA = torch.stack(pathwise_transforms_A)

    del paths_t1
    del hidden_size_1
    del mlp_transformations_1
    del s_attn_all_1
    del s_ff_all_1
    gc.collect()
    empty_cache()

    # Task B
    paths_t2 = data_t2["paths"]
    hidden_size_2 = data_t2['hidden_size']
    mlp_transformations_2 = data_t2['mlp_transformations']
    s_attn_all_2 = data_t2['s_attn_all']
    s_ff_all_2 = data_t2['s_ff_all']

    pathwise_transforms_B = []
    n_identity_B = 0
    if src_token_t2 in paths_t2:
        for path in tqdm(paths_t2[src_token_t2]):
            matB = torch.eye(hidden_size_2, hidden_size_2)
            # Iterate over the subtuples
            n_applied = 0
            for layer_i, heads_info, target_token_2 in select_path_steps(path, start_layer_m2, end_layer_m2):
                if heads_info is None:
                    continue
                n_applied += 1
                # Slice out the subtuples that happen before the start_layer of interest, and apply_edge_vec for these
                matB = apply_edge_vec(
                    layer_i, 
                    target_token_2, 
                    heads_info, 
                    matB, 
                    layers_B,
                    hidden_size_2,
                    mlp_transformations_2,
                    s_attn_all_2,
                    s_ff_all_2,
                    model_base,
                    ) 
            n_identity_B += int(n_applied == 0)
            pathwise_transforms_B.append(matB)
        if n_identity_B > 0:
            print(f"Warning: {n_identity_B}/{len(pathwise_transforms_B)} path transforms for side B are the identity "
                  f"(no edges in layers [{start_layer_m2}, {end_layer_m2})). Their subspaces are arbitrary.")
    else:
        raise RuntimeError(f"Task B has no paths to target token from src token {src_token_t2}.")
        
    batchB = torch.stack(pathwise_transforms_B)

    del paths_t2
    del hidden_size_2
    del mlp_transformations_2
    del s_attn_all_2
    del s_ff_all_2
    gc.collect()
    empty_cache()

    res = pairwise_subspace_similarities(
                batchA, batchB,
                rank=target_rank,
                oversamples=20,
                n_iter=2,
                device=DEVICE,
                dtype=torch.float32,
                subspace_method=subspace_method,
                sketch_seed=sketch_seed,
    )
    return res

# Stable batched SVD helper
def stable_batched_svd(M: torch.Tensor, driver: str = 'gesvdj') -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    M: (..., r, c)
    returns U, S, Vh with same batch shape as M[:-2]
    Uses try/except to fall back to a more robust driver if needed.
    """
    try:
        U, S, Vh = torch.linalg.svd(M, full_matrices=True)
    except RuntimeError:
        # retry in double with gesvdj
        if M.is_cuda:
            M_d = M.double()
            U_d, S_d, Vh_d = torch.linalg.svd(M_d, full_matrices=True, driver='gesvdj')
        else:
            # MPS has no float64 and `driver` is CUDA-only -> retry on CPU in double
            U_d, S_d, Vh_d = torch.linalg.svd(M.cpu().double(), full_matrices=True)
        U, S, Vh = (t.to(device=M.device, dtype=M.dtype) for t in (U_d, S_d, Vh_d))
    return U, S, Vh


# Pairwise subspace similarity between two sets of matrices
def pairwise_subspace_similarities(
    matsA: torch.Tensor,
    matsB: torch.Tensor,
    rank: int = 256,
    oversamples: int = 50,
    n_iter: int = 2,
    device: torch.device = None,
    dtype: torch.dtype = torch.float32,
    normalize_trace: bool = True,
    subspace_method: str = "exact",
    sketch_seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """
    matsA: (m, n, n)
    matsB: (p, n, n)
    Returns dictionary with:
      - 'norm_trace_sim': (m, p) similarity in [0,1] (trace normalized by min(rankA,rankB))
      - 'affinity_sim':   (m, p) sqrt(trace)/sqrt(min_rank) in [0,1]
      - 'max_angle':      (m, p) maximum principal angle in radians
      - 'geodesic':       (m, p) sqrt(sum theta^2)
      - 'chordal':        (m, p) sqrt(sum sin^2 theta)
      - 'singular_values': (m, p, r_min) singular values (cosines) for each pair (padded/truncated)
      - 'ranks': (m,), (p,) estimated ranks used (here both equal to chosen rank truncated by n)

    subspace_method:
      - 'shared_sketch': randomized range finder, with one Omega (seeded by sketch_seed) shared by
                         all matrices in A and B. Identical matrices give identical subspaces.
      - 'exact':         top-`rank` left singular vectors from a full SVD of each matrix.
    """
    if device is None:
        device = matsA.device
    matsA = matsA.to(device=device, dtype=dtype)
    matsB = matsB.to(device=device, dtype=dtype)

    m, n, _ = matsA.shape
    p, _, _ = matsB.shape  

    # Step 1: compute orthonormal bases QA, QB
    if subspace_method == "exact":
        QA = exact_top_subspace_batch(matsA, rank=rank)  # (m,n,rA)
        QB = exact_top_subspace_batch(matsB, rank=rank)  # (p,n,rB)
    elif subspace_method == "shared_sketch":
        if matsB.shape[-1] != n:
            raise ValueError(f"shared_sketch needs equal hidden sizes for A and B, got {n} and {matsB.shape[-1]}")
        Omega = make_sketch_matrix(n, rank, oversamples, seed=sketch_seed, device=device, dtype=dtype)
        QA = randomized_range_finder_batch(matsA, rank=rank, n_oversamples=oversamples, n_iter=n_iter, device=device, dtype=dtype, Omega=Omega)  # (m,n,rA)
        QB = randomized_range_finder_batch(matsB, rank=rank, n_oversamples=oversamples, n_iter=n_iter, device=device, dtype=dtype, Omega=Omega)  # (p,n,rB)
    else:
        raise ValueError(f"Unknown subspace_method '{subspace_method}', expected 'shared_sketch' or 'exact'")
    #print("QA:", QA, QA.shape)
    #print("QB:", QB, QB.shape)
    rA = QA.shape[-1]
    rB = QB.shape[-1]
    rmin = min(rA, rB)

    # Pre-allocate result tensors
    norm_trace_sim = torch.empty((m, p), device=device, dtype=dtype)
    affinity_sim = torch.empty((m, p), device=device, dtype=dtype)
    max_angle = torch.empty((m, p), device=device, dtype=dtype)
    geodesic = torch.empty((m, p), device=device, dtype=dtype)
    chordal = torch.empty((m, p), device=device, dtype=dtype)

    singular_values = torch.empty((m, p, rmin), device=device, dtype=dtype)

    eye_small = None

    for j in tqdm(range(p)):
        QA_perm = QA.permute(0, 2, 1)           # (m, rA, n)
        # result: (m, rA, rB)
        M_batch = QA_perm.matmul(QB[j])        # (m, rA, rB)

        #print("MBATCH SHAPE:", M_batch.shape)

        M_batch = torch.nan_to_num(M_batch, nan=0.0, posinf=1e6, neginf=-1e6)
        if eye_small is None or eye_small.shape[-1] != M_batch.shape[-1]:
            eye_small = torch.eye(M_batch.shape[-1], device=device, dtype=dtype).expand(M_batch.shape[0], -1, -1)
        M_batch = M_batch + 1e-12 * eye_small

        # batched SVD on M_batch (shape (m, rA, rB))
        U_batch, S_batch, Vh_batch = stable_batched_svd(M_batch)  # S_batch: (m, min(rA,rB))

        # clamp singular values
        S_batch = torch.clamp(S_batch, -1.0, 1.0)

        # Save singular values
        if S_batch.shape[-1] >= rmin:
            singular_values[:, j, :] = S_batch[:, :rmin]
        else:
            # pad with zeros if needed (unlikely because rmin <= rA,rB)
            pad = torch.zeros((m, rmin - S_batch.shape[-1]), device=device, dtype=dtype)
            singular_values[:, j, :S_batch.shape[-1]] = S_batch
            singular_values[:, j, S_batch.shape[-1]:] = pad

        # compute derived metrics
        sig = S_batch  # (m, r_current)
        #print("SIG SHAPE:", sig, sig**2)
        thetas = torch.acos(sig)     # principal angles (m, r_current)
        sinsq = 1.0 - sig**2         # (m, r_current)
        trace_PA_PB = torch.sum(sig**2, dim=-1)  # (m,)

        # normalize trace similarity by min(rankA, rankB) to map to [0,1]
        denom = float(min(rA, rB))
        #print("TRACE:", trace_PA_PB)
        divide = trace_PA_PB / denom
        #print("DIVIDE:", trace_PA_PB / denom, divide.shape)
        norm_trace_sim[:, j] = trace_PA_PB / denom
        #affinity similarity normalized: sqrt(trace)/sqrt(min_rank)
        affinity_sim[:, j] = torch.sqrt(trace_PA_PB) / math.sqrt(denom)

        # distances
        chordal[:, j] = torch.sqrt(torch.clamp(torch.sum(sinsq, dim=-1), min=0.0))
        max_angle[:, j] = torch.max(thetas, dim=-1).values
        geodesic[:, j] = torch.sqrt(torch.clamp(torch.sum(thetas**2, dim=-1), min=0.0))

    results = {
        'norm_trace_sim': norm_trace_sim,
        'affinity_sim': affinity_sim,
        'max_angle': max_angle,
        'geodesic': geodesic,
        'chordal': chordal,
        'singular_values': singular_values,
        'ranks': (rA, rB),
    }
    return results
