import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm

from src import PROJECT_ROOT, config
from src.graph_utils import (
    head_activity_ci_heatmap,
    head_k_correlation_plot,
    pvalue_summary_table,
)
from src.latex_utils import comparisons_to_latex


def t_test(activity_heatmap):
    """
    t-test for a single average head activity heatmap,
    for one token position and one task
    """
    data = activity_heatmap
    baseline = 0.5
    n_rows, n_cols, n_samples = data.shape

    # Compute mean and std
    means = data.mean(axis=2)
    stds = data.std(axis=2, ddof=1)

    # t-statistic
    t_vals = (means - baseline) / (stds / np.sqrt(n_samples))

    # p-values (two-sided)
    p_vals = 2 * stats.t.sf(np.abs(t_vals), df=n_samples - 1)

    # Flatten for multiple testing correction
    p_flat = p_vals.flatten()

    # FDR correction
    _, p_fdr, _, _ = multipletests(p_flat, alpha=0.05, method='fdr_bh')

    # Reshape back
    p_fdr = p_fdr.reshape(n_rows, n_cols)
    return p_fdr


def mean_activity_rate_for_sample(src_token, task_dir, sample_idx, num_heads, num_layers):
    """
    Collect head activity info across all paths for a single sample of a task.

    Returns:
        heads_info[layer][head] = {
            "rate_active": float,  -> count_active / count_total
            "count_active": int,
            "count_total": int
        }
    """

    src_token_path_data = torch.load(f"{task_dir}/{sample_idx}/{src_token}.pt", weights_only=False)
    paths = src_token_path_data["path"].tolist()

    # Flatten every (layer, head-mask) pair across all paths into one (N, num_heads) bool
    # tensor plus a parallel (N,) layer index.
    masks, layer_ids = [], []
    for path in paths:
        for layer, activity, _targ_tok_idx in path:
            if activity is None:
                # Root of the path (layer == -1); carries no head mask.
                continue
            masks.append(activity[0])  # boolean tensor of shape [num_heads]
            layer_ids.append(layer)

    count_active = torch.zeros(num_layers, num_heads, dtype=torch.long)
    count_total = torch.zeros(num_layers, dtype=torch.long)
    if masks:
        head_activity = torch.stack(masks)
        layer_ids = torch.tensor(layer_ids)
        count_active.index_add_(0, layer_ids, head_activity.long())
        # Every head in a layer is observed once per subtuple, so the observation
        # count is per-layer rather than per-head.
        count_total = torch.bincount(layer_ids, minlength=num_layers)

    heads_info = {}
    for layer in range(num_layers):
        total = int(count_total[layer])
        heads_info[layer] = {}
        for head_idx in range(num_heads):
            active = int(count_active[layer, head_idx])
            heads_info[layer][f"head_{head_idx}"] = {
                # None when the layer was never observed, matching the "no data" case
                # that callers check for before accumulating.
                "rate_active": (active / total) if total > 0 else None,
                "count_active": active,
                "count_inactive": total - active,
                "count_total": total,
            }

    return heads_info


def bootstrap_head_activity(
        src_token, 
        task_dir, 
        samples, 
        num_heads, 
        num_layers, 
        n_bootstrap=10000,
    ):
    """
    Determine whether the head activity for a single sample is significanty different from noise.

    First collect per-sample activity rates for each (layer, head), compute bootstrapped
    CIs for the mean, then test whether the variance across samples is consistent
    with Gaussian noise via a chi-squared variance test.

    With N=100 samples (>30), the Central Limit Theorem justifies modelling the activity rates as i.i.d.
    Gaussian, making the chi-squared variance test exact. The null variance is
    p*(1-p) / mean(n_obs_i): the Gaussian approximation to the variance of a sample
    proportion, using the mean observation count as the effective sample size.
    A significant p-value means the head's variance across samples is too large or
    too small to be explained by noise.

    Args:
        src_token:   token position (loads {sample_idx}/{src_token}.pt per sample)
        task_dir:    directory containing per-sample subdirectories
        samples:     list of sample indices
        n_bootstrap: number of bootstrap resamples for CI estimation

    Returns:
        results[layer][head_key] = {
            "mean":       float        - mean activity rate across samples
            "ci_lower":   float        - bootstrap 95% CI lower bound on the mean
            "ci_upper":   float        - bootstrap 95% CI upper bound on the mean
            "rates":      list[float]  - per-sample activity rates
            "var_pvalue": float        - two-tailed chi-sq p-value vs Gaussian null
                                         (None if fewer than 2 valid samples or mean is 0/1)
        }
    """
    # per_sample[layer][head_key] = list of (rate, n_paths) one entry per valid sample
    per_sample = {
        layer: {f"head_{i}": [] for i in range(num_heads)}
        for layer in range(num_layers)
    }

    for sample_idx in samples:
        pt_path = f"{task_dir}/{sample_idx}/{src_token}.pt"
        try:
            src_token_path_data = torch.load(pt_path, weights_only=False)
        except FileNotFoundError:
            print("FILE NOT FOUND:", pt_path)
            continue

        paths = [src_token_path_data.loc[i]["path"] for i in range(len(src_token_path_data))]
        if not paths:
            continue

        active_counts = {layer: {f"head_{i}": 0 for i in range(num_heads)} for layer in range(num_layers)}
        observations    = {layer: {f"head_{i}": 0 for i in range(num_heads)} for layer in range(num_layers)}

        for path in paths:
            for subtuple in path:
                if subtuple[1] is None:
                    continue
                layer = subtuple[0]
                head_tensor = subtuple[1][0]
                for head_idx in range(num_heads):
                    # Head is observed
                    head_key = f"head_{head_idx}"
                    observations[layer][head_key] += 1
                    if head_tensor[head_idx]:
                        # Head is active
                        active_counts[layer][head_key] += 1

        for layer in range(num_layers):
            for head_idx in range(num_heads):
                head_key = f"head_{head_idx}"
                num_observations = observations[layer][head_key]
                if num_observations > 0:
                    per_sample[layer][head_key].append((active_counts[layer][head_key] / num_observations, num_observations))

    rng = np.random.default_rng(seed=42)
    results = {}

    for layer in range(num_layers):
        results[layer] = {}
        for head_idx in range(num_heads):
            head_key = f"head_{head_idx}"
            entries = per_sample[layer][head_key]

            if not entries:
                results[layer][head_key] = {
                    "mean": None, "ci_lower": None, "ci_upper": None,
                    "rates": [], "var_pvalue": None,
                }
                continue

            active_rates = np.array([e[0] for e in entries])
            N = len(active_rates)  # number of samples for which that head was observed ( = len(samples))
            mean_rate = float(active_rates.mean())

            # Bootstrap CI for the mean
            boot_means = np.array([
                rng.choice(active_rates, size=N, replace=True).mean()   # the mean of randomly-chosen activity rates
                for _ in range(n_bootstrap)
            ])
            ci_lower = float(np.percentile(boot_means, 2.5))
            ci_upper = float(np.percentile(boot_means, 97.5))

            var_pvalue = None
            if N >= 2 and float(np.std(active_rates, ddof=1)) > 0:
                var_pvalue = float(t_test(active_rates.reshape(1, 1, -1))[0, 0])


            results[layer][head_key] = {
                "mean": mean_rate,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "rates": active_rates.tolist(),
                "var_pvalue": var_pvalue,
            }

    return results


def compare_heatmaps(heatmap_k1, heatmap_k2, num_heads, num_layers, activity_threshold=0.1):
    """
    Compare two mean activity rate heatmaps, e.g. from k=1 vs k=2.

    Each heatmap has the structure: heatmap[layer][head_key] = float (mean activity in [0, 1]),
    matching the format of tok_info[token_pos][task] after averaging over samples.

    Args:
        activity_threshold: heads with mean activity above this are considered "active"
                            for the Jaccard calculation.

    Returns:
        {
            "spearman_overall":   float         - Spearman r across all (layer, head) pairs
            "spearman_per_layer": list[float]   - per-layer Spearman r, length num_layers
            "spearman_per_head":  list[float]   - per-head Spearman r across layers, length num_heads
            "jaccard":            float         - Jaccard similarity of thresholded active-head masks
            "diff_heatmap":       np.ndarray    - shape (num_layers, num_heads), values are k2 - k1
        }
    """
    def to_matrix(heatmap):
        mat = np.zeros((num_layers, num_heads))
        for layer in range(num_layers):
            for head_idx in range(num_heads):
                val = heatmap[layer][f"head_{head_idx}"]
                mat[layer, head_idx] = val if val is not None else 0.0
        return mat

    mat1 = to_matrix(heatmap_k1)
    mat2 = to_matrix(heatmap_k2)

    r_overall, _ = spearmanr(mat1.flatten(), mat2.flatten())

    r_per_layer = []
    for layer in range(num_layers):
        r, _ = spearmanr(mat1[layer], mat2[layer])
        r_per_layer.append(float(r))

    r_per_head = []
    for head_idx in range(num_heads):
        r, _ = spearmanr(mat1[:, head_idx], mat2[:, head_idx])
        r_per_head.append(float(r))

    mask1 = mat1 > activity_threshold
    mask2 = mat2 > activity_threshold
    intersection = (mask1 & mask2).sum()
    union = (mask1 | mask2).sum()
    jaccard = float(intersection / union) if union > 0 else 1.0

    return {
        "spearman_overall": float(r_overall),
        "spearman_per_layer": r_per_layer,
        "spearman_per_head": r_per_head,
        "jaccard": jaccard,
        "diff_heatmap": mat2 - mat1,
    }


def jaccard_by_layer_groups(
        heatmap_1, 
        heatmap_2, 
        num_heads, 
        layer_groups,
        activity_threshold=0.1,
    ):
    """
    Compute Jaccard similarity between two head activity heatmaps restricted to
    predefined layer groups: Layers 1-2, Layers 4-5, Layers 14-15.

    Args:
        heatmap_k1:          heatmap[layer][head_key] = float, for the first k value
        heatmap_k2:          heatmap[layer][head_key] = float, for the second k value
        num_heads:           number of attention heads per layer
        activity_threshold:  heads above this rate are considered "active"

    Returns:
        dict mapping group label -> Jaccard similarity float, e.g.:
        {
            "layers_1-2":   float,
            "layers_4-5":   float,
            "layers_14-15": float,
        }
    """

    def group_mask(heatmap, layers):
        rows = []
        for layer in layers:
            row = np.array([
                heatmap[layer][f"head_{h}"] or 0.0
                for h in range(num_heads)
            ])
            rows.append(row)
        mat = np.vstack(rows)   # shape (len(layers), num_heads)
        return mat > activity_threshold

    results = {}
    for label, layers in layer_groups.items():
        mask1 = group_mask(heatmap_1, layers)
        mask2 = group_mask(heatmap_2, layers)
        intersection = (mask1 & mask2).sum()
        union = (mask1 | mask2).sum()
        results[label] = float(intersection / union) if union > 0 else 1.0

    return results


def mean_activity_rate_per_token(k, task_pair, model_dir, samples, num_heads, num_layers, token_positions=None):
    """
    Accumulate and average head activity info for both subtasks in
    a contrastive pair, over all samples for a given k.

    Args:
        token_positions: if given, only these token positions are read from disk.
                         Callers that inspect a couple of positions should pass them —
                         otherwise every position with a .pt file is loaded for every
                         sample, which dominates the runtime.

    Returns:
        tok_info:        defaultdict — tok_info[token_pos][subtask][layer][head_key] = mean activity rate
        prompt_tokens_1: DataFrame for the first task's prompt tokens (last valid sample)
        prompt_tokens_2: DataFrame for the second task's prompt tokens (last valid sample)
        len_longest:     length of the longest prompt seen across all samples
    """
    task_dirs = [
        f"{model_dir}/{task_pair[0]}/k={k}",
        f"{model_dir}/{task_pair[1]}/k={k}",
    ]

    tok_info = defaultdict(dict)
    len_longest = 0
    prompt_tokens_1 = None
    prompt_tokens_2 = None

    for sample_idx in tqdm(samples, desc=f"k={k}"):
        try:
            task_1 = os.listdir(f"{task_dirs[0]}/{sample_idx}")
            prompt_tokens_1 = pd.read_csv(f"{task_dirs[0]}/{sample_idx}/prompt_tokens.csv")
        except FileNotFoundError:
            raise RuntimeError(f"Data for Sample {sample_idx} not found. Stopping.")
        try:
            task_2 = os.listdir(f"{task_dirs[1]}/{sample_idx}")
            prompt_tokens_2 = pd.read_csv(f"{task_dirs[1]}/{sample_idx}/prompt_tokens.csv")
        except FileNotFoundError:
            raise RuntimeError(f"Data for Sample {sample_idx} not found. Stopping.")

        longest_prompt = max(len(prompt_tokens_1), len(prompt_tokens_2))
        if longest_prompt > len_longest:
            len_longest = longest_prompt

        wanted = range(longest_prompt) if token_positions is None else token_positions
        for token_pos in wanted:
            contribs_file = f"{token_pos}.pt"

            if contribs_file in task_1:
                heads_info = mean_activity_rate_for_sample(token_pos, task_dirs[0], sample_idx, num_heads, num_layers)
                if task_pair[0] in tok_info[token_pos]:
                    for src_layer in tok_info[token_pos][task_pair[0]]:
                        for head in tok_info[token_pos][task_pair[0]][src_layer]:
                            # Take the head's mean activity
                            active_rate = heads_info[src_layer][head]["rate_active"]
                            if active_rate is not None:
                                tok_info[token_pos][task_pair[0]][src_layer][head] += active_rate
                else:
                    tok_info[token_pos][task_pair[0]] = {
                        layer: {head_key: (heads_info[layer][head_key]["rate_active"] or 0) for head_key in heads_info[layer]}
                        for layer in heads_info
                    }

            if contribs_file in task_2:
                heads_info = mean_activity_rate_for_sample(token_pos, task_dirs[1], sample_idx, num_heads, num_layers)
                if task_pair[1] in tok_info[token_pos]:
                    for src_layer in tok_info[token_pos][task_pair[1]]:
                        for head in tok_info[token_pos][task_pair[1]][src_layer]:
                            # Take the head's mean activity
                            active_rate = heads_info[src_layer][head]["rate_active"]
                            if active_rate is not None:
                                tok_info[token_pos][task_pair[1]][src_layer][head] += active_rate
                else:
                    tok_info[token_pos][task_pair[1]] = {
                        layer: {head_key: (heads_info[layer][head_key]["rate_active"] or 0) for head_key in heads_info[layer]}
                        for layer in heads_info
                    }

    if prompt_tokens_1 is None or prompt_tokens_2 is None:
        raise RuntimeError(f"Data is incomplete for k={k}.")

    for token_pos, task_dict in tok_info.items():
        for task in task_pair:
            if task not in task_dict:
                continue
            for src_layer, head_dict in task_dict[task].items():
                for head, mean_sum in head_dict.items():
                    tok_info[token_pos][task][src_layer][head] = round(mean_sum / (len(samples)), 4)

    return tok_info, prompt_tokens_1, prompt_tokens_2, len_longest


def compare_across_k_values(
        samples,
        model_dir, 
        num_heads, 
        num_layers, 
        task_pair, 
        query_tok_idx, 
        k_value_1, 
        k_value_2,
        layer_groups,
    ):
    """Make heatmap comparison graphs across k values (bar graph & heatmap)"""
    tok_info_k1, _, _, _ = mean_activity_rate_per_token(
        k=k_value_1, task_pair=task_pair, model_dir=model_dir, samples=samples, num_heads=num_heads, num_layers=num_layers,
        token_positions=[query_tok_idx],
    )
    tok_info_k2, _, _, _ = mean_activity_rate_per_token(
        k=k_value_2, task_pair=task_pair, model_dir=model_dir, samples=samples, num_heads=num_heads, num_layers=num_layers,
        token_positions=[query_tok_idx],
    )
    comparisons = {}
    for task in task_pair:
        if (
            # Only proceed if head activity was logged for the provided token position
            query_tok_idx in tok_info_k1 and task in tok_info_k1[query_tok_idx]
            and query_tok_idx in tok_info_k2 and task in tok_info_k2[query_tok_idx]
        ):
            comparisons[task] = compare_heatmaps(
                tok_info_k1[query_tok_idx][task],
                tok_info_k2[query_tok_idx][task],
                num_heads=num_heads,
                num_layers=num_layers,
            )

            group_jaccards = jaccard_by_layer_groups(
                tok_info_k1[query_tok_idx][task],
                tok_info_k2[query_tok_idx][task],
                num_heads,
                layer_groups,
            )
            print("GROUP JACCARDS:", group_jaccards)
            #all_model_comparisons[model][task] = comparisons[task]
    if comparisons:
        head_k_correlation_plot(
            comparisons,
            task_pair=[t for t in task_pair if t in comparisons],
            num_heads=num_heads,
            num_layers=num_layers,
            title=f"{model} | token_pos={query_tok_idx} | k=1 vs k=2 head correlation",
            save_path=f"{PROJECT_ROOT}/experiments/output/graphs/heads_{base_task}_{model}_k_correlation.png",
        )


def compare_across_task_pair(
        samples,
        model_dir, 
        num_heads,
        num_layers,
        task_pair, 
        query_tok_idx_t1,
        query_tok_idx_t2,
        k,
        layer_groups,
        activity_threshold,
    ):
    """
    Compare head activity for a single model and k for a single contrastive task pair.
    """
    tok_info_task_pair, _, _, _ = mean_activity_rate_per_token(
        k=k, task_pair=task_pair, model_dir=model_dir, samples=samples, num_heads=num_heads, num_layers=num_layers,
        token_positions=sorted({query_tok_idx_t1, query_tok_idx_t2}),
    )

    """comparisons = {}
    comparisons[f"{task_pair}"] = compare_heatmaps(
        tok_info_task_pair[query_tok_idx_t1][task_pair[0]],
        tok_info_task_pair[query_tok_idx_t2][task_pair[1]],
        num_heads=num_heads,
        num_layers=num_layers,
    )"""

    group_jaccards = jaccard_by_layer_groups(
        tok_info_task_pair[query_tok_idx_t1][task_pair[0]],
        tok_info_task_pair[query_tok_idx_t2][task_pair[1]],
        num_heads,
        layer_groups,
        activity_threshold,
    )
    return group_jaccards


def make_heatmaps_with_cis(model_dir, src_token_t1, src_token_t2):
    # Compute bootstrapped confidence intervals for the head activity heatmap plot
    bootstrap_src_tokens = {task_pair[0]: src_token_t1, task_pair[1]: src_token_t2}
    for bootstrap_k in [1]:
        bootstrap_results = {
            task_pair[0]: bootstrap_head_activity(
                src_token=bootstrap_src_tokens[task_pair[0]],
                task_dir=f"{model_dir}/{task_pair[0]}/k={bootstrap_k}",
                samples=samples,
                num_heads=num_heads,
                num_layers=num_layers,
            ),
            task_pair[1]: bootstrap_head_activity(
                src_token=bootstrap_src_tokens[task_pair[1]],
                task_dir=f"{model_dir}/{task_pair[1]}/k={bootstrap_k}",
                samples=samples,
                num_heads=num_heads,
                num_layers=num_layers,
            ),
        }
        tok_label = ", ".join(f"{t}={bootstrap_src_tokens[t]}" for t in task_pair)

        model_path = f"{PROJECT_ROOT}/experiments/output/graphs/{model}/"
        os.makedirs(model_path, exist_ok=True)

        head_activity_ci_heatmap(
            bootstrap_results,
            task_pair=task_pair,
            num_heads=num_heads,
            num_layers=num_layers,
            token_positions=bootstrap_src_tokens,
            title=f"token_pos: {tok_label} | k={bootstrap_k} | bootstrapped CIs + variance test",
            save_path=f"{model_path}/{base_task}_{model}_bootstrap_k{bootstrap_k}_tok_{tok_label}.png",
        )
        pvalue_summary_table(
            bootstrap_results,
            task_pair=task_pair,
            num_heads=num_heads,
            num_layers=num_layers,
            token_positions=bootstrap_src_tokens,
            title=f"token_pos: {tok_label} | k={bootstrap_k} | p-value summary",
            save_path=f"{model_path}/{base_task}_{model}_bootstrap_k{bootstrap_k}_tok_{tok_label}_k{bootstrap_k}_pvalue_table.png",
        )

# Choose a task pair
task_idx = 1
base_task = ["adjectives", "animals"][task_idx]
task_pair = [
    ["adjectives_adj_comp", "adjectives_adj_ant"], 
    ["animals_anim_color", "animals_can_fly"],
][task_idx]


models = [
    # model_name, num_heads, num_layers
    #"olmo-1b", 
    #"olmo-1b-sft", 
    #"olmo-1b-dpo",
    #("pythia-70m", 8, 6),
    #("pythia-70m-sft", 8, 6),
    ("pythia-160m", 12, 12),
    ("pythia-160m-sft", 12, 12),
    #("pythia-410m", 16, 24),
    #("pythia-410m-sft", 16, 24),
]

all_model_comparisons = {model: {} for model in models}

samples = [i for i in range(100)]

for model, num_heads, num_layers in models:
    print("MODEL:", model)
    model_dir = f"{PROJECT_ROOT}/experiments/output/path_analysis/{model}"

    # pythia-410m & sft
    """layer_groups = {
        "layers_0-5":   [0, 6],
        "layers_6-15":   [6, 16],
        "layers_16-23":   [16, 23],
        f"layers_{num_layers - 2}-{num_layers - 1}":     [num_layers - 2, num_layers - 1],
        "all-layers":   [0, num_layers - 1],
    }"""

    # pythia-160m & sft
    layer_groups = {
        "layers_0-3":   [0, 4],
        "layers_6-15":   [4, 7],
        "layers_16-23":   [7, 11],
        f"layers_{num_layers - 2}-{num_layers - 1}":     [num_layers - 2, num_layers - 1],
        "all-layers":   [0, num_layers - 1],
    }

    make_heatmaps_with_cis(model_dir, config.args.query_tok_t1, config.args.query_tok_t2)
    jaccard_sim = compare_across_task_pair(
        samples,
        model_dir, 
        num_heads, 
        num_layers,
        task_pair,
        config.args.query_tok_t1,
        config.args.query_tok_t2,
        config.args.k_value_1,
        layer_groups,
        activity_threshold=config.args.jaccard_th,
    )
    print("JACCARD SIM:", jaccard_sim)

    if config.args.k_value_1 and config.args.k_value_2:
        compare_across_k_values(
            samples,
            model_dir, 
            num_heads, 
            num_layers,
            task_pair,
            config.args.query_tok_t1,
            config.args.k_value_1, 
            config.args.k_value_2,
            layer_groups,
        )
    

"""# Generate one LaTeX table per task. Rows = models
for task in task_pair:
    task_comparisons = {
        model: all_model_comparisons[model][task]
        for model in models
        if task in all_model_comparisons[model]
    }
    if task_comparisons:
        comparisons_to_latex(
            task_comparisons,
            models=[m for m in models if m in task_comparisons],
            task=task,
            num_heads=num_heads,
            num_layers=num_layers,
            save_path=f"{PROJECT_ROOT}/experiments/output/tables/{base_task}_{task}_comparison.tex",
        )"""