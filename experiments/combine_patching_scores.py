"""
Combine patching scores spread across multiple experiment runs for a specified task.

Assumes that the task directory contains subdirectories for individual experiment runs
where each run saved a dictionary of scores for a subset of task samples.

The script combines the partitioned dictionaries into one dictionary for all num_samples.
Return the normalized scores (divided over num_samples)

Sample command:
uv run python -m experiments.combine_patching_scores --model_idx 35 --task "implicatures" --comparison "pt-it"

uv run python -m experiments.combine_patching_scores  --base_patching --model_idx 28 --task "snarks" --comparison "pt-to"
"""

import os
from collections import defaultdict
from typing import Dict

import numpy as np
import torch

from src import PROJECT_ROOT, config

setting = "rank"     # ['logit_contribs', 'rank']
token_pos = "pos0"   # ['pos0', 'pos1']

base_patching = "base_patching/" if config.args.base_patching else ""

model = config.short_name
task = config.args.task
scores_dir = f"{PROJECT_ROOT}/experiments/output/patching_scores/{base_patching}{model}/{task}"
folders = [
    f"{scores_dir}/{name}" for name in os.listdir(scores_dir) 
    if os.path.isdir(f"{scores_dir}/{name}")
    and name != "combined_scores"
]

output_dir = f"{scores_dir}/combined_scores"

scores_all_samples = defaultdict(list)
num_samples_per_folder = []

for folder in folders:
    files = os.listdir(folder)
    if len(files) == 0:
        print("Folder empty. Skipping.")
        continue

    target_file = f"{folder}/unnorm_{setting}_{config.args.comparison}-{token_pos}.pt"
    target_info: Dict = torch.load(target_file, weights_only=False)

    for patching_combination in target_info:
        scores_list = target_info[patching_combination]
        if isinstance(scores_list, list):
            scores_all_samples[patching_combination] = scores_all_samples[patching_combination] + scores_list
            if not base_patching:
                num_samples_this_folder = len(scores_list)  # messy but works, since all lists are of equal length
            else:
                num_samples_per_folder = "n/a for base patching"
        else:
            scores_all_samples[patching_combination] = np.nan


if not base_patching:
    print("Total available samples:\t", np.sum(num_samples_per_folder))
    print("Total samples in combined dict:\t", len(scores_all_samples[(0,0)]))
    print("All samples gathered?\t", len(scores_all_samples[(0,0)]) == np.sum(num_samples_per_folder))

normalized_scores = {
    patching_combination: np.mean(scores_all_samples[patching_combination]) 
    for patching_combination in scores_all_samples
}

if not base_patching:
    print(f"Len unnormalized dict: {len(scores_all_samples)} keys, {len(scores_all_samples[(0,0)])} samples per key")
    print(f"Len normalized dict: {len(normalized_scores)} keys")

os.makedirs(output_dir, exist_ok=True)
torch.save(normalized_scores, f"{output_dir}/mean_{setting}_{config.args.comparison}-{token_pos}.pt")



