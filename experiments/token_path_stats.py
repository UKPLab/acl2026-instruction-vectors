"""
Script for graphing the high-rank path contributions per token position.
(Figure 4 of our paper)
"""

import os
from collections import defaultdict

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

size = "1b"
models = [
    f"olmo-{size}-dpo" , 
    #f"olmo-{size}-sft", 
    f"olmo-{size}"
    ]

samples = [i for i in range(0,100)]

tasks = [
    "adjectives_adj_comp", 
    "adjectives_adj_ant",
    #"animals_anim_color", 
    #"animals_can_fly"
]

t_inst_per_task = {
    "adjectives_adj_comp": 8, 
    "adjectives_adj_ant": 8,
    #"animals_anim_color": 10, 
    #"animals_can_fly": 19,
}

xlim_per_task = {
    "adjectives_adj_comp": (6, 17), 
    "adjectives_adj_ant": (6, 17),
    "animals_anim_color": (6, 18), 
    "animals_can_fly": (6, 28),
}

num_tasks = 4
tok_info = defaultdict(dict)
graph_file_s = f"/Users/irina/Documents/0_UKP/arxiv2026-instruction-vectors/experiments/output/graphs/paths_count_{size}_fraction_k=3.png"
num_tokens = 30

k=3


# data per model
# 'task': (model_1, model_2, model_3)
high_ranking_path_counts = {
    'adjectives_adj_comp': [],
    'adjectives_adj_ant': [],
    #'animals_anim_color': [],
    #'animals_can_fly': [],
}

total_path_counts = {
    'adjectives_adj_comp': [],
    'adjectives_adj_ant': [],
    #'animals_anim_color': [],
    #'animals_can_fly': [],
}

for model in models:
    print("Model:", model)
    model_dir = f"/Users/irina/Documents/0_UKP/arxiv2026-instruction-vectors/experiments/output/path_analysis/{model}"

    for task in tasks:
        print("Task:", task)
        
        num_completed_samples = 0
        token_stats_t1 = [0] * num_tokens
        total_token_stats = [0] * num_tokens

        for sample_idx in tqdm(samples):
            # Check that the folder isn't empty (i.e. the task was done for this sample)
            try:
                task_1 = os.listdir(f"{model_dir}/{task}/k={k}/{sample_idx}")
                
                prompt_tokens_1 = pd.read_csv(f"{model_dir}/{task}/k={k}/{sample_idx}/prompt_tokens.csv")
                decoded_1 = [prompt_tokens_1["decoded"][idx].replace("Ġ", "") for idx in range(len(prompt_tokens_1))]
                num_completed_samples += 1
            except FileNotFoundError:
                continue

            # Accumulate total paths per token position
            total_df = pd.read_csv(f"/Users/irina/Documents/0_UKP/arxiv2026-instruction-vectors/experiments/output/path_analysis/{model}/{task}/k={k}/{sample_idx}/total_paths_per_tok.csv", index_col=0)
            for col in total_df.columns:
                token_pos = int(col)
                if token_pos < num_tokens:
                    total_token_stats[token_pos] += total_df[col].iloc[0]

            # Now check the output files for this sample
            # Some token positions might have high-ranking paths and others won't - this is ok
            for token_pos in range(num_tokens):

                # Does this token_pos have a file in the task?
                contribs_file = f"{model}_path_logit_contribs_{token_pos}.csv"
                if contribs_file in task_1:
                    df = pd.read_csv(f"{model_dir}/{task}/k={k}/{sample_idx}/{contribs_file}")
                    num_paths = len(df)
                    token_stats_t1[token_pos] += num_paths

        # Normalize the sums according to the number of samples completed
        print("# Completed samples:", num_completed_samples)
        total_high_ranking = sum(token_stats_t1)
        for tok_idx in range(len(token_stats_t1)):
            token_stats_t1[tok_idx] = token_stats_t1[tok_idx] / total_high_ranking if total_high_ranking != 0 else 0
            total_token_stats[tok_idx] = total_token_stats[tok_idx] / num_completed_samples

        high_ranking_path_counts[task].append(token_stats_t1)
        #total_path_counts[task].append(total_token_stats)
        

cmap = mpl.colormaps['cool']
colors = [
    "#00CA98",
    #"#8095ff",
    "#99eae9",
]

x = np.arange(num_tokens)  # token positions
multiplier = 0

items = list(high_ranking_path_counts.items())

fig = plt.figure(figsize=(3 * num_tasks, 5))
spec = fig.add_gridspec(ncols=3, nrows=2)

ax1 = fig.add_subplot(spec[1, :])
ax00 = fig.add_subplot(spec[0, 0], sharey=ax1)
ax01 = fig.add_subplot(spec[0, 1], sharey=ax1)
ax02 = fig.add_subplot(spec[0, 2], sharey=ax1)


axs = [ax00, ax01, ax02, ax1]

width = 0.8 / len(items[0][1])  # fit all models within one token slot

for ax, (task, models_scores) in zip(axs, items):
    x_lims = xlim_per_task[task]

    for model_idx, scores in enumerate(models_scores):
        offset = (model_idx - (len(models_scores) - 1) / 2) * width

        """ax.bar(
            x + offset,
            total_path_counts[task][model_idx],
            width,
            color="gray",
            linewidth=0.2, edgecolor="black",
            alpha=0.25,
            zorder=0,
        )"""

        rects = ax.bar(
            x + offset,
            scores,
            width,
            label=f"{models[model_idx]}",
            color = colors[model_idx],
            linewidth=0.2, edgecolor="black",
            zorder=1,
        )
    
    x_lims = xlim_per_task[task]
    ax.set_xticks(x)
    ax.set_xlim(x_lims[0] + 0.5, x_lims[1] - 0.5)

    ax.get_xticklabels()[t_inst_per_task[task]].set_color("blue")
    ax.set_xlabel("Token position")
    #ax.set_yscale('log', base=10)
    ax.set_title(task)
    ax.legend(fontsize=8)
    

axs[0].set_ylabel("Fraction of high-ranking paths")
axs[3].set_ylabel("Fraction of high-ranking paths")
fig.tight_layout()
plt.savefig(graph_file_s, dpi=200)
