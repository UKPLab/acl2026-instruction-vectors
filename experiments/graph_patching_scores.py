"""
Script for graphing results of standard multilayer patching experiments (target model -> target model)
and for base patching experiments (donor model -> target model). 

The following graph types are produced:

Standard patching: A heatmap that shows scores over all possible 2-layer combinations.
Base patching: A bargraph that shows scores for specific chosen combinations of 2+ layers.

Sample standard patching command: 
uv run python -m experiments.graph_patching_scores --model_group "pythia-1b" --tasks "contrastive" --scores_type "rank" --comparison "pt-to"

Sample base patching command:
uv run python -m experiments.graph_patching_scores --base_patching --model_list "pythia-70m" "pythia-410m" --tasks "contrastive" --scores_type "rank" --comparison "pt-to"


TODO: 
- Fix the issue where base patching requires only 2 models, not all 3 from the models dict
"""

import os

import torch

from src import PROJECT_ROOT, config
from src.graph_utils import graph_custom_tuple_scores, make_mlp_heatmap


def load_and_merge_scores(dir, model, subtask, setting_name):
    path = f"{dir}/{model}/{subtask}"
    two_layer_file = f"{path}/combined_scores/{setting_name}-pos0.pt"
    scores_dict = torch.load(two_layer_file, weights_only=False)

    # If there are separate files for 1-LP scores, merge these into the 2LP dicts
    one_layer_file = f"{path}/1_layer_{setting_name}-pos0.pt"
    if os.path.exists(one_layer_file):
        one_layer_scores = torch.load(one_layer_file, weights_only=False)
        for key in one_layer_scores:
            # Basic check of the one-layer tuples
            if key[0] == key[1]:
                scores_dict[key] = one_layer_scores[key]

    return scores_dict

if config.args.base_patching:
    files_path = f"{PROJECT_ROOT}/experiments/output/patching_scores/base_patching"
    graph_type = "base_patching"
else:
    files_path = f"{PROJECT_ROOT}/experiments/output/patching_scores"
    graph_type = "heatmap"

task_list = {
    "contrastive": ["adj_ant", "adj_comp", "anim_color", "can_fly"],
    "bigbench": ["metaphor_boolean", "implicatures", "object_counting", "snarks"],
}
task_display_names = {
    "contrastive": [
        "adjective: antonym", 
        "adjective: comparative",
        "animal: color",
        "animal: can_fly",
    ],
    "bigbench": [
        "metaphor_boolean",
        "implicatures",
        "object_counting",
        "snarks",
    ]
}
tasks = task_list[config.args.tasks]
task_names = task_display_names[config.args.tasks]

models_list = {
    "olmo-1b": [
        "olmo-1b-dpo",
        "olmo-1b-sft",
        "olmo-1b",
    ],
    "olmo-7b": [
        "olmo-7b-dpo",
        "olmo-7b-sft",
        "olmo-7b",
    ],
    "olmo3-7b": [
        "olmo3-7bi-dpo",
        "olmo3-7bi-sft",
        "olmo3-7b",
    ],
    "pythia-70m": [
        "pythia-70m",
        "pythia-70m-sft",
    ],
    "pythia-160m": [
        "pythia-160m",
        "pythia-160m-sft",
    ],
    "pythia-410m": [
        "pythia-410m",
        "pythia-410m-sft",
    ],
    "pythia-1b": [
        "pythia-1b",
        "pythia-1b-sft",
    ]

}
model_layers = {
    "olmo-1b": 16,
    "olmo-7b": 32,
    "olmo3-7b": 32,
    "pythia-70m": 6,
    "pythia-160m": 12,
    "pythia-410m": 24,
    "pythia-1b": 16,
}

if config.args.base_patching:
    models = config.args.model_list
    graph_model_name = "-".join(config.args.model_list)
else:
    models = models_list[config.args.model_group]
    num_layers = model_layers[config.args.model_group]
    graph_model_name = config.args.model_group


settings = { 
    "logits": f"mean_logit_contribs_{config.args.comparison}", 
    "rank": f"mean_rank_{config.args.comparison}",
}
setting = settings[config.args.scores_type]


scores_m1 = [load_and_merge_scores(files_path, models[0], subtask, setting) for subtask in tasks]
scores_m2 = [load_and_merge_scores(files_path, models[1], subtask, setting) for subtask in tasks]
scores_m3 = [load_and_merge_scores(files_path, models[2], subtask, setting) for subtask in tasks]
scores_m4 = [load_and_merge_scores(files_path, models[3], subtask, setting) for subtask in tasks]

scores = [
    scores_m1, 
    scores_m2, 
    scores_m3,
    scores_m4,
]

save_path_prefix = f"{PROJECT_ROOT}/experiments/output/graphs/activation_patching"
suffix = "-normed" if config.args.normalize else ""
save_name = f"{save_path_prefix}/{graph_model_name}-{config.args.tasks}-{config.args.scores_type}-{config.args.comparison}{suffix}.pdf"

if graph_type == "heatmap":
    graph = make_mlp_heatmap(
            scores,
            save_path=save_name,
            num_layers=num_layers,
            task_names=task_names,
            num_tasks=len(task_names),
            model_names=models,
            transpose_axis=False,
            colormap='viridis',
            normalize=config.args.normalize,
            )
elif graph_type == "base_patching":
    graph = graph_custom_tuple_scores(
    scores,
    save_path=save_name,
    task_names=task_names,
    model_names=models,
    )