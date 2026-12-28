"""
Comparison across subtasks, model is fixed:

CUDA_LAUNCH_BLOCKING=1 "$VENV_PYTHON" "$BASE_PATH/functional_comparison.py" --model_idx 29 --task "adjectives" --src_token_t1 10 --src_token_t2 9 --start_layer 9 --end_layer 11 --k 1 --num_samples 100

Comparison across models, task is fixed:

CUDA_LAUNCH_BLOCKING=1 "$VENV_PYTHON" "$BASE_PATH/functional_comparison.py" --model_idx 0 --comparison_models 29 36 --comparison_axis "model" --task "adjectives" --subtask "adj_comp" --src_token_t1 10 --src_token_t2 10 --start_layer 9 --end_layer 11 --k 1 --num_samples 10

"""


import gc
import os
import sys
from collections import defaultdict
from timeit import default_timer as timer

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src import PROJECT_ROOT, SCRATCH_ROOT, config
from src.data.load_datasets import InferenceDataset, load_task
from src.graph_utils import make_scatter
from src.path_analysis.path_similarity import get_similarity_between_paths

# Required by nnsight
sys.setrecursionlimit(10000)

# Full determinism for GPU calculations
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)
torch.set_grad_enabled(False)

from src.device import empty_cache
from src.path_analysis.attn_tracer import (
    compute_path_transformation_matrix,
    compute_path_transformation_vector,
    get_attn_paths,
    get_model_for_paths,
)
from src.utils import setup_model

start_time = timer()

# Compute transformation matrices and get similarity
# Choose one src_token and iterate over n_samples
n_samples = config.args.num_samples
paths_src_token_t1 = config.args.src_token_t1
paths_src_token_t2 = config.args.src_token_t2
start_layer_m1 = config.args.start_layer_m1
end_layer_m1 = config.args.end_layer_m1
start_layer_m2 = config.args.start_layer_m2
end_layer_m2 = config.args.end_layer_m2


subtask_dict = {
        "adjectives": ["adj_comp", "adj_ant"],
        "animals": ["anim_color", "can_fly"]
    }
subtasks = subtask_dict[config.args.task]

# When the subtask is fixed, we want to extract the needed task from filtered_paths
subtask_to_idx = {
    "adj_comp": 0,
    "adj_ant": 1,
    "anim_color": 0,
    "can_fly": 1
}

to_file = defaultdict(list)
to_file = {
    "models": [config.args.comparison_models if config.args.comparison_models else config.short_name],
    "subtask": [config.args.subtask if config.args.subtask else None],
    "src_token_model1": [paths_src_token_t1],
    "src_token_model2": [paths_src_token_t2],
    "start_layer_m1": [start_layer_m1],
    "end_layer_m1": [end_layer_m1],
    "start_layer_m2": [start_layer_m2],
    "end_layer_m2": [end_layer_m2],
    "num_samples": [n_samples],
    "top_k_paths": ["all" if config.args.top_paths_k is None else config.args.top_paths_k],
    "subspace_method": [config.args.subspace_method],
    }


if config.args.comparison_axis == "task":
    # Compare one model across two tasks

    out_dir = f"{PROJECT_ROOT}/output/functional_comparison/"
    os.makedirs(out_dir, exist_ok=True)

    out_file = f"path_similarities_{config.args.task}.csv"
    res_obj = f"res_avg_{config.short_name}_{config.args.task}_{n_samples}.pt"

    full_out_path = out_dir + out_file
    res_avg_path = out_dir + res_obj

    if out_file in os.listdir(out_dir):
        header = False
    else:
        header = True

    # Gather saved path data for contrastive tasks from n individual samples
    # Be flexible with which samples exist in the folders; what matters is n_samples, not the specific samples
    print("N SAMPLES:", n_samples)
    task = config.args.task
    saved_sample_dir = f"{SCRATCH_ROOT}/experiments/output/path_analysis/{config.short_name}/{task}/"
    print("SEARCHING IN DIR:", saved_sample_dir)
    saved_files = [f for f in os.listdir(saved_sample_dir) if ".pt" in f]
    saved_files = sorted(saved_files, key=lambda name: int(name.replace(f"{task}_", "").replace("sample_", "").replace("_paths.pt", "")))
    print("SAVED FILES:", saved_files)

    selected_files = np.random.choice(saved_files, n_samples, replace=False)
    print("SELECTION:", selected_files)
    selected_idxs = [int(fname.replace(f"{task}_", "").replace("sample_", "").replace("_paths.pt", "")) for fname in selected_files]

    selected_samples = {int(idx): file for idx, file in zip(selected_idxs, selected_files)}
    print("SELECTED SAMPLES:", selected_samples)

    # But track the exact indices of these samples for proper data loading
    res_avg = defaultdict(list)

    model_base = config.model_base


elif config.args.comparison_axis == "model":
    # Compare two models across one task

    out_dir = f"{PROJECT_ROOT}/output/functional_comparison/"
    os.makedirs(out_dir, exist_ok=True)

    out_file = f"path_similarities_{config.args.task}.csv"
    res_obj = f"res_avg_{config.args.comparison_models}_{config.args.task}_{n_samples}.pt"

    full_out_path = out_dir + out_file
    res_avg_path = out_dir + res_obj

    if out_file in os.listdir(out_dir):
        header = False
    else:
        header = True


    # Gather saved path data for contrastive models from n individual samples
    selected_samples_per_model = {}

    sample_selection_indices = np.random.choice(
        list(range(config.args.num_samples)), # TODO: 100 is how many samples we did the path analysis for, but this can vary
        n_samples, 
        replace=False,
    )

    for model_idx in config.args.comparison_models:
        print("MODEL IDX:", model_idx, type(model_idx))
        # Load model info separately for each
        model_info = config.all_models[model_idx]
        short_name = model_info[1]
        model_base = model_info[3]  # TODO: assume it is identical for both models for now

        # Be flexible with which samples exist in the folders; what matters is n_samples, not the specific samples
        print("N SAMPLES:", n_samples)
        task = config.args.task
        saved_sample_dir = f"{SCRATCH_ROOT}/experiments/output/path_analysis/{short_name}/{task}/"
        print("SEARCHING IN DIR:", saved_sample_dir)
        saved_files = [f for f in os.listdir(saved_sample_dir) if ".pt" in f]
        saved_files = sorted(saved_files, key=lambda name: int(name.replace(f"{task}_", "").replace("sample_", "").replace("_paths.pt", "")))

        # Select from the shared list of chosen indices
        selected_files = [saved_files[i] for i in sample_selection_indices]
        print("SELECTION:", selected_files)
        selected_idxs = [int(fname.replace(f"{task}_", "").replace("sample_", "").replace("_paths.pt", "")) for fname in selected_files]

        selected_samples = {int(idx): file for idx, file in zip(selected_idxs, selected_files)}
        print("SELECTED SAMPLES:", selected_samples)
        selected_samples_per_model[model_idx] = selected_samples

        # But track the exact indices of these samples for proper data loading
        res_avg = defaultdict(list)

comparison_pair = []

def new_per_sample_data():
    # Each field holds one entry per sample, so entry i of item A is paired with entry i of item B
    return {
        'paths': [],
        'hidden_size': [],
        'mlp_transformations': [],
        's_attn_all': [],
        's_ff_all': [],
    }

def append_sample_data(per_sample_data, paths, model_data):
    per_sample_data["paths"].append(paths)
    per_sample_data["hidden_size"].append(model_data['hidden_size'])
    per_sample_data["mlp_transformations"].append(model_data['mlp_transformations'])
    per_sample_data["s_attn_all"].append(model_data['s_attn_all'])
    per_sample_data["s_ff_all"].append(model_data.get('s_ff_all', {}))

def compile_topk_paths_from_token_files_old(subtask_dir, k=None, token_idx=None):
    """
    Combine the top_k-ranking paths from individual DataFrame files saved as .pt in a single directory
    Returns: a DataFrame containing the top-k paths across all tokens in the directory, or for a specific token_idx
    """
    path_files = [f for f in os.listdir(subtask_dir) if ".pt" in f]
    if token_idx:
        # Prepend subtask_dir after filtering to prevent overmatching of token_idx to a part of subtask_dir
        path_files = [f"{subtask_dir}/{filename}" for filename in path_files if f"{token_idx}" in filename]

    all_top_paths = pd.DataFrame()

    for file in path_files:
        token_paths: pd.DataFrame = torch.load(file, weights_only=False)
        ranks = token_paths["rank_of_target"]
        top_k_paths = ranks.sort_values()[0:k]
        print(ranks)
        print(top_k_paths)
        top_k_paths = token_paths.iloc[top_k_paths.index]
        all_top_paths = pd.concat([all_top_paths, top_k_paths], ignore_index=True)

    print("ALL TOP PATHS:", all_top_paths)
    return all_top_paths

def compile_topk_paths_from_token_files(subtask_dir, k=None, token_idx=None):
    """
    Load the top-k ranking paths (lowest rank_of_target) from the per-token {token_idx}.pt files.
    Returns: {src_token: [path, ...]}, with up to k paths per token
    """
    if token_idx is not None:
        path_files = [f"{token_idx}.pt"]
    else:
        path_files = [f for f in os.listdir(subtask_dir) if f.endswith(".pt")]

    top_paths = {}
    for filename in path_files:
        token_paths = torch.load(f"{subtask_dir}/{filename}", weights_only=False)
        top_k = token_paths.sort_values("rank_of_target").head(len(token_paths) if k is None else k)
        top_paths[int(filename.removesuffix(".pt"))] = top_k["path"].tolist()
    return top_paths

if config.args.comparison_axis == "task":
    # One entry per subtask; each holds per-sample data
    comparison_pair = [new_per_sample_data() for _ in subtasks]
    # Model is fixed, compare across tasks
    model_path = config.model_name
    print("Model:", model_path)
    model, tokenizer = setup_model(model_path)
    
    if "pythia" in config.short_name:
        layers = model.gpt_neox.layers
    else:
        layers = model.model.layers

    for sample_idx in tqdm(selected_samples):
        for subtask_idx in range(len(subtasks)):
            subtask = subtasks[subtask_idx]
            print("Subtask:", subtask)

            # Load prompt for the sample
            task_data = load_task(
                task, 
                subtask, 
                tokenizer,
            )
            task_samples, task_instruction = (
                task_data.load_test(),
                task_data.instruction_prompt
            )
            task_samples = InferenceDataset(task_samples)
            sample_idx = config.args.tracing_sample_idx
            prompt, answer, _, _ = task_samples[sample_idx]
            #print(f"Prompt:'{prompt}'\nAnswer:'{answer}'")
            
            subtask_start_pos = [config.args.src_token_t1, config.args.src_token_t2]
            start_pos = subtask_start_pos[subtask_idx]
            end_pos = config.args.end_pos

            enc = tokenizer(prompt, return_tensors="pt")
            tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())

            attn_paths = get_attn_paths(
                model, 
                prompt, 
                tokens, 
                config.args.k, 
                start_pos, 
                end_pos,
            )

            total_paths = sum(len(paths) for paths in attn_paths.values())
            #print(f"Found {total_paths} paths from position {start_pos}")
            #for src_token, paths in attn_paths.items():
            #    print(f"  Token {src_token} ('{tokens[src_token]}'): {len(paths)} paths")

            model_data = get_model_for_paths(model, prompt, attn_paths, start_pos)
            
            # We skip the path filtering process here because we already did it in run.py
            # Now we just need to load the saved files
            # The .pt file contains a list of len=2 (=len(subtasks)). Input each item in the list into comparison_pair separately.
            filtered_paths = torch.load(f"{saved_sample_dir}/{task}_sample_{sample_idx}_paths.pt", weights_only=False)
            print("FILTERED PATHS:", f"{saved_sample_dir}/{task}_sample_{sample_idx}_paths.pt")
            fig_savepath = f"{saved_sample_dir}/path_sim.png"
            append_sample_data(comparison_pair[subtask_idx], filtered_paths[subtask_idx], model_data)
            del model_data
            gc.collect()
            empty_cache()
    
elif config.args.comparison_axis == "model":
        # Task is fixed -  compare across models, i.e. base vs SFT
        # Each model is split across all visible GPUs
        task = config.args.task
        subtask = config.args.subtask
        subtask_idx = subtask_to_idx[subtask]
        print("Task:", task)
        print("Subtask:", subtask)
        model_count = 0

        models_layers = []
        loaded_models = []
        
        for model_idx in config.args.comparison_models:
            print("MODEL IDX:", model_idx, model_count)
            model_selected_samples = selected_samples_per_model[model_idx]
            src_tokens = [
                config.args.src_token_t1,
                config.args.src_token_t2,
            ]

            per_model_data = new_per_sample_data()

            # Load model info separately for each
            model_info = config.all_models[model_idx]
            model_path = model_info[0]
            short_name = model_info[1]
            n_layers = model_info[2]
            model_base = model_info[3]

            print("Model:", model_path)
            model, tokenizer = setup_model(model_path)
            loaded_models.append(model)

            if "pythia" in short_name:
                layers = model.gpt_neox.layers
            else:
                layers = model.model.layers
            models_layers.append(layers)

            # Load task
            # Load prompt for the sample
            task_data = load_task(
                task, 
                subtask, 
                tokenizer, 
                custom_num_samples="all",  # load all samples
            )
            task_samples, task_instruction = (
                task_data.load_test(),
                task_data.instruction_prompt
            )
            task_samples = InferenceDataset(task_samples)

            for sample_idx in tqdm(model_selected_samples):
                prompt, answer, _, _ = task_samples[sample_idx]
                #print(f"Prompt:'{prompt}'\nAnswer:'{answer}'")
                
                subtask_start_pos = [config.args.src_token_t1, config.args.src_token_t2]
                start_pos = subtask_start_pos[model_count]
                end_pos = config.args.end_pos

                enc = tokenizer(prompt, return_tensors="pt")
                tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())

                attn_paths = get_attn_paths(
                    model, 
                    prompt, 
                    tokens, 
                    config.args.k, 
                    start_pos, 
                    end_pos,
                )

                total_paths = sum(len(paths) for paths in attn_paths.values())
                #print(f"Found {total_paths} paths from position {start_pos}")
                #for src_token, paths in attn_paths.items():
                #    print(f"  Token {src_token} ('{tokens[src_token]}'): {len(paths)} paths")

                #print("\nCollecting model data for paths...")
                model_data = get_model_for_paths(model, prompt, attn_paths, start_pos)

                # We skip the path filtering process here because we already did it in run.py
                # Now we just need to load the saved files
                

                if config.args.topk_paths_only:
                    # We take from the individual {sample_idx}.pt files
                    paths_dir = f"{SCRATCH_ROOT}/experiments/output/path_analysis/{short_name}/{task}_{subtask}/k={config.args.k}/{sample_idx}"
                    fig_savepath = f"{paths_dir}/path_sim.png"
                    #print("PATHS DIR:", paths_dir)
                    filtered_paths: list = compile_topk_paths_from_token_files(
                        subtask_dir=paths_dir,
                        token_idx=src_tokens[model_count],
                        k=config.args.top_paths_k,
                    )
                    append_sample_data(per_model_data, filtered_paths, model_data)
                else: 
                    # We take from the combined {subtask}.pt files
                    # The .pt file contains a list of len=2 (=len(subtasks)). 
                    # Input each item in the list into comparison_pair separately.
                    paths_dir = f"{SCRATCH_ROOT}/experiments/output/path_analysis/{short_name}/{task}/"
                    filtered_paths: list = torch.load(f"{paths_dir}/{task}_sample_{sample_idx}_paths.pt", weights_only=False)
                    print("FILTERED PATHS:", f"{paths_dir}/{task}_sample_{sample_idx}_paths.pt")
                    fig_savepath = f"{paths_dir}/path_sim.png"
                    # The filtered_paths dict is natively saved as [subtask1, subtask2]
                    # We need to index to get the subtask we want
                    append_sample_data(per_model_data, filtered_paths[subtask_idx], model_data)

                del model_data
                gc.collect()
                empty_cache()
            comparison_pair.append(per_model_data)
            model_count += 1

print(f"Begin computing path transformation similarity at src_token 1 {paths_src_token_t1} and src_token 2 {paths_src_token_t2}")

print("COMPARISON PAIR:", len(comparison_pair))

if config.args.comparison_axis == "model":
    layers_A = models_layers[0]
    layers_B = models_layers[1]
else:
    layers_A = layers
    layers_B = None

def sample_slice(per_sample_data, i):
    # Pick out sample i from each per-sample field
    return {key: vals[i] for key, vals in per_sample_data.items()}

# Pair sample i of comparison item A with sample i of comparison item B
n_pairs = min(len(comparison_pair[0]["paths"]), len(comparison_pair[1]["paths"]))
if n_pairs == 0:
    print("Warning: No high-ranking paths found for either comparison item. Can't compute similarity.")

for i in range(n_pairs):
    data_A = sample_slice(comparison_pair[0], i)
    data_B = sample_slice(comparison_pair[1], i)

    if paths_src_token_t1 not in data_A["paths"] or paths_src_token_t2 not in data_B["paths"]:
        print(f"Warning (sample pair {i}): one of src_token 1 {paths_src_token_t1} or src_token 2 {paths_src_token_t2} (or both) has no high-ranking paths.")
        print("Tokens for Comparison Item 1:", data_A["paths"].keys())
        print("Tokens for Comparison Item 2:", data_B["paths"].keys())
        continue

    res_dict = get_similarity_between_paths(
        data_t1=data_A,
        data_t2=data_B,
        src_token_t1=paths_src_token_t1,
        src_token_t2=paths_src_token_t2,
        fig_savepath=fig_savepath,
        model_base=model_base,
        layers_A=layers_A,
        layers_B=layers_B,
        batch_size=5000,
        start_layer_m1=start_layer_m1,
        end_layer_m1=end_layer_m1,
        start_layer_m2=start_layer_m2,
        end_layer_m2=end_layer_m2,
        subspace_method=config.args.subspace_method,
        sketch_seed=config.args.sketch_seed,
        )
    for key, val in res_dict.items():
        res_avg[key].append(val)

torch.save(res_avg, res_avg_path)
print(f"Saved res_avg to {res_avg_path}.")

# Remove extra enclosing dimension from each tensor
for idx in range(len(res_avg['singular_values'])):
    res_avg['singular_values'][idx] = res_avg['singular_values'][idx][0]

# Get the average across all samples
for key in res_avg:
    if key != "ranks":
        # Samples have different numbers of paths, so average within each sample first,
        # then across samples (each sample weighted equally)
        res_avg[key] = torch.stack([torch.mean(val) for val in res_avg[key]])
        res_avg[key] = torch.mean(res_avg[key])
        to_file[key] = [res_avg[key].item()]
    if key == "ranks":
        to_file["ranks"] = [str(res_avg["ranks"][0])]

print("RES AVG:", res_avg)
print("TO FILE:", to_file)

final_df = pd.DataFrame(to_file, columns=to_file.keys())
existing_cols = None if header else list(pd.read_csv(full_out_path, nrows=0).columns)
if existing_cols is None or existing_cols == list(final_df.columns):
    final_df.to_csv(full_out_path, sep=",", mode='a', header=header, index=False)
else:
    # Columns changed (e.g. a new column was added): rewrite the file with the union of columns
    # so old rows aren't misaligned. Missing values in old rows are left empty.
    print(f"Column mismatch with existing {full_out_path}; rewriting with merged columns.")
    old_df = pd.read_csv(full_out_path)
    merged_df = pd.concat([old_df, final_df], ignore_index=True)
    # Use the current column order so later runs can append without rewriting again
    col_order = list(final_df.columns) + [c for c in old_df.columns if c not in final_df.columns]
    merged_df[col_order].to_csv(full_out_path, sep=",", index=False)

print(f"Results written to {full_out_path}.")

end_time = timer()

print("Execution time:", end_time - start_time)