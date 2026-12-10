"""
Comparison across subtasks, model is fixed:

CUDA_LAUNCH_BLOCKING=1 "$VENV_PYTHON" "$BASE_PATH/functional_comparison.py" --model_idx 29 --task "adjectives" --src_token_t1 10 --src_token_t2 9 --start_layer 9 --end_layer 11 --k 1 --num_samples 100

Comparison across models, task is fixed:

CUDA_LAUNCH_BLOCKING=1 "$VENV_PYTHON" "$BASE_PATH/functional_comparison.py" --model_idx 0 --comparison_models 29 36 --comparison_axis "model" --task "adjectives" --subtask "adj_comp" --src_token_t1 10 --src_token_t2 10 --start_layer 9 --end_layer 11 --k 1 --num_samples 10

"""


from collections import defaultdict
from timeit import default_timer as timer
import gc
from src import PROJECT_ROOT, SCRATCH_ROOT, config
from src.graph_utils import make_scatter
from src.data.load_datasets import load_task, InferenceDataset
import numpy as np
import os
import pandas as pd
import sys
import torch
from src.path_analysis.path_similarity import get_similarity_between_paths

# Required by nnsight
sys.setrecursionlimit(10000)

# Full determinism for GPU calculations
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)
torch.set_grad_enabled(False)

from src.path_analysis.attn_tracer import get_attn_paths, get_model_for_paths, compute_path_transformation_vector, compute_path_transformation_matrix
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

    to_file = defaultdict(list)
    to_file = {
        "model": [config.short_name],
        "src_token_t1": [paths_src_token_t1],
        "src_token_t2": [paths_src_token_t2],
        "start_layer_m1": [start_layer_m1],
        "end_layer_m1": [end_layer_m1],
        "start_layer_m2": [start_layer_m2],
        "end_layer_m2": [end_layer_m2],
        "num_samples": [n_samples],
        }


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

    to_file = defaultdict(list)
    to_file = {
        "models": [config.args.comparison_models],
        "subtask": [config.args.subtask if config.args.subtask else None],
        "src_token_model1": [paths_src_token_t1],
        "src_token_model2": [paths_src_token_t2],
        "start_layer_m1": [start_layer_m1],
        "end_layer_m1": [end_layer_m1],
        "start_layer_m2": [start_layer_m2],
        "end_layer_m2": [end_layer_m2],
        "num_samples": [n_samples],
        }

    # Gather saved path data for contrastive models from n individual samples
    selected_samples_per_model = {}

    sample_selection_indices = np.random.choice(
        list(range(100)), # TODO: 100 is how many samples we did the path analysis for, but this can vary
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
    
if config.args.comparison_axis == "task":
    # Model is fixed, compare across tasks
    model_path = config.model_name
    print("Model:", model_path)
    model, tokenizer = setup_model(model_path)
    
    if "pythia" in config.short_name:
        layers = model.gpt_neox.layers
    else:
        layers = model.model.layers

    for sample_idx in selected_samples:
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
            print(f"Prompt:'{prompt}'\nAnswer:'{answer}'")
            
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
            print(f"Found {total_paths} paths from position {start_pos}")
            for src_token, paths in attn_paths.items():
                print(f"  Token {src_token} ('{tokens[src_token]}'): {len(paths)} paths")


            print("\nCollecting model data for paths...")
            model_data = get_model_for_paths(model, prompt, attn_paths, start_pos)
            
            # We skip the path filtering process here because we already did it in run.py
            # Now we just need to load the saved files
            # The .pt file contains a list of len=2 (=len(subtasks)). Input each item in the list into comparison_pair separately.
            filtered_paths = torch.load(f"{saved_sample_dir}/{task}_sample_{sample_idx}_paths.pt", weights_only=False)
            print("FILTERED PATHS:", f"{saved_sample_dir}/{task}_sample_{sample_idx}_paths.pt")
            fig_savepath = f"{saved_sample_dir}/path_sim.png"
            comparison_pair.append([
                filtered_paths[subtask_idx],
                model_data['hidden_size'], 
                model_data['mlp_transformations'],
                model_data['s_attn_all'],
                model_data.get('s_ff_all', {})
                ])
            del model_data
            gc.collect()
            torch.cuda.empty_cache()
    
elif config.args.comparison_axis == "model":
        # Task is fixed -  compare across models, i.e. base vs SFT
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

            for sample_idx in model_selected_samples:
                print("SAMPLE IDX??????", sample_idx)
                prompt, answer, _, _ = task_samples[sample_idx]
                print(f"Prompt:'{prompt}'\nAnswer:'{answer}'")
                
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
                print(f"Found {total_paths} paths from position {start_pos}")
                for src_token, paths in attn_paths.items():
                    print(f"  Token {src_token} ('{tokens[src_token]}'): {len(paths)} paths")


                print("\nCollecting model data for paths...")
                model_data = get_model_for_paths(model, prompt, attn_paths, start_pos)
                
                # We skip the path filtering process here because we already did it in run.py
                # Now we just need to load the saved files
                # The .pt file contains a list of len=2 (=len(subtasks)). Input each item in the list into comparison_pair separately.
                paths_dir = f"{SCRATCH_ROOT}/experiments/output/path_analysis/{short_name}/{task}/"
                filtered_paths = torch.load(f"{paths_dir}/{task}_sample_{sample_idx}_paths.pt", weights_only=False)
                print("FILTERED PATHS:", f"{paths_dir}/{task}_sample_{sample_idx}_paths.pt")
                fig_savepath = f"{paths_dir}/path_sim.png"
                comparison_pair.append([
                    filtered_paths[subtask_idx],   # NOTE: The filtered_paths dict is already saved as [subtask1, subtask2], we need to work around this in the code
                    model_data['hidden_size'], 
                    model_data['mlp_transformations'],
                    model_data['s_attn_all'],
                    model_data.get('s_ff_all', {})
                    ])
                del model_data
                gc.collect()
                torch.cuda.empty_cache()
            model_count += 1

print(f"Begin computing path transformation similarity at src_token 1 {paths_src_token_t1} and src_token 2 {paths_src_token_t2}")

print("COMPARISON PAIR:", len(comparison_pair))

if config.args.comparison_axis == "model":
    layers_A = models_layers[0]
    layers_B = models_layers[1]
else:
    layers_A = layers
    layers_B = None

if (len(comparison_pair[0]) > 0 and len(comparison_pair[1]) > 0):
    if paths_src_token_t1 in comparison_pair[0][0].keys() and paths_src_token_t2 in comparison_pair[1][0].keys():

        res_dict = get_similarity_between_paths(
            data_t1=comparison_pair[0],
            data_t2=comparison_pair[1],
            src_token_t1=paths_src_token_t1,
            src_token_t2=paths_src_token_t2,
            fig_savepath=fig_savepath,
            model_base=model_base,
            layers_A=layers_A,
            layers_B=layers_B,
            batch_size=5000,
            start_layer_m1=start_layer_m1,
            end_layer_m1=end_layer_m1,
            start_layer_m2=start_layer_m1,
            end_layer_m2=end_layer_m2,
            )
        for key, val in res_dict.items():
            res_avg[key].append(val)
    else:
        print(f"Warning: one of src_token 1 {paths_src_token_t1} or src_token 2 {paths_src_token_t2} (or both) has no high-ranking paths in its task.")
        print("Tokens for Comparison Item 1:", comparison_pair[0][0].keys())
        print("Tokens for Comparison Item 2:", comparison_pair[1][0].keys())
else:
    print("Warning: No high-ranking paths found for either subtask. Can't compute similarity.")

torch.save(res_avg, res_avg_path)
print(f"Saved res_avg to {res_avg_path}.")

# Remove extra enclosing dimension from each tensor
for idx in range(len(res_avg['singular_values'])):
    res_avg['singular_values'][idx] = res_avg['singular_values'][idx][0]

# Get the average across all samples
for key in res_avg:
    if key != "ranks":
        print("KEY:", key, res_avg[key])
        #res_avg[key] = torch.cat(res_avg[key], 0)
        res_avg[key] = torch.stack(res_avg[key])
        res_avg[key] = torch.mean(res_avg[key])
        to_file[key] = [res_avg[key].item()]
    if key == "ranks":
        to_file["ranks"] = [str(res_avg["ranks"][0])]

print("RES AVG:", res_avg)
print("TO FILE:", to_file)

final_df = pd.DataFrame(to_file, columns=to_file.keys())
final_df.to_csv(full_out_path, sep=",", mode='a', header=header, index=False)

print(f"Results written to {full_out_path}.")

end_time = timer()

print("Execution time:", end_time - start_time)