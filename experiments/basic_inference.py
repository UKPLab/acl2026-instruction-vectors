import os
import re
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from vllm import LLM, SamplingParams
except ImportError:  # vllm is only a dependency on Linux
    LLM, SamplingParams = None, None

from src import PROJECT_ROOT, config
from src.data.load_datasets import InferenceDataset, load_task
from src.metric_utils import (
    basic_accuracy,
    instruction_accuracy,
    judge_accuracy,
)

# Make deterministic
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.use_deterministic_algorithms(True)

# Load model
# Fall back to HF when vllm isn't installed, or on macOS for GPT-NeoX (Pythia),
# since vllm-metal can't run its attention
use_hf = LLM is None or (
    sys.platform == "darwin"
    #and AutoConfig.from_pretrained(config.model_name).model_type == "gpt_neox"
)

sft_trained_models_repos = {
    "pythia-70m-sft": "EleutherAI/pythia-70m",
    "pythia-160m-sft": "EleutherAI/pythia-160m",
    "pythia-410m-sft": "EleutherAI/pythia-410m",
}

model_repo_name = sft_trained_models_repos.get(config.short_name, config.model_name)
tokenizer = AutoTokenizer.from_pretrained(model_repo_name)

if use_hf:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_repo_name, dtype="auto").to(device)
    model.eval()
    # Separate tokenizer so left padding doesn't affect task prompt construction
    gen_tokenizer = AutoTokenizer.from_pretrained(model_repo_name, padding_side="left")
    if gen_tokenizer.pad_token is None:
        gen_tokenizer.pad_token = gen_tokenizer.eos_token
else:
    model = LLM(config.model_name)
    sampling_params = SamplingParams(
                            temperature=0,
                            max_tokens=config.args.max_tokens,
                            logprobs=5,
                            )
print("Model:", model_repo_name, "(HF)" if use_hf else "(vLLM)")


def generate(prompts):
    """Greedy-decode a batch of prompts and return the generated texts."""
    if not use_hf:
        responses = model.generate(prompts, sampling_params=sampling_params)
        return [response.outputs[0].text for response in responses]

    enc = gen_tokenizer(list(prompts), return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=config.args.max_tokens,
            do_sample=False,
            pad_token_id=gen_tokenizer.pad_token_id,
        )
    return gen_tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


# Load task
task = load_task(config.args.task, config.args.subtask, tokenizer)

task_samples, task_instruction = (
    task.load_test(), 
    task.instruction_prompt
)
task_samples = InferenceDataset(task_samples)

# Prepare output paths for text responses and graphs
if "score_sheets" not in os.listdir(PROJECT_ROOT / "experiments/output/"):
    os.makedirs(PROJECT_ROOT / "experiments/output/score_sheets", exist_ok=True)
if config.args.task not in os.listdir(PROJECT_ROOT / "experiments/output/responses/"):
    os.makedirs(PROJECT_ROOT / "experiments/output/responses/" / config.args.task, exist_ok=True)
if config.args.task not in os.listdir(PROJECT_ROOT / "experiments/output/graphs/"):    
    os.makedirs(PROJECT_ROOT / "experiments/output/graphs/" / config.args.task, exist_ok=True)

# Make model subfolders
if config.short_name not in os.listdir(PROJECT_ROOT / "experiments/output/responses/" / config.args.task):
    os.makedirs(PROJECT_ROOT / "experiments/output/responses/" / config.args.task / config.short_name, exist_ok=True)
response_file = PROJECT_ROOT / "experiments/output/responses" / config.args.task / config.short_name / "response.txt"

score_sheet = PROJECT_ROOT / "experiments/output/score_sheets" / "{}.csv".format(config.short_name)
model_responses = PROJECT_ROOT / "experiments/output/score_sheets" / "{}_responses_repeat.csv".format(config.short_name)

if config.short_name + ".csv" in os.listdir(PROJECT_ROOT / "experiments/output/score_sheets"):
    header = False
else:
    header = True

if config.short_name + "_responses.csv" in os.listdir(PROJECT_ROOT / "experiments/output/score_sheets"):
    responses_header = False
else:
    responses_header = True

test_dataloader = DataLoader(task_samples, 
                             batch_size=config.args.test_batch_size,
                             shuffle=False,
                             )

write_to_file = {
    "model": config.short_name,
    "task": config.args.task if config.args.subtask is None else config.args.task + "_" + config.args.subtask,
    "num_samples": len(task_samples),
    }

all_outputs = {
    "sample": [],
    "output": []
    }

batched_outputs = []
batched_targets = []
batched_options = []
batched_instructions = []

for batch in test_dataloader:
    inputs, targets, options, instructions = batch[0], batch[1], batch[2], batch[3]
    for input in inputs:
        all_outputs["sample"].append(input)
    outputs = generate(inputs)

    if config.args.task == "object_counting":
        options = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
        options = [str(o) for o in options]
    else:
        # vLLM duplicates each option * batch_size, need to correct this
        options = [opt[0] for opt in options]

    # Do basic postprocessing
    # Take first line only. Then strip spaces and remove periods
    postproc_outputs = []
    for o in outputs:
        o = o.split("\n")[0].strip()    # take first line
        o = re.sub(r"[\.\n,]", "", o)   # remove period and newline
        o = o.replace("<|im_end|>", "") # for olmo3
        o = re.sub(r"[\W]", "", o)  # remove any non-word chars
        o = o.replace("?| ", "")  # remove common gibberish pattern
        o = o.replace(".", "")
        if config.args.task in ["adjectives", "animals"]:
            o = o.lower()   # lowercase
        o = o.strip()
        postproc_outputs.append(o)
        all_outputs["output"].append(o)
    outputs = postproc_outputs

    print("ALL OUTPUTS:", all_outputs)

    batched_outputs.append(outputs)
    batched_targets.append(targets)
    batched_options.append(options)
    batched_instructions.append(instructions)

basic_acc = basic_accuracy(batched_outputs, batched_targets)
instr_acc = instruction_accuracy(batched_outputs, batched_options)
if config.args.subtask in [
    "adj_ant", 
    "adj_comp",
    "anim_color",
    "metaphor_boolean", 
    "implicatures", 
    "snarks", 
    "object_counting"
]:
    #judge_acc = judge_accuracy(batched_outputs, batched_instructions, config.args.subtask)
    judge_acc = None
else:
    judge_acc = None

write_to_file["basic_accuracy"] = basic_acc
write_to_file["instruction_accuracy"] = instr_acc
write_to_file["judge_accuracy"] = judge_acc

final_df = pd.DataFrame(write_to_file, columns=write_to_file.keys(), index=[0])
final_df.to_csv(score_sheet, sep=",", mode='a', header=header, index=False)

responses_df = pd.DataFrame(all_outputs)
responses_df.to_csv(model_responses, sep=",", mode='a', header=responses_header, index=False)

print("OVERALL BA:", basic_acc)
print("OVERALL INSTR ACC:", instr_acc)
print("OVERALL JUDGE ACC:", judge_acc)

