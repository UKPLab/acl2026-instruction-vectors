import os
import time

import pandas as pd
import torch
from datasets import load_dataset
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, logging
from trl import SFTConfig, SFTTrainer, clone_chat_template

import wandb
from src import PROJECT_ROOT, config
from src.data import model_to_dataset

load_dotenv()
torch.set_printoptions(threshold=10_000)

device = torch.device("cuda" if torch.cuda.is_available() else "mps")
wandb.login(key=os.getenv("WANDB_KEY"))
logging.set_verbosity_info()


saved_model_name = time.strftime("%Y%m%d_%H%M%S", time.localtime())
out_dir = PROJECT_ROOT / "experiments/saved_models" / saved_model_name
os.makedirs(out_dir, exist_ok=True)

model = AutoModelForCausalLM.from_pretrained(config.model_name, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)

# Need to supplement some tokenizers (e.g. Pythia) with a chat template
# This lets SFTTrainer properly process the dataset's user/assistant chat template
if "pythia" in config.short_name:
    model, tokenizer, added_tokens = clone_chat_template(model, tokenizer, "Qwen/Qwen3-0.6B")

resume_checkpoint = False
dataset_name = model_to_dataset[config.short_name]
dataset = load_dataset(dataset_name)

run = wandb.init(
    project="Instruction Vectors",
    config={
        "model": config.short_name,
        "epochs": config.args.num_epochs,
        "dataset": dataset_name,
    },
)

# Prepare Train Data
raw_train = dataset["train"].shuffle()
if config.args.num_train:
    indices = [i for i in range(config.args.num_train)]
    raw_train = raw_train.select(indices)


if resume_checkpoint:
    orig_run_name = config.args.run_name
    raw_train = dataset.select(indices)
    out_dir = (
        config.path
        + "saved_models/"
        + orig_run_name
        + "/resume_"
        + str(config.args.train_data_cutoff)
    )
    orig_checkpoint_dir = (
        config.path + "/saved_models/" + config.args.continue_from_trained
    )
else:
    
    out_dir = PROJECT_ROOT / "experiments/saved_models" / saved_model_name
    os.makedirs(out_dir, exist_ok=True)
    orig_checkpoint_dir = False

# Prepare Val Data
indices_val = [i for i in range(2)]

training_args = SFTConfig(
    run_name=saved_model_name,
    seed=config.args.seed,
    do_train=True,
    do_eval=False,
    use_cpu=False,
    # max_steps=-1,   # if batch_size=1, max_steps=num_train/num_gpus Source: https://github.com/Lightning-AI/pytorch-lightning/discussions/11192
    # evaluation_strategy="steps",
    # eval_steps=0.1,
    per_device_eval_batch_size=1,
    disable_tqdm=False,
    num_train_epochs=config.args.num_epochs,
    assistant_only_loss=True,
    logging_steps=0.1,
    output_dir=out_dir,
    report_to="wandb",
    per_device_train_batch_size=config.args.batch_size,
    warmup_ratio=0.03,
    group_by_length=True,
    gradient_checkpointing=True,
    packing=False,
)

run_info = {
    "seed": config.args.seed,
    "run_name": saved_model_name,
    "model_name": config.short_name,
    "dataset": dataset_name,
    "epochs": config.args.num_epochs,
    "num_train": config.args.num_train,
    "batch_size": config.args.batch_size,
    "device": device,
}

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=raw_train,
    processing_class=tokenizer,  # else TRL reloads a template-less tokenizer from the hub
    #eval_dataset=raw_val,
)

print("Begin training.")

"""for batch in trainer.get_train_dataloader():
    print("BATCH PRINTOUT:")
    inputs = batch["input_ids"][0]
    printed_inputs = tokenizer.convert_ids_to_tokens(inputs)
    print("INPUT IDS:", printed_inputs)

    labels = batch["labels"][0]
    print("LABELS:", labels)
    break"""

trainer.train(resume_from_checkpoint=orig_checkpoint_dir)

model.save_pretrained(save_directory=out_dir)
tokenizer.save_pretrained(save_directory=out_dir)

run_df = pd.DataFrame(run_info, columns=run_info.keys(), index=[0])

if "train_logs.csv" in os.listdir(PROJECT_ROOT):
    header = False
else:
    header = True
run_df.to_csv("train_logs.csv", sep=",", mode="a", header=header, index=False)

print(f"Saved model to {out_dir}")
print("Saved train info to train_log.csv")