import os
import time

import pandas as pd
import torch
from datasets import load_dataset
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, logging
from trl import SFTConfig, SFTTrainer

import wandb
from src import PROJECT_ROOT, SCRATCH_ROOT, config
from src.data import model_to_dataset

load_dotenv()
torch.set_printoptions(threshold=10_000)

# Write processed dataset to scratch partition to handle large file size
hf_cache_root = SCRATCH_ROOT / ".cache" / "huggingface"
tmp_root = SCRATCH_ROOT / ".tmp"
for path in (hf_cache_root, tmp_root, hf_cache_root / "datasets", hf_cache_root / "transformers"):
    path.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(hf_cache_root)
os.environ["HF_DATASETS_CACHE"] = str(hf_cache_root / "datasets")
os.environ["TRANSFORMERS_CACHE"] = str(hf_cache_root / "transformers")
os.environ["TMPDIR"] = str(tmp_root)
os.environ["TMP"] = str(tmp_root)
os.environ["TEMP"] = str(tmp_root)

device = torch.device("cuda" if torch.cuda.is_available() else "mps")
wandb.login(key=os.getenv("WANDB_KEY"))
logging.set_verbosity_info()

saved_model_name = time.strftime("%Y%m%d_%H%M%S", time.localtime())
out_dir = SCRATCH_ROOT / "experiments/saved_models" / saved_model_name
os.makedirs(out_dir, exist_ok=True)

model = AutoModelForCausalLM.from_pretrained(
    config.model_name,
    device_map="auto",
    cache_dir=str(hf_cache_root),
)
tokenizer = AutoTokenizer.from_pretrained(
    config.model_name,
    use_fast=True,
    cache_dir=str(hf_cache_root),
)

# Need to supplement some tokenizers (e.g. Pythia) with a chat template
# This lets SFTTrainer properly process the dataset's user/assistant chat template
if "pythia" in config.short_name:
    # Manually set chat template to avoid partial wrapping issues with clone_chat_template
    source_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    tokenizer.chat_template = source_tokenizer.get_chat_template()
    # Add special tokens from source if needed
    special_tokens = {}
    if hasattr(source_tokenizer, 'eos_token') and source_tokenizer.eos_token:
        special_tokens['eos_token'] = source_tokenizer.eos_token
    if special_tokens:
        tokenizer.add_special_tokens(special_tokens)
        model.resize_token_embeddings(len(tokenizer))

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
    out_dir = SCRATCH_ROOT / "experiments/saved_models" / saved_model_name
    os.makedirs(out_dir, exist_ok=True)
    orig_checkpoint_dir = False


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
    per_device_train_batch_size=config.args.batch_size,
    disable_tqdm=False,
    num_train_epochs=config.args.num_epochs,
    assistant_only_loss=True,
    logging_steps=0.1,
    output_dir=out_dir,
    report_to="wandb",
    warmup_ratio=0.03,
    group_by_length=True,
    gradient_checkpointing=True,
    packing=False,
    save_strategy="epoch",
    learning_rate=config.args.learn_rate,
    loss_type="nll",  # Avoid chunked_nll which has a bug in TRL 1.11.0 with partial-wrapped forward
)

run_info = {
    "seed": config.args.seed,
    "run_name": saved_model_name,
    "model_name": config.short_name,
    "dataset": dataset_name,
    "epochs": config.args.num_epochs,
    "learn_rate": config.args.learn_rate,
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