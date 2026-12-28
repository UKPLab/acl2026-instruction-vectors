from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from nnsight import LanguageModel
import torch
import gc
from src.device import MODEL_DEVICES


def build_split_device_map(model_config, devices):
    """
    Assign equal, contiguous blocks of decoder layers to each device.
    Embeddings go on the first device; the final norm and LM head go on the last.
    """
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(model_config)
    prefix = model.base_model_prefix
    first, last = devices[0], devices[-1]

    device_map = {}
    seen_layers = False
    for name, module in model.base_model.named_children():
        if isinstance(module, torch.nn.ModuleList):
            seen_layers = True
            n_layers = len(module)
            for i in range(n_layers):
                device_map[f"{prefix}.{name}.{i}"] = devices[i * len(devices) // n_layers]
        else:
            is_input_side = not seen_layers or "rotary" in name
            device_map[f"{prefix}.{name}"] = first if is_input_side else last

    # A tied LM head shares its weight with the embeddings, so it has to sit with them
    head_device = first if model_config.tie_word_embeddings else last
    for name, _ in model.named_children():
        if name != prefix:
            device_map[name] = head_device
    return device_map


def setup_model(model_path, devices=MODEL_DEVICES):
    """Load a model with its layers split evenly across `devices` (default: all visible GPUs)."""
    model_config = AutoConfig.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})

    if len(devices) > 1:
        device_map = build_split_device_map(model_config, devices)
        for d in devices:
            n_on_device = sum(v == d and k.split(".")[-1].isdigit() for k, v in device_map.items())
            print(f"  {d}: {n_on_device} layers")
    else:
        device_map = devices[0]
        print(f"  Only one device visible, not splitting: {device_map}")

    lm = LanguageModel(
        model_path, 
        tokenizer=tokenizer, 
        device_map=device_map, 
        attn_implementation="eager",
    )
    #print("Model on device: ", next(lm._module.parameters()).device)
    return lm, tokenizer

def get_token_position(prompt: str, subword: str, tokenizer) -> int:
    encoding = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
    offsets = encoding["offset_mapping"]
    tokens = tokenizer.convert_ids_to_tokens(encoding["input_ids"])

    sub_enc = tokenizer(subword, add_special_tokens=False, return_offsets_mapping=True)
    sub_tokens = tokenizer.convert_ids_to_tokens(sub_enc["input_ids"])

    n = len(sub_tokens)

    for i in range(len(tokens) - n + 1):
        if tokens[i:i+n] == sub_tokens:
            return i
    return 0


def print_gpu_tensors():
    gpu_memory_gb = torch.cuda.memory_allocated() / 1024**3
    print(f"\nGPU memory used: {gpu_memory_gb:.2f} GB")
    print("\nTensors on GPU:")
    tensor_groups = {}
    for obj in gc.get_objects():
        try:
            if torch.is_tensor(obj) and obj.is_cuda:
                key = (obj.shape, obj.dtype)
                if key not in tensor_groups:
                    tensor_groups[key] = {'count': 0, 'size_mb': obj.element_size() * obj.nelement() / 1024**2}
                tensor_groups[key]['count'] += 1
        except:
            pass

    for (shape, dtype), info in sorted(tensor_groups.items(), key=lambda x: x[1]['count'] * x[1]['size_mb'], reverse=True):
        count = info['count']
        size_mb = info['size_mb']
        if count > 1:
            print(f"  {count}x{shape}, dtype={dtype}, size={count * size_mb:.2f} MB")
        else:
            print(f"  {shape}, dtype={dtype}, size={size_mb:.2f} MB")
            