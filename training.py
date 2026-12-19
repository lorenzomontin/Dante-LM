"""Tokenizing text and training"""

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

# Setting seed and loading model, and tokenizer

torch.manual_seed(42)
model_name = "sapienzanlp/Minerva-1B-base-v1.0"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,  # for colab t4
    device_map="auto",
)


# Tokenizer
def tokenize_data(tokenizer, file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    return tokenizer(text)["input_ids"]


train_tokens = tokenize_data(tokenizer, "./data/train.txt")
val_tokens = tokenize_data(tokenizer, "./data/val.txt")


# defining batches of data to feed into LM:
# batch size is number of example (16), block size is token per each example (128)


def chunk_data(ids_data, block_size=128):
    chunks = []
    for i in range(0, len(ids_data) - block_size + 1, block_size):
        chunks.append(ids_data[i : i + block_size])
    return chunks


train_chunk = chunk_data(train_tokens, block_size=128)
val_chunk = chunk_data(val_tokens, block_size=128)


# testing and saving a sample before training
def generate_text(prompt, max_new_tokens=150, temperature=0.8, top_k=50):
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


print(generate_text("Nel mezzo del cammin di nostra vita"))


# Preparing for lora _config
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    task_type=TaskType.CAUSAL_LM,
    target_modules="all-linear",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
