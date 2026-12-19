"""Tokenizing text and training"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# Setting seed and loading model, and tokenizer

torch.manual_seed(42)
model_name = "sapienzanlp/Minerva-1B-base-v1.0"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
)
input_text = "Nel mezzo del cammin di nostra vita"

output = generator(
    input_text,
    max_new_tokens=64,
    do_sample=True,
    temperature=0.8,
)

# print(output[0]["generated_text"])


# Tokenizer


def tokenize_data(tokenizer, file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    token_data = tokenizer(text)
    return token_data


train_tokens = tokenize_data(tokenizer, "./data/train.txt")
val_tokens = tokenize_data(tokenizer, "./data/val.txt")
