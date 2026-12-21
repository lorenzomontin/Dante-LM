"""Eval for Dante-LM: bits-per-char + generation samples.

Runs three configurations through the same code path on the same test.txt:
  1. GePpeTto + existing LoRA adapter
  2. Minerva-1B zero-shot
  3. Minerva-1B + new LoRA adapter"""

import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Configuration

DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
TEST_TEXT = DATA_DIR / "test.txt"

GEPPETTO_BASE = "LorenzoDeMattei/GePpeTto"
# Adapter weights live in the Dante-LM GitHub repo under geppetto-dante-lora/;
# point GEPPETTO_ADAPTER at a local clone or a Hub repo if you prefer.
GEPPETTO_ADAPTER = os.getenv("GEPPETTO_ADAPTER", "./geppetto-dante-lora")
MINERVA_BASE = "sapienzanlp/Minerva-1B-base-v1.0"
MINERVA_ADAPTER = os.getenv("HF_HUB_REPO", "LorenzoMontin/minerva-1b-dante-lora")
BLOCK_SIZE = 128
MAX_NEW_TOKENS = 150
TEMPERATURE = 0.8
TOP_K = 50

PROMPTS = [
    "Nel mezzo del cammin di nostra vita",
    "Ahi serva Italia, di dolore ostello",
    "L'amor che move il sole e l'altre stelle",
]

HAS_CUDA = torch.cuda.is_available()
DTYPE = torch.float16 if HAS_CUDA else torch.float32
DEVICE = "cuda" if HAS_CUDA else "cpu"


def load_model(base, adapter=None):
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=DTYPE, device_map="auto" if HAS_CUDA else None
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tokenizer


def evaluate_bpc(model, tokenizer, text, block_size=BLOCK_SIZE):
    """Total NLL over non-overlapping windows, normalized per character.
    Tokenizer indipendente, so different models are comparable.
    Returns bits per char (mean per-token loss for reference only)"""

    ids = tokenizer(text)["input_ids"]
    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for i in range(0, len(ids) - block_size - 1, block_size):
            window = ids[i : i + block_size + 1]
            inputs = torch.tensor([window[:-1]], device=DEVICE)
            labels = torch.tensor([window[1:]], device=DEVICE)
            logits = model(input_ids=inputs).logits.float()

            loss_sum = F.cross_entropy(
                logits.view(-1, logits.size(-1)), labels.view(-1), reduction="sum"
            )
            total_nll += loss_sum.item()
            total_tokens += labels.numel()

    bpc = (total_nll / math.log(2)) / len(text) if total_tokens else float("nan")
    per_token = (total_nll / total_tokens) if total_tokens else float("nan")
    return bpc, per_token


def generate(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_k=TOP_K,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)


def main():
    with open(TEST_TEXT, "r", encoding="utf-8") as f:
        test_text = f.read()

    configs = [
        ("GePpeTto + LoRA", GEPPETTO_BASE, GEPPETTO_ADAPTER),
        ("Minerva zero-shot", MINERVA_BASE, None),
        ("Minerva + LoRA", MINERVA_BASE, MINERVA_ADAPTER),
    ]

    for name, base, adapter in configs:
        print(f"=== {name} ===")
        model, tokenizer = load_model(base, adapter)
        bpc, per_token = evaluate_bpc(model, tokenizer, test_text)
        print(
            f"bits/char: {bpc:.3f}   (per-token loss {per_token:.3f}, reference only)"
        )

        for prompt in PROMPTS:
            sample = generate(model, tokenizer, prompt)
            print(f"\nPrompt: {prompt}\n{sample}\n")

        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
