"""Tokenizing text, LoRA fine-tuning, and Hub upload for Minerva-1B."""

import os
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

MODEL_NAME = "sapienzanlp/Minerva-1B-base-v1.0"
HUB_REPO_ID = os.getenv("HF_HUB_REPO", "lorenzomontin/minerva-1b-dante-lora")
BLOCK_SIZE = 128


class TokenChunkDataset(Dataset):
    def __init__(self, chunks):
        self.chunks = chunks

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        ids = torch.tensor(self.chunks[idx], dtype=torch.long)
        return {"input_ids": ids, "labels": ids.clone()}


def tokenize_data(tokenizer, file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def chunk_data(ids_data, block_size=BLOCK_SIZE):
    return [
        ids_data[i : i + block_size]
        for i in range(0, len(ids_data) - block_size + 1, block_size)
    ]


@torch.no_grad()
def generate_text(
    model, tokenizer, prompt, max_new_tokens=150, temperature=0.8, top_k=50
):
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)

    output_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


def main():
    torch.manual_seed(42)
    has_cuda = torch.cuda.is_available()
    dtype = torch.float16 if has_cuda else torch.float32

    data_dir = Path(os.getenv("DATA_DIR", "./data"))
    local_save_dir = Path("./minerva-dante-best-lora")
    drive_save_dir = (
        Path(os.environ["DRIVE_SAVE_DIR"]) if "DRIVE_SAVE_DIR" in os.environ else None
    )
    push_to_hub = os.getenv("PUSH_TO_HUB", "1") == "1" and has_cuda

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        device_map="auto" if has_cuda else None,
    )

    # Smoke test / baseline check (comment out if you want faster runs)
    print("Baseline (before LoRA)")
    print(generate_text(base_model, tokenizer, "Nel mezzo del cammin di nostra vita"))

    train_tokens = tokenize_data(tokenizer, data_dir / "train.txt")
    val_tokens = tokenize_data(tokenizer, data_dir / "val.txt")
    train_dataset = TokenChunkDataset(chunk_data(train_tokens, BLOCK_SIZE))
    val_dataset = TokenChunkDataset(chunk_data(val_tokens, BLOCK_SIZE))

    if os.getenv("SMOKE_TEST_ONLY") == "1":
        print(
            f"Smoke test OK: train_chunks={len(train_dataset)}, val_chunks={len(val_dataset)}"
        )
        return

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    )
    peft_model = get_peft_model(base_model, lora_config)
    peft_model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir="./minerva-dante-lora",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=1,
        learning_rate=2e-4,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        fp16=has_cuda,
        gradient_checkpointing=has_cuda,
        optim="adamw_torch",
        logging_steps=10,
        push_to_hub=False,  # We push the clean adapter once at the end
    )

    trainer = Trainer(
        model=peft_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )
    trainer.train()

    local_save_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(local_save_dir)
    tokenizer.save_pretrained(local_save_dir)

    if drive_save_dir is not None:
        drive_save_dir.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(drive_save_dir)
        tokenizer.save_pretrained(drive_save_dir)
        print(f"Saved adapter to Drive: {drive_save_dir}")

    if push_to_hub:
        peft_model.push_to_hub(HUB_REPO_ID)
        tokenizer.push_to_hub(HUB_REPO_ID)
        print(f"Pushed adapter to Hub: {HUB_REPO_ID}")

    # Clean reload check (fresh base model, not double-wrapped)
    del peft_model, trainer, base_model
    if has_cuda:
        torch.cuda.empty_cache()

    fresh_base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=dtype,
        device_map="auto" if has_cuda else None,
    )
    eval_model = PeftModel.from_pretrained(fresh_base, local_save_dir)
    print("Fine-tuned LoRA")
    print(generate_text(eval_model, tokenizer, "Nel mezzo del cammin di nostra vita"))


if __name__ == "__main__":
    main()
