#!/usr/bin/env python3
"""Fine-tune Qwen 2.5 3B for Australian bank transaction categorization.

Uses PEFT/LoRA for efficient fine-tuning with 4-bit quantization.
"""

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# Configuration
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
OUTPUT_DIR = "./lora_transactions"
MAX_SEQ_LENGTH = 256  # Transactions are short

print("=" * 60)
print("Transaction Categorization Fine-Tuning")
print("=" * 60)

# Load dataset
print("\n[1/5] Loading training data...")
dataset = load_dataset("json", data_files="transaction_training_data.jsonl", split="train")
print(f"Loaded {len(dataset)} examples")

# Setup tokenizer
print("\n[2/5] Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Format examples for training
def format_example(example):
    messages = example["messages"]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": text}

print("Formatting dataset...")
dataset = dataset.map(format_example, remove_columns=dataset.column_names)
print(f"Sample: {dataset[0]['text'][:200]}...")

# Load model with 4-bit quantization
print("\n[3/5] Loading model with 4-bit quantization...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

# Prepare for training
model = prepare_model_for_kbit_training(model)

# Configure LoRA
print("\n[4/5] Configuring LoRA...")
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Training config
print("\n[5/5] Starting training...")
sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=2,  # 2 epochs for 5000 examples
    learning_rate=2e-4,
    fp16=True,  # Use fp16 for better compatibility
    logging_steps=50,
    save_strategy="epoch",
    max_length=MAX_SEQ_LENGTH,
    packing=False,
    dataset_num_proc=1,
    dataset_text_field="text",
    report_to="none",
)

# Create trainer
trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=dataset,
    args=sft_config,
)

# Train
import time
start = time.time()
trainer.train()
elapsed = time.time() - start

print(f"\n{'=' * 60}")
print(f"Training complete in {elapsed:.1f} seconds")
print(f"{'=' * 60}")

# Save the LoRA adapter
print("\nSaving LoRA adapter...")
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"\nModel saved to: {OUTPUT_DIR}")
print("Next: Run export_transactions.py to create Ollama model")
