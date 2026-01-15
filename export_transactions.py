#!/usr/bin/env python3
"""Export fine-tuned transaction model to GGUF for Ollama."""

import os
import subprocess
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
LORA_PATH = "./lora_transactions"
MERGED_PATH = "./merged_transactions"
GGUF_PATH = "./transaction-categorizer.gguf"

print("=" * 60)
print("Exporting Transaction Model to Ollama")
print("=" * 60)

# Step 1: Load and merge
print("\n[1/3] Loading base model and LoRA adapter...")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="cpu",
    trust_remote_code=True,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Merging LoRA weights...")
model = PeftModel.from_pretrained(base_model, LORA_PATH)
model = model.merge_and_unload()

print(f"Saving merged model to {MERGED_PATH}...")
model.save_pretrained(MERGED_PATH)
tokenizer.save_pretrained(MERGED_PATH)

# Step 2: Convert to GGUF
print("\n[2/3] Converting to GGUF format...")
llama_cpp_path = os.path.expanduser("~/Projects/omen_linux/finetune/llama.cpp")
convert_script = os.path.join(llama_cpp_path, "convert_hf_to_gguf.py")

if os.path.exists(convert_script):
    subprocess.run([
        "python3", convert_script,
        MERGED_PATH,
        "--outfile", GGUF_PATH,
        "--outtype", "f16",
    ], check=True)
else:
    print(f"ERROR: {convert_script} not found")
    print("Run the conversion manually after llama.cpp is set up")
    exit(1)

# Step 3: Create Modelfile
print("\n[3/3] Creating Ollama Modelfile...")
modelfile = """FROM ./transaction-categorizer.gguf

TEMPLATE \"\"\"{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
\"\"\"

SYSTEM \"\"\"Categorize this Australian bank transaction. Return JSON with category, vendor, and tax_code.\"\"\"

PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER stop "<|im_end|>"
"""

with open("Modelfile.transactions", "w") as f:
    f.write(modelfile)

print("\n" + "=" * 60)
print("Export complete!")
print("=" * 60)
print(f"\nGGUF model: {GGUF_PATH}")
print("\nTo import into Ollama:")
print("  ollama create transaction-categorizer -f Modelfile.transactions")
