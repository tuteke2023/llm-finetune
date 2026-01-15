#!/usr/bin/env python3
"""Export LoRA model to GGUF format for Ollama"""

import os
import subprocess
import shutil

def main():
    print("=" * 60)
    print("Exporting Model to GGUF Format")
    print("=" * 60)

    # Step 1: Merge LoRA with base model
    print("\n[1/4] Merging LoRA adapter with base model...")

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    base_model_name = "Qwen/Qwen2.5-3B-Instruct"
    lora_path = "lora_model"
    merged_path = "merged_model"

    # Load base model
    print("Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)

    # Load and merge LoRA
    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(base_model, lora_path)

    print("Merging weights...")
    model = model.merge_and_unload()

    # Save merged model
    print(f"Saving merged model to {merged_path}/...")
    model.save_pretrained(merged_path, safe_serialization=True)
    tokenizer.save_pretrained(merged_path)
    print("Merged model saved!")

    # Step 2: Install llama.cpp if needed
    print("\n[2/4] Setting up llama.cpp for GGUF conversion...")

    llama_cpp_path = "llama.cpp"
    if not os.path.exists(llama_cpp_path):
        print("Cloning llama.cpp...")
        subprocess.run([
            "git", "clone", "--depth", "1",
            "https://github.com/ggerganov/llama.cpp.git"
        ], check=True)

    # Install conversion dependencies
    print("Installing conversion dependencies...")
    subprocess.run([
        "pip", "install", "-q", "gguf", "sentencepiece"
    ], check=True)

    # Step 3: Convert to GGUF
    print("\n[3/4] Converting to GGUF format...")

    gguf_f16_path = "personal-assistant-f16.gguf"
    gguf_path = "personal-assistant.gguf"
    convert_script = os.path.join(llama_cpp_path, "convert_hf_to_gguf.py")

    # First convert to F16 GGUF
    print("Converting to F16 GGUF...")
    subprocess.run([
        "python3", convert_script,
        merged_path,
        "--outfile", gguf_f16_path,
        "--outtype", "f16"
    ], check=True)

    print(f"F16 GGUF model saved to: {gguf_f16_path}")
    print(f"\nNote: For smaller file size, you can quantize with llama-quantize")
    print(f"      or use the F16 model directly with Ollama")

    # Rename for simplicity
    shutil.copy(gguf_f16_path, gguf_path)
    print(f"Copied to: {gguf_path}")

    # Step 4: Create Ollama Modelfile
    print("\n[4/4] Creating Ollama Modelfile...")

    modelfile_content = f'''FROM ./{gguf_path}

TEMPLATE """{{{{ if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
<|im_start|>assistant
"""

SYSTEM """You are a personal assistant that helps with calendar and email tasks.
When the user asks you to perform an action, respond with a JSON object containing the function name and parameters.
Always respond with valid JSON only, no additional text."""

PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER stop "<|im_end|>"
'''

    with open("Modelfile", "w") as f:
        f.write(modelfile_content)

    print("Modelfile created!")

    print("\n" + "=" * 60)
    print("Export Complete!")
    print("=" * 60)
    print(f"\nFiles created:")
    print(f"  - {merged_path}/ (merged HuggingFace model)")
    print(f"  - {gguf_path} (quantized GGUF model)")
    print(f"  - Modelfile (Ollama configuration)")
    print(f"\nNext step: Import to Ollama with:")
    print(f"  ollama create personal-assistant -f Modelfile")

if __name__ == "__main__":
    main()
