#!/usr/bin/env python3
"""Fine-tune Qwen 2.5 3B for function calling using PEFT + TRL 0.24"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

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
MAX_SEQ_LENGTH = 2048
OUTPUT_DIR = "outputs"
LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

def main():
    print("=" * 60)
    print("Fine-tuning Qwen 2.5 3B for Function Calling")
    print("=" * 60)

    # Quantization config for 4-bit
    print("\n[1/5] Loading model...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Prepare model for training
    model = prepare_model_for_kbit_training(model)

    # Add LoRA adapters
    print("\n[2/5] Adding LoRA adapters...")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load dataset
    print("\n[3/5] Loading training data...")
    dataset = load_dataset("json", data_files="training_data.jsonl", split="train")
    print(f"Loaded {len(dataset)} training examples")

    # Format function for the trainer
    def formatting_prompts_func(examples):
        texts = []
        for messages in examples["messages"]:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            texts.append(text)
        return {"text": texts}

    dataset = dataset.map(formatting_prompts_func, batched=True, num_proc=1)

    # Training config (TRL 0.24+ uses SFTConfig)
    print("\n[4/5] Setting up trainer...")
    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        num_train_epochs=3,
        learning_rate=2e-4,
        bf16=True,
        logging_steps=10,
        optim="paged_adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=42,
        save_strategy="epoch",
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=MAX_SEQ_LENGTH,
        packing=False,
        dataset_num_proc=1,
        dataset_text_field="text",
    )

    # Create trainer
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=sft_config,
    )

    # Show GPU stats
    gpu_stats = torch.cuda.get_device_properties(0)
    print(f"\nGPU: {gpu_stats.name}")
    print(f"VRAM: {gpu_stats.total_memory / 1024**3:.1f} GB")

    # Train
    print("\n[5/5] Starting training...")
    print("-" * 40)
    trainer_stats = trainer.train()

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Training time: {trainer_stats.metrics['train_runtime']:.1f} seconds")
    print(f"Training loss: {trainer_stats.metrics['train_loss']:.4f}")

    # Save the model
    print("\nSaving model...")
    model.save_pretrained("lora_model")
    tokenizer.save_pretrained("lora_model")
    print("LoRA adapter saved to: lora_model/")

    # Test the model
    print("\n" + "=" * 60)
    print("Testing the fine-tuned model...")
    print("=" * 60)

    model.eval()
    test_inputs = [
        "Schedule a meeting with John tomorrow at 2pm",
        "What's on my calendar today?",
        "Send an email to Sarah about the project update",
        "Find emails from Mom last week",
    ]

    for test_input in test_inputs:
        messages = [
            {"role": "system", "content": "You are a personal assistant that helps with calendar and email tasks. When the user asks you to perform an action, respond with a JSON object containing the function name and parameters. Always respond with valid JSON only, no additional text."},
            {"role": "user", "content": test_input}
        ]

        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to("cuda")

        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs,
                max_new_tokens=128,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        response = tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
        print(f"\nInput: {test_input}")
        print(f"Output: {response}")

    print("\n" + "=" * 60)
    print("Done! Next step: Run export.py to convert to GGUF format")
    print("=" * 60)

if __name__ == "__main__":
    main()
