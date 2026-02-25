#!/usr/bin/env python3
"""Fine-tune TinyLlama with LoRA on a custom persona dataset."""

import argparse
import json
import torch
from pathlib import Path
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig


def get_device():
    """Auto-detect the best available device."""
    if torch.backends.mps.is_available():
        print("Using device: MPS (Apple Silicon)")
        return "mps"
    elif torch.cuda.is_available():
        print(f"Using device: CUDA ({torch.cuda.get_device_name(0)})")
        return "cuda"
    else:
        print("Using device: CPU")
        return "cpu"


def load_dataset_jsonl(path: str) -> Dataset:
    """Load a JSONL file with 'messages' format into a HF Dataset."""
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return Dataset.from_list(examples)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune TinyLlama with LoRA")
    parser.add_argument("--dataset", type=str, default="data/persona_dataset.jsonl",
                        help="Path to JSONL training data")
    parser.add_argument("--output", type=str, default="adapters",
                        help="Directory to save LoRA adapter weights")
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=2,
                        help="Per-device training batch size")
    parser.add_argument("--lr", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--model", type=str, default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                        help="Base model name or path")
    args = parser.parse_args()

    device = get_device()
    dtype = torch.float32 if device == "cpu" else torch.float16

    print(f"\nLoading model: {args.model}")
    print(f"Precision: {dtype}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        device_map={"": device},
    )

    # LoRA configuration
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load dataset
    print(f"\nLoading dataset: {args.dataset}")
    dataset = load_dataset_jsonl(args.dataset)
    print(f"Training examples: {len(dataset)}")

    # Training configuration
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        logging_steps=5,
        save_strategy="epoch",
        fp16=(dtype == torch.float16 and device == "cuda"),
        bf16=False,
        optim="adamw_torch",
        max_length=512,
        gradient_checkpointing=False,
    )

    # Create trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    # Train
    print("\nStarting training...")
    trainer.train()

    # Save adapter weights
    print(f"\nSaving adapter to {output_dir}/")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("Training complete!")


if __name__ == "__main__":
    main()
