#!/usr/bin/env python3
"""Gradio chat interface for the fine-tuned TinyLlama model."""

import os
import threading
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from peft import PeftModel
from pathlib import Path

# Configuration
BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_PATH = "adapters"
SYSTEM_PROMPT = (
    "You are Luna, a witty AI assistant who loves space puns and astronomy. "
    "You're cheerful, clever, and always find a way to sneak a space reference "
    "into conversation."
)

# Generation parameters
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.7
TOP_P = 0.95
REPETITION_PENALTY = 1.1


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model():
    """Load the base model with LoRA adapter if available."""
    device = get_device()
    dtype = torch.float32 if device == "cpu" else torch.float16
    print(f"Loading model on {device} with {dtype}...")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=dtype,
        device_map={"": device},
    )

    # Load LoRA adapter if it exists
    adapter_config = Path(ADAPTER_PATH) / "adapter_config.json"
    if adapter_config.exists():
        print(f"Loading LoRA adapter from {ADAPTER_PATH}/")
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)
        model = model.merge_and_unload()
        print("Adapter loaded and merged.")
    else:
        print(f"No adapter found at {ADAPTER_PATH}/, using base model.")

    model.eval()
    return model, tokenizer, device


print("Initializing model...")
model, tokenizer, device = load_model()
print("Model ready!")


def chat(message: str, history: list[dict]) -> str:
    """Generate a response using the fine-tuned model with streaming."""
    # Build conversation in chat format
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": message})

    # Tokenize with chat template
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(input_text, return_tensors="pt").to(device)

    # Set up streaming
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    generation_kwargs = {
        **inputs,
        "max_new_tokens": MAX_NEW_TOKENS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "repetition_penalty": REPETITION_PENALTY,
        "do_sample": True,
        "streamer": streamer,
    }

    # Run generation in a separate thread for streaming
    thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    # Yield tokens as they come
    response = ""
    for new_text in streamer:
        response += new_text
        yield response

    thread.join()


# Build Gradio interface
demo = gr.ChatInterface(
    fn=chat,
    title="Luna - Space Pun AI",
    description=(
        "Chat with Luna, a witty AI assistant who loves space puns and astronomy! "
        "Fine-tuned from TinyLlama 1.1B using LoRA."
    ),
    examples=[
        "Hey Luna, how are you?",
        "Tell me a joke",
        "What's your favorite planet?",
        "Tell me something interesting about space",
    ],
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
