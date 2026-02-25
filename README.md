---
title: Luna - Space Pun AI
emoji: 🌙
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: "4.44.0"
app_file: app.py
pinned: false
license: mit
---

# Luna - Space Pun AI

A fine-tuned **TinyLlama 1.1B** chatbot with a custom persona, served via Gradio.

Luna is a witty AI assistant who loves space puns and astronomy. She's cheerful, clever, and always finds a way to sneak a space reference into conversation.

## How It Works

- **Base model:** [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
- **Fine-tuning:** LoRA (Low-Rank Adaptation) with `r=16`, targeting attention layers
- **Training data:** Custom persona conversations in JSONL chat format
- **Serving:** Gradio `ChatInterface` with streaming responses

## Local Setup

```bash
# Install training dependencies
make setup-train

# Validate your dataset
make validate

# Fine-tune the model
make train

# Launch the chat UI
make run
```

## Dataset Format

Training data uses the `messages` JSONL format:

```jsonl
{"messages": [{"role": "system", "content": "You are Luna..."}, {"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "Hey there! My day has been stellar!"}]}
```

See `data/example_dataset.jsonl` for more examples.

## Deploy to Hugging Face Spaces

1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) with Gradio SDK
2. After training, run `make upload` and enter your Space repo ID
3. The adapter weights (~10-30MB) are uploaded alongside the app

## Project Structure

```
├── app.py                    # Gradio chat interface
├── train.py                  # LoRA fine-tuning script
├── data/
│   ├── persona_dataset.jsonl # Training data
│   └── example_dataset.jsonl # Format examples
├── scripts/
│   └── prepare_data.py       # Dataset validator
└── adapters/                 # LoRA weights (after training)
```
