.PHONY: setup setup-train validate train run upload clean

VENV := venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

# Create venv and install deployment dependencies
setup:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

# Create venv and install training dependencies (superset)
setup-train:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements-train.txt

# Validate dataset format
validate:
	$(PYTHON) scripts/prepare_data.py data/persona_dataset.jsonl

# Run fine-tuning with default settings
train:
	$(PYTHON) train.py --dataset data/persona_dataset.jsonl --output adapters

# Launch Gradio app locally
run:
	$(PYTHON) app.py

# Upload to Hugging Face Spaces
upload:
	$(PYTHON) -c "\
	from huggingface_hub import HfApi; \
	api = HfApi(); \
	api.upload_folder( \
		folder_path='.', \
		repo_id=input('Enter your HF Space repo (e.g. username/space-name): '), \
		repo_type='space', \
		ignore_patterns=['venv/*', '__pycache__/*', '.git/*', '.claude/*', 'Makefile', 'requirements-train.txt', 'scripts/*'] \
	); \
	print('Upload complete!')"

# Remove generated artifacts
clean:
	rm -rf adapters/*.safetensors adapters/*.json adapters/*.bin
	rm -rf __pycache__ .cache
