.PHONY: train

train:
	@echo "Backing up checkpoints..."
	@[ -d checkpoints ] && mv checkpoints checkpoints-$$(date +%Y-%m-%d-%H%M%S) || echo "No checkpoints to backup."
	@echo "Clearing runs..."
	@rm -rf runs
	@echo "Starting training..."
	@uv run train.py
