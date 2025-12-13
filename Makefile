.PHONY: train clean

train:
	@if [ -d checkpoints ] || [ -d runs ]; then \
		echo "Backing up checkpoints and runs..."; \
		SNAPSHOT="snapshot/$$(date +%Y-%m-%d-%H%M%S)"; \
		mkdir -p "$$SNAPSHOT"; \
		[ -d checkpoints ] && mv checkpoints "$$SNAPSHOT/" || true; \
		[ -d runs ] && mv runs "$$SNAPSHOT/" || true; \
		echo "Backup stored in $$SNAPSHOT"; \
	fi
	@echo "Starting training..."
	@uv run train.py $(ARGS)

clean:
	@echo "Cleaning up runs, checkpoints, and results..."
	@rm -rf runs checkpoints results
	@echo "Cleanup complete"
