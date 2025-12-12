.PHONY: train

train:
	@echo "Backing up checkpoints and runs..."
	@SNAPSHOT="snapshot/$$(date +%Y-%m-%d-%H%M%S)"; \
	mkdir -p "$$SNAPSHOT"; \
	[ -d checkpoints ] && mv checkpoints "$$SNAPSHOT/" || true; \
	[ -d runs ] && mv runs "$$SNAPSHOT/" || true; \
	echo "Backup stored in $$SNAPSHOT"
	@echo "Starting training..."
	@uv run train.py $(filter-out train,$(MAKECMDGOALS))

%:
	@:
