.PHONY: install lint test train train-stage1 train-stage2 train-stage3 \
        stage1 stage2 stage3 app clean help

# ── Dependencies ──────────────────────────────────────────────────────────────

install:
	pip install -e .

# ── Tests & quality ───────────────────────────────────────────────────────────

test:
	pytest tests/ -v --tb=short

lint:
	pylint src/ pipelines/ app/ --fail-under=7.0

# ── Training (preferred via root wrapper) ─────────────────────────────────────

train:
	python run_pipeline.py --stage all

train-stage1:
	python run_pipeline.py --stage approval

train-stage2:
	python run_pipeline.py --stage limit

train-stage3:
	python run_pipeline.py --stage profit

# ── Training (direct pipeline scripts — still supported) ─────────────────────

stage1:
	python pipelines/run_stage1.py

stage2:
	python pipelines/run_stage2.py

stage3:
	python pipelines/run_stage3.py

# ── Application ──────────────────────────────────────────────────────────────

app:
	flask --app app/flask_app.py run --host 127.0.0.1 --port 5001

# ── Cleanup ───────────────────────────────────────────────────────────────────

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null; true
	rm -rf src/*.egg-info .pytest_cache .coverage

# ── Help ──────────────────────────────────────────────────────────────────────

help:
	@echo ""
	@echo "CLA Credit Decision Pipeline — Makefile targets"
	@echo "================================================"
	@echo ""
	@echo "Training:"
	@echo "  make train          Run all three stages (equivalent: python run_pipeline.py --stage all)"
	@echo "  make train-stage1   Run Stage 1 approval model only"
	@echo "  make train-stage2   Run Stage 2 limit tier model only"
	@echo "  make train-stage3   Run Stage 3 earnings + profit model only"
	@echo ""
	@echo "Testing & quality:"
	@echo "  make test           Run full pytest suite"
	@echo "  make lint           Run pylint (threshold 7.0)"
	@echo "  make install        pip install -e ."
	@echo ""
	@echo "Application:"
	@echo "  make app            Start Flask demo server on http://127.0.0.1:5001"
	@echo ""
	@echo "Utility:"
	@echo "  make clean          Remove .pyc, __pycache__, .pytest_cache"
	@echo ""
	@echo "Direct script aliases (bypass run_pipeline.py):"
	@echo "  make stage1 / stage2 / stage3"
	@echo ""
