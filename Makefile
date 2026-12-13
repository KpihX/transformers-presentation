SHELL := /bin/zsh

.PHONY: help sync check figs anims deck preview build status

help:  ## Show this help
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-9s %s\n", $$1, $$2}'

sync:  ## Install the locked environment with uv (never pip)
	uv sync

check:  ## Dash hygiene gate FIRST, then bidirectional key validator
	sh scripts/check-dashes.sh
	uv run python scripts/check_keys.py

figs:  ## Regenerate all progressive step PNGs and annex figures
	uv run python render.py figs

anims:  ## No video/MP4 (native OOXML click animations only)
	@echo "No MP4 animations (native clickEffect only)"

deck:  ## Assemble the PPTX (native click reveals)
	uv run python render.py deck

preview:  ## LibreOffice PDF export, pdftoppm PNGs and 6-up contact sheets
	uv run python render.py preview

build: check figs deck preview  ## Full reproducible pipeline

status:  ## Git status
	@git status -sb
