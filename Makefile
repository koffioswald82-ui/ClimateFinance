SHELL := /bin/bash
PY := .venv/bin/python
export PYTHONPATH := $(CURDIR)/src
export MPLCONFIGDIR := $(CURDIR)/.cache/mpl
export PYTENSOR_FLAGS := base_compiledir=$(CURDIR)/.cache/pytensor,cxx=
export OMP_NUM_THREADS := 1
export PLAYWRIGHT_BROWSERS_PATH := $(CURDIR)/.cache/browser
TECTONIC ?= tectonic

.PHONY: data setup study test app paper demo video track
setup:
	python3.12 -m venv .venv
	$(PY) -m pip install -r requirements.lock
data:
	$(PY) data/fetch.py
study: data
	$(PY) -m climatefinance.learn
	$(PY) -m climatefinance.study
	$(PY) -m climatefinance.robustness
	$(PY) -m climatefinance.transfer
	$(PY) paper/figures.py
	$(PY) demo/build.py
test:
	$(PY) -m pytest -q
app:
	$(PY) -m streamlit run app.py --browser.gatherUsageStats false
demo:
	$(PY) demo/build.py
video: demo
	$(PY) -m playwright install chromium --only-shell
	$(PY) demo/render.py
	$(PY) demo/render.py --video
paper:
	$(PY) paper/transfer_table.py
	cd paper && "$(TECTONIC)" main.tex
	$(PY) -c 'from pypdf import PdfReader; assert len(PdfReader("paper/main.pdf").pages)==11'
track:
	$(PY) -m climatefinance.track

.PHONY: experiments wandb wandb-online wandb-report wandb-sweep
experiments: data
	$(PY) -m climatefinance.experiments
wandb:
	WANDB_MODE=offline $(PY) -m climatefinance.wb
wandb-online:
	WANDB_MODE=online $(PY) -m climatefinance.wb
wandb-report:
	WANDB_MODE=online $(PY) -m climatefinance.wb_report
wandb-sweep: data
	WANDB_MODE=online $(PY) -m climatefinance.wb_sweep
