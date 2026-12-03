PY ?= python
RUN = PYTHONPATH=src $(PY) -m capagent

.PHONY: install test prepare train evaluate campaign figures all demo
install:
	$(PY) -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -r requirements.txt
test:
	PYTHONPATH=src $(PY) -m pytest
prepare:
	$(RUN) prepare --dataset all
train:
	$(RUN) train --dataset abilene
	$(RUN) train --dataset geant --models naive ets sarima dcrnn lstm
evaluate:
	$(RUN) evaluate --dataset abilene
	$(RUN) evaluate --dataset geant
campaign:
	$(RUN) campaign --dataset abilene
	$(RUN) campaign --dataset geant
	$(RUN) frontier --dataset abilene
	$(RUN) overhead --dataset abilene
figures:
	$(RUN) figures
demo:
	$(RUN) demo --dataset abilene --scenario spike --arm hybrid --explain
all: prepare train evaluate campaign figures
