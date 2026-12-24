# Development commands. On Windows run with `mingw32-make <target>`.

ifeq ($(OS),Windows_NT)
	PY := .venv/Scripts/python
	SYS_PY := python
else
	PY := .venv/bin/python
	SYS_PY := python3
endif

.DEFAULT_GOAL := help
.PHONY: help venv install lint format test data interim clean-data features train predict compare reports app-data pipeline

help:
	@echo Targets:
	@echo   install  create .venv and install the project with dev and notebook extras
	@echo   lint     run ruff lint and format check, then mypy
	@echo   format   auto-format and fix lint issues with ruff
	@echo   test     run the test suite
	@echo   data     download the raw Kaggle dataset into data/raw
	@echo   interim  merge raw files into data/interim/train_merged.parquet
	@echo   clean-data  clean and validate into data/processed/clean.parquet
	@echo   features  build model features into data/processed/features.parquet
	@echo   train    train LightGBM and save it with metadata to models/
	@echo   predict  refit final models and write holdout predictions
	@echo   compare  cross-validate the candidate models, about 2 minutes
	@echo   reports  build all result tables in reports
	@echo   app-data  export small dashboard artifacts into data/app
	@echo   pipeline  run everything from raw data to dashboard artifacts

venv:
	$(SYS_PY) -m venv .venv

install: venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev,notebook]"
	$(PY) -m pre_commit install

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .
	$(PY) -m mypy

format:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

test:
	$(PY) -m pytest

data:
	$(PY) -m wastewise.data.download

interim: data
	$(PY) -m wastewise.data.load

clean-data: interim
	$(PY) -m wastewise.data.clean

features: clean-data
	$(PY) -m wastewise.features.build

train:
	$(PY) -m wastewise.models.train

predict:
	$(PY) -m wastewise.models.predict

compare:
	$(PY) -m wastewise.models.compare

reports:
	$(PY) -m wastewise.reports

app-data:
	$(PY) -m wastewise.export

# Uses the tuned parameters in reports/best_params.json; re-tune with python -m wastewise.models.tune
pipeline: features
	$(PY) -m wastewise.models.compare
	$(PY) -m wastewise.models.predict
	$(PY) -m wastewise.reports
	$(PY) -m wastewise.export
