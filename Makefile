# Development commands. On Windows run with `mingw32-make <target>`.

ifeq ($(OS),Windows_NT)
	PY := .venv/Scripts/python
	SYS_PY := python
else
	PY := .venv/bin/python
	SYS_PY := python3
endif

.DEFAULT_GOAL := help
.PHONY: help venv install lint format test data interim clean-data features train predict app-data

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
	@echo   app-data  export small dashboard artifacts into data/app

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

app-data:
	$(PY) -m wastewise.export
