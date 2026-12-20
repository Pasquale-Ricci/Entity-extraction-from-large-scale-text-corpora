#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = Entity extraction from large-scale text corpora
PYTHON_VERSION = 3.15
PYTHON_INTERPRETER = .venv/Scripts/python.exe
#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python dependencies
.PHONY: requirements
requirements:
	$(PYTHON_INTERPRETER) -m pip install -U pip
	$(PYTHON_INTERPRETER) -m pip install -r requirements.txt
	



## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	ruff format --check
	ruff check

## Format source code with ruff
.PHONY: format
format:
	ruff check --fix
	ruff format



## Run tests
.PHONY: test
test:
	python -m pytest tests


## Set up Python interpreter environment
.PHONY: create_environment
create_environment:
	pipenv --python $(PYTHON_VERSION)
	@echo ">>> New pipenv created. Activate with:\npipenv shell"
	



#################################################################################
# PROJECT RULES                                                                 #
#################################################################################


## Make dataset
LANGS ?= it en

.PHONY: data
data: requirements
	$(PYTHON_INTERPRETER) semantics/dataset.py $(foreach lang,$(LANGS),--langs $(lang))


#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)

LANGS_ARGS = --langs it --langs en

.PHONY: data train-ner eval-ner eval-llm hybrid all mlflow-ui

data:
	$(PYTHON_INTERPRETER) -m semantics.dataset $(LANGS_ARGS)

train-ner:
	$(PYTHON_INTERPRETER) -m semantics.modeling.train_ner

eval-ner:
	$(PYTHON_INTERPRETER) -m semantics.modeling.predict_ner

eval-llm:
	$(PYTHON_INTERPRETER) -m semantics.modeling.predict_llm --mode fewshot

hybrid:
	$(PYTHON_INTERPRETER) -m semantics.modeling.hybrid

## "Play button": scarica i dati, addestra, valuta i 3 approcci
all: data train-ner eval-ner eval-llm hybrid

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db