test:
	python -m pytest -q tests

train:
	python -m src.ml.train

.PHONY: test train
