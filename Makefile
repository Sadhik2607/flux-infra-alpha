.PHONY: test lint smoke docker-cpu docker-gpu tf-check
PYTHON ?= python
OUT ?= results/stub-smoke
export PYTHONPATH := src

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests benchmarks
	$(PYTHON) -m ruff format --check src tests benchmarks

smoke:
	$(PYTHON) -m benchmarks.run --backend stub --output "$(OUT)" --rates 12 --seconds 1 --repeats 1
	$(PYTHON) -m benchmarks.report "$(OUT)"

docker-cpu:
	docker build --target cpu -t flux-infra-alpha:cpu .

docker-gpu:
	docker build --target gpu -t flux-infra-alpha:gpu .

tf-check:
	for root in infra/aws infra/azure; do \
	  terraform -chdir="$$root" fmt -check -recursive && \
	  terraform -chdir="$$root" init -backend=false -input=false && \
	  terraform -chdir="$$root" validate || exit; \
	done
