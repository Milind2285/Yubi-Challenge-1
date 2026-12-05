IMAGE ?= voiceguard:1.0.0
PY    ?= python3
export PYTHONPATH := src
export PYTHONHASHSEED := 0

.PHONY: run docker-build docker-run local test fuzz demo bench-100k clean

## One command: build container (runs test suite during build) and run end-to-end
run: docker-build docker-run

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	mkdir -p out
	docker run --rm --user $$(id -u):$$(id -g) -v "$$(pwd)/out:/app/out" $(IMAGE)

## Same pipeline without Docker (Python >= 3.10, stdlib only)
local: test
	$(PY) -m voiceguard run-all --out out

test:
	$(PY) -m unittest discover -s tests -t tests -v

## Heavy property/fuzz run (≈3000 cases per invariant)
fuzz:
	VOICEGUARD_FUZZ=3000 $(PY) -m unittest discover -s tests -t tests

demo:
	$(PY) -m voiceguard guard-demo

## Full daily volume: 100,000 calls through audit + evaluation
bench-100k:
	$(PY) -m voiceguard run-all --calls 100000 --heldout 10000 --guard-calls 5000 --out out-100k

clean:
	rm -rf out out-100k **/__pycache__
