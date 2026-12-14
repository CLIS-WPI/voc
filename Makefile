SHELL := /bin/bash
export COMPOSE_PROJECT_NAME ?= voc-glrt
IMAGE ?= isaclab:1.0.0
export ISAC_IMAGE ?= $(IMAGE)
export ISAC_SOURCE_SHA := $(shell git rev-parse HEAD)
export ISAC_TREE_HASH := $(shell bash scripts/source_tree_hash.sh)
export ISAC_IMAGE_ID := $(shell docker image inspect --format '{{.Id}}' $(IMAGE) 2>/dev/null)
COMPOSE ?= docker compose -p $(COMPOSE_PROJECT_NAME) -f compose.yaml -f compose.integration.yaml
RUN = $(COMPOSE) run --rm -T isac
GPU ?= 0
TRACE_BYTES ?= 0

.PHONY: dev-aliasing help preflight lock build doctor test-select p2-prior p2-smoke p2-gate-a p2-grid p3 p4 p5 p5-run p5-verify test-p5 test-cpu test-gpu test-failure test-all \
	smoke audit-sources fetch verify-data replay pilot freeze evaluate report \
	verify reproduce resume paired clean detector-check detector-unit detector-parity dev-pilot dev-compare \
	phy-check verify-dev report-dev clean-preview dev-compare-task dev-compare-2p5 build-phy-host

help:
	@echo "Targets: preflight lock build doctor test-cpu test-gpu test-failure test-all"
	@echo "         smoke audit-sources fetch verify-data replay pilot freeze evaluate"
	@echo "         report verify reproduce resume paired"

preflight:
	@echo "$(RUN) preflight"
	@$(RUN) preflight

lock:
	@echo "$(RUN) lock"
	@$(RUN) lock

build:
	@echo "$(COMPOSE) build"
	@$(COMPOSE) build
	@bash scripts/record_image.sh "$(IMAGE)"

doctor:
	@echo "project=$(COMPOSE_PROJECT_NAME) service=isac image=$(ISAC_IMAGE) id=$(ISAC_IMAGE_ID) sha=$(ISAC_SOURCE_SHA) tree=$(ISAC_TREE_HASH) gpu=$(GPU) output=artifacts,evidence"
	@$(COMPOSE) config >/tmp/voc-glrt-compose.rendered.yml
	@echo "rendered compose: /tmp/voc-glrt-compose.rendered.yml"
	@$(RUN) doctor

test-cpu:
	@echo "$(RUN) test --kind cpu"
	@$(RUN) test --kind cpu

test-select:  # make test-select TESTS="tests/test_phase2.py -x"; same container as test-cpu
	@echo "$(COMPOSE) run --rm -T --entrypoint python isac -m pytest $(TESTS)"
	@$(COMPOSE) run --rm -T --entrypoint python isac -m pytest -q -p no:cacheprovider --basetemp=/tmp/pytest $(TESTS)

p2-prior:  # Phase 2 step 0/1: recompute the previous 5% tables and audit the lead join
	@echo "project=$(COMPOSE_PROJECT_NAME) service=isac image=$(ISAC_IMAGE) id=$(ISAC_IMAGE_ID) sha=$(ISAC_SOURCE_SHA) tree=$(ISAC_TREE_HASH) output=evidence/phase2-20261212/prior_recompute"
	@$(RUN) p2-prior

P2_ARGS ?=
p2-smoke p2-gate-a p2-grid:  # make p2-gate-a P2_ARGS="dev|freeze|validate"
	@echo "project=$(COMPOSE_PROJECT_NAME) service=isac image=$(ISAC_IMAGE) id=$(ISAC_IMAGE_ID) sha=$(ISAC_SOURCE_SHA) tree=$(ISAC_TREE_HASH) cmd=$@ $(P2_ARGS)"
	@$(RUN) $@ $(P2_ARGS)

test-gpu:
	@echo "$(RUN) test --kind gpu --gpu $(GPU)"
	@$(RUN) test --kind gpu --gpu $(GPU)

test-failure:
	@echo "$(RUN) test --kind failure"
	@$(RUN) test --kind failure

test-all:
	@echo "$(RUN) test --kind all"
	@$(RUN) test --kind all

smoke:
	@echo "$(RUN) smoke --gpu $(GPU)"
	@$(RUN) smoke --gpu $(GPU)

audit-sources:
	@echo "$(RUN) audit-sources"
	@$(RUN) audit-sources

fetch:
	@test -n "$(SOURCE)" && test -n "$(RUNS)" || (echo "usage: make fetch SOURCE=nvidia RUNS=002,008"; exit 2)
	@echo "$(COMPOSE) run --rm -T fetch fetch --source $(SOURCE) --runs $(RUNS) --include-trace-bytes $(TRACE_BYTES)"
	@$(COMPOSE) run --rm -T fetch fetch --source $(SOURCE) --runs $(RUNS) --include-trace-bytes $(TRACE_BYTES)

verify-data:
	@echo "$(RUN) verify-data"
	@$(RUN) verify-data

replay:
	@test -n "$(RUNS)" || (echo "usage: make replay RUNS=002,008 GPU=0"; exit 2)
	@echo "$(RUN) replay --runs $(RUNS) --gpu $(GPU)"
	@$(RUN) replay --runs $(RUNS) --gpu $(GPU)

pilot:
	@test -n "$(PLAN)" || (echo "usage: make pilot PLAN=configs/pilot.yaml GPU=0"; exit 2)
	@echo "$(RUN) pilot --plan /workspace/$(PLAN) --gpu $(GPU)"
	@$(RUN) pilot --plan /workspace/$(PLAN) --gpu $(GPU)

freeze:
	@test -n "$(PLAN)" || (echo "usage: make freeze PLAN=configs/confirmatory.yaml"; exit 2)
	@echo "$(RUN) freeze --plan /workspace/$(PLAN)"
	@$(RUN) freeze --plan /workspace/$(PLAN)

evaluate:
	@test -n "$(PLAN)" || (echo "usage: make evaluate PLAN=configs/confirmatory.yaml GPUS=0"; exit 2)
	@echo "$(RUN) evaluate --plan /workspace/$(PLAN) --gpus $(GPUS)"
	@$(RUN) evaluate --plan /workspace/$(PLAN) --gpus $(or $(GPUS),0)

report:
	@test -n "$(STUDY_ID)" || (echo "usage: make report STUDY_ID=<id>"; exit 2)
	@echo "$(RUN) report --study-id $(STUDY_ID)"
	@$(RUN) report --study-id $(STUDY_ID)

verify:
	@test -n "$(STUDY_ID)" || (echo "usage: make verify STUDY_ID=<id>"; exit 2)
	@echo "$(RUN) verify --study-id $(STUDY_ID)"
	@$(RUN) verify --study-id $(STUDY_ID)

reproduce:
	@test -n "$(RUN_ID)" || (echo "usage: make reproduce RUN_ID=<id>"; exit 2)
	@echo "$(RUN) reproduce --run-id $(RUN_ID)"
	@$(RUN) reproduce --run-id $(RUN_ID)

resume:
	@test -n "$(RUN_ID)" || (echo "usage: make resume RUN_ID=<id>"; exit 2)
	@echo "$(RUN) resume --run-id $(RUN_ID)"
	@$(RUN) resume --run-id $(RUN_ID)

paired:
	@echo "$(RUN) paired $(if $(STUDY_ID),--study-id $(STUDY_ID),)"
	@$(RUN) paired $(if $(STUDY_ID),--study-id $(STUDY_ID),)

accept:
	@echo "$(RUN) accept --write-tracker $(if $(IDS),--ids $(IDS),)"
	@$(RUN) accept --write-tracker $(if $(IDS),--ids $(IDS),)

AUDIT_REF_DIR ?= $(abspath ../TheVOC-oracle-audit/artifacts/detector-feasibility/worlds)

detector-check: detector-unit detector-parity

detector-unit:
	@echo "project=$(COMPOSE_PROJECT_NAME) service=isac image=$(ISAC_IMAGE) id=$(ISAC_IMAGE_ID) sha=$(ISAC_SOURCE_SHA) tree=$(ISAC_TREE_HASH) gpu=0"
	@$(RUN) detector-check

# The raw audit arrays are mounted read-only only when the directory exists.
# Without them the parity still compares every aggregate reference row.
detector-parity:
	@echo "project=$(COMPOSE_PROJECT_NAME) service=isac image=$(ISAC_IMAGE) id=$(ISAC_IMAGE_ID) sha=$(ISAC_SOURCE_SHA) tree=$(ISAC_TREE_HASH) audit_ref=$(if $(wildcard $(AUDIT_REF_DIR)),$(AUDIT_REF_DIR):ro,not mounted)"
	@AUDIT_REF_DIR=$(AUDIT_REF_DIR) $(COMPOSE) $(if $(wildcard $(AUDIT_REF_DIR)),-f compose.parity.yaml,) run --rm -T isac detector-parity

dev-pilot:
	@echo "project=$(COMPOSE_PROJECT_NAME) service=isac image=$(ISAC_IMAGE) id=$(ISAC_IMAGE_ID) sha=$(ISAC_SOURCE_SHA) tree=$(ISAC_TREE_HASH) gpu=0 output=evidence/integration-20261212"
	@$(RUN) dev-pilot

DEV_ARGS ?=
dev-compare:
	@echo "project=$(COMPOSE_PROJECT_NAME) service=isac image=$(ISAC_IMAGE) id=$(ISAC_IMAGE_ID) sha=$(ISAC_SOURCE_SHA) tree=$(ISAC_TREE_HASH) gpu=0 output=evidence/integration-20261212 args=$(DEV_ARGS)"
	@$(RUN) dev-compare $(DEV_ARGS)

# Same design on the task-driven traffic branch, and at the 2.5% cap (core arms only).
dev-compare-task:
	@$(MAKE) --no-print-directory dev-compare DEV_ARGS="--mode TASK_DRIVEN --core-only"

dev-compare-2p5:
	@$(MAKE) --no-print-directory dev-compare DEV_ARGS="--budget 0.025 --core-only"

verify-dev:
	@$(RUN) verify-dev $(VERIFY_ARGS)

report-dev:
	@$(RUN) report-dev $(VERIFY_ARGS)

PHY_BASE_ID ?= sha256:75b5cad677816ae533cc16e01832f97a7cd4972f32ade4a46b3732ce3e7989f3
PHY_HOST_TAG ?= 1.1.0
# Build a new versioned tag; the existing isaclab-phy-host:1.0.0 and isaclab-phy:1.0.0 are kept.
build-phy-host:
	@test "$$(docker image inspect --format '{{.Id}}' isaclab:1.0.0)" = "$(PHY_BASE_ID)" || \
	  (echo "base image isaclab:1.0.0 is not $(PHY_BASE_ID); refusing to build"; exit 1)
	@docker image inspect isaclab-phy-host:$(PHY_HOST_TAG) >/dev/null 2>&1 && \
	  (echo "isaclab-phy-host:$(PHY_HOST_TAG) already exists; choose another PHY_HOST_TAG"; exit 1) || true
	docker build -f docker/Dockerfile.phy_host --build-arg BASE_IMAGE_ID=$(PHY_BASE_ID) \
	  -t isaclab-phy-host:$(PHY_HOST_TAG) .

phy-check:
	@echo "project=voc-glrt-phy service=phy-host image=isaclab-phy-host:$(or $(PHY_HOST_TAG),1.1.0) gpu=0"
	@docker image inspect --format "{{.Id}}" isaclab-phy-host:$(or $(PHY_HOST_TAG),1.1.0)
	@COMPOSE_PROJECT_NAME=voc-glrt-phy ISAC_SOURCE_SHA=$(ISAC_SOURCE_SHA) ISAC_TREE_HASH=$(ISAC_TREE_HASH) \
	  docker compose -f compose.phy_host.yaml -f compose.phy.integration.yaml run --rm -T phy-host phy-check

clean-preview:
	@bash scripts/clean_preview.sh

clean:
	rm -rf artifacts/smoke artifacts/tmp

# usage: make dev-aliasing RAW=artifacts/.../stage2_validation OUT=evidence/.../aliasing.json
dev-aliasing:
	@$(RUN) dev-aliasing --raw $(RAW) --out $(OUT)

P3_ARGS ?=
p3:  # make p3 P3_ARGS="manifest|gate_dataset|gate|..." (Phase 3 stages; see evidence/phase3-20261212/protocol.md)
	@echo "project=$(COMPOSE_PROJECT_NAME) service=isac image=$(ISAC_IMAGE) id=$(ISAC_IMAGE_ID) sha=$(ISAC_SOURCE_SHA) tree=$(ISAC_TREE_HASH) cmd=p3 $(P3_ARGS)"
	@$(RUN) p3 $(P3_ARGS)

P4_ARGS ?=
p4:  # make p4 P4_ARGS="<stage>" (Phase 4 stages; see evidence/phase4-20261213/protocol.md)
	@echo "project=$(COMPOSE_PROJECT_NAME) service=isac image=$(ISAC_IMAGE) id=$(ISAC_IMAGE_ID) sha=$(ISAC_SOURCE_SHA) tree=$(ISAC_TREE_HASH) cmd=p4 $(P4_ARGS)"
	@$(RUN) p4 $(P4_ARGS)

# Phase 5 (cue-control study; see evidence/phase5-20261213/protocol.md). Always an explicit Compose project name.
P5_ARGS ?=
COMPOSE5 = docker compose -p $(COMPOSE_PROJECT_NAME) -f compose.yaml -f compose.integration.yaml -f compose.phase5.yaml
export P5_LOCK_COMMIT := $(shell git log -1 --format=%H -- evidence/phase5-20261213/lock.json 2>/dev/null)
p5:  # make p5 P5_ARGS="<stage> [--workers N]"
	@echo "project=$(COMPOSE_PROJECT_NAME) service=isac image=$(ISAC_IMAGE) id=$(ISAC_IMAGE_ID) sha=$(ISAC_SOURCE_SHA) tree=$(ISAC_TREE_HASH) lock_commit=$(P5_LOCK_COMMIT) cmd=p5 $(P5_ARGS)"
	@$(COMPOSE5) run --rm -T isac p5 $(P5_ARGS)

PYTEST_ARGS ?= tests/test_phase5.py
test-p5:  # make test-p5 PYTEST_ARGS="tests/test_phase5.py -k adapter" (selected tests, inside the container)
	@$(COMPOSE5) run --rm -T --entrypoint python isac -m pytest -q -p no:cacheprovider --basetemp=/tmp/pytest $(PYTEST_ARGS)

p5-verify:  # standalone recount of the paired results from the raw records (imports nothing from isaclab)
	@$(COMPOSE5) run --rm -T --entrypoint python isac /workspace/scripts/p5_independent_verify.py \
	  --raw /workspace/artifacts/phase5-20261213/eval/records --evidence /workspace/evidence/phase5-20261213 \
	  --out /workspace/evidence/phase5-20261213/results/independent_verification.json

p5-run:  # the one locked evaluation: requires a clean tree and a committed lock
	@test -z "$$(git status --porcelain)" || { echo "refusing: working tree is not clean"; exit 1; }
	@test -n "$(P5_LOCK_COMMIT)" || { echo "refusing: lock.json is not committed"; exit 1; }
	@echo "project=$(COMPOSE_PROJECT_NAME) sha=$(ISAC_SOURCE_SHA) tree=$(ISAC_TREE_HASH) lock_commit=$(P5_LOCK_COMMIT) cmd=p5 run"
	@$(COMPOSE5) run --rm -T isac p5 run --workers 56
