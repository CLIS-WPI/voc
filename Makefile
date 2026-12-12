SHELL := /bin/bash
COMPOSE ?= docker compose
IMAGE ?= isaclab:1.0.0
RUN = $(COMPOSE) run --rm -T isac
GPU ?= 0

.PHONY: help preflight lock build doctor test-cpu test-gpu test-failure test-all \
	smoke audit-sources fetch verify-data replay pilot freeze evaluate report \
	verify reproduce resume paired clean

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
	@echo "$(RUN) doctor"
	@$(RUN) doctor

test-cpu:
	@echo "$(RUN) test --kind cpu"
	@$(RUN) test --kind cpu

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
	@echo "$(COMPOSE) run --rm -T fetch fetch --source $(SOURCE) --runs $(RUNS)"
	@$(COMPOSE) run --rm -T fetch fetch --source $(SOURCE) --runs $(RUNS)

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

clean:
	rm -rf artifacts/smoke artifacts/tmp
