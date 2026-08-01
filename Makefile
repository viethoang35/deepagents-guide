# Deep Agents Hands-on Guide — convenience targets (see README for details).
#
# Usage:
#   make sync          # install deps
#   make b5            # run Step 5 (repo-ops agent)
#   make eval          # run model regression eval (costs tokens)
#   make help          # list all targets

PYTHON := env -u PYTHONPATH uv run --no-sync .venv/bin/python
PHOENIX := env -u PYTHONPATH uv run --no-sync python -m phoenix.server.main serve

.PHONY: help sync compile \
	b2 b2-advanced b3 b4 b4-interactive b5 b5-interactive b5-docker b5b b5b-interactive verify-docker b6 \
	b7 b7b b8 b8b b12 \
	b9 b9-interactive b9-live b10 b10-interactive b11 b11-interactive \
	eval eval-mini phoenix

help:
	@echo "Deep Agents Guide — make targets"
	@echo ""
	@echo "Setup:"
	@echo "  sync              uv sync (install dependencies)"
	@echo "  compile           py_compile all scripts + evals"
	@echo ""
	@echo "Part 1 — Harness:"
	@echo "  b2                B2 quickstart (single agent + tool)"
	@echo "  b2-advanced       B2 advanced (sub-agent + filesystem + streaming)"
	@echo "  b3                B3 multi-model orchestrator"
	@echo "  b4                B4 hardened agent (auto-approve)"
	@echo "  b4-interactive    B4 with manual HITL approval"
	@echo "  b5                B5 repo-ops agent (auto-approve)"
	@echo "  b5-interactive    B5 with manual HITL approval"
	@echo "  b5-docker         B5 repo-ops in Docker sandbox (Tier 3)"
	@echo "  b5b               B5b fix bug + open draft PR (needs GITHUB_TOKEN + --repo)"
	@echo "  b5b-interactive   B5b with manual HITL approval"
	@echo "  verify-docker     Smoke-test Docker sandbox (no API calls)"
	@echo "  b6                B6 cross-thread memory"
	@echo "  b7                B7 LangSmith trace (orchestrator/researcher)"
	@echo "  b7b               B7b StateGraph multi-agent trace"
	@echo "  b8                B8 LangSmith eval (cloud)"
	@echo "  b8b               B8b Phoenix eval (local)"
	@echo "  b12               B12 cost/token tracking"
	@echo ""
	@echo "Part 2 — Real-world:"
	@echo "  b9                B9 PR review (mock comment)"
	@echo "  b9-interactive    B9 with manual approval"
	@echo "  b9-live           B9 against a real GitHub PR (needs GITHUB_TOKEN)"
	@echo "  b10               B10 support triage"
	@echo "  b10-interactive   B10 with manual escalation approval"
	@echo "  b11               B11 ops/infra triage"
	@echo "  b11-interactive   B11 with manual incident approval"
	@echo ""
	@echo "Eval:"
	@echo "  eval              pytest evals/ (default models, costs tokens)"
	@echo "  eval-mini         eval with gpt-4o-mini only (cheaper CI-style run)"
	@echo "  phoenix           start local Phoenix server (for b8b / b12)"

sync:
	uv sync

compile:
	$(PYTHON) -m py_compile harness/*.py scripts/*.py evals/*.py

b2:
	$(PYTHON) scripts/B2_quickstart.py

b2-advanced:
	$(PYTHON) scripts/B2_advanced.py

b3:
	$(PYTHON) scripts/B3_nemotron_deep_agent.py

b4:
	$(PYTHON) scripts/B4_hardened_agent.py

b4-interactive:
	$(PYTHON) scripts/B4_hardened_agent.py --interactive

b5:
	$(PYTHON) scripts/B5_repo_ops_agent.py

b5-interactive:
	$(PYTHON) scripts/B5_repo_ops_agent.py --interactive

b5-docker:
	$(PYTHON) scripts/B5_repo_ops_agent.py --docker

b5b:
	@echo "Usage: make b5b REPO=owner/repo [BASE=main] [INTERACTIVE=1] [DOCKER=1]"
	@test -n "$(REPO)" || (echo "Set REPO=owner/repo"; exit 1)
	$(PYTHON) scripts/B5b_repo_ops_open_pr.py --repo $(REPO) --base $(or $(BASE),main) \
		$(if $(filter 1,$(INTERACTIVE)),--interactive,) \
		$(if $(filter 1,$(DOCKER)),--docker,)

b5b-interactive:
	@echo "Usage: make b5b-interactive REPO=owner/repo [BASE=main]"
	@test -n "$(REPO)" || (echo "Set REPO=owner/repo"; exit 1)
	$(PYTHON) scripts/B5b_repo_ops_open_pr.py --repo $(REPO) --base $(or $(BASE),main) --interactive

verify-docker:
	$(PYTHON) scripts/B5b_repo_ops_open_pr.py --verify-docker-only

b6:
	$(PYTHON) scripts/B6_cross_thread_memory.py

b7:
	$(PYTHON) scripts/B7_langsmith_trace.py

b7b:
	$(PYTHON) scripts/B7b_multi_agent_trace.py

b8:
	$(PYTHON) scripts/B8_langsmith_eval.py

b8b:
	$(PYTHON) scripts/B8b_phoenix_eval.py

b12:
	$(PYTHON) scripts/B12_cost_tracking.py

b9:
	$(PYTHON) scripts/B9_pr_review_agent.py

b9-interactive:
	$(PYTHON) scripts/B9_pr_review_agent.py --interactive

b9-live:
	@echo "Usage: make b9-live REPO=owner/repo PR=1 [TEST_DIR=path] [INTERACTIVE=1]"
	@test -n "$(REPO)" && test -n "$(PR)" || (echo "Set REPO=owner/repo and PR=<number>"; exit 1)
	$(PYTHON) scripts/B9_pr_review_agent_live.py --repo $(REPO) --pr $(PR) \
		$(if $(TEST_DIR),--test-dir $(TEST_DIR),) \
		$(if $(filter 1,$(INTERACTIVE)),--interactive,)

b10:
	$(PYTHON) scripts/B10_support_triage_agent.py

b10-interactive:
	$(PYTHON) scripts/B10_support_triage_agent.py --interactive

b11:
	$(PYTHON) scripts/B11_ops_infra_triage_agent.py

b11-interactive:
	$(PYTHON) scripts/B11_ops_infra_triage_agent.py --interactive

eval:
	$(PYTHON) -m pytest evals/ -v

eval-mini:
	EVAL_MODELS=openrouter:openai/gpt-4o-mini $(PYTHON) -m pytest evals/ -v

phoenix:
	$(PHOENIX)
