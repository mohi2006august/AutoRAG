"""FR-03 optimiser, orchestrator caching and budgets, plus the tiny-corpus smoke test."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import optuna
import pytest
from typer.testing import CliRunner

from autorag.budget import Budget, BudgetExhaustedError, PriceTable
from autorag.cli import app
from autorag.dsl.schema import Price
from autorag.evals.builder import build_evalset
from autorag.evals.generators import TemplateGenerator
from autorag.llm import LLMResponse
from autorag.optimize.fidelity import rotation_epoch, rungs, stratified_order
from autorag.optimize.optuna_runner import Optimizer, best_feasible_trials, trial_config
from autorag.types import Question, Span
from autorag.workspace import Workspace

from .conftest import write_spec


def _workspace(spec_path: Path) -> tuple[Workspace, object]:
    ws = Workspace.open(spec_path)
    evalset = build_evalset(
        ws.corpus,
        ws.spec.evalset,
        ws.workdir,
        TemplateGenerator(),
        human_path=ws.spec.resolve(ws.spec.evalset.human),
    )
    return ws, evalset


# -- fidelity --------------------------------------------------------------------------


def test_rungs_follow_the_hyperband_ladder():
    assert rungs(500, 50, 3) == [50, 150, 500]
    assert rungs(1000, 50, 3) == [50, 150, 450, 1000]
    assert rungs(76, 50, 3) == [9, 27, 76]
    assert rungs(10, 50, 3) == [5, 10]
    assert rungs(3, 50, 3) == [3]


def test_stratified_order_keeps_the_mix_in_every_prefix():
    questions = [
        Question(
            qid=f"q{i:03d}",
            question="q",
            answer="a",
            evidence=(Span(doc_id="d", start=i, end=i + 1),),
            source="human" if i % 4 == 0 else "synthetic",
        )
        for i in range(100)
    ]
    order = stratified_order(questions, seed=0)
    assert sorted(q.qid for q in order) == sorted(q.qid for q in questions)
    for size in (8, 20, 40):
        human = sum(q.source == "human" for q in order[:size])
        assert abs(human / size - 0.25) <= 1 / size + 0.01
    assert order == stratified_order(questions, seed=0)
    assert order != stratified_order(questions, seed=1)


def test_rotation_epochs():
    assert [rotation_epoch(n, 3) for n in range(7)] == [0, 0, 0, 1, 1, 1, 2]
    assert rotation_epoch(99, 0) == 0


# -- budget ----------------------------------------------------------------------------


def test_budget_caps_and_persists(tmp_path: Path):
    state = tmp_path / "spend.json"
    budget = Budget(usd_cap=1.0, state_path=state)
    budget.charge_usd(0.6, "a")
    budget.check()
    budget.charge_usd(0.5, "b")
    assert budget.exhausted
    with pytest.raises(BudgetExhaustedError, match="budget exhausted"):
        budget.check("generation")
    assert Budget(usd_cap=5.0, state_path=state).spent_usd == pytest.approx(1.1)


def test_compute_cap():
    budget = Budget(compute_hours_cap=0.001)
    budget.charge_compute(4.0, "embed")
    assert budget.exhausted


def test_price_table():
    prices = PriceTable({"extractive": Price(input_per_mtok=1.0, output_per_mtok=5.0)})
    assert prices.cost("claude-opus-5-5", 1_000_000, 0) == pytest.approx(4.0)
    assert prices.cost("extractive", 1000, 100) == pytest.approx(0.0015)
    assert prices.cost("mystery", 10, 10) == 0.0
    assert prices.billable("claude-haiku-4-5") and not prices.billable("extractive")


# -- orchestrator caching ----------------------------------------------------------------


def test_reevaluation_is_served_entirely_from_cache(spec_path):
    ws, evalset = _workspace(spec_path)
    config = ws.compiled.config_from_nested(
        {"retrieve": {"mode": "hybrid", "top_k": 20}, "rerank": {"model": "lexical", "keep": 4}}
    )
    first = ws.orchestrator.evaluate(config, evalset.opt)
    ws.store.reset_stats()
    second = ws.orchestrator.evaluate(config, evalset.opt)
    stats = ws.store.stats()
    assert stats.misses == 0 and stats.hits > 0
    assert second.summary == first.summary
    ws.close()


def test_late_stage_change_reuses_upstream_work(spec_path):
    ws, evalset = _workspace(spec_path)
    base = {"retrieve": {"mode": "hybrid", "top_k": 20}, "rerank": {"model": "lexical", "keep": 4}}
    ws.orchestrator.evaluate(ws.compiled.config_from_nested(base), evalset.opt)

    ws.store.reset_stats()
    keep_changed = {**base, "rerank": {"model": "lexical", "keep": 2}}
    ws.orchestrator.evaluate(ws.compiled.config_from_nested(keep_changed), evalset.opt)
    stages = ws.store.stats().stages
    for stage in ("embed_query", "retrieve", "rerank"):
        assert stages[stage].misses == 0, stage

    ws.store.reset_stats()
    top_k_changed = {**base, "retrieve": {"mode": "hybrid", "top_k": 30}}
    ws.orchestrator.evaluate(ws.compiled.config_from_nested(top_k_changed), evalset.opt)
    stages = ws.store.stats().stages
    assert stages["retrieve"].misses == 0  # cached at candidate depth, sliced to top_k
    assert stages["rerank"].misses > 0  # a different candidate list to re-rank
    ws.close()


def test_per_question_metrics_are_populated(spec_path):
    ws, evalset = _workspace(spec_path)
    result = ws.orchestrator.evaluate(ws.compiled.config_from_nested({}), evalset.opt[:5])
    for row in result.results:
        assert 0.0 <= row.metrics["answer_correctness"] <= 1.0
        assert set(row.judges) == {"lexical", "semantic"}
        assert row.context and set(row.context) <= set(row.ranked)
    assert result.summary["usd_per_1k_queries"] > 0  # the example prices the extractive model
    assert ws.budget.spent_usd == 0  # notional prices never draw down the real budget
    ws.close()


class _FakeClaude:
    def __init__(self):
        self.calls = 0

    def complete(self, **kwargs):
        self.calls += 1
        return LLMResponse("Each shard keeps three replicas.", kwargs["model"], 1000, 20, 3.0)


def test_claude_spend_is_charged_once_and_capped(tmp_path):
    spec_path = write_spec(
        tmp_path,
        budget={"usd": 0.02},
        stages={"generate": {"model": "claude-haiku-4-5"}},
    )
    fake = _FakeClaude()
    ws = Workspace.open(spec_path, llm_client=fake)
    evalset = build_evalset(ws.corpus, ws.spec.evalset, ws.workdir, TemplateGenerator())
    config = ws.compiled.config_from_nested({})
    ws.orchestrator.evaluate(config, evalset.opt[:3])
    per_call = PriceTable().cost("claude-haiku-4-5", 1000, 20)
    assert ws.budget.spent_usd == pytest.approx(3 * per_call)
    ws.orchestrator.evaluate(config, evalset.opt[:3])  # cache hits cost nothing
    assert fake.calls == 3

    with pytest.raises(BudgetExhaustedError):
        ws.orchestrator.evaluate(config, evalset.opt)
    assert ws.budget.spent_usd <= 0.02 + per_call
    ws.close()


# -- optimiser ---------------------------------------------------------------------------


@pytest.mark.slow
def test_tiny_corpus_optimisation_smoke(spec_path):
    """The CI smoke test: build an eval set, search, prune, record, resume."""
    ws, evalset = _workspace(spec_path)
    optimizer = Optimizer(ws, evalset.opt)
    summary = optimizer.run(n_trials=8)
    assert summary.trials == 8 and summary.failed == 0
    assert summary.complete >= 1
    assert summary.baseline_value is not None
    assert summary.cache_hit_rate > 0.2

    study = optimizer.study()
    states = Counter(t.state for t in study.trials)
    assert states[optuna.trial.TrialState.PRUNED] + states[optuna.trial.TrialState.COMPLETE] == 8
    best = best_feasible_trials(study, 3)
    assert best and best[0].value == summary.best_value
    assert trial_config(ws, best[0]).flat() == best[0].user_attrs["config"]
    assert ws.results.question_results(ws.study_name, best[0].number)
    assert study.user_attrs["baseline"]["describe"].startswith("fixed-chunk 256")

    # Re-running resumes the same study instead of starting over.
    again = Optimizer(ws, evalset.opt).run(n_trials=2)
    assert again.trials == 10
    ws.close()


def test_infeasible_constraints_leave_no_winner(tmp_path, monkeypatch):
    monkeypatch.delenv("OPTUNA_STORAGE", raising=False)
    spec_path = write_spec(
        tmp_path,
        objective={
            "maximize": "answer_correctness",
            "constraints": {"usd_per_1k_queries": "< 0.000001"},
        },
    )
    ws, evalset = _workspace(spec_path)
    summary = Optimizer(ws, evalset.opt).run(n_trials=3)
    assert summary.best_trial is None
    ws.close()


def test_budget_exhaustion_stops_the_study(tmp_path):
    spec_path = write_spec(tmp_path, budget={"usd": 0.001})
    ws, evalset = _workspace(spec_path)
    ws.budget.charge_usd(1.0, "earlier run")
    summary = Optimizer(ws, evalset.opt).run(n_trials=5)
    assert summary.stopped_by_budget and summary.trials == 0
    ws.close()


@pytest.mark.slow
def test_cli_optimize_builds_the_evalset_and_runs(spec_path):
    result = CliRunner().invoke(app, ["optimize", "--config", str(spec_path), "--trials", "3"])
    assert result.exit_code == 0, result.output
    assert "baseline" in result.output and "cache hit rate" in result.output
    review = CliRunner().invoke(app, ["evalset", "review", "--config", str(spec_path), "--n", "4"])
    assert review.exit_code == 0 and "questions for review" in review.output
    stats = CliRunner().invoke(app, ["cache", "stats", "--config", str(spec_path)])
    assert "retrieve" in stats.output
