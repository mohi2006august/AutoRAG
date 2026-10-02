"""FR-06 overfitting guard: synthetic overfit scenarios, selection, holdout release, export."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from autorag.cli import app
from autorag.evals.builder import build_evalset
from autorag.evals.generators import TemplateGenerator
from autorag.export import ExportError, export_release, load_release, next_release
from autorag.guard.complexity import complexity, complexity_terms
from autorag.guard.holdout import HoldoutAccessError
from autorag.guard.nested_cv import (
    Candidate,
    fold_scores,
    gap_verdict,
    nested_cv,
    one_standard_error,
    simpler_fallback,
)
from autorag.guard.selection import Selection, load_selection, release_check, select
from autorag.optimize.optuna_runner import Optimizer
from autorag.types import Question, Span
from autorag.workspace import Workspace

# -- statistics on synthetic scenarios ---------------------------------------------------


def _noisy_candidates(rng, n=30, folds=5, true=0.7, noise=0.05):
    """Configs that are all equally good in truth; any spread is noise."""
    return [
        Candidate(
            name=str(i),
            complexity=float(rng.uniform(0, 1)),
            opt_score=true,
            fold_scores=tuple(true + rng.normal(0, noise, folds)),
        )
        for i in range(n)
    ]


def test_naive_best_is_optimistic_and_nested_cv_corrects_it():
    naive_errors, nested_errors, optimism = [], [], []
    for seed in range(40):
        result = nested_cv(_noisy_candidates(np.random.default_rng(seed)))
        naive_errors.append(result.naive_best - 0.7)
        nested_errors.append(result.mean - 0.7)
        optimism.append(result.optimism)
    # Picking the max of 30 equally good configs looks better than it is...
    assert np.mean(naive_errors) > 0.02
    # ...while nested CV's estimate of the selection procedure is close to the truth.
    assert abs(np.mean(nested_errors)) < np.mean(naive_errors) / 3
    assert np.mean(optimism) > 0.02


def test_one_standard_error_prefers_the_simpler_config():
    best = Candidate(
        "best", complexity=0.9, opt_score=0.8, fold_scores=(0.82, 0.78, 0.80, 0.84, 0.76)
    )
    close = Candidate(
        "close", complexity=0.3, opt_score=0.79, fold_scores=(0.80, 0.77, 0.79, 0.81, 0.78)
    )
    weak = Candidate(
        "weak", complexity=0.1, opt_score=0.7, fold_scores=(0.70, 0.69, 0.71, 0.70, 0.70)
    )
    chosen, top = one_standard_error([best, close, weak])
    assert top.name == "best"
    assert chosen.name == "close"
    assert simpler_fallback([best, close, weak], chosen).name == "weak"
    assert simpler_fallback([best, close], close) is None


def test_gap_verdicts():
    assert gap_verdict(0.01, max_gap=0.02, se=0.05) == "pass"
    assert gap_verdict(0.05, max_gap=0.02, se=0.05) == "warn"  # over, but within noise
    assert gap_verdict(0.20, max_gap=0.02, se=0.03) == "fail"


def test_overfit_candidate_has_a_large_gap():
    overfit = Candidate("x", 0.5, opt_score=0.92, fold_scores=(0.70, 0.71, 0.69))
    assert overfit.gap == pytest.approx(0.22)
    assert gap_verdict(overfit.gap, 0.02, overfit.cv_se) == "fail"


def test_fold_scores_are_weighted_and_missing_counts_as_zero():
    def q(qid, fold, weight=1.0):
        return Question(
            qid=qid,
            question="q",
            answer="a",
            evidence=(Span(doc_id="d", start=0, end=1),),
            weight=weight,
            fold=fold,
        )

    folds = [[q("a", 0, 2.0), q("b", 0)], [q("c", 1)]]
    assert fold_scores({"a": 1.0, "b": 0.0, "c": 0.5}, folds) == pytest.approx((2 / 3, 0.5))
    assert fold_scores({}, folds) == (0.0, 0.0)


def test_nested_cv_validates_folds():
    with pytest.raises(ValueError):
        nested_cv([Candidate("a", 0, 0, (0.5,))])


def test_complexity_counts_machinery(spec_path):
    ws = Workspace.open(spec_path)
    simple = ws.compiled.config_from_nested(
        {"retrieve": {"mode": "bm25", "top_k": 5}, "rerank": {"model": "none"}}
    )
    heavy = ws.compiled.config_from_nested(
        {
            "retrieve": {"mode": "hybrid", "top_k": 60},
            "rerank": {"model": "lexical"},
            "pack": {"compression": "extractive"},
        }
    )
    assert complexity(simple) < complexity(heavy)
    assert set(complexity_terms(simple)) == {
        "reranker",
        "finetuned_embedder",
        "finetuned_reranker",
        "hybrid",
        "top_k",
        "context_budget",
        "compression",
        "overlap",
    }
    ws.close()


# -- end to end --------------------------------------------------------------------------


@pytest.fixture
def optimised(spec_path):
    ws = Workspace.open(spec_path)
    evalset = build_evalset(
        ws.corpus,
        ws.spec.evalset,
        ws.workdir,
        TemplateGenerator(),
        human_path=ws.spec.resolve(ws.spec.evalset.human),
    )
    optimizer = Optimizer(ws, evalset.opt)
    optimizer.run(n_trials=8)
    yield ws, optimizer.study(), evalset
    ws.close()


@pytest.mark.slow
def test_select_release_export_and_query(optimised):
    ws, study, evalset = optimised
    selection = select(ws, study, evalset, top_n=3)
    assert selection.winner in {c.trial for c in selection.candidates}
    assert len(selection.candidates[0].fold_scores) == 5
    assert load_selection(study) == selection
    assert ws.results.question_results(ws.study_name, selection.winner, "cv")

    assert selection.baseline is not None
    winner = selection.candidate(selection.winner)
    assert winner.adjusted_gap == pytest.approx(winner.gap - selection.baseline["gap"])

    check = release_check(ws, study, evalset, selection, "v1")
    assert check.status in {"verified", "overfit_fallback", "warn", "unverified"}
    assert check.results["winner"]["n"] == evalset.holdout.size
    # The baseline rides along in the same single access, as the reference.
    assert "baseline" in check.results
    assert len([e for e in evalset.holdout.access_log() if e["event"] == "evaluated"]) == 1
    # Per-question holdout results never reach the results store.
    assert not ws.results._rows("SELECT * FROM question_results WHERE split = 'holdout'", [])
    with pytest.raises(HoldoutAccessError):
        release_check(ws, study, evalset, selection, "v1")

    path = export_release(
        ws, selection, check, study.user_attrs.get("baseline"), allow_unverified=True
    )
    config, document = load_release(path)
    assert document["evaluation"]["status"] == check.status
    assert document["provenance"]["corpus_key"] == ws.corpus.key
    assert set(document["provenance"]["artifacts"]) >= {"chunk"}
    assert next_release(ws.exports_dir) == "v2"
    answer = ws.orchestrator.answer(config, "How long are audit log entries kept?")
    assert answer.answer and answer.context

    with pytest.raises(ExportError, match="immutable"):
        export_release(ws, selection, check, allow_unverified=True)

    tampered = yaml.safe_load((path / "pipeline.yaml").read_text(encoding="utf-8"))
    tampered["stages"]["retrieve"]["top_k"] = 99
    (path / "pipeline.yaml").write_text(yaml.safe_dump(tampered), encoding="utf-8")
    with pytest.raises(ExportError, match="edited"):
        load_release(path)


@pytest.mark.slow
def test_overfit_winner_falls_back_to_the_simpler_config(optimised):
    ws, study, evalset = optimised
    selection = select(ws, study, evalset, top_n=8)
    by_complexity = sorted(selection.candidates, key=lambda c: c.complexity)
    simplest, heaviest = by_complexity[0], by_complexity[-1]
    assert simplest.complexity < heaviest.complexity
    # Pretend the search badly over-rated a heavy winner: opt says 1.0, and the
    # simple fallback was under-rated, so only the winner can fail the holdout.
    inflated = [
        dataclasses.replace(c, opt_score=1.0)
        if c.trial == heaviest.trial
        else dataclasses.replace(c, opt_score=0.0)
        if c.trial == simplest.trial
        else c
        for c in selection.candidates
    ]
    rigged = dataclasses.replace(
        selection, winner=heaviest.trial, fallback=simplest.trial, candidates=inflated
    )
    check = release_check(ws, study, evalset, rigged, "v-overfit")
    assert check.results["winner"]["verdict"] == "fail"
    assert check.status == "overfit_fallback"
    assert check.chosen_trial == simplest.trial
    assert "simpler config chosen" in check.message

    with pytest.raises(ExportError, match="holdout check"):
        export_release(
            ws, dataclasses.replace(rigged), dataclasses.replace(check, status="unverified")
        )


@pytest.mark.slow
def test_cli_release_flow(spec_path):
    runner = CliRunner()
    result = runner.invoke(app, ["optimize", "--config", str(spec_path), "--trials", "6"])
    assert result.exit_code == 0, result.output
    assert "Top candidates on CV folds" in result.output
    exported = runner.invoke(app, ["export", "--config", str(spec_path), "--allow-unverified"])
    assert exported.exit_code == 0, exported.output
    assert "Release v1" in exported.output and "Exported" in exported.output
    answer = runner.invoke(
        app, ["query", "How long are audit log entries kept?", "--config", str(spec_path)]
    )
    assert answer.exit_code == 0, answer.output
    assert "v1" in answer.output


def test_selection_round_trips():
    data = {
        "metric": "answer_correctness",
        "winner": 1,
        "best_cv": 2,
        "fallback": None,
        "gap_verdict": "pass",
        "nested": {},
        "candidates": [
            {
                "trial": 1,
                "describe": "d",
                "complexity": 0.1,
                "opt_score": 0.5,
                "cv_mean": 0.5,
                "cv_se": 0.01,
                "fold_scores": [0.5],
                "gap": 0.0,
                "adjusted_gap": 0.0,
                "config": {},
            },
        ],
        "baseline": None,
    }
    assert Selection.from_dict(data).to_dict() == data
