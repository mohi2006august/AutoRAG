"""Choosing the winner and checking it on the holdout (FR-06).

1. `select`: the top-N feasible trials are re-scored on the CV folds. The
   one-standard-error rule picks the winner, a strictly simpler fallback is
   declared, and nested CV estimates how optimistic the search was.
2. `release_check`: the winner, its fallback and the baseline are scored on
   the locked holdout in a single audited access, once per release. If the
   winner's holdout score falls clearly below what the optimiser saw, the
   simpler fallback ships instead.

Gaps are reported raw and baseline-adjusted. Splits of a few dozen questions
can differ in difficulty, so even an untuned config scores differently on
each. Subtracting the baseline's own gap leaves the part the search caused,
and verdicts use that adjusted gap whenever a baseline exists.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import optuna

from autorag.dsl.compile import PipelineConfig
from autorag.evals.builder import EvalSet
from autorag.evals.metrics import standard_error
from autorag.guard.complexity import complexity
from autorag.guard.nested_cv import (
    Candidate,
    Verdict,
    fold_scores,
    gap_verdict,
    nested_cv,
    one_standard_error,
    simpler_fallback,
)
from autorag.log import get_logger
from autorag.optimize.optuna_runner import best_feasible_trials, trial_config
from autorag.types import Question
from autorag.workspace import Workspace

log = get_logger(__name__)

ReleaseStatus = Literal["verified", "overfit_fallback", "warn", "unverified"]


class GuardError(RuntimeError):
    pass


@dataclass(frozen=True)
class CandidateReport:
    trial: int
    describe: str
    complexity: float
    opt_score: float
    cv_mean: float
    cv_se: float
    fold_scores: list[float]
    gap: float
    # Gap minus the baseline's gap on the same splits (equals `gap` without a baseline).
    adjusted_gap: float
    config: dict[str, Any]


@dataclass(frozen=True)
class Selection:
    metric: str
    winner: int
    best_cv: int
    fallback: int | None
    gap_verdict: Verdict
    nested: dict[str, Any]
    candidates: list[CandidateReport] = field(default_factory=list)
    # The baseline's opt/CV scores, when the spec has one.
    baseline: dict[str, Any] | None = None

    def candidate(self, trial: int) -> CandidateReport:
        return next(c for c in self.candidates if c.trial == trial)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Selection:
        return cls(
            **{k: v for k, v in data.items() if k != "candidates"},
            candidates=[CandidateReport(**c) for c in data["candidates"]],
        )


def _cv_candidate(
    ws: Workspace,
    evalset: EvalSet,
    name: str,
    config: PipelineConfig,
    opt_score: float,
    record_as: int,
) -> Candidate:
    metric = ws.spec.objective.maximize
    result = ws.orchestrator.evaluate(config, evalset.cv)
    ws.results.record(ws.study_name, record_as, "cv", len(evalset.cv), result.results)
    return Candidate(
        name=name,
        complexity=complexity(config),
        opt_score=opt_score,
        fold_scores=fold_scores(result.scores(metric), evalset.folds()),
    )


def select(
    ws: Workspace, study: optuna.Study, evalset: EvalSet, top_n: int | None = None
) -> Selection:
    metric = ws.spec.objective.maximize
    trials = best_feasible_trials(study, top_n or ws.spec.guard.top_n)
    if not trials:
        raise GuardError("no completed trial satisfies the constraints; nothing to select")

    baseline_gap = 0.0
    baseline_info = None
    baseline_attrs = study.user_attrs.get("baseline")
    if baseline_attrs:
        baseline_config = ws.compiled.config_from(baseline_attrs["config"])
        reference = _cv_candidate(
            ws,
            evalset,
            "baseline",
            baseline_config,
            baseline_attrs["metrics"][metric],
            record_as=-1,
        )
        baseline_gap = reference.gap
        baseline_info = {
            "opt": reference.opt_score,
            "cv_mean": reference.cv_mean,
            "cv_se": reference.cv_se,
            "gap": reference.gap,
            "config": baseline_attrs["config"],
            "describe": baseline_attrs["describe"],
        }

    candidates: list[Candidate] = []
    reports: list[CandidateReport] = []
    for trial in trials:
        config = trial_config(ws, trial)
        candidate = _cv_candidate(
            ws,
            evalset,
            str(trial.number),
            config,
            float(trial.user_attrs["metrics"][metric]),
            trial.number,
        )
        candidates.append(candidate)
        reports.append(
            CandidateReport(
                trial=trial.number,
                describe=config.describe(),
                complexity=candidate.complexity,
                opt_score=candidate.opt_score,
                cv_mean=candidate.cv_mean,
                cv_se=candidate.cv_se,
                fold_scores=list(candidate.fold_scores),
                gap=candidate.gap,
                adjusted_gap=candidate.gap - baseline_gap,
                config=config.flat(),
            )
        )

    chosen, best = one_standard_error(candidates)
    fallback = simpler_fallback(candidates, chosen)
    nested = nested_cv(candidates) if len(evalset.folds()) >= 2 else None
    chosen_report = next(r for r in reports if r.trial == int(chosen.name))
    selection = Selection(
        metric=metric,
        winner=int(chosen.name),
        best_cv=int(best.name),
        fallback=int(fallback.name) if fallback else None,
        gap_verdict=gap_verdict(chosen_report.adjusted_gap, ws.spec.guard.max_gap, chosen.cv_se),
        nested={
            "mean": nested.mean,
            "se": nested.se,
            "optimism": nested.optimism,
            "naive_best": nested.naive_best,
            "outer_scores": list(nested.outer_scores),
            "selected": [int(s) for s in nested.selected],
        }
        if nested
        else {},
        candidates=reports,
        baseline=baseline_info,
    )
    study.set_user_attr("selection", selection.to_dict())
    log.info(
        "winner_selected",
        trial=selection.winner,
        best_cv=selection.best_cv,
        cv=f"{chosen.cv_mean:.4f}+-{chosen.cv_se:.4f}",
        gap=chosen.gap,
        adjusted_gap=chosen_report.adjusted_gap,
        verdict=selection.gap_verdict,
    )
    return selection


def load_selection(study: optuna.Study) -> Selection | None:
    data = study.user_attrs.get("selection")
    return Selection.from_dict(data) if data else None


@dataclass(frozen=True)
class ReleaseCheck:
    release: str
    metric: str
    status: ReleaseStatus
    chosen: str
    chosen_trial: int
    message: str
    results: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_MESSAGES = {
    "verified": "holdout confirms the optimisation score",
    "overfit_fallback": "likely overfitting to eval set, simpler config chosen",
    "warn": "holdout gap above tolerance but within noise; add holdout questions to confirm",
    "unverified": "holdout score is well below the optimisation score and no simpler config held up",
}


def release_check(
    ws: Workspace,
    study: optuna.Study,
    evalset: EvalSet,
    selection: Selection,
    release: str,
    reason: str = "release check",
    allow_repeat: bool = False,
) -> ReleaseCheck:
    metric = selection.metric
    trials = {"winner": selection.winner}
    if selection.fallback is not None:
        trials["fallback"] = selection.fallback
    configs: dict[str, PipelineConfig] = {
        name: ws.compiled.config_from(selection.candidate(number).config)
        for name, number in trials.items()
    }
    opt_scores = {name: selection.candidate(number).opt_score for name, number in trials.items()}
    if selection.baseline:
        # Declared up front with the others: still a single look at the holdout.
        configs["baseline"] = ws.compiled.config_from(selection.baseline["config"])
        opt_scores["baseline"] = selection.baseline["opt"]

    def evaluate(questions: list[Question], config: PipelineConfig) -> dict[str, float]:
        result = ws.orchestrator.evaluate(config, questions)
        scores = [r.metrics[metric] for r in result.results]
        return {**result.summary, "holdout_se": standard_error(scores), "n": float(len(scores))}

    aggregates = evalset.holdout.evaluate(
        release, configs, evaluate, reason=reason, allow_repeat=allow_repeat
    )

    baseline_gap = 0.0
    baseline_se = 0.0
    if "baseline" in aggregates:
        baseline_gap = opt_scores["baseline"] - aggregates["baseline"][metric]
        baseline_se = aggregates["baseline"]["holdout_se"]

    results: dict[str, dict[str, Any]] = {}
    for name in configs:
        holdout = aggregates[name][metric]
        gap = opt_scores[name] - holdout
        adjusted = gap - baseline_gap if name != "baseline" else gap
        se = aggregates[name]["holdout_se"]
        combined_se = math.hypot(se, baseline_se) if name != "baseline" and baseline_se else se
        entry: dict[str, Any] = {
            "trial": trials.get(name, -1),
            "opt": opt_scores[name],
            "holdout": holdout,
            "holdout_se": se,
            "n": int(aggregates[name]["n"]),
            "gap": gap,
            "adjusted_gap": adjusted,
            "verdict": gap_verdict(adjusted, ws.spec.guard.max_gap, combined_se),
            "metrics": aggregates[name],
        }
        if name in trials:
            candidate = selection.candidate(trials[name])
            entry |= {"cv_mean": candidate.cv_mean, "cv_se": candidate.cv_se}
        elif selection.baseline:
            entry |= {
                "cv_mean": selection.baseline["cv_mean"],
                "cv_se": selection.baseline["cv_se"],
            }
        results[name] = entry

    winner = results["winner"]["verdict"]
    fallback = results.get("fallback", {}).get("verdict")
    if winner == "pass":
        status, chosen = "verified", "winner"
    elif fallback == "pass":
        status, chosen = "overfit_fallback", "fallback"
    elif winner == "warn":
        status, chosen = "warn", "winner"
    else:
        status, chosen = "unverified", "winner"
    check = ReleaseCheck(
        release=release,
        metric=metric,
        status=status,
        chosen=chosen,
        chosen_trial=trials[chosen],
        message=_MESSAGES[status],
        results=results,
    )
    study.set_user_attr(f"release:{release}", check.to_dict())
    log.info("release_checked", release=release, status=status, chosen=chosen, trial=trials[chosen])
    return check
