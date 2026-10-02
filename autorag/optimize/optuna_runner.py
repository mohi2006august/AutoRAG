"""Optuna TPE + Hyperband over the pipeline's search space (FR-03).

Each trial samples a config, then climbs the fidelity rungs (50 -> 150 -> all
opt questions). Hyperband prunes trials that trail their bracket at a rung,
so most of the budget goes to promising configs. Constraints (latency, cost)
are passed to TPE as Optuna constraints, so infeasible regions are learned
rather than just filtered at the end.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import optuna

from autorag.budget import BudgetExhaustedError
from autorag.dsl.compile import PipelineConfig
from autorag.guard.complexity import complexity
from autorag.log import get_logger
from autorag.optimize.fidelity import rotation_epoch, rungs, stratified_order
from autorag.optimize.orchestrator import EvalResult
from autorag.types import Question
from autorag.workspace import Workspace

log = get_logger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)

BASELINE_TRIAL = -1


@dataclass(frozen=True)
class RunSummary:
    study_name: str
    trials: int
    complete: int
    pruned: int
    failed: int
    best_trial: int | None
    best_value: float | None
    baseline_value: float | None
    spend: dict[str, float | None]
    cache_hit_rate: float
    seconds: float
    stopped_by_budget: bool


def _round(metrics: dict[str, float]) -> dict[str, float]:
    return {k: round(float(v), 6) for k, v in metrics.items()}


def feasible(trial: optuna.trial.FrozenTrial) -> bool:
    return all(v <= 0 for v in trial.user_attrs.get("constraints", []))


def best_feasible_trials(study: optuna.Study, n: int = 1) -> list[optuna.trial.FrozenTrial]:
    """Top completed trials that satisfy every constraint (Optuna's best_trial ignores them)."""
    done = [
        t
        for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        if feasible(t) and t.value is not None
    ]
    return sorted(done, key=lambda t: (-t.value, t.number))[:n]


class Optimizer:
    def __init__(self, workspace: Workspace, opt_questions: Sequence[Question]) -> None:
        self.ws = workspace
        self.spec = workspace.spec
        self.questions = tuple(opt_questions)
        fidelity = self.spec.optimizer.fidelity
        self.rungs = rungs(len(self.questions), fidelity.min_questions, fidelity.eta)
        self.constraints = self.spec.objective.parsed_constraints()
        self._orders: dict[int, list[Question]] = {}

    # -- study ---------------------------------------------------------------------

    def _sampler(self) -> optuna.samplers.BaseSampler:
        opts = self.spec.optimizer
        if opts.sampler == "random":
            return optuna.samplers.RandomSampler(seed=opts.seed)
        if opts.sampler == "grid":
            return optuna.samplers.GridSampler(self.ws.compiled.grid(), seed=opts.seed)
        with warnings.catch_warnings():
            # multivariate/group TPE is marked experimental but handles conditional spaces best.
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            return optuna.samplers.TPESampler(
                seed=opts.seed,
                multivariate=True,
                group=True,
                constant_liar=opts.n_jobs > 1,
                n_startup_trials=min(10, max(3, opts.trials // 10)),
            )

    def _pruner(self) -> optuna.pruners.BasePruner:
        if len(self.rungs) < 2:
            return optuna.pruners.NopPruner()
        return optuna.pruners.HyperbandPruner(
            min_resource=self.rungs[0],
            max_resource=self.rungs[-1],
            reduction_factor=self.spec.optimizer.fidelity.eta,
        )

    def study(self) -> optuna.Study:
        study = optuna.create_study(
            storage=self.ws.storage_url,
            study_name=self.ws.study_name,
            direction="maximize",
            sampler=self._sampler(),
            pruner=self._pruner(),
            load_if_exists=True,
        )
        study.set_user_attr("objective", self.spec.objective.maximize)
        study.set_user_attr("rungs", self.rungs)
        study.set_user_attr("constraints", [str(c) for c in self.constraints])
        return study

    # -- objective -----------------------------------------------------------------

    def objective_value(self, result: EvalResult) -> float:
        penalty = self.spec.guard.complexity_penalty * complexity(result.config)
        return result.summary[self.spec.objective.maximize] - penalty

    def violations(self, summary: dict[str, float]) -> list[float]:
        return [c.violation(summary[c.metric]) for c in self.constraints]

    def _order(self, epoch: int) -> list[Question]:
        if epoch not in self._orders:
            self._orders[epoch] = stratified_order(
                self.questions, seed=self.spec.optimizer.seed * 1000 + epoch
            )
        return self._orders[epoch]

    def _record_attrs(self, trial: optuna.Trial, result: EvalResult, size: int) -> None:
        trial.set_user_attr("fidelity", size)
        trial.set_user_attr("metrics", _round(result.summary))
        trial.set_user_attr("constraints", self.violations(result.summary))
        trial.set_user_attr("config", result.config.flat())
        trial.set_user_attr("describe", result.config.describe())
        trial.set_user_attr("complexity", complexity(result.config))
        trial.set_user_attr("spend_usd", round(self.ws.budget.spent_usd, 6))

    def objective(self, trial: optuna.Trial) -> float:
        config = self.ws.compiled.sample(trial)
        epoch = rotation_epoch(trial.number, self.spec.optimizer.rotate_every)
        trial.set_user_attr("epoch", epoch)
        order = self._order(epoch)
        result: EvalResult | None = None
        for size in self.rungs:
            result = self.ws.orchestrator.evaluate(config, order[:size])
            value = self.objective_value(result)
            self._record_attrs(trial, result, size)
            trial.report(value, size)
            if size < self.rungs[-1] and trial.should_prune():
                self._set_constraints(trial, result)
                self.ws.results.record(
                    self.ws.study_name, trial.number, "opt", size, result.results
                )
                raise optuna.TrialPruned()
        assert result is not None
        self._set_constraints(trial, result)
        self.ws.results.record(
            self.ws.study_name, trial.number, "opt", self.rungs[-1], result.results
        )
        return value

    def _set_constraints(self, trial: optuna.Trial, result: EvalResult) -> None:
        """Hand the final violations to TPE; Optuna accepts each constraint once per trial."""
        for constraint, violation in zip(
            self.constraints, self.violations(result.summary), strict=True
        ):
            trial.set_constraint(constraint.metric, violation)

    # -- baseline ------------------------------------------------------------------

    def evaluate_baseline(self, study: optuna.Study) -> dict[str, Any] | None:
        baseline = self.ws.compiled.baseline()
        if baseline is None:
            return None
        result = self.ws.orchestrator.evaluate(baseline, self.questions)
        record = {
            "value": self.objective_value(result),
            "metrics": _round(result.summary),
            "config": result.config.flat(),
            "describe": result.config.describe(),
            "complexity": complexity(result.config),
            "feasible": all(v <= 0 for v in self.violations(result.summary)),
        }
        study.set_user_attr("baseline", record)
        self.ws.results.record(
            self.ws.study_name, BASELINE_TRIAL, "opt", len(self.questions), result.results
        )
        log.info("baseline_evaluated", value=record["value"], config=record["describe"])
        return record

    # -- run -----------------------------------------------------------------------

    def run(
        self,
        n_trials: int | None = None,
        timeout: float | None = None,
        callbacks: Sequence[Callable[[optuna.Study, optuna.trial.FrozenTrial], None]] = (),
    ) -> RunSummary:
        started = time.perf_counter()
        study = self.study()
        baseline = study.user_attrs.get("baseline") or self.evaluate_baseline(study)
        stopped_by_budget = False

        def budget_guard(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            nonlocal stopped_by_budget
            if self.ws.budget.exhausted:
                stopped_by_budget = True
                log.warning("budget_exhausted_stopping", **self.ws.budget.snapshot())
                study.stop()

        def progress(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            log.info(
                "trial_finished",
                number=trial.number,
                state=trial.state.name,
                value=trial.value if trial.value is not None else "-",
                fidelity=trial.user_attrs.get("fidelity", 0),
                config=trial.user_attrs.get("describe", ""),
            )

        log.info(
            "optimisation_started",
            study=self.ws.study_name,
            trials=n_trials or self.spec.optimizer.trials,
            rungs=self.rungs,
            sampler=self.spec.optimizer.sampler,
        )
        if not self.ws.budget.exhausted:
            study.optimize(
                self.objective,
                n_trials=n_trials or self.spec.optimizer.trials,
                timeout=timeout,
                n_jobs=self.spec.optimizer.n_jobs,
                catch=(BudgetExhaustedError,),
                callbacks=[budget_guard, progress, *callbacks],
            )
        else:
            stopped_by_budget = True
        return self.summarise(study, baseline, time.perf_counter() - started, stopped_by_budget)

    def summarise(
        self,
        study: optuna.Study,
        baseline: dict[str, Any] | None,
        seconds: float,
        stopped_by_budget: bool,
    ) -> RunSummary:
        states = [t.state for t in study.get_trials(deepcopy=False)]
        best = best_feasible_trials(study, 1)
        return RunSummary(
            study_name=study.study_name,
            trials=len(states),
            complete=states.count(optuna.trial.TrialState.COMPLETE),
            pruned=states.count(optuna.trial.TrialState.PRUNED),
            failed=states.count(optuna.trial.TrialState.FAIL),
            best_trial=best[0].number if best else None,
            best_value=best[0].value if best else None,
            baseline_value=baseline["value"] if baseline else None,
            spend=self.ws.budget.snapshot(),
            cache_hit_rate=self.ws.store.stats().hit_rate,
            seconds=seconds,
            stopped_by_budget=stopped_by_budget,
        )


def trial_config(workspace: Workspace, trial: optuna.trial.FrozenTrial) -> PipelineConfig:
    """Rebuild the exact config a finished trial ran, with fine-tuned models pinned."""
    return workspace.compiled.config_from(trial.user_attrs["config"])
