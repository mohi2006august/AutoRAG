"""FR-01: declarative YAML of stages with typed search spaces."""

import re
from pathlib import Path

import optuna
import pytest
import yaml

from autorag.dsl.compile import (
    PipelineConfig,
    compile_pipeline,
    downstream,
    reused_when_changed,
)
from autorag.dsl.schema import SpecError, load_spec, parse_spec
from autorag.dsl.search_spaces import Condition, ConditionError, FloatSpec, IntSpec, grid_values

ROOT = Path(__file__).resolve().parents[1]


def technical_md_example() -> dict:
    """The pipeline.yaml example from TECHNICAL.md, verbatim."""
    text = (ROOT / "TECHNICAL.md").read_text(encoding="utf-8")
    block = re.search(r"```yaml\n# pipeline.yaml\n(.*?)```", text, re.DOTALL)
    assert block, "TECHNICAL.md lost its pipeline.yaml example"
    return yaml.safe_load(block.group(1))


def test_technical_md_example_compiles():
    compiled = compile_pipeline(parse_spec(technical_md_example()))
    names = [p.qualified for p in compiled.params]
    assert names == [
        "chunk.strategy",
        "chunk.size_tokens",
        "chunk.overlap",
        "embed.model",
        "retrieve.mode",
        "retrieve.hybrid_alpha",
        "retrieve.top_k",
        "rerank.model",
        "rerank.keep",
        "pack.order",
        "pack.budget_tokens",
    ]
    alpha = next(p for p in compiled.params if p.name == "hybrid_alpha")
    assert alpha.condition is not None
    constraints = {str(c) for c in compiled.spec.objective.parsed_constraints()}
    assert constraints == {"p95_latency_ms < 4000", "usd_per_1k_queries < 5"}


def test_conditional_params_only_sampled_when_active():
    compiled = compile_pipeline(parse_spec(technical_md_example()))
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    configs = []

    def objective(trial):
        configs.append((compiled.sample(trial), dict(trial.params)))
        return 0.0

    study.optimize(objective, n_trials=40)
    modes = set()
    for config, params in configs:
        modes.add(config.retrieve.mode)
        assert ("retrieve.hybrid_alpha" in params) == (config.retrieve.mode == "hybrid")
        assert 128 <= config.chunk.size_tokens <= 1024
        assert isinstance(config, PipelineConfig)
    assert modes == {"dense", "bm25", "hybrid"}


def test_trial_params_round_trip_through_enqueue():
    compiled = compile_pipeline(parse_spec(technical_md_example()))
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
    sampled = []
    study.optimize(lambda t: sampled.append(compiled.sample(t)) or 0.0, n_trials=1)

    replay = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=99))
    replay.enqueue_trial(compiled.trial_params(sampled[0]))
    again = []
    replay.optimize(lambda t: again.append(compiled.sample(t)) or 0.0, n_trials=1)
    assert again[0] == sampled[0]
    assert compiled.config_from(replay.trials[0].params) == sampled[0]


def test_fixed_values_and_baseline():
    spec = parse_spec(
        {
            "stages": {
                "chunk": {"strategy": "heading", "size_tokens": {"int": [64, 512]}},
                "generate": {"prompt": "cited"},
            },
            "baseline": {"chunk": {"size_tokens": 256}, "retrieve": {"mode": "bm25"}},
        }
    )
    compiled = compile_pipeline(spec)
    base = compiled.baseline()
    assert base.chunk.strategy == "heading"  # fixed value applies to the baseline too
    assert base.chunk.size_tokens == 256
    assert base.retrieve.mode == "bm25"
    assert base.generate.prompt == "cited"
    assert "heading-chunk 256" in base.describe()


@pytest.mark.parametrize(
    ("stages", "message"),
    [
        ({"chonk": {}}, "unknown stages"),
        ({"chunk": {"sise": 3}}, "not a parameter"),
        ({"chunk": {"strategy": {"choice": ["fixed", "magic"]}}}, "stages.chunk.strategy"),
        ({"embed": {"model": {"choice": ["hash-1024", "word2vec"]}}}, "unknown embedding model"),
        ({"rerank": {"model": "colbert"}}, "unknown re-ranker"),
        ({"generate": {"model": "gpt-x"}}, "unknown generator"),
        ({"retrieve": {"top_k": {"int": [10, 500]}}}, "candidate_depth"),
        (
            {
                "retrieve": {
                    "hybrid_alpha": {"float": [0.2, 0.8], "when": "mode == 'hybrid'"},
                    "mode": {"choice": ["dense", "hybrid"]},
                }
            },
            "sampled later",
        ),
        (
            {"retrieve": {"top_k": {"int": [5, 50], "when": "__import__('os').system('x')"}}},
            "unsupported",
        ),
        ({"retrieve": {"top_k": {"int": [5, 50], "when": "bogus.param > 1"}}}, "unknown"),
    ],
)
def test_compile_errors_are_specific(stages, message):
    with pytest.raises(SpecError, match=message):
        compile_pipeline(parse_spec({"stages": stages}))


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"stages": {"chunk": {"size_tokens": {"int": [512, 128]}}}}, "low < high"),
        ({"stages": {"chunk": {"overlap": {"float": [0.0, 0.3], "log": True}}}}, "low > 0"),
        ({"objective": {"maximize": "p95_latency_ms"}}, "objective.maximize"),
        ({"objective": {"constraints": {"p95_latency_ms": "about 4s"}}}, "must look like"),
        ({"objective": {"constraints": {"vibes": "< 1"}}}, "unknown constraint"),
        ({"evalset": {"splits": {"opt": 0.5, "cv": 0.5, "holdout": 0.5}}}, "sum to 1"),
        ({"optimiser": {}}, "optimiser"),
    ],
)
def test_schema_errors(raw, message):
    with pytest.raises(SpecError, match=message):
        parse_spec(raw)


def test_constraint_violation_follows_optuna_convention():
    constraint = parse_spec(
        {"objective": {"constraints": {"p95_latency_ms": "< 4000", "recall_at_k": ">= 0.8"}}}
    ).objective.parsed_constraints()
    latency, recall = sorted(constraint, key=lambda c: c.metric)
    assert latency.violation(3000) < 0 and latency.satisfied(3000)
    assert latency.violation(4500) == 500
    assert recall.violation(0.9) < 0 and not recall.satisfied(0.7)


def test_condition_language():
    cond = Condition("mode in ['hybrid', 'dense'] and not top_k > 50", stage="retrieve")
    assert cond.references == {"retrieve.mode", "retrieve.top_k"}
    assert cond({"retrieve.mode": "hybrid", "retrieve.top_k": 20})
    assert not cond({"retrieve.mode": "bm25", "retrieve.top_k": 20})
    assert Condition("rerank.model != 'none'", stage="pack")({"rerank.model": "lexical"})
    with pytest.raises(ConditionError):
        Condition("open('x')", stage="chunk")
    with pytest.raises(ConditionError):
        Condition("mode.__class__.__name__", stage="chunk")


def test_grid_values():
    assert grid_values(IntSpec.model_validate({"int": [1, 3]}), 5) == [1, 2, 3]
    assert grid_values(IntSpec.model_validate({"int": [128, 1024], "log": True}), 4) == [
        128,
        256,
        512,
        1024,
    ]
    assert grid_values(FloatSpec.model_validate({"float": [0.0, 0.3]}), 4) == [0.0, 0.1, 0.2, 0.3]


def test_grid_search_covers_the_grid():
    compiled = compile_pipeline(
        parse_spec(
            {
                "stages": {
                    "chunk": {"strategy": {"choice": ["fixed", "heading"]}},
                    "retrieve": {"top_k": {"int": [10, 30]}},
                },
                "optimizer": {"grid_points": 3},
            }
        )
    )
    grid = compiled.grid()
    assert grid == {"chunk.strategy": ["fixed", "heading"], "retrieve.top_k": [10, 20, 30]}
    study = optuna.create_study(sampler=optuna.samplers.GridSampler(grid, seed=0))
    seen = set()
    study.optimize(
        lambda t: seen.add((c := compiled.sample(t)).chunk.strategy + str(c.retrieve.top_k)) or 0.0,
        n_trials=6,
    )
    assert len(seen) == 6
    assert compiled.size() == 2 * 21


def test_dag_cache_reuse():
    assert reused_when_changed("rerank") == ("chunk", "embed", "index", "bm25", "retrieve")
    assert reused_when_changed("embed") == ("chunk", "bm25")
    assert downstream("chunk") >= {"embed", "index", "bm25", "retrieve", "generate"}


def test_load_spec_resolves_paths_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = tmp_path / "conf" / "pipeline.yaml"
    config.parent.mkdir()
    config.write_text("corpus: ../docs\nbudget: {usd: 10}\n", encoding="utf-8")
    monkeypatch.setenv("AUTORAG_BUDGET_USD", "150")
    monkeypatch.setenv("JUDGE_MODELS", "lexical, claude-haiku-4-5")
    spec = load_spec(config)
    assert spec.corpus_path == (tmp_path / "docs").resolve()
    assert spec.workdir_path == (tmp_path / "conf" / ".autorag").resolve()
    assert spec.budget.usd == 150
    assert spec.judges == ["lexical", "claude-haiku-4-5"]


def test_load_spec_reports_missing_and_malformed_files(tmp_path: Path):
    with pytest.raises(SpecError, match="not found"):
        load_spec(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(SpecError, match="mapping"):
        load_spec(bad)
