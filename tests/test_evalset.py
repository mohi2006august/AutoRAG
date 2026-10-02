"""FR-02 eval set builder, judges, splits and the locked holdout."""

import json
from collections import Counter
from pathlib import Path

import pytest

from autorag.corpus import load_corpus
from autorag.dsl.schema import EvalSetSpec, SplitSpec
from autorag.evals.builder import (
    BuilderError,
    DifficultyProbe,
    allocate,
    build_evalset,
    load_evalset,
    load_human_seeds,
    review_sample,
)
from autorag.evals.generators import (
    TemplateGenerator,
    content_overlap,
    extract_facts,
    load_generator,
)
from autorag.evals.judges import JudgePanel, agreement, load_judge
from autorag.evals.judges.claude import ClaudeJudge
from autorag.evals.judges.panel import LabelledAnswer, disagreements
from autorag.evals.relevance import ChunkLocator
from autorag.guard.holdout import HoldoutAccessError, HoldoutTamperedError, HoldoutVault
from autorag.guard.splits import leaked_groups, make_splits
from autorag.llm import LLMResponse
from autorag.types import Chunk, Document, Question, Span

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "examples" / "corpus"
SEEDS = ROOT / "examples" / "seeds.jsonl"


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(CORPUS_DIR)


# -- generators --------------------------------------------------------------------


def test_extract_facts_finds_definitions_relations_and_numbers():
    doc = Document(
        doc_id="d",
        text="The memtable is an in-memory buffer of points. The coordinator assigns shards to nodes. "
        "Snapshots are taken every 6 hours.",
    )
    kinds = {f.kind: f for f in extract_facts(doc)}
    assert kinds["definition"].subject == "The memtable"
    assert kinds["relation"].obj == "shards to nodes"
    assert kinds["numeric"].obj == "6 hours"


def test_template_generator_mix_and_determinism(corpus):
    counts = {"factoid": 20, "paraphrase": 15, "multi_hop": 8}
    first = TemplateGenerator().generate(corpus, counts, seed=3)
    second = TemplateGenerator().generate(corpus, counts, seed=3)
    assert first == second
    made = Counter(q.qtype for q in first)
    assert made["factoid"] == 20 and made["paraphrase"] == 15 and made["multi_hop"] == 8
    assert len({q.question for q in first}) == len(first)


def test_paraphrases_overlap_less_than_factoids(corpus):
    questions = TemplateGenerator().generate(corpus, {"factoid": 25, "paraphrase": 25}, seed=0)

    def mean_overlap(qtype):
        values = [
            content_overlap(
                q.question,
                corpus.by_id[q.evidence[0].doc_id].text[q.evidence[0].start : q.evidence[0].end],
            )
            for q in questions
            if q.qtype == qtype
        ]
        return sum(values) / len(values)

    assert mean_overlap("paraphrase") < mean_overlap("factoid")


def test_multi_hop_questions_need_two_passages(corpus):
    questions = TemplateGenerator().generate(corpus, {"multi_hop": 10}, seed=0)
    assert questions
    for q in questions:
        assert len(q.evidence) == 2
        assert q.evidence[0] != q.evidence[1]
        if q.question.startswith("In the statement"):
            assert "____" in q.question


def test_unknown_generator():
    with pytest.raises(ValueError):
        load_generator("gpt")


class _FakeLLM:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        return LLMResponse(json.dumps(self.payloads.pop(0)), kwargs["model"], 50, 20, 1.0)


def test_claude_generator_keeps_only_verified_quotes(corpus):
    fake = _FakeLLM(
        [
            {"question": "Q1?", "answer": "A1", "evidence_quotes": ["not in the corpus at all"]},
            {
                "question": "How long is raw data kept?",
                "answer": "30 days",
                "evidence_quotes": ["The default retention policy keeps raw data for 30 days."],
            },
        ]
        * 3
    )
    usage = []
    generator = load_generator("claude-opus-5-5", client=fake, on_usage=lambda *u: usage.append(u))
    # Pin the passage choice to retention.md so the verbatim quote can be found.
    from autorag.corpus import Corpus

    retention = Corpus(documents=(corpus.by_id["retention.md"],))
    out = generator.generate(retention, {"factoid": 1}, seed=0)
    assert len(out) == 1 and out[0].answer == "30 days"
    span = out[0].evidence[0]
    assert retention.by_id["retention.md"].text[span.start : span.end].startswith("The default")
    assert fake.calls[0]["json_schema"]["required"] == ["question", "answer", "evidence_quotes"]
    assert usage


# -- human seeds -----------------------------------------------------------------


def test_human_seeds_resolve_to_exact_spans(corpus):
    seeds = load_human_seeds(SEEDS, corpus, weight=2.0)
    assert len(seeds) == 60
    for q in seeds:
        assert q.source == "human" and q.weight == 2.0
        for span in q.evidence:
            assert corpus.by_id[span.doc_id].text[span.start : span.end].strip()
    assert sum(q.qtype == "multi_hop" for q in seeds) == 10


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (
            {"question": "q", "answer": "a", "evidence": [{"doc_id": "nope.md", "quote": "x"}]},
            "unknown doc_id",
        ),
        (
            {
                "question": "q",
                "answer": "a",
                "evidence": [{"doc_id": "glossary.md", "quote": "fabricated"}],
            },
            "quote not found",
        ),
        ({"question": "q", "answer": "a", "evidence": []}, "seeds.jsonl:1"),
    ],
)
def test_bad_seeds_are_reported_with_line_numbers(corpus, tmp_path, row, message):
    path = tmp_path / "seeds.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(BuilderError, match=message):
        load_human_seeds(path, corpus, 1.0)


def test_quotes_tolerate_rewrapped_whitespace(corpus, tmp_path):
    quote = "A quorum is a majority\n   of the replicas of a shard."
    path = tmp_path / "seeds.jsonl"
    row = {"question": "q", "answer": "a", "evidence": [{"doc_id": "glossary.md", "quote": quote}]}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert load_human_seeds(path, corpus, 1.0)[0].evidence[0].end > 0


# -- difficulty / relevance ----------------------------------------------------------


def test_difficulty_probe_orders_by_retrievability(corpus):
    probe = DifficultyProbe(corpus)
    text = corpus.by_id["security.md"].text
    start = text.index("Audit log entries are kept")
    span = Span(doc_id="security.md", start=start, end=text.index(".", start) + 1)
    assert probe.difficulty("How long are audit log entries kept?", [span]) == "easy"
    assert probe.rank("zebra", [span]) > 5


def test_chunk_locator_handles_long_spans_and_small_chunks():
    chunks = [
        Chunk(chunk_id=f"d#{i}", doc_id="d", ordinal=i, start=i * 10, end=i * 10 + 10, text="x")
        for i in range(5)
    ]
    locator = ChunkLocator(chunks)
    assert locator.covering(Span(doc_id="d", start=12, end=18)) == {1}
    # A span longer than any chunk is covered by the chunks inside it.
    assert locator.covering(Span(doc_id="d", start=5, end=45)) == {0, 1, 2, 3, 4}
    assert locator.covering(Span(doc_id="other", start=0, end=5)) == frozenset()


def test_allocate_uses_largest_remainder():
    assert allocate(10, {"factoid": 0.4, "paraphrase": 0.35, "multi_hop": 0.25}) == {
        "factoid": 4,
        "paraphrase": 4,
        "multi_hop": 2,
    }
    assert sum(allocate(7, {"factoid": 1, "paraphrase": 1, "multi_hop": 1}).values()) == 7


# -- splits ----------------------------------------------------------------------------


def _questions(n_groups, per_group=2):
    out = []
    for g in range(n_groups):
        for k in range(per_group):
            out.append(
                Question(
                    qid=f"q{g:03d}{k}",
                    question=f"question {g} {k}",
                    answer="a",
                    evidence=(Span(doc_id=f"d{g % 7}", start=g * 100, end=g * 100 + 50),),
                    source="human" if g % 3 == 0 else "synthetic",
                    qtype=("factoid", "paraphrase", "multi_hop")[k % 3],
                    difficulty=("easy", "medium", "hard")[g % 3],
                )
            )
    return out


def test_splits_are_group_aware_stratified_and_deterministic():
    questions = _questions(120)
    splits = make_splits(questions, SplitSpec(), folds=5, seed=0)
    assert not leaked_groups(splits)
    sizes = splits.sizes()
    assert sum(sizes.values()) == len(questions)
    assert sizes["opt"] == pytest.approx(0.5 * 240, abs=6)
    assert sizes["holdout"] == pytest.approx(0.2 * 240, abs=6)
    fold_sizes = [len(f) for f in splits.folds()]
    assert len(fold_sizes) == 5 and max(fold_sizes) - min(fold_sizes) <= 2
    # Every stratum is represented in the holdout roughly in proportion.
    holdout_human = sum(q.source == "human" for q in splits.holdout) / len(splits.holdout)
    overall_human = sum(q.source == "human" for q in questions) / len(questions)
    assert holdout_human == pytest.approx(overall_human, abs=0.1)
    assert make_splits(questions, SplitSpec(), folds=5, seed=0) == splits
    assert make_splits(questions, SplitSpec(), folds=5, seed=1) != splits


def test_paraphrase_twins_never_straddle_splits():
    questions = _questions(60, per_group=3)
    splits = make_splits(questions, SplitSpec(), folds=3, seed=7)
    where = {}
    for name in ("opt", "cv", "holdout"):
        for q in getattr(splits, name):
            where.setdefault(q.group, set()).add(name)
    assert all(len(names) == 1 for names in where.values())


# -- holdout vault ---------------------------------------------------------------------


def _mean_weight(questions, multiplier):
    return {"answer_correctness": multiplier * len(questions) / 10}


def test_holdout_once_per_release_with_audit_trail(tmp_path):
    vault = HoldoutVault(tmp_path)
    vault.seal(_questions(5), corpus_key="c")
    results = vault.evaluate("v1", {"winner": 1.0, "simpler": 0.5}, _mean_weight, reason="release")
    assert results == {
        "winner": {"answer_correctness": 1.0},
        "simpler": {"answer_correctness": 0.5},
    }
    with pytest.raises(HoldoutAccessError, match="already used"):
        vault.evaluate("v1", {"winner": 1.0}, _mean_weight, reason="peek again")
    vault.evaluate(
        "v1", {"winner": 1.0}, _mean_weight, reason="audited re-check", allow_repeat=True
    )
    vault.evaluate("v2", {"winner": 1.0}, _mean_weight, reason="next release")

    events = [e["event"] for e in vault.access_log()]
    assert events == ["sealed", "evaluated", "evaluated", "evaluated"]
    assert vault.access_log()[2]["repeat"] is True
    assert vault.verify_log()
    assert vault.releases_used() == {"v1", "v2"}


def test_failed_evaluation_is_logged_but_does_not_use_up_the_release(tmp_path):
    vault = HoldoutVault(tmp_path)
    vault.seal(_questions(3), corpus_key="c")

    def boom(questions, candidate):
        raise RuntimeError("pipeline crashed")

    with pytest.raises(RuntimeError):
        vault.evaluate("v1", {"winner": 1}, boom, reason="release")
    assert vault.access_log()[-1]["event"] == "failed"
    vault.evaluate("v1", {"winner": 1.0}, _mean_weight, reason="retry after fix")


def test_tampering_is_detected(tmp_path):
    vault = HoldoutVault(tmp_path)
    vault.seal(_questions(3), corpus_key="c")
    vault.evaluate("v1", {"w": 1.0}, _mean_weight, reason="r")

    log_path = tmp_path / HoldoutVault.AUDIT_LOG
    original = log_path.read_text(encoding="utf-8")
    lines = original.splitlines()
    log_path.write_text(original.replace('"release": "v1"', '"release": "v0"'), encoding="utf-8")
    assert not vault.verify_log()  # edited in place
    log_path.write_text(lines[0] + "\n", encoding="utf-8")  # truncate the evaluation record
    assert not vault.verify_log()
    with pytest.raises(HoldoutTamperedError, match="audit log"):
        vault.evaluate("v1", {"w": 1.0}, _mean_weight, reason="pretend it never happened")

    vault2 = HoldoutVault(tmp_path / "b")
    vault2.seal(_questions(3), corpus_key="c")
    sealed = tmp_path / "b" / HoldoutVault.SEALED
    sealed.write_bytes(sealed.read_bytes()[:-3] + b"xyz")
    with pytest.raises(HoldoutTamperedError, match="checksum"):
        vault2.evaluate("v1", {"w": 1.0}, _mean_weight, reason="r")


def test_sealing_twice_needs_overwrite(tmp_path):
    vault = HoldoutVault(tmp_path)
    vault.seal(_questions(2), corpus_key="c")
    with pytest.raises(HoldoutAccessError):
        vault.seal(_questions(2), corpus_key="c")
    vault.seal(_questions(3), corpus_key="c", overwrite=True)
    assert vault.size == 6 and vault.access_log()[-1]["event"] == "resealed"


# -- builder end to end ------------------------------------------------------------


def test_build_evalset_end_to_end(corpus, tmp_path):
    spec = EvalSetSpec(n=120)
    built = build_evalset(corpus, spec, tmp_path, TemplateGenerator(), human_path=SEEDS)
    manifest = built.manifest
    assert manifest["questions"] == 120
    assert manifest["by_source"] == {"human": 48, "synthetic": 72}
    assert sum(manifest["splits"].values()) == 120
    assert built.holdout.size == manifest["splits"]["holdout"]

    loaded = load_evalset(tmp_path, corpus)
    assert loaded.opt == built.opt and len(loaded.folds()) == 5
    holdout_free = {q.qid for q in [*loaded.opt, *loaded.cv]}
    assert {q.qid for q in review_sample(loaded, 20)} <= holdout_free
    assert len(review_sample(loaded, 20)) == 20

    with pytest.raises(BuilderError, match="overwrite"):
        build_evalset(corpus, spec, tmp_path, TemplateGenerator(), human_path=SEEDS)


def test_short_human_set_is_filled_and_reported(corpus, tmp_path):
    built = build_evalset(
        corpus, EvalSetSpec(n=40, synthetic_fraction=0.5), tmp_path, TemplateGenerator()
    )
    assert built.manifest["by_source"] == {"synthetic": 40}
    assert any("human" in w for w in built.manifest["warnings"])


def test_load_evalset_detects_edits_and_corpus_changes(corpus, tmp_path):
    build_evalset(corpus, EvalSetSpec(n=40), tmp_path, TemplateGenerator(), human_path=SEEDS)
    changed = load_corpus(CORPUS_DIR)
    object.__setattr__(changed, "documents", changed.documents[1:])
    changed.__dict__.pop("key", None)
    with pytest.raises(BuilderError, match="corpus changed"):
        load_evalset(tmp_path, changed)
    opt = tmp_path / "evalset" / "opt.jsonl"
    opt.write_text(opt.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(BuilderError, match="opt.jsonl changed"):
        load_evalset(tmp_path)


# -- judges ----------------------------------------------------------------------------


def test_offline_judges():
    lexical, semantic = load_judge("lexical"), load_judge("semantic")
    gold = "three replicas"
    good = "Each shard keeps three replicas across zones."
    for judge in (lexical, semantic):
        assert judge.judge("q", gold, good, good).score > 0.7
        assert judge.judge("q", gold, "Tokens expire daily.", "").score < 0.3
        assert judge.judge("q", gold, "I don't know.", "").score == 0.0
    rambling = good + " " + "Unrelated filler sentence about other topics. " * 20
    assert lexical.judge("q", gold, rambling, "").score < lexical.judge("q", gold, good, "").score


def test_panel_combines_and_checks_agreement():
    panel = JudgePanel.from_names(["lexical", "semantic"])
    judgements = panel.judge_all(
        "q", "three replicas", "Three replicas per shard.", "Three replicas per shard."
    )
    score, faithful = panel.combine(judgements)
    assert 0 < score <= 1 and faithful == 1.0

    pairs = agreement({"a": [0, 0.5, 1, 1], "b": [0, 0.4, 0.9, 1], "c": [1, 0, 0, 1]})
    flagged = disagreements(pairs)
    assert any("a vs c" in f for f in flagged) and not any("a vs b" in f for f in flagged)


def test_panel_calibration_against_human_grades():
    panel = JudgePanel.from_names(["lexical"])
    labelled = [
        LabelledAnswer(
            question="q", gold="three replicas", prediction="three replicas", human_score=1.0
        ),
        LabelledAnswer(
            question="q", gold="three replicas", prediction="two shards", human_score=0.0
        ),
    ]
    (report,) = panel.calibrate(labelled)
    assert report.n == 2 and report.pearson > 0.9 and report.mean_abs_error < 0.3


def test_claude_judge_parses_rubric_scores():
    fake = _FakeLLM([{"correctness": 3, "faithfulness": 4, "rationale": "minor omission"}])
    judgement = ClaudeJudge("claude-haiku-4-5", client=fake).judge("q", "gold", "pred", "ctx")
    assert judgement.score == 0.75 and judgement.faithfulness == 1.0
    assert fake.calls[0]["model"] == "claude-haiku-4-5"
    assert "Reference answer:\ngold" in fake.calls[0]["user"]
