from pathlib import Path

import pytest

from autorag.corpus import CorpusError, load_corpus
from autorag.hashing import canonical_json, combine_keys, stable_hash
from autorag.text import content_words, count_tokens, normalise_answer, sentence_spans, words
from autorag.types import Span


def test_sentence_spans_respect_headings_and_paragraphs():
    text = "# Title\nFirst sentence. Second one here!\n\n- item one\n- item two\n"
    sentences = [text[s:e] for s, e in sentence_spans(text)]
    assert sentences == [
        "# Title",
        "First sentence.",
        "Second one here!",
        "- item one",
        "- item two",
    ]


def test_sentence_spans_are_exact_offsets():
    text = "Alpha beta.  Gamma delta? Epsilon."
    for start, end in sentence_spans(text):
        assert text[start:end] == text[start:end].strip()
    assert len(sentence_spans(text)) == 3


def test_words_stem_plurals_and_drop_stopwords():
    assert words("Replicas and Policies") == ["replica", "and", "policy"]
    assert content_words("What is the write-ahead log?") == ["write", "ahead", "log"]


def test_count_tokens_counts_words_and_punctuation():
    assert count_tokens("Hello, world!") == 4


def test_normalise_answer_strips_articles_and_punctuation():
    assert normalise_answer("The  Write-Ahead Log.") == "write ahead log"


def test_stable_hash_ignores_key_order_and_float_noise():
    assert stable_hash({"a": 1, "b": 0.1}) == stable_hash({"b": 0.1 + 1e-17, "a": 1})
    assert stable_hash({"a": 1}) != stable_hash({"a": 2})
    assert canonical_json((1, 2)) == "[1,2]"


def test_combine_keys_is_order_sensitive():
    assert combine_keys("a", "b") != combine_keys("b", "a")


def test_span_overlap():
    span = Span(doc_id="d", start=10, end=20)
    assert span.overlap("d", 15, 30) == 5
    assert span.overlap("d", 20, 30) == 0
    assert span.overlap("other", 0, 100) == 0


def test_load_corpus_normalises_newlines_and_hashes_content(tmp_path: Path):
    (tmp_path / "a.md").write_bytes(b"# Alpha\r\nBody text.\r\n")
    (tmp_path / "b.txt").write_text("Plain body.", encoding="utf-8")
    corpus = load_corpus(tmp_path)
    assert [d.doc_id for d in corpus.documents] == ["a.md", "b.txt"]
    assert corpus.by_id["a.md"].text == "# Alpha\nBody text.\n"
    assert corpus.by_id["a.md"].title == "Alpha"

    key_before = corpus.key
    (tmp_path / "b.txt").write_text("Plain body, edited.", encoding="utf-8")
    assert load_corpus(tmp_path).key != key_before


def test_load_corpus_rejects_empty_directory(tmp_path: Path):
    with pytest.raises(CorpusError):
        load_corpus(tmp_path)
