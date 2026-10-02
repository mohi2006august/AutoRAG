from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autorag.finetune.registry import ModelRegistry, RegistryError, parse_finetuned
from autorag.llm import FALLBACK_BETA, AnthropicClient, LLMResponse
from autorag.stages import chunk, embed, generate, index, pack, rerank, retrieve
from autorag.types import Document

DOC = Document(
    doc_id="guide.md",
    title="Guide",
    text=(
        "# Storage\n"
        "The write-ahead log records every change before it is applied. "
        "Snapshots are taken every 10 minutes.\n\n"
        "## Replication\n"
        "Each shard keeps three replicas across zones. "
        "A replica that falls behind is rebuilt from the latest snapshot.\n\n"
        "# Auth\n"
        "Tokens expire after 24 hours. Refresh tokens are rotated on every use.\n"
    ),
)


# -- chunk ---------------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["fixed", "sentence_window", "heading"])
def test_chunks_keep_exact_source_spans(strategy):
    chunks = chunk.chunk_documents([DOC], chunk.ChunkParams(strategy=strategy, size_tokens=20))
    assert chunks
    for c in chunks:
        assert DOC.text[c.start : c.end] in c.text
        assert c.chunk_id == f"guide.md#{c.ordinal}"


def test_fixed_chunks_respect_size_and_overlap():
    params = chunk.ChunkParams(strategy="fixed", size_tokens=16, overlap=0.5)
    chunks = chunk.chunk_documents([DOC], params)
    from autorag.text import count_tokens

    assert all(count_tokens(c.text) <= 16 for c in chunks)
    # 50% overlap: consecutive windows share text.
    assert chunks[1].start < chunks[0].end


def test_sentence_windows_never_split_sentences():
    from autorag.text import sentence_spans

    starts = {s for s, _ in sentence_spans(DOC.text)}
    ends = {e for _, e in sentence_spans(DOC.text)}
    chunks = chunk.chunk_documents(
        [DOC], chunk.ChunkParams(strategy="sentence_window", size_tokens=30, overlap=0.0)
    )
    assert len(chunks) > 1
    for c in chunks:
        assert c.start in starts and c.end in ends


def test_heading_chunks_carry_their_parent_path():
    chunks = chunk.chunk_documents([DOC], chunk.ChunkParams(strategy="heading", size_tokens=200))
    replication = next(c for c in chunks if "three replicas" in c.text)
    assert replication.text.startswith("Storage\n## Replication")
    assert not any("Auth" in c.text and "replicas" in c.text for c in chunks)


def test_chunking_is_deterministic():
    params = chunk.ChunkParams(strategy="heading", size_tokens=24, overlap=0.2)
    assert chunk.chunk_documents([DOC], params) == chunk.chunk_documents([DOC], params)


# -- embed ---------------------------------------------------------------------


def test_hash_embedder_is_deterministic_and_normalised():
    model = embed.load_embedder("hash-1024")
    a = model.encode(["three replicas per shard"])
    b = model.encode(["three replicas per shard"])
    np.testing.assert_array_equal(a, b)
    assert a.shape == (1, 1024)
    assert np.linalg.norm(a[0]) == pytest.approx(1.0, abs=1e-5)


def test_hash_embedder_ranks_related_text_higher():
    model = embed.load_embedder("hash-4096")
    query, related, unrelated = model.encode(
        ["how many replicas per shard", "each shard keeps three replicas", "tokens expire daily"]
    )
    assert query @ related > query @ unrelated


def test_identity_adapter_matches_its_base():
    base = embed.HASH_MODELS["hash-256"]
    rng = np.random.default_rng(0)
    down = rng.normal(size=(256, 8)).astype(np.float32)
    adapter = embed.AdapterEmbedder("ft:hash-256@v0001", base, down, np.zeros((8, 256), np.float32))
    np.testing.assert_allclose(adapter.encode(["abc def"]), base.encode(["abc def"]), atol=1e-6)
    assert adapter.fingerprint != base.fingerprint and adapter.rank == 8


def test_unknown_embedder_is_a_clear_error():
    with pytest.raises(embed.EmbedderError, match="unknown embedding model"):
        embed.load_embedder("word2vec")


def test_embed_stage_output_is_read_only():
    out = embed.embed_texts(
        embed.EmbedInputs(["a b"], embed.load_embedder("hash-256")), embed.EmbedParams()
    )
    assert not out.flags.writeable


# -- index / retrieve ----------------------------------------------------------


def test_numpy_index_returns_best_first_with_stable_ties():
    vectors = np.array([[1, 0], [0, 1], [1, 0], [0.6, 0.8]], dtype=np.float32)
    ids, scores = index.NumpyIndex(vectors).search(np.array([1, 0], dtype=np.float32), 3)
    assert ids.tolist() == [0, 2, 3]
    assert scores[0] == pytest.approx(1.0)


def test_build_numpy_index_handle(tmp_path: Path):
    vectors = np.eye(3, dtype=np.float32)
    handle = index.build_index(index.IndexInputs(vectors, "idx", tmp_path), index.IndexParams())
    assert (handle.backend, handle.size, handle.dim, handle.location) == ("numpy", 3, 3, None)


def test_bm25_matches_reference_formula():
    texts = ["red apple", "green apple apple", "blue sky"]
    params = retrieve.BM25Params(k1=1.2, b=0.75)
    bm25 = retrieve.build_bm25(texts, params)
    scores = bm25.scores("apple")

    import math

    lengths = [2, 3, 2]
    avg = sum(lengths) / 3
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    for doc, tf in ((0, 1), (1, 2)):
        norm = 1 - params.b + params.b * lengths[doc] / avg
        assert scores[doc] == pytest.approx(idf * tf * (params.k1 + 1) / (tf + params.k1 * norm))
    assert scores[2] == 0
    ids, _ = bm25.search("apple", 5)
    assert ids.tolist() == [1, 0]


def test_weighted_fusion_and_rrf():
    dense = (np.array([0, 1]), np.array([0.9, 0.1]))
    sparse = (np.array([1, 2]), np.array([5.0, 1.0]))
    ids, _ = retrieve.fuse(dense, sparse, alpha=1.0, method="weighted")
    assert ids[0] == 0
    ids, _ = retrieve.fuse(dense, sparse, alpha=0.0, method="weighted")
    assert ids[0] == 1
    ids, _ = retrieve.fuse(dense, sparse, alpha=0.5, method="rrf")
    assert ids[0] == 1  # ranked in both lists


def test_retrieve_params_reject_top_k_beyond_depth():
    with pytest.raises(ValueError, match="candidate_depth"):
        retrieve.RetrieveParams(top_k=50, candidate_depth=20)


def test_retrieve_cache_params_ignore_top_k_and_unused_alpha():
    a = retrieve.RetrieveParams(mode="dense", top_k=10, hybrid_alpha=0.2)
    b = retrieve.RetrieveParams(mode="dense", top_k=40, hybrid_alpha=0.9)
    assert a.cache_params() == b.cache_params()
    c = retrieve.RetrieveParams(mode="hybrid", hybrid_alpha=0.2)
    d = retrieve.RetrieveParams(mode="hybrid", hybrid_alpha=0.9)
    assert c.cache_params() != d.cache_params()


def test_retrieve_all_modes_find_the_evidence(tmp_path: Path):
    chunks = chunk.chunk_documents([DOC], chunk.ChunkParams(strategy="heading", size_tokens=40))
    texts = [c.text for c in chunks]
    model = embed.load_embedder("hash-4096")
    vectors = model.encode(texts)
    dense = index.open_index(
        index.build_index(index.IndexInputs(vectors, "i", tmp_path), index.IndexParams()), vectors
    )
    sparse = retrieve.build_bm25(texts, retrieve.BM25Params())
    query = "How many replicas does each shard keep?"
    for mode in ("dense", "bm25", "hybrid"):
        result = retrieve.retrieve(
            retrieve.RetrieveInputs(query, model.encode([query], "query")[0], dense, sparse),
            retrieve.RetrieveParams(mode=mode, top_k=2, candidate_depth=5),
        )
        assert "three replicas" in texts[result.ids[0]], mode
        assert len(result.top(1).ids) == 1


# -- rerank --------------------------------------------------------------------


def test_pair_features_are_bounded_and_informative():
    good = rerank.pair_features("shard replicas", "Each shard keeps three replicas.")
    bad = rerank.pair_features("shard replicas", "Tokens expire after a day.")
    assert good.shape == (len(rerank.FEATURE_NAMES),)
    assert np.all((good >= 0) & (good <= 1))
    assert good[0] == 1.0 and bad[0] == 0.0


def test_lexical_reranker_orders_by_match():
    passages = ["Tokens expire after 24 hours.", "Each shard keeps three replicas across zones."]
    result = rerank.rerank(
        rerank.RerankInputs("replicas per shard", passages, rerank.LEXICAL),
        rerank.RerankParams(model="lexical"),
    )
    assert result.order == (1, 0)


def test_feature_reranker_round_trips(tmp_path: Path):
    model = rerank.FeatureReranker("ft:lexical@v0001", np.arange(7, dtype=np.float32), 0.5)
    model.save(tmp_path)
    loaded = rerank.FeatureReranker.load("ft:lexical@v0001", tmp_path)
    assert loaded.fingerprint == model.fingerprint
    assert rerank.load_reranker("none") is None


# -- pack ----------------------------------------------------------------------


def test_edges_first_puts_the_best_at_both_ends():
    assert pack.edges_first([0, 1, 2, 3, 4]) == [0, 2, 4, 3, 1]
    assert pack.edges_first([0, 1]) == [0, 1]


def test_pack_respects_budget_and_never_returns_empty():
    passages = [pack.Passage(i, "word " * 50, "Doc") for i in range(5)]
    packed = pack.pack(pack.PackInputs("q", passages), pack.PackParams(budget_tokens=120))
    assert packed.tokens <= 120 + 2  # block separators
    assert packed.dropped == 5 - len(packed.chunk_indices)
    tiny = pack.pack(pack.PackInputs("q", passages), pack.PackParams(budget_tokens=32))
    assert len(tiny.chunk_indices) == 1


def test_pack_ordering_changes_prompt_order():
    passages = [pack.Passage(i, f"passage {i}.") for i in range(4)]
    packed = pack.pack(pack.PackInputs("q", passages), pack.PackParams(order="edges_first"))
    assert packed.chunk_indices == (0, 2, 3, 1)


def test_extractive_compression_keeps_query_sentences():
    text = "Shards keep three replicas. The sky is blue. Grass is green. Cats sleep."
    assert pack.compress("how many replicas", text, keep=0.25) == "Shards keep three replicas."


# -- generate ------------------------------------------------------------------


def test_extractive_generator_answers_from_context():
    context = (
        "[1] Guide\nTokens expire after 24 hours.\n\n[2] Guide\nEach shard keeps three replicas."
    )
    gen = generate.ExtractiveGenerator()
    out = gen.generate("How many replicas per shard?", context, generate.GenerateParams())
    assert out.answer == "Each shard keeps three replicas."
    cited = gen.generate(
        "How many replicas per shard?", context, generate.GenerateParams(prompt="cited")
    )
    assert cited.answer.endswith("[2]")
    none = gen.generate("Who painted it?", context, generate.GenerateParams())
    assert none.answer == generate.NO_ANSWER


class _FakeLLM:
    def __init__(self, text="three", refuse=False):
        self.calls = []
        self.text, self.refuse = text, refuse

    def complete(self, **kwargs):
        from autorag.llm import LLMRefusal

        self.calls.append(kwargs)
        if self.refuse:
            raise LLMRefusal("declined")
        return LLMResponse(self.text, kwargs["model"], 120, 3, 5.0)


def test_claude_generator_uses_prompt_and_effort():
    fake = _FakeLLM()
    gen = generate.load_generator("claude-opus-5-5", client=fake)
    out = gen.generate(
        "q?", "[1] ctx", generate.GenerateParams(model="claude-opus-5-5", effort="medium")
    )
    assert out.answer == "three" and out.input_tokens == 120
    assert fake.calls[0]["effort"] == "medium"
    assert fake.calls[0]["system"] == generate.PROMPTS["concise"]


def test_claude_generator_turns_refusal_into_no_answer():
    gen = generate.ClaudeGenerator("claude-opus-5-5", client=_FakeLLM(refuse=True))
    out = gen.generate("q?", "ctx", generate.GenerateParams())
    assert out.refused and out.answer == generate.NO_ANSWER


# -- Claude client (fake SDK transport) ----------------------------------------


def _sdk_response(stop_reason="end_turn", text="ok"):
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category="cyber") if stop_reason == "refusal" else None,
        content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)],
        model="claude-opus-5-5",
        usage=SimpleNamespace(input_tokens=10, output_tokens=2),
    )


class _FakeSDK:
    def __init__(self, response):
        self.requests = []
        create = lambda **kw: self.requests.append(kw) or response  # noqa: E731
        self.messages = SimpleNamespace(create=create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))


def test_client_opts_into_fallbacks_and_effort_on_opus():
    sdk = _FakeSDK(_sdk_response(text=' {"a": 1} '))
    out = AnthropicClient(sdk).complete("claude-opus-5-5", "sys", "user", 1000, effort="low")
    request = sdk.requests[0]
    assert request["betas"] == [FALLBACK_BETA] and request["fallbacks"] == "default"
    assert request["output_config"] == {"effort": "low"}
    assert out.text == '{"a": 1}' and out.output_tokens == 2


def test_client_skips_effort_and_fallbacks_on_haiku():
    sdk = _FakeSDK(_sdk_response())
    AnthropicClient(sdk).complete("claude-haiku-4-5", "sys", "user", 1000, effort="low")
    assert "fallbacks" not in sdk.requests[0] and "output_config" not in sdk.requests[0]


def test_client_raises_on_refusal():
    from autorag.llm import LLMRefusal

    with pytest.raises(LLMRefusal, match="cyber"):
        AnthropicClient(_FakeSDK(_sdk_response("refusal"))).complete(
            "claude-opus-5-5", "s", "u", 100
        )


# -- registry ------------------------------------------------------------------


def test_registry_versions_and_resolution(tmp_path: Path):
    registry = ModelRegistry(tmp_path)
    assert registry.resolve("embedder", "ft:hash-1024@latest") == "hash-1024"
    assert registry.resolve("reranker", "ft:reranker@latest", fallback="lexical") == "lexical"

    for _ in range(2):
        version, path = registry.allocate("embedder", "hash-1024")
        registry.commit("embedder", "hash-1024", version, "adapter", "hash-1024", f"fp{version}")
    assert registry.resolve("embedder", "ft:hash-1024@latest") == "ft:hash-1024@v0002"
    assert registry.get("embedder", "ft:hash-1024@v0001").fingerprint == "fp1"

    version, _ = registry.allocate("reranker", "lexical")
    registry.commit("reranker", "lexical", version, "feature-lr", "lexical", "fp")
    assert registry.resolve("reranker", "ft:reranker@latest") == "ft:lexical@v0001"


def test_uncommitted_versions_are_invisible(tmp_path: Path):
    registry = ModelRegistry(tmp_path)
    registry.allocate("embedder", "hash-256")  # crashed before commit
    assert registry.versions("embedder") == []
    with pytest.raises(RegistryError):
        registry.get("embedder", "ft:hash-256@latest")


def test_parse_finetuned():
    assert parse_finetuned("ft:bge-base") == ("bge-base", "latest")
    assert parse_finetuned("ft:bge-base@v0003") == ("bge-base", "v0003")
    with pytest.raises(RegistryError):
        parse_finetuned("bge-base")
