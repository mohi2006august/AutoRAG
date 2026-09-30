"""FR-04: same key => identical artifact; any param change => new key."""

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from autorag.cache import cas
from autorag.cache.cas import ContentStore, cache_key
from autorag.stages.base import Stage, StageParams


class _Params(StageParams):
    size: int = 1
    mode: str = "a"


def test_key_depends_on_every_component():
    base = cache_key("chunk", _Params(), "up", "1")
    assert base == cache_key("chunk", _Params(), "up", "1")
    assert base != cache_key("embed", _Params(), "up", "1")
    assert base != cache_key("chunk", _Params(size=2), "up", "1")
    assert base != cache_key("chunk", _Params(), "other", "1")
    assert base != cache_key("chunk", _Params(), "up", "2")


def test_key_is_independent_of_param_ordering():
    assert cache_key("s", {"a": 1, "b": 2}, "up", "1") == cache_key(
        "s", {"b": 2, "a": 1}, "up", "1"
    )


def test_same_key_returns_identical_artifact_without_recomputing(tmp_path: Path):
    store = ContentStore(tmp_path)
    calls = []

    def compute():
        calls.append(1)
        return {"vectors": np.arange(6, dtype=np.float32).reshape(2, 3), "n": 2}

    first = store.get_or_compute("embed", _Params(), "up", "1", compute)
    second = store.get_or_compute("embed", _Params(), "up", "1", compute)

    assert len(calls) == 1
    assert (first.hit, second.hit) == (False, True)
    assert first.key == second.key
    np.testing.assert_array_equal(first.value["vectors"], second.value["vectors"])


def test_param_change_recomputes(tmp_path: Path):
    store = ContentStore(tmp_path)
    a = store.get_or_compute("chunk", _Params(size=1), "up", "1", lambda: "one")
    b = store.get_or_compute("chunk", _Params(size=2), "up", "1", lambda: "two")
    assert a.key != b.key
    assert (a.value, b.value) == ("one", "two")
    assert not b.hit


def test_code_version_bump_invalidates(tmp_path: Path):
    store = ContentStore(tmp_path)
    store.get_or_compute("chunk", _Params(), "up", "1", lambda: "old logic")
    bumped = store.get_or_compute("chunk", _Params(), "up", "2", lambda: "new logic")
    assert not bumped.hit
    assert bumped.value == "new logic"


def test_artifacts_survive_a_new_process_view(tmp_path: Path):
    ContentStore(tmp_path).get_or_compute("chunk", _Params(), "up", "1", lambda: [1, 2, 3])
    reopened = ContentStore(tmp_path)
    result = reopened.get_or_compute(
        "chunk", _Params(), "up", "1", lambda: pytest.fail("recomputed")
    )
    assert result.hit
    assert result.value == [1, 2, 3]


def test_large_artifacts_spill_to_object_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cas, "INLINE_LIMIT_BYTES", 64)
    store = ContentStore(tmp_path, memory_bytes=0)
    big = np.ones((64, 64), dtype=np.float32)
    result = store.get_or_compute("embed", _Params(), "up", "1", lambda: big)

    objects = list((tmp_path / "objects").rglob("*.bin"))
    assert len(objects) == 1
    assert not list((tmp_path / "objects").rglob("*.tmp"))
    found, value = store.get(result.key)
    assert found
    np.testing.assert_array_equal(value, big)


def test_content_hash_is_deterministic(tmp_path: Path):
    a = ContentStore(tmp_path / "a")
    b = ContentStore(tmp_path / "b")
    ka = a.get_or_compute("chunk", _Params(), "up", "1", lambda: ("x", 1)).key
    kb = b.get_or_compute("chunk", _Params(), "up", "1", lambda: ("x", 1)).key
    assert ka == kb
    assert a.content_hash(ka) == b.content_hash(kb) is not None


def test_corrupt_artifact_is_recomputed(tmp_path: Path):
    store = ContentStore(tmp_path, memory_bytes=0)
    key = store.get_or_compute("chunk", _Params(), "up", "1", lambda: "good").key
    with sqlite3.connect(tmp_path / "index.sqlite") as conn:
        conn.execute("UPDATE artifacts SET content_sha256 = 'tampered' WHERE key = ?", (key,))

    found, _ = store.get(key)
    assert not found
    healed = store.get_or_compute("chunk", _Params(), "up", "1", lambda: "good")
    assert not healed.hit
    assert store.get(key) == (True, "good")


def test_stats_track_hits_per_stage(tmp_path: Path):
    store = ContentStore(tmp_path)
    for _ in range(3):
        store.get_or_compute("chunk", _Params(), "up", "1", lambda: 1)
    store.get_or_compute("embed", _Params(), "up", "1", lambda: 2)

    stats = store.stats()
    assert (stats.stages["chunk"].hits, stats.stages["chunk"].misses) == (2, 1)
    assert stats.stages["embed"].hit_rate == 0.0
    assert stats.hit_rate == pytest.approx(0.5)
    assert store.summary()["chunk"]["artifacts"] == 1


def test_clear_by_stage(tmp_path: Path):
    store = ContentStore(tmp_path)
    store.get_or_compute("chunk", _Params(), "up", "1", lambda: 1)
    store.get_or_compute("embed", _Params(), "up", "1", lambda: 2)
    assert store.clear("chunk") == 1
    assert set(store.summary()) == {"embed"}


def test_stage_run_skips_inputs_on_hit_and_honours_key_params(tmp_path: Path):
    store = ContentStore(tmp_path)
    stage: Stage[int, _Params, int] = Stage("double", "1", lambda x, p: x * 2 * p.size)

    first = stage.run(store, _Params(size=2, mode="a"), "up", lambda: 5, key_params={"size": 2})
    assert first.value == 20

    def never() -> int:
        raise AssertionError("inputs materialised on a cache hit")

    # `mode` is outside key_params, so changing it still hits.
    second = stage.run(store, _Params(size=2, mode="b"), "up", never, key_params={"size": 2})
    assert second.hit
    assert second.key == first.key
    assert stage.key({"size": 2}, "up") == first.key
