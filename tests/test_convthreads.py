# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Tests for storage/memory/convthreads.py."""

import json

import pytest

from typeagent.aitools.model_adapters import create_test_embedding_model
from typeagent.aitools.vectorbase import TextEmbeddingIndexSettings
from typeagent.knowpro.interfaces import TextLocation, TextRange, Thread
from typeagent.knowpro.serialization_data import ConversationThreadData
from typeagent.storage.memory.convthreads import ConversationThreads


@pytest.fixture
def settings() -> TextEmbeddingIndexSettings:
    return TextEmbeddingIndexSettings(create_test_embedding_model())


@pytest.fixture
def threads(settings: TextEmbeddingIndexSettings) -> ConversationThreads:
    return ConversationThreads(settings)


def make_thread(description: str, start: int = 0, end: int = 1) -> Thread:
    return Thread(
        description=description,
        ranges=[
            TextRange(start=TextLocation(start), end=TextLocation(end)),
        ],
    )


@pytest.mark.asyncio
async def test_add_thread_appends(threads: ConversationThreads) -> None:
    await threads.add_thread(make_thread("topic one"))
    assert len(threads.threads) == 1
    assert threads.threads[0].description == "topic one"


@pytest.mark.asyncio
async def test_add_multiple_threads(threads: ConversationThreads) -> None:
    await threads.add_thread(make_thread("alpha"))
    await threads.add_thread(make_thread("beta"))
    await threads.add_thread(make_thread("gamma"))
    assert len(threads.threads) == 3


@pytest.mark.asyncio
async def test_clear_resets_state(threads: ConversationThreads) -> None:
    await threads.add_thread(make_thread("something"))
    threads.clear()
    assert len(threads.threads) == 0
    assert len(threads.vector_base) == 0


@pytest.mark.asyncio
async def test_build_index_rebuilds_from_threads(threads: ConversationThreads) -> None:
    # Manually add threads without building the vector index.
    t1 = make_thread("python programming")
    t2 = make_thread("data science")
    threads.threads.append(t1)
    threads.threads.append(t2)
    # build_index should embed all existing threads.
    await threads.build_index()
    assert len(threads.vector_base) == 2


@pytest.mark.asyncio
async def test_serialize_roundtrip(threads: ConversationThreads) -> None:
    await threads.add_thread(make_thread("episode one", 0, 5))
    await threads.add_thread(make_thread("episode two", 5, 10))

    data = threads.serialize()
    assert "threads" in data
    thread_list = data["threads"]
    assert thread_list is not None
    assert len(thread_list) == 2

    # Deserialize into a fresh instance.
    settings = TextEmbeddingIndexSettings(create_test_embedding_model())
    fresh = ConversationThreads(settings)
    fresh.deserialize(data)
    assert len(fresh.threads) == 2
    assert fresh.threads[0].description == "episode one"
    assert fresh.threads[1].description == "episode two"


@pytest.mark.asyncio
async def test_deserialize_empty_data(threads: ConversationThreads) -> None:
    data: ConversationThreadData = {}  # type: ignore[typeddict-item]
    threads.deserialize(data)
    assert len(threads.threads) == 0


@pytest.mark.asyncio
async def test_serialize_without_embeddings(threads: ConversationThreads) -> None:
    # Add a thread without going through add_thread (so no embedding yet).
    threads.threads.append(make_thread("bare thread"))
    data = threads.serialize()
    thread_list = data["threads"]
    assert thread_list is not None
    assert len(thread_list) == 1
    # Embedding may be None because vector_base has no entries for this slot.
    assert thread_list[0]["embedding"] is None or isinstance(
        thread_list[0]["embedding"], list
    )


@pytest.mark.asyncio
async def test_lookup_thread_returns_matches(threads: ConversationThreads) -> None:
    await threads.add_thread(make_thread("machine learning and AI"))
    await threads.add_thread(make_thread("cooking recipes"))
    results = await threads.lookup_thread("artificial intelligence")
    assert len(results) > 0
    assert results[0].thread_ordinal == 0  # ordinal of the matching thread


@pytest.mark.asyncio
async def test_lookup_thread_empty_index(threads: ConversationThreads) -> None:
    results = await threads.lookup_thread("anything")
    assert results == []


@pytest.mark.asyncio
async def test_serialize_produces_json_serializable_python_floats(
    threads: ConversationThreads,
) -> None:
    await threads.add_thread(make_thread("episode one", 0, 5))
    data = threads.serialize()
    thread_list = data["threads"]
    assert thread_list is not None
    embedding = thread_list[0]["embedding"]
    assert isinstance(embedding, list)
    assert len(embedding) > 0
    assert all(type(v) is float for v in embedding)
    encoded = json.dumps(data)
    assert isinstance(encoded, str)


@pytest.mark.asyncio
async def test_deserialize_accepts_omitted_embedding_key(
    threads: ConversationThreads,
) -> None:
    raw_thread = make_thread("unindexed thread", 0, 2).serialize()
    data: ConversationThreadData = {"threads": [{"thread": raw_thread}]}  # type: ignore[typeddict-item]
    threads.deserialize(data)
    assert len(threads.threads) == 1
    assert threads.threads[0].description == "unindexed thread"
    assert len(threads.vector_base) == 0


@pytest.mark.asyncio
async def test_deserialize_rejects_partial_embeddings_without_mutating_state(
    threads: ConversationThreads,
) -> None:
    await threads.add_thread(make_thread("existing thread", 0, 3))
    existing_data = threads.serialize()
    assert existing_data["threads"] is not None
    valid_embedding = existing_data["threads"][0]["embedding"]
    assert valid_embedding is not None

    partial: ConversationThreadData = {
        "threads": [
            {"thread": make_thread("missing emb", 0, 1).serialize(), "embedding": None},
            {
                "thread": make_thread("has emb", 1, 2).serialize(),
                "embedding": valid_embedding,
            },
        ]
    }
    with pytest.raises(ValueError, match="all threads or none"):
        threads.deserialize(partial)

    # Existing state must be preserved intact on deserialization error.
    assert [t.description for t in threads.threads] == ["existing thread"]
    assert len(threads.vector_base) == 1


@pytest.mark.asyncio
async def test_deserialize_malformed_data_preserves_existing_threads(
    threads: ConversationThreads,
) -> None:
    await threads.add_thread(make_thread("keep me", 0, 4))
    existing_data = threads.serialize()
    assert existing_data["threads"] is not None
    valid_embedding = existing_data["threads"][0]["embedding"]
    assert valid_embedding is not None

    # Dimension mismatch on the second item must not wipe existing threads.
    bad_dims: ConversationThreadData = {
        "threads": [
            {
                "thread": make_thread("first", 0, 1).serialize(),
                "embedding": valid_embedding,
            },
            {
                "thread": make_thread("second", 1, 2).serialize(),
                "embedding": [1.0, 2.0],
            },
        ]
    }
    with pytest.raises(ValueError):
        threads.deserialize(bad_dims)

    assert [t.description for t in threads.threads] == ["keep me"]
    assert len(threads.vector_base) == 1

    # Missing required "thread" key must also preserve existing threads.
    missing_thread: ConversationThreadData = {"threads": [{"embedding": None}]}  # type: ignore[typeddict-item]
    with pytest.raises(KeyError):
        threads.deserialize(missing_thread)

    assert [t.description for t in threads.threads] == ["keep me"]
    assert len(threads.vector_base) == 1

    # Empty 1D embedding must raise ValueError without mutating existing threads.
    empty_emb: ConversationThreadData = {
        "threads": [{"thread": make_thread("empty", 0, 1).serialize(), "embedding": []}]
    }
    with pytest.raises(ValueError, match="non-empty 1D embedding"):
        threads.deserialize(empty_emb)

    assert [t.description for t in threads.threads] == ["keep me"]
    assert len(threads.vector_base) == 1


@pytest.mark.asyncio
async def test_build_index_preserves_existing_vectors_on_embedding_error(
    threads: ConversationThreads,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await threads.add_thread(make_thread("first topic", 0, 2))
    assert len(threads.vector_base) == 1

    async def boom(keys: list[str], cache: bool = True):
        raise RuntimeError("embedding provider unavailable")

    monkeypatch.setattr(threads.vector_base, "get_embeddings", boom)
    with pytest.raises(RuntimeError, match="embedding provider unavailable"):
        await threads.build_index()

    assert len(threads.vector_base) == 1
