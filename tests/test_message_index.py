# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from typing import cast
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from typeagent.knowpro.convsettings import MessageTextIndexSettings
from typeagent.knowpro.interfaces import (
    MessageTextIndexData,
    TextLocation,
    TextToTextLocationIndexData,
)
from typeagent.knowpro.text_location_index import TextToTextLocationIndex
from typeagent.storage.memory import MemoryStorageProvider
from typeagent.storage.memory.message_index import (
    build_message_index,
    IMessageTextEmbeddingIndex,
    MessageTextIndex,
)

from conftest import FakeConversation, FakeMessage


@pytest.fixture
def mock_text_location_index() -> MagicMock:
    """Fixture to mock the TextToTextLocationIndex."""
    mock_index = MagicMock(spec=TextToTextLocationIndex)
    # Empty index, so first message starts at ordinal 0
    mock_index.size = AsyncMock(return_value=0)

    def _fake_generate_embeddings(
        texts: list[str], cache: bool = True
    ) -> list[np.ndarray]:
        del cache
        return [np.array([1.0, 0.0, 0.0], dtype=np.float32) for _ in texts]

    mock_index.generate_embeddings = AsyncMock(side_effect=_fake_generate_embeddings)
    mock_index.add_text_locations = AsyncMock(return_value=None)
    mock_index.add_text_locations_with_embeddings = AsyncMock(return_value=None)
    mock_index.lookup_text = AsyncMock(return_value=[])
    mock_index.lookup_text_in_subset = AsyncMock(return_value=[])
    mock_index.serialize = MagicMock(return_value={"mock": "data"})
    mock_index.deserialize = MagicMock()
    return mock_index


@pytest.fixture
def message_text_index(
    mock_text_location_index: MagicMock,
) -> IMessageTextEmbeddingIndex:
    """Fixture to create a MessageTextIndex instance with a mocked TextToTextLocationIndex."""
    from typeagent.aitools.model_adapters import create_test_embedding_model
    from typeagent.aitools.vectorbase import TextEmbeddingIndexSettings

    test_model = create_test_embedding_model()
    embedding_settings = TextEmbeddingIndexSettings(test_model)
    settings = MessageTextIndexSettings(embedding_settings)
    index = MessageTextIndex(settings)
    index.text_location_index = mock_text_location_index
    return index


def test_message_text_index_init(needs_auth: None):
    """Test initialization of MessageTextIndex."""
    from typeagent.aitools.model_adapters import create_test_embedding_model
    from typeagent.aitools.vectorbase import TextEmbeddingIndexSettings

    test_model = create_test_embedding_model()
    embedding_settings = TextEmbeddingIndexSettings(test_model)
    settings = MessageTextIndexSettings(embedding_settings)
    index = MessageTextIndex(settings)
    assert index.settings == settings
    assert isinstance(index.text_location_index, TextToTextLocationIndex)


@pytest.mark.asyncio
async def test_add_messages(
    message_text_index: IMessageTextEmbeddingIndex, needs_auth: None
):
    """Test adding messages to the MessageTextIndex."""
    messages = [
        MagicMock(text_chunks=["chunk1", "chunk2"]),
        MagicMock(text_chunks=["chunk3"]),
    ]

    await message_text_index.add_messages(messages)

    # Check that add_text_locations_with_embeddings was called with expected locations
    # and one embedding per chunk.
    mock_text_loc_index = cast(
        MagicMock, cast(MessageTextIndex, message_text_index).text_location_index
    )
    call_args = mock_text_loc_index.add_text_locations_with_embeddings.call_args
    assert call_args is not None
    text_locations = call_args[0][0]  # First positional argument
    embeddings = call_args[0][1]  # Second positional argument
    assert len(text_locations) == 3  # Two chunks from first message, one from second
    assert text_locations[0] == TextLocation(0, 0)  # First message starts at ordinal 0
    assert text_locations[1] == TextLocation(0, 1)
    assert text_locations[2] == TextLocation(1, 0)  # Second message at ordinal 1
    assert len(embeddings) == 3


@pytest.mark.asyncio
async def test_lookup_messages(message_text_index: IMessageTextEmbeddingIndex):
    """Test looking up messages in the MessageTextIndex."""
    mock_text_loc_index = cast(
        MagicMock, cast(MessageTextIndex, message_text_index).text_location_index
    )
    mock_text_loc_index.lookup_text.return_value = [
        MagicMock(text_location=TextLocation(1, 0), score=0.9),
        MagicMock(text_location=TextLocation(2, 0), score=0.8),
    ]

    result = await message_text_index.lookup_messages(
        "test message", max_matches=2, threshold_score=0.5
    )

    assert len(result) == 2
    assert result[0].message_ordinal == 1
    assert result[0].score == 0.9
    assert result[1].message_ordinal == 2
    assert result[1].score == 0.8


@pytest.mark.asyncio
async def test_lookup_messages_in_subset(
    message_text_index: IMessageTextEmbeddingIndex,
):
    """Test looking up messages in a subset of the MessageTextIndex."""
    mock_text_loc_index = cast(
        MagicMock, cast(MessageTextIndex, message_text_index).text_location_index
    )
    mock_text_loc_index.lookup_text_in_subset.return_value = [
        MagicMock(text_location=TextLocation(1, 0), score=0.9),
    ]

    result = await message_text_index.lookup_messages_in_subset(
        "test message", [1, 2], max_matches=1, threshold_score=0.5
    )

    assert len(result) == 1
    assert result[0].message_ordinal == 1
    assert result[0].score == 0.9


@pytest.mark.asyncio
async def test_generate_embedding(needs_auth: None):
    """Test generating an embedding for a message without mocking."""
    from typeagent.aitools.model_adapters import create_test_embedding_model
    from typeagent.aitools.vectorbase import TextEmbeddingIndexSettings

    # Create real MessageTextIndex with test model
    test_model = create_test_embedding_model()
    embedding_settings = TextEmbeddingIndexSettings(test_model)
    settings = MessageTextIndexSettings(embedding_settings)
    index = MessageTextIndex(settings)

    embedding = await index.generate_embedding("test message")

    assert embedding is not None
    assert len(embedding) == 3  # test model uses embedding size 3

    dot = float(np.dot(embedding, embedding))
    assert abs(dot - 1.0) < 1e-6, f"Embedding not normalized: {dot}"

    embedding2 = await index.generate_embedding("test message")
    assert np.allclose(embedding, embedding2)


@pytest.mark.asyncio
async def test_serialize(message_text_index: IMessageTextEmbeddingIndex):
    """Test serialization of the MessageTextIndex."""
    serialized = await message_text_index.serialize()
    assert serialized.get("indexData") == {"mock": "data"}
    mock_text_loc_index = cast(
        MagicMock, cast(MessageTextIndex, message_text_index).text_location_index
    )
    mock_text_loc_index.serialize.assert_called_once()


@pytest.mark.asyncio
async def test_deserialize(message_text_index: IMessageTextEmbeddingIndex):
    """Test deserialization of the MessageTextIndex."""
    data = MessageTextIndexData(
        indexData=TextToTextLocationIndexData(textLocations=[], embeddings=None)
    )
    await message_text_index.deserialize(data)
    mock_text_loc_index = cast(
        MagicMock, cast(MessageTextIndex, message_text_index).text_location_index
    )
    mock_text_loc_index.deserialize.assert_called_once_with(
        dict(textLocations=[], embeddings=None)
    )


@pytest.mark.asyncio
async def test_build_message_index(needs_auth: None):
    """Test building a message index without using mocks."""

    # Create test messages and conversation
    messages = [
        FakeMessage(["chunk1", "chunk2"]),
        FakeMessage(["chunk3"]),
    ]

    # Create storage provider asynchronously
    from typeagent.aitools.model_adapters import create_test_embedding_model
    from typeagent.aitools.vectorbase import TextEmbeddingIndexSettings
    from typeagent.knowpro.convsettings import (
        MessageTextIndexSettings,
        RelatedTermIndexSettings,
    )

    test_model = create_test_embedding_model()
    embedding_settings = TextEmbeddingIndexSettings(test_model)
    message_text_settings = MessageTextIndexSettings(embedding_settings)
    related_terms_settings = RelatedTermIndexSettings(embedding_settings)

    storage_provider = MemoryStorageProvider(
        message_text_settings=message_text_settings,
        related_terms_settings=related_terms_settings,
    )
    conversation = FakeConversation(
        messages=messages, storage_provider=storage_provider, has_secondary_indexes=True
    )

    # Build the message index
    # Pass the storage provider instead of settings
    storage_provider = await conversation.settings.get_storage_provider()
    await build_message_index(conversation, storage_provider)


@pytest.mark.asyncio
async def test_add_messages_increments_ordinal_after_multichunk_message() -> None:
    """Subsequent add_messages() calls must advance by message ordinal, not chunk count."""
    from typeagent.aitools.model_adapters import create_test_embedding_model
    from typeagent.aitools.vectorbase import TextEmbeddingIndexSettings

    settings = MessageTextIndexSettings(
        TextEmbeddingIndexSettings(create_test_embedding_model())
    )
    index = MessageTextIndex(settings)

    await index.add_messages([FakeMessage(["chunk a", "chunk b", "chunk c"])])
    await index.add_messages([FakeMessage(["chunk d"])])

    assert [index.text_location_index.get(i) for i in range(4)] == [
        TextLocation(0, 0),
        TextLocation(0, 1),
        TextLocation(0, 2),
        TextLocation(1, 0),
    ]


@pytest.mark.asyncio
async def test_lookup_messages_in_subset_maps_message_ordinals_across_multichunk_messages() -> (
    None
):
    """Subset lookup must map message ordinals to all of their chunk positions."""
    from typeagent.aitools.model_adapters import create_test_embedding_model
    from typeagent.aitools.vectorbase import TextEmbeddingIndexSettings

    settings = MessageTextIndexSettings(
        TextEmbeddingIndexSettings(create_test_embedding_model(), min_score=0.0)
    )
    index = MessageTextIndex(settings)

    await index.add_messages(
        [
            FakeMessage(["alpha topic", "beta topic"]),
            FakeMessage(["gamma topic"]),
        ]
    )

    msg1_matches = await index.lookup_messages_in_subset(
        "gamma topic", [1], threshold_score=0.0
    )
    assert [m.message_ordinal for m in msg1_matches] == [1]

    msg0_chunk1_matches = await index.lookup_messages_in_subset(
        "beta topic", [0], threshold_score=0.99
    )
    assert [m.message_ordinal for m in msg0_chunk1_matches] == [0]

    gamma_emb = await index.generate_embedding("gamma topic")
    emb_matches = await index.lookup_in_subset_by_embedding(
        gamma_emb, [1], threshold_score=0.0
    )
    assert [m.message_ordinal for m in emb_matches] == [1]

    assert await index.lookup_messages_in_subset("gamma topic", [99]) == []


@pytest.mark.asyncio
async def test_lookup_messages_preserves_zero_threshold_and_deserialize_none_clears() -> (
    None
):
    """threshold_score=0.0 must not be replaced by settings.min_score, and None clears."""
    from typeagent.aitools.model_adapters import create_test_embedding_model
    from typeagent.aitools.vectorbase import TextEmbeddingIndexSettings

    settings = MessageTextIndexSettings(
        TextEmbeddingIndexSettings(create_test_embedding_model(), min_score=0.9999)
    )
    index = MessageTextIndex(settings)
    await index.add_messages(
        [FakeMessage(["distinct alpha"]), FakeMessage(["distinct beta"])]
    )

    matches = await index.lookup_messages("distinct alpha", threshold_score=0.0)
    assert len(matches) == 2

    await index.deserialize(MessageTextIndexData(indexData=None))
    assert await index.size() == 0
