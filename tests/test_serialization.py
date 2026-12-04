# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from pathlib import Path
from typing import Any, cast, Literal

import numpy as np
import pytest

from typeagent.knowpro.interfaces import (
    ConversationDataWithIndexes,
    MessageTextIndexData,
    Tag,
    TermsToRelatedTermsIndexData,
    TextToTextLocationIndexData,
    Topic,
)
from typeagent.knowpro.knowledge_schema import ConcreteEntity, Quantity
from typeagent.knowpro.serialization import (
    ConversationBinaryData,
    ConversationFileData,
    ConversationJsonData,
    create_file_header,
    DeserializationError,
    deserialize_knowledge,
    deserialize_object,
    from_conversation_file_data,
    is_primitive,
    serialize_embeddings,
    serialize_object,
    to_conversation_file_data,
    write_conversation_data_to_file,
)
from typeagent.podcasts.podcast import Podcast

type SampleData = Any  # Anything more refined causes type errors


@pytest.fixture
def sample_conversation_data() -> SampleData:
    """Fixture to provide sample conversation data."""
    return {
        "relatedTermsIndexData": {
            "textEmbeddingData": {
                "embeddings": np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
            }
        },
        "messageIndexData": {
            "indexData": {
                "embeddings": np.array([[0.5, 0.6], [0.7, 0.8]], dtype=np.float32)
            }
        },
    }


def test_serialize_object():
    """Test the serialize_object function."""
    entity = ConcreteEntity(name="ExampleEntity", type=["ExampleType"])
    serialized = serialize_object(entity)
    assert serialized == {
        "name": "ExampleEntity",
        "type": ["ExampleType"],
        "facets": None,
    }


def test_create_file_header():
    """Test the create_file_header function."""
    header = create_file_header()
    assert header["version"] == "0.1"


def test_serialize_embeddings():
    """Test the serialize_embeddings function."""
    embeddings = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    serialized = serialize_embeddings(embeddings)
    assert np.array_equal(serialized, embeddings.flatten())


def test_to_conversation_file_data(sample_conversation_data: SampleData):
    """Test the to_conversation_file_data function."""
    file_data = to_conversation_file_data(sample_conversation_data)
    assert "jsonData" in file_data
    assert "binaryData" in file_data
    embeddings_list = file_data["binaryData"].get("embeddingsList")
    assert embeddings_list is not None
    assert len(embeddings_list) == 2


def test_from_conversation_file_data():
    """Test the from_conversation_file_data function."""
    sample_conversation_data = ConversationDataWithIndexes(
        nameTag="mock name",
        messages=[],
        tags=[],
        semanticRefs=[],
        messageIndexData=MessageTextIndexData(
            indexData=TextToTextLocationIndexData(
                textLocations=[],
                embeddings=np.array([[0.5, 0.6], [0.7, 0.8]], dtype=np.float32),
            )
        ),
        relatedTermsIndexData=TermsToRelatedTermsIndexData(),
    )

    file_data = to_conversation_file_data(sample_conversation_data)
    conversation_data = from_conversation_file_data(file_data)
    assert conversation_data is not None
    assert conversation_data.get("relatedTermsIndexData") is not None


def test_write_and_read_conversation_data(
    tmp_path: Path, sample_conversation_data: SampleData
):
    """Test writing and reading conversation data to and from files."""
    filename = tmp_path / "conversation"
    write_conversation_data_to_file(
        cast(ConversationDataWithIndexes, sample_conversation_data), str(filename)
    )

    # Read back the data
    read_data = Podcast._read_conversation_data_from_file(
        str(filename),
    )
    assert read_data is not None
    assert read_data.get("relatedTermsIndexData") is not None
    assert read_data.get("messageIndexData") is not None


def test_deserialize_object():
    """Test the deserialize_object function."""
    obj = {"amount": 5.0, "units": "kg"}
    deserialized = deserialize_object(Quantity, obj)
    assert isinstance(deserialized, Quantity)
    assert deserialized.amount == 5.0
    assert deserialized.units == "kg"


def test_deserialization_error():
    """Test that DeserializationError is raised for invalid data."""
    with pytest.raises(DeserializationError, match="Pydantic validation failed"):
        deserialize_object(Quantity, {"invalid_key": "value"})


# ---------------------------------------------------------------------------
# Additional tests for broader coverage
# ---------------------------------------------------------------------------


def test_from_conversation_file_data_missing_header_raises():
    """from_conversation_file_data raises when fileHeader is absent."""
    json_data: ConversationJsonData[Any] = ConversationJsonData(
        nameTag="x", messages=[], tags=[], semanticRefs=None
    )
    file_data: ConversationFileData[Any] = ConversationFileData(
        jsonData=json_data,
        binaryData=ConversationBinaryData(embeddingsList=[]),
    )
    with pytest.raises(DeserializationError, match="Missing file header"):
        from_conversation_file_data(file_data)


def test_from_conversation_file_data_bad_version_raises():
    """from_conversation_file_data raises on unsupported version."""
    json_data: ConversationJsonData[Any] = ConversationJsonData(
        nameTag="x",
        messages=[],
        tags=[],
        semanticRefs=None,
        fileHeader={"version": "99.9"},
        embeddingFileHeader={},
    )
    file_data: ConversationFileData[Any] = ConversationFileData(
        jsonData=json_data,
        binaryData=ConversationBinaryData(embeddingsList=[]),
    )
    with pytest.raises(DeserializationError, match="Unsupported file version"):
        from_conversation_file_data(file_data)


def test_from_conversation_file_data_missing_embedding_header_raises():
    """from_conversation_file_data raises when embeddingFileHeader is absent."""
    json_data: ConversationJsonData[Any] = ConversationJsonData(
        nameTag="x",
        messages=[],
        tags=[],
        semanticRefs=None,
        fileHeader={"version": "0.1"},
    )
    file_data: ConversationFileData[Any] = ConversationFileData(
        jsonData=json_data,
        binaryData=ConversationBinaryData(embeddingsList=[]),
    )
    with pytest.raises(DeserializationError, match="Missing embedding file header"):
        from_conversation_file_data(file_data)


def test_from_conversation_file_data_missing_embeddings_list_raises():
    """from_conversation_file_data raises when embeddingsList is None."""
    json_data: ConversationJsonData[Any] = ConversationJsonData(
        nameTag="x",
        messages=[],
        tags=[],
        semanticRefs=None,
        fileHeader={"version": "0.1"},
        embeddingFileHeader={},
    )
    file_data: ConversationFileData[Any] = ConversationFileData(
        jsonData=json_data,
        binaryData=ConversationBinaryData(embeddingsList=None),
    )
    with pytest.raises(DeserializationError, match="Missing embeddings list"):
        from_conversation_file_data(file_data)


def test_from_conversation_file_data_success_empty():
    """from_conversation_file_data succeeds with minimal valid data."""
    emb = np.zeros((0, 4), dtype=np.float32)
    json_data: ConversationJsonData[Any] = ConversationJsonData(
        nameTag="test",
        messages=[],
        tags=[],
        semanticRefs=None,
        fileHeader={"version": "0.1"},
        embeddingFileHeader={},
    )
    file_data: ConversationFileData[Any] = ConversationFileData(
        jsonData=json_data,
        binaryData=ConversationBinaryData(embeddingsList=[emb]),
    )
    result = from_conversation_file_data(file_data)
    assert result["nameTag"] == "test"


def test_is_primitive():
    """Test is_primitive classification."""
    for t in (int, float, bool, str, type(None)):
        assert is_primitive(t), f"Expected {t} to be primitive"
    assert not is_primitive(list)
    assert not is_primitive(dict)


def test_deserialize_object_union_none():
    """deserialize_object handles optional (X | None) type with None input."""
    result = deserialize_object(int | None, None)
    assert result is None


def test_deserialize_object_list_of_int():
    """deserialize_object can deserialize a list of ints."""
    result = deserialize_object(list[int], [1, 2, 3])
    assert result == [1, 2, 3]


def test_deserialize_knowledge_entity():
    """deserialize_knowledge reconstructs a ConcreteEntity."""
    obj = {"name": "Bob", "type": ["person"]}
    result = deserialize_knowledge("entity", obj)
    assert isinstance(result, ConcreteEntity)
    assert result.name == "Bob"


def test_deserialize_knowledge_topic():
    """deserialize_knowledge reconstructs a Topic."""
    obj = {"text": "AI ethics"}
    result = deserialize_knowledge("topic", obj)
    assert isinstance(result, Topic)
    assert result.text == "AI ethics"


def test_deserialize_knowledge_tag():
    """deserialize_knowledge reconstructs a Tag."""
    obj = {"text": "important"}
    result = deserialize_knowledge("tag", obj)
    assert isinstance(result, Tag)


def test_roundtrip_both_embedding_indexes_without_mutating_input(
    sample_conversation_data: SampleData,
):
    """to_conversation_file_data preserves caller input and round-trips 2 embedding blocks."""
    orig_related = sample_conversation_data["relatedTermsIndexData"][
        "textEmbeddingData"
    ]["embeddings"].copy()
    orig_message = sample_conversation_data["messageIndexData"]["indexData"][
        "embeddings"
    ].copy()

    file_data = to_conversation_file_data(sample_conversation_data)

    # Caller's original dict must not have its embeddings cleared in place.
    assert np.array_equal(
        sample_conversation_data["relatedTermsIndexData"]["textEmbeddingData"][
            "embeddings"
        ],
        orig_related,
    )
    assert np.array_equal(
        sample_conversation_data["messageIndexData"]["indexData"]["embeddings"],
        orig_message,
    )

    restored = from_conversation_file_data(file_data)
    rel_data = restored.get("relatedTermsIndexData")
    msg_data = restored.get("messageIndexData")
    assert rel_data is not None
    rel_text_emb = rel_data.get("textEmbeddingData")
    assert rel_text_emb is not None
    assert msg_data is not None
    msg_index_data = msg_data.get("indexData")
    assert msg_index_data is not None
    rel_emb = rel_text_emb.get("embeddings")
    msg_emb = msg_index_data.get("embeddings")
    assert rel_emb is not None and np.array_equal(rel_emb, orig_related)
    assert msg_emb is not None and np.array_equal(msg_emb, orig_message)


def test_roundtrip_with_no_embeddings():
    """Conversations with zero embeddings round-trip cleanly without raising."""
    data = ConversationDataWithIndexes(
        nameTag="empty",
        messages=[],
        tags=[],
        semanticRefs=[],
    )
    file_data = to_conversation_file_data(data)
    assert file_data["binaryData"].get("embeddingsList") == []
    restored = from_conversation_file_data(file_data)
    assert restored["nameTag"] == "empty"


def test_from_conversation_file_data_empty_embeddings_with_nonzero_header_raises():
    """An empty embeddingsList with non-zero header counts raises DeserializationError."""
    json_data: ConversationJsonData[Any] = ConversationJsonData(
        nameTag="bad",
        messages=[],
        tags=[],
        semanticRefs=None,
        fileHeader={"version": "0.1"},
        embeddingFileHeader={"relatedCount": 2},
    )
    file_data: ConversationFileData[Any] = ConversationFileData(
        jsonData=json_data,
        binaryData=ConversationBinaryData(embeddingsList=[]),
    )
    with pytest.raises(DeserializationError, match="Expected 2 embeddings"):
        from_conversation_file_data(file_data)


def test_deserialize_object_rejects_bool_for_int():
    """Booleans must not be accepted as int primitives."""
    with pytest.raises(DeserializationError):
        deserialize_object(int, True)
    with pytest.raises(DeserializationError):
        deserialize_object(int, False)


def test_deserialize_object_non_string_literal_and_bool_distinction():
    """Literal supports non-string values while keeping bool and int distinct."""
    assert deserialize_object(Literal[1, 2], 2) == 2
    assert deserialize_object(Literal[True], True) is True
    with pytest.raises(DeserializationError):
        deserialize_object(Literal[1], True)
    with pytest.raises(DeserializationError):
        deserialize_object(Literal[True], 1)
