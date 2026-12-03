# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Tests for storage/memory/semantic_ref_index.py helper functions."""

import pytest

import typechat

from typeagent.knowpro.convsettings import SemanticRefIndexSettings
from typeagent.knowpro.interfaces import Topic
from typeagent.knowpro.knowledge_schema import (
    Action,
    ConcreteEntity,
    Facet,
    KnowledgeResponse,
)
from typeagent.storage.memory import MemorySemanticRefCollection
from typeagent.storage.memory.semantic_ref_index import (
    add_action,
    add_entity,
    add_facet,
    add_term_to_index,
    add_to_semantic_ref_index,
    add_topic,
    TermToSemanticRefIndex,
)

from conftest import FakeConversation, FakeMessage, FakeTermIndex


def make_semrefs() -> MemorySemanticRefCollection:
    return MemorySemanticRefCollection([])


def make_index() -> FakeTermIndex:
    return FakeTermIndex()


# ---------------------------------------------------------------------------
# add_term_to_index
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_add_term_to_index_basic() -> None:
    index = make_index()
    terms_added: set[str] = set()
    await add_term_to_index(index, "hello", 0, terms_added)
    assert "hello" in terms_added
    assert await index.size() == 1


@pytest.mark.asyncio
async def test_add_term_to_index_no_terms_added_set() -> None:
    index = make_index()
    await add_term_to_index(index, "world", 1)
    assert await index.size() == 1


@pytest.mark.asyncio
async def test_add_term_empty_string_is_stored() -> None:
    """The function does not filter empty terms — delegated to the index."""
    index = make_index()
    await add_term_to_index(index, "", 0)
    # FakeTermIndex stores empty strings too
    assert await index.size() == 1


# ---------------------------------------------------------------------------
# add_facet
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_add_facet_none_does_nothing() -> None:
    index = make_index()
    await add_facet(None, 0, index)
    assert await index.size() == 0


@pytest.mark.asyncio
async def test_add_facet_string_value() -> None:
    index = make_index()
    facet = Facet(name="colour", value="red")
    await add_facet(facet, 0, index)
    terms = await index.get_terms()
    assert "colour" in terms
    assert "red" in terms


@pytest.mark.asyncio
async def test_add_facet_numeric_value() -> None:
    index = make_index()
    facet = Facet(name="count", value=42.0)
    await add_facet(facet, 0, index)
    terms = await index.get_terms()
    assert "count" in terms
    assert "42.0" in terms


# ---------------------------------------------------------------------------
# add_entity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_add_entity_registers_name_and_types() -> None:
    semrefs = make_semrefs()
    index = make_index()
    entity = ConcreteEntity(name="Alice", type=["person", "employee"])
    terms_added: set[str] = set()
    await add_entity(
        entity,
        semrefs,
        index,
        message_ordinal=0,
        chunk_ordinal=0,
        terms_added=terms_added,
    )
    assert "Alice" in terms_added
    assert "person" in terms_added
    assert "employee" in terms_added
    assert await semrefs.size() == 1


@pytest.mark.asyncio
async def test_add_entity_with_facets() -> None:
    semrefs = make_semrefs()
    index = make_index()
    entity = ConcreteEntity(
        name="Book",
        type=["item"],
        facets=[Facet(name="genre", value="fiction")],
    )
    await add_entity(entity, semrefs, index, message_ordinal=1, chunk_ordinal=0)
    terms = await index.get_terms()
    assert "genre" in terms
    assert "fiction" in terms


# ---------------------------------------------------------------------------
# add_topic
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_add_topic_registers_text() -> None:
    semrefs = make_semrefs()
    index = make_index()
    topic = Topic(text="machine learning")
    terms_added: set[str] = set()
    await add_topic(
        topic,
        semrefs,
        index,
        message_ordinal=2,
        chunk_ordinal=0,
        terms_added=terms_added,
    )
    assert "machine learning" in terms_added
    assert await semrefs.size() == 1


# ---------------------------------------------------------------------------
# add_action
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_add_action_registers_verbs() -> None:
    semrefs = make_semrefs()
    index = make_index()
    action = Action(
        verbs=["run", "execute"],
        verb_tense="present",
        subject_entity_name="Alice",
        object_entity_name="script",
        indirect_object_entity_name="none",
    )
    terms_added: set[str] = set()
    await add_action(
        action,
        semrefs,
        index,
        message_ordinal=0,
        chunk_ordinal=0,
        terms_added=terms_added,
    )
    terms = set(await index.get_terms())
    assert "run execute" in terms
    assert "Alice" in terms
    assert "script" in terms
    assert await semrefs.size() == 1


@pytest.mark.asyncio
async def test_add_action_none_entities_skipped() -> None:
    semrefs = make_semrefs()
    index = make_index()
    action = Action(
        verbs=["go"],
        verb_tense="present",
        subject_entity_name="none",
        object_entity_name="none",
        indirect_object_entity_name="none",
    )
    await add_action(action, semrefs, index, message_ordinal=0, chunk_ordinal=0)
    terms = await index.get_terms()
    assert "none" not in terms
    assert "go" in terms


@pytest.mark.asyncio
async def test_add_entity_records_facet_terms_in_terms_added() -> None:
    semrefs = make_semrefs()
    index = make_index()
    entity = ConcreteEntity(
        name="Book",
        type=["item"],
        facets=[Facet(name="genre", value="fiction")],
    )
    terms_added: set[str] = set()
    await add_entity(
        entity,
        semrefs,
        index,
        message_ordinal=1,
        chunk_ordinal=0,
        terms_added=terms_added,
    )
    assert "genre" in terms_added
    assert "fiction" in terms_added


@pytest.mark.asyncio
async def test_add_term_to_index_skips_empty_normalized_term_in_terms_added() -> None:
    index = TermToSemanticRefIndex()
    terms_added: set[str] = set()
    await add_term_to_index(index, "   ", 0, terms_added)
    assert terms_added == set()
    assert await index.size() == 0


@pytest.mark.asyncio
async def test_add_to_semantic_ref_index_respects_start_ordinal() -> None:
    extracted: list[str] = []

    class _RecordingExtractor:
        async def extract(self, message: str) -> typechat.Result[KnowledgeResponse]:
            extracted.append(message)
            return typechat.Success(
                KnowledgeResponse(
                    entities=[],
                    actions=[],
                    inverse_actions=[],
                    topics=[f"topic:{message}"],
                )
            )

    conv = FakeConversation(
        messages=[
            FakeMessage(["msg0"]),
            FakeMessage(["msg1"]),
            FakeMessage(["msg2a", "msg2b"]),
            FakeMessage(["msg3"]),
        ]
    )
    await conv.ensure_initialized()
    settings = SemanticRefIndexSettings(
        concurrency=2,
        auto_extract_knowledge=True,
        knowledge_extractor=_RecordingExtractor(),
    )

    await add_to_semantic_ref_index(conv, settings, message_ordinal_start_at=2)

    assert extracted == ["msg2a", "msg2b", "msg3"]
    assert conv.semantic_refs is not None
    refs = await conv.semantic_refs.get_slice(0, await conv.semantic_refs.size())
    assert [
        (r.range.start.message_ordinal, r.range.start.chunk_ordinal) for r in refs
    ] == [
        (2, 0),
        (2, 1),
        (3, 0),
    ]
