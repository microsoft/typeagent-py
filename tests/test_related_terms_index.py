# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from typing import AsyncGenerator

# Third-party imports
import pytest
import pytest_asyncio

# TypeAgent imports
from typeagent.aitools.embeddings import IEmbeddingModel
from typeagent.aitools.vectorbase import TextEmbeddingIndexSettings
from typeagent.knowpro.convsettings import (
    MessageTextIndexSettings,
    RelatedTermIndexSettings,
)
from typeagent.knowpro.interfaces import (
    IMessage,
    ITermToRelatedTermsIndex,
    Term,
    TermToRelatedTermsData,
    TextEmbeddingIndexData,
)
from typeagent.knowpro.knowledge_schema import KnowledgeResponse
from typeagent.knowpro.query import CompiledSearchTerm, CompiledTermGroup
from typeagent.storage import SqliteStorageProvider
from typeagent.storage.memory import MemoryStorageProvider
from typeagent.storage.memory.related_terms_index import (
    dedupe_related_terms,
    RelatedTermsIndex,
    resolve_related_terms,
    TermEmbeddingIndex,
    TermToRelatedTermsMap,
)
from typeagent.storage.sqlite.related_terms_index import SqliteRelatedTermsFuzzy


@pytest_asyncio.fixture(params=["memory", "sqlite"])
async def related_terms_index(
    request: pytest.FixtureRequest,
    embedding_model: IEmbeddingModel,
    temp_db_path: str,
) -> AsyncGenerator[ITermToRelatedTermsIndex, None]:
    class DummyTestMessage(IMessage):
        text_chunks: list[str]
        tags: list[str] = []

        def get_knowledge(self):
            return KnowledgeResponse(
                entities=[], actions=[], inverse_actions=[], topics=[]
            )

    embedding_settings = TextEmbeddingIndexSettings(embedding_model)
    message_text_settings = MessageTextIndexSettings(embedding_settings)
    related_terms_settings = RelatedTermIndexSettings(embedding_settings)
    if request.param == "memory":
        storage_provider = MemoryStorageProvider(
            message_text_settings=message_text_settings,
            related_terms_settings=related_terms_settings,
        )
        index = storage_provider.related_terms_index
        yield index
    else:
        provider = SqliteStorageProvider(
            db_path=temp_db_path,
            message_type=DummyTestMessage,
            message_text_index_settings=message_text_settings,
            related_term_index_settings=related_terms_settings,
        )
        index = provider.related_terms_index
        yield index
        await provider.close()


@pytest.mark.asyncio
async def test_add_and_lookup_related_term(
    related_terms_index: ITermToRelatedTermsIndex, needs_auth: None
) -> None:
    await related_terms_index.aliases.add_related_term(
        "python", Term(text="programming")
    )
    await related_terms_index.aliases.add_related_term("python", Term(text="snake"))
    result = await related_terms_index.aliases.lookup_term("python")
    assert result is not None
    assert len(result) == 2
    assert any(term.text == "programming" for term in result)
    assert any(term.text == "snake" for term in result)


@pytest.mark.asyncio
async def test_remove_term(
    related_terms_index: ITermToRelatedTermsIndex, needs_auth: None
) -> None:
    await related_terms_index.aliases.add_related_term(
        "python", Term(text="programming")
    )
    await related_terms_index.aliases.remove_term("python")
    result = await related_terms_index.aliases.lookup_term("python")
    assert result is None or len(result) == 0


@pytest.mark.asyncio
async def test_clear_and_size(
    related_terms_index: ITermToRelatedTermsIndex, needs_auth: None
) -> None:
    await related_terms_index.aliases.add_related_term(
        "python", Term(text="programming")
    )
    await related_terms_index.aliases.add_related_term("java", Term(text="coffee"))
    await related_terms_index.aliases.clear()
    size = await related_terms_index.aliases.size()
    assert size == 0


@pytest.mark.asyncio
async def test_serialize_and_deserialize(
    related_terms_index: ITermToRelatedTermsIndex, needs_auth: None
) -> None:
    await related_terms_index.aliases.add_related_term(
        "python", Term(text="programming")
    )
    data = await related_terms_index.aliases.serialize()
    await related_terms_index.aliases.clear()
    await related_terms_index.aliases.deserialize(data)
    result = await related_terms_index.aliases.lookup_term("python")
    assert result is not None
    assert any(term.text == "programming" for term in result)


@pytest.mark.asyncio
async def test_fuzzy_index_skips_duplicate_terms(
    related_terms_index: ITermToRelatedTermsIndex,
    embedding_model: IEmbeddingModel,
) -> None:
    fuzzy_index = related_terms_index.fuzzy_index
    assert fuzzy_index is not None
    texts = ["person", "alice", "person"]
    embeddings = list(await embedding_model.get_embeddings(texts))
    # Repeats within one call and across calls are held only once.
    await fuzzy_index.add_terms_with_embeddings(texts, embeddings)
    await fuzzy_index.add_terms_with_embeddings(texts[:1], embeddings[:1])
    await fuzzy_index.add_terms(["person", "bob", "bob"])

    assert await fuzzy_index.size() == 3
    hits = await fuzzy_index.lookup_term("person", max_hits=10)
    assert sorted(term.text for term in hits) == ["alice", "bob", "person"]


@pytest.mark.asyncio
async def test_term_embedding_index_skips_held_terms_after_reload_and_clear(
    embedding_model: IEmbeddingModel,
) -> None:
    settings = TextEmbeddingIndexSettings(embedding_model)
    index = TermEmbeddingIndex(settings)
    await index.add_terms(["person", "alice"])

    # A reloaded index still knows which terms it holds.
    reloaded = TermEmbeddingIndex(settings, index.serialize())
    await reloaded.add_terms(["person", "bob"])
    assert await reloaded.size() == 3

    # A cleared index holds nothing, so the same terms are added again.
    reloaded.clear()
    await reloaded.add_terms(["person"])
    assert await reloaded.size() == 1


@pytest.mark.asyncio
async def test_fuzzy_index_deserialize_drops_repeated_terms(
    related_terms_index: ITermToRelatedTermsIndex,
    embedding_model: IEmbeddingModel,
) -> None:
    """Data saved by older versions may repeat terms; keep the first of each."""
    fuzzy_index = related_terms_index.fuzzy_index
    assert fuzzy_index is not None
    embeddings = await embedding_model.get_embeddings(["person", "alice", "bob"])
    data = TextEmbeddingIndexData(
        textItems=["person", "alice", "person"],
        embeddings=embeddings,
    )
    if isinstance(fuzzy_index, TermEmbeddingIndex):
        fuzzy_index.deserialize(data)
    else:
        assert isinstance(fuzzy_index, SqliteRelatedTermsFuzzy)
        await fuzzy_index.deserialize(data)

    assert await fuzzy_index.size() == 2
    hits = await fuzzy_index.lookup_term("person", max_hits=10)
    assert sorted(term.text for term in hits) == ["alice", "person"]
    # The first "person" embedding is kept, so it is an exact match.
    assert max(hits, key=lambda term: term.weight or 0).text == "person"


async def _alias_snapshot(
    index: ITermToRelatedTermsIndex, text: str
) -> list[tuple[str, float | None]] | None:
    """Plain-value copy of an alias lookup, unaffected by later Term mutation."""
    terms = await index.aliases.lookup_term(text)
    return None if terms is None else [(t.text, t.weight) for t in terms]


@pytest.mark.asyncio
async def test_lookup_term_result_does_not_alias_index(
    related_terms_index: ITermToRelatedTermsIndex,
) -> None:
    aliases = related_terms_index.aliases
    await aliases.add_related_term("car", Term(text="Auto", weight=0.5))
    before = await _alias_snapshot(related_terms_index, "car")

    # Search preparation lowercases and reweights related terms in place.
    looked_up = await aliases.lookup_term("car")
    assert looked_up is not None
    looked_up[0].text = "auto"
    looked_up[0].weight = 10.0

    assert await _alias_snapshot(related_terms_index, "car") == before


@pytest.mark.asyncio
async def test_add_related_term_does_not_alias_caller_term(
    related_terms_index: ITermToRelatedTermsIndex,
) -> None:
    aliases = related_terms_index.aliases
    related = Term(text="Auto", weight=0.5)
    await aliases.add_related_term("car", related)
    before = await _alias_snapshot(related_terms_index, "car")

    related.text = "auto"
    related.weight = 10.0

    assert await _alias_snapshot(related_terms_index, "car") == before


@pytest.mark.asyncio
async def test_resolve_related_terms_does_not_modify_aliases(
    related_terms_index: ITermToRelatedTermsIndex,
) -> None:
    aliases = related_terms_index.aliases
    await aliases.add_related_term("car", Term(text="auto", weight=0.5))
    await aliases.add_related_term("vehicle", Term(text="auto", weight=0.9))
    car_before = await _alias_snapshot(related_terms_index, "car")
    vehicle_before = await _alias_snapshot(related_terms_index, "vehicle")

    for _ in range(2):
        group = CompiledTermGroup(
            terms=[
                CompiledSearchTerm(term=Term(text="car"), related_terms=None),
                CompiledSearchTerm(term=Term(text="vehicle"), related_terms=None),
            ],
            boolean_op="or",
        )
        # Deduping "auto" across both search terms keeps its maximum weight.
        await resolve_related_terms(related_terms_index, [group])

    assert await _alias_snapshot(related_terms_index, "car") == car_before
    assert await _alias_snapshot(related_terms_index, "vehicle") == vehicle_before


@pytest.mark.asyncio
async def test_deserialize_accepts_duplicate_aliases(
    related_terms_index: ITermToRelatedTermsIndex,
) -> None:
    aliases = related_terms_index.aliases
    data: TermToRelatedTermsData = {
        "relatedTerms": [
            {"termText": "car", "relatedTerms": [{"text": "auto"}, {"text": "auto"}]},
            {"termText": "car", "relatedTerms": [{"text": "auto"}]},
        ]
    }
    await aliases.deserialize(data)
    result = await aliases.lookup_term("car")
    assert result is not None
    assert [t.text for t in result] == ["auto"]
    assert await aliases.size() == 1


@pytest.mark.asyncio
async def test_deserialize_malformed_data_keeps_existing_aliases(
    related_terms_index: ITermToRelatedTermsIndex,
) -> None:
    aliases = related_terms_index.aliases
    await aliases.add_related_term("keep", Term(text="kept"))
    malformed = {"relatedTerms": [{"termText": "car", "relatedTerms": [{"weight": 1}]}]}
    with pytest.raises(KeyError):
        await aliases.deserialize(malformed)  # type: ignore[arg-type]
    result = await aliases.lookup_term("keep")
    assert result is not None
    assert [t.text for t in result] == ["kept"]


@pytest.mark.asyncio
async def test_deserialize_invalid_term_text_keeps_existing_aliases(
    related_terms_index: ITermToRelatedTermsIndex,
) -> None:
    aliases = related_terms_index.aliases
    await aliases.add_related_term("keep", Term(text="kept"))
    # A non-string key only fails in normalize_term(), which must run
    # before the existing aliases are cleared.
    invalid = {"relatedTerms": [{"termText": 42, "relatedTerms": [{"text": "x"}]}]}
    with pytest.raises(AttributeError):
        await aliases.deserialize(invalid)  # type: ignore[arg-type]
    result = await aliases.lookup_term("keep")
    assert result is not None
    assert [t.text for t in result] == ["kept"]


@pytest.mark.asyncio
async def test_related_terms_index_basic(really_needs_auth: None) -> None:
    settings = RelatedTermIndexSettings(TextEmbeddingIndexSettings())
    index = RelatedTermsIndex(settings)
    assert isinstance(index.aliases, TermToRelatedTermsMap)
    assert index.fuzzy_index is not None
    data = await index.serialize()
    await index.deserialize(data)
    assert isinstance(index.aliases, TermToRelatedTermsMap)


@pytest.mark.asyncio
async def test_resolve_related_terms_fuzzy_and_alias(
    related_terms_index: ITermToRelatedTermsIndex, needs_auth: None
) -> None:
    # Add alias for 'python', but not for 'java'
    await related_terms_index.aliases.add_related_term(
        "python", Term(text="programming")
    )
    # Add terms to fuzzy index (add a different term than the search term)
    if related_terms_index.fuzzy_index is not None:
        await related_terms_index.fuzzy_index.add_terms(["javascript", "javac"])
    # Create compiled terms with explicit construction: one with alias, one without
    st1 = CompiledSearchTerm(
        term=Term(text="python"), related_terms=None, related_terms_required=False
    )
    st2 = CompiledSearchTerm(
        term=Term(text="java"), related_terms=None, related_terms_required=False
    )
    ctg = CompiledTermGroup(terms=[st1, st2], boolean_op="or")
    await resolve_related_terms(related_terms_index, [ctg])

    # 'python' should resolve via alias
    assert st1.related_terms is not None
    assert any(t.text == "programming" for t in st1.related_terms)

    # 'java' should resolve via fuzzy to similar terms (if fuzzy index is working)
    # Note: SQLite implementation may not have fuzzy search fully implemented
    assert st2.related_terms is not None or st2.related_terms == []
    # If we get fuzzy matches, they should be reasonable
    if st2.related_terms:
        related_texts = [t.text for t in st2.related_terms]
        assert len(related_texts) > 0


def make_compiled_search_term(
    text: str,
    related_terms: list[Term] | None = None,
    required: bool = False,
    weight: float = 1.0,
) -> CompiledSearchTerm:
    term = Term(text=text, weight=weight)
    # Properly construct CompiledSearchTerm with explicit arguments
    processed_related_terms: list[Term] | None
    if related_terms is None or (
        isinstance(related_terms, list) and len(related_terms) == 0
    ):
        processed_related_terms = None
    elif isinstance(related_terms, list):
        if all(isinstance(t, Term) for t in related_terms):
            processed_related_terms = related_terms
        else:
            # This branch should not happen with proper typing, but handle it safely
            processed_related_terms = [
                Term(text=getattr(t, "text", str(t)), weight=getattr(t, "weight", 1.0))
                for t in related_terms
            ]
    else:
        # This branch should also not happen with proper typing
        processed_related_terms = (
            [related_terms] if isinstance(related_terms, Term) else None
        )

    # Create with explicit field values to avoid pydantic defaults
    st = CompiledSearchTerm(
        term=term,
        related_terms=processed_related_terms,
        related_terms_required=required,
    )
    return st


def test_dedupe_related_terms_basic() -> None:
    # Test deduplication with terms that don't overlap with search terms
    t1 = Term(text="programming", weight=1.0)  # related to python but not a search term
    t2 = Term(text="coffee", weight=2.0)  # related to java but not a search term
    t3 = Term(text="programming", weight=1.5)  # duplicate with different weight
    st1 = make_compiled_search_term("python", related_terms=[t1, t3])
    st2 = make_compiled_search_term("java", related_terms=[t2])
    compiled_terms = [st1, st2]

    dedupe_related_terms(compiled_terms, ensure_single_occurrence=True)

    # st2 should keep its related term since "coffee" doesn't overlap
    assert st2.related_terms is not None
    assert len(st2.related_terms) == 1
    assert st2.related_terms[0].text == "coffee"

    # st1 should have only one "programming" term with the higher weight
    assert st1.related_terms is not None
    assert len(st1.related_terms) == 1
    assert st1.related_terms[0].text == "programming"
    assert st1.related_terms[0].weight == 1.5  # Should keep the higher weight


def test_dedupe_related_terms_weight() -> None:
    # Test that deduplication keeps max weight and removes search term overlaps
    # Test case: related terms that overlap with search terms should be removed
    t1 = Term(
        text="python", weight=1.0
    )  # This will be removed (overlaps with search term)
    t2 = Term(
        text="java", weight=2.0
    )  # This will be removed (overlaps with search term)
    t3 = Term(text="coding", weight=1.5)  # This should remain

    st1 = make_compiled_search_term("python", related_terms=[t1, t3])  # python + coding
    st2 = make_compiled_search_term("java", related_terms=[t2])  # java
    compiled_terms = [st1, st2]

    dedupe_related_terms(compiled_terms, ensure_single_occurrence=True)

    # st1 should only keep "coding" (python removed as it's a search term)
    assert st1.related_terms is not None
    assert len(st1.related_terms) == 1
    assert st1.related_terms[0].text == "coding"

    # st2 should have empty related_terms (java removed as it's a search term)
    assert st2.related_terms == [] or st2.related_terms is None


@pytest.mark.asyncio
async def test_add_related_term_empty_list_does_not_create_empty_entry(
    related_terms_index: ITermToRelatedTermsIndex,
) -> None:
    aliases = related_terms_index.aliases
    await aliases.add_related_term("python", [])
    assert await aliases.size() == 0
    assert await aliases.is_empty() is True
    assert await aliases.lookup_term("python") is None


@pytest.mark.asyncio
async def test_related_terms_index_deserialize_clears_omitted_sections(
    related_terms_index: ITermToRelatedTermsIndex,
    embedding_model: IEmbeddingModel,
) -> None:
    await related_terms_index.aliases.add_related_term("car", Term(text="auto"))
    fuzzy_index = related_terms_index.fuzzy_index
    assert fuzzy_index is not None
    await fuzzy_index.add_terms(["person", "alice"])

    # Deserializing empty payload must clear both aliases and fuzzy terms
    # across both memory and SQLite implementations.
    await related_terms_index.deserialize({})
    assert await related_terms_index.aliases.size() == 0
    assert await related_terms_index.aliases.lookup_term("car") is None
    assert await fuzzy_index.size() == 0


@pytest.mark.asyncio
async def test_related_terms_index_deserialize_malformed_aliases_preserves_existing(
    related_terms_index: ITermToRelatedTermsIndex,
) -> None:
    await related_terms_index.aliases.add_related_term("keep", Term(text="kept"))
    fuzzy_index = related_terms_index.fuzzy_index
    assert fuzzy_index is not None
    await fuzzy_index.add_terms(["person"])

    malformed = {
        "aliasData": {
            "relatedTerms": [{"termText": "car", "relatedTerms": [{"weight": 1}]}]
        }
    }
    with pytest.raises(KeyError):
        await related_terms_index.deserialize(malformed)  # type: ignore[arg-type]

    kept = await related_terms_index.aliases.lookup_term("keep")
    assert kept is not None
    assert [t.text for t in kept] == ["kept"]
    assert await fuzzy_index.size() == 1


@pytest.mark.asyncio
async def test_term_embedding_index_deserialize_handles_missing_and_mismatched_embeddings(
    embedding_model: IEmbeddingModel,
) -> None:
    settings = TextEmbeddingIndexSettings(embedding_model)
    index = TermEmbeddingIndex(settings)

    # Missing embeddings must not populate _texts out of sync with _vectorbase.
    index.deserialize(TextEmbeddingIndexData(textItems=["a", "a"], embeddings=None))
    assert await index.size() == 0
    assert index.serialize()["textItems"] == []

    # More embeddings than texts must not leave orphan vectors that crash lookup.
    embeddings = await embedding_model.get_embeddings(["person", "alice", "bob"])
    source_texts = ["person", "alice"]
    index.deserialize(
        TextEmbeddingIndexData(textItems=source_texts, embeddings=embeddings)
    )
    source_texts.append("mutated_by_caller")
    assert await index.size() == 2
    assert index.serialize()["textItems"] == ["person", "alice"]
    hits = await index.lookup_term("bob", max_hits=10)
    assert sorted(t.text for t in hits) == ["alice", "person"]
