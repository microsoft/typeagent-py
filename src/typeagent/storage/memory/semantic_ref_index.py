# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations  # TODO: Avoid

from collections.abc import AsyncIterable, Callable, Iterable, Sequence

from typechat import Failure

from ...knowpro import convknowledge, secondary_index
from ...knowpro.common import normalize_term
from ...knowpro.convsettings import ConversationSettings, SemanticRefIndexSettings
from ...knowpro.interfaces import (  # Interfaces.; Other imports.
    IConversation,
    IKnowledgeExtractor,
    IMessage,
    ISemanticRefCollection,
    ITermToSemanticRefIndex,
    Knowledge,
    KnowledgeType,
    MessageOrdinal,
    ScoredSemanticRefOrdinal,
    SemanticRef,
    SemanticRefOrdinal,
    TermToSemanticRefIndexData,
    TermToSemanticRefIndexItemData,
    TextLocation,
    Topic,
)
from ...knowpro.knowledge import extract_knowledge_from_text_batch
from ...knowpro.knowledge_schema import Action, ConcreteEntity, Facet, KnowledgeResponse
from ...knowpro.messageutils import (
    text_range_from_message_chunk,
)

type KnowledgeValidator = Callable[
    [
        KnowledgeType,  # knowledge_type
        Knowledge,  # knowledge
    ],
    bool,
]


async def add_batch_to_semantic_ref_index[
    TMessage: IMessage, TTermToSemanticRefIndex: ITermToSemanticRefIndex
](
    conversation: IConversation[TMessage, TTermToSemanticRefIndex],
    batch: list[TextLocation],
    knowledge_extractor: IKnowledgeExtractor,
    concurrency: int = 4,
) -> None:
    """Extract knowledge and bulk-add to the semantic ref index."""
    messages = conversation.messages

    text_batch = [
        (await messages.get_item(tl.message_ordinal))
        .text_chunks[tl.chunk_ordinal]
        .strip()
        for tl in batch
    ]

    knowledge_results = await extract_knowledge_from_text_batch(
        knowledge_extractor,
        text_batch,
        concurrency,
    )
    bulk_items: list[tuple[int, int, KnowledgeResponse]] = []
    for i, knowledge_result in enumerate(knowledge_results):
        if isinstance(knowledge_result, Failure):
            raise RuntimeError(
                f"Knowledge extraction failed: {knowledge_result.message}"
            )
        tl = batch[i]
        bulk_items.append(
            (tl.message_ordinal, tl.chunk_ordinal, knowledge_result.value)
        )
    if bulk_items:
        await add_knowledge_batch_to_semantic_ref_index(conversation, bulk_items)


async def add_batch_to_semantic_ref_index_from_list[
    TMessage: IMessage, TTermToSemanticRefIndex: ITermToSemanticRefIndex
](
    conversation: IConversation[TMessage, TTermToSemanticRefIndex],
    messages: list[TMessage],
    batch: list[TextLocation],
    knowledge_extractor: IKnowledgeExtractor,
    concurrency: int = 4,
) -> None:
    """Extract knowledge from messages and bulk-add to the semantic ref index."""
    if not batch:
        return
    start_ordinal = batch[0].message_ordinal

    text_batch = []
    for tl in batch:
        list_index = tl.message_ordinal - start_ordinal
        if list_index < 0 or list_index >= len(messages):
            raise IndexError(
                f"Message ordinal {tl.message_ordinal} out of range "
                f"for list starting at {start_ordinal}"
            )
        text_batch.append(messages[list_index].text_chunks[tl.chunk_ordinal].strip())

    knowledge_results = await extract_knowledge_from_text_batch(
        knowledge_extractor,
        text_batch,
        concurrency,
    )
    bulk_items: list[tuple[int, int, KnowledgeResponse]] = []
    for i, knowledge_result in enumerate(knowledge_results):
        if isinstance(knowledge_result, Failure):
            raise RuntimeError(
                f"Knowledge extraction failed: {knowledge_result.message:.150}"
            )
        tl = batch[i]
        bulk_items.append(
            (tl.message_ordinal, tl.chunk_ordinal, knowledge_result.value)
        )
    if bulk_items:
        await add_knowledge_batch_to_semantic_ref_index(conversation, bulk_items)


async def add_term_to_index(
    index: ITermToSemanticRefIndex,
    term: str,
    semantic_ref_ordinal: SemanticRefOrdinal,
    terms_added: set[str] | None = None,
) -> None:
    """Add a term to the semantic reference index.

    Args:
        index: The index to add the term to
        term: The term to add
        semantic_ref_ordinal: Ordinal of the semantic reference
        terms_added: Optional set to track terms added to the index
    """
    term = await index.add_term(term, semantic_ref_ordinal)
    if term and terms_added is not None:
        terms_added.add(term)


async def add_entity(
    entity: ConcreteEntity,
    semantic_refs: ISemanticRefCollection,
    semantic_ref_index: ITermToSemanticRefIndex,
    message_ordinal: MessageOrdinal,
    chunk_ordinal: int = 0,
    terms_added: set[str] | None = None,
) -> None:
    """Add an entity to the semantic reference index.

    Args:
        entity: The concrete entity to add
        semantic_refs: Collection of semantic references to add to
        semantic_ref_index: Index to add terms to
        message_ordinal: Ordinal of the message containing the entity
        chunk_ordinal: Ordinal of the chunk within the message
        terms_added: Optional set to track terms added to the index
    """
    semantic_ref_ordinal = await semantic_refs.size()
    await semantic_refs.append(
        SemanticRef(
            semantic_ref_ordinal=semantic_ref_ordinal,
            range=text_range_from_message_chunk(message_ordinal, chunk_ordinal),
            knowledge=entity,
        )
    )
    await add_term_to_index(
        semantic_ref_index,
        entity.name,
        semantic_ref_ordinal,
        terms_added,
    )

    # Add each type as a separate term
    for type_name in entity.type:
        await add_term_to_index(
            semantic_ref_index, type_name, semantic_ref_ordinal, terms_added
        )

    # Add every facet name as a separate term
    if entity.facets:
        for facet in entity.facets:
            await add_facet(
                facet, semantic_ref_ordinal, semantic_ref_index, terms_added
            )


async def add_facet(
    facet: Facet | None,
    semantic_ref_ordinal: SemanticRefOrdinal,
    semantic_ref_index: ITermToSemanticRefIndex,
    terms_added: set[str] | None = None,
) -> None:
    if facet is not None:
        await add_term_to_index(
            semantic_ref_index,
            facet.name,
            semantic_ref_ordinal,
            terms_added,
        )
        if facet.value is not None:
            await add_term_to_index(
                semantic_ref_index,
                str(facet.value),
                semantic_ref_ordinal,
                terms_added,
            )
        # semantic_ref_index.add_term(facet.name, ref_ordinal)
        # semantic_ref_index.add_term(str(facet), ref_ordinal)


async def add_topic(
    topic: Topic,
    semantic_refs: ISemanticRefCollection,
    semantic_ref_index: ITermToSemanticRefIndex,
    message_ordinal: MessageOrdinal,
    chunk_ordinal: int = 0,
    terms_added: set[str] | None = None,
) -> None:
    """Add a topic to the semantic reference index.

    Args:
        topic: The topic to add
        semantic_refs: Collection of semantic references to add to
        semantic_ref_index: Index to add terms to
        message_ordinal: Ordinal of the message containing the topic
        chunk_ordinal: Ordinal of the chunk within the message
        terms_added: Optional set to track terms added to the index
    """
    semantic_ref_ordinal = await semantic_refs.size()
    await semantic_refs.append(
        SemanticRef(
            semantic_ref_ordinal=semantic_ref_ordinal,
            range=text_range_from_message_chunk(message_ordinal, chunk_ordinal),
            knowledge=topic,
        )
    )

    await add_term_to_index(
        semantic_ref_index,
        topic.text,
        semantic_ref_ordinal,
        terms_added,
    )


async def add_action(
    action: Action,
    semantic_refs: ISemanticRefCollection,
    semantic_ref_index: ITermToSemanticRefIndex,
    message_ordinal: MessageOrdinal,
    chunk_ordinal: int = 0,
    terms_added: set[str] | None = None,
) -> None:
    """Add an action to the semantic reference index.

    Args:
        action: The action to add
        semantic_refs: Collection of semantic references to add to
        semantic_ref_index: Index to add terms to
        message_ordinal: Ordinal of the message containing the action
        chunk_ordinal: Ordinal of the chunk within the message
        terms_added: Optional set to track terms added to the index
    """
    semantic_ref_ordinal = await semantic_refs.size()
    await semantic_refs.append(
        SemanticRef(
            semantic_ref_ordinal=semantic_ref_ordinal,
            range=text_range_from_message_chunk(message_ordinal, chunk_ordinal),
            knowledge=action,
        )
    )

    await add_term_to_index(
        semantic_ref_index,
        " ".join(action.verbs),
        semantic_ref_ordinal,
        terms_added,
    )

    if action.subject_entity_name != "none":
        await add_term_to_index(
            semantic_ref_index,
            action.subject_entity_name,
            semantic_ref_ordinal,
            terms_added,
        )

    if action.object_entity_name != "none":
        await add_term_to_index(
            semantic_ref_index,
            action.object_entity_name,
            semantic_ref_ordinal,
            terms_added,
        )

    if action.indirect_object_entity_name != "none":
        await add_term_to_index(
            semantic_ref_index,
            action.indirect_object_entity_name,
            semantic_ref_ordinal,
            terms_added,
        )

    if action.params:
        for param in action.params:
            if isinstance(param, str):
                await add_term_to_index(
                    semantic_ref_index,
                    param,
                    semantic_ref_ordinal,
                    terms_added,
                )
            else:
                await add_term_to_index(
                    semantic_ref_index,
                    param.name,
                    semantic_ref_ordinal,
                    terms_added,
                )
                if isinstance(param.value, str):
                    await add_term_to_index(
                        semantic_ref_index,
                        param.value,
                        semantic_ref_ordinal,
                        terms_added,
                    )

    await add_facet(
        action.subject_entity_facet,
        semantic_ref_ordinal,
        semantic_ref_index,
        terms_added,
    )


# TODO: add_tag
# TODO:L KnowledgeValidator


def _collect_knowledge_refs_and_terms(
    base_ordinal: SemanticRefOrdinal,
    message_ordinal: MessageOrdinal,
    chunk_ordinal: int,
    knowledge: KnowledgeResponse,
) -> tuple[list[SemanticRef], list[tuple[str, SemanticRefOrdinal]]]:
    """Collect SemanticRefs and index terms without writing to storage."""
    refs: list[SemanticRef] = []
    terms: list[tuple[str, SemanticRefOrdinal]] = []
    ordinal = base_ordinal
    text_range = text_range_from_message_chunk(message_ordinal, chunk_ordinal)

    for entity in knowledge.entities:
        if not validate_entity(entity):
            continue
        refs.append(
            SemanticRef(
                semantic_ref_ordinal=ordinal,
                range=text_range,
                knowledge=entity,
            )
        )
        terms.append((entity.name, ordinal))
        for type_name in entity.type:
            terms.append((type_name, ordinal))
        if entity.facets:
            for facet in entity.facets:
                if facet is not None:
                    terms.append((facet.name, ordinal))
                    if facet.value is not None:
                        terms.append((str(facet.value), ordinal))
        ordinal += 1

    for action in list(knowledge.actions) + list(knowledge.inverse_actions):
        refs.append(
            SemanticRef(
                semantic_ref_ordinal=ordinal,
                range=text_range,
                knowledge=action,
            )
        )
        terms.append((" ".join(action.verbs), ordinal))
        if action.subject_entity_name != "none":
            terms.append((action.subject_entity_name, ordinal))
        if action.object_entity_name != "none":
            terms.append((action.object_entity_name, ordinal))
        if action.indirect_object_entity_name != "none":
            terms.append((action.indirect_object_entity_name, ordinal))
        if action.params:
            for param in action.params:
                if isinstance(param, str):
                    terms.append((param, ordinal))
                else:
                    terms.append((param.name, ordinal))
                    if isinstance(param.value, str):
                        terms.append((param.value, ordinal))
        if action.subject_entity_facet is not None:
            terms.append((action.subject_entity_facet.name, ordinal))
            if action.subject_entity_facet.value is not None:
                terms.append((str(action.subject_entity_facet.value), ordinal))
        ordinal += 1

    for topic_text in knowledge.topics:
        refs.append(
            SemanticRef(
                semantic_ref_ordinal=ordinal,
                range=text_range,
                knowledge=Topic(text=topic_text),
            )
        )
        terms.append((topic_text, ordinal))
        ordinal += 1

    return refs, terms


async def add_knowledge_to_semantic_ref_index(
    conversation: IConversation,
    message_ordinal: MessageOrdinal,
    chunk_ordinal: int,
    knowledge: KnowledgeResponse,
) -> None:
    """Add knowledge to the semantic reference index of a conversation."""
    verify_has_semantic_ref_index(conversation)

    semantic_refs = conversation.semantic_refs
    assert semantic_refs is not None
    semantic_ref_index = conversation.semantic_ref_index
    assert semantic_ref_index is not None

    base_ordinal = await semantic_refs.size()
    refs, terms = _collect_knowledge_refs_and_terms(
        base_ordinal,
        message_ordinal,
        chunk_ordinal,
        knowledge,
    )

    if refs:
        await semantic_refs.extend(refs)
    if terms:
        await semantic_ref_index.add_terms_batch(terms)


async def add_knowledge_batch_to_semantic_ref_index(
    conversation: IConversation,
    items: list[tuple[MessageOrdinal, int, KnowledgeResponse]],
) -> None:
    """Bulk-add knowledge from multiple chunks in two DB round-trips."""
    if not items:
        return
    verify_has_semantic_ref_index(conversation)

    semantic_refs = conversation.semantic_refs
    assert semantic_refs is not None
    semantic_ref_index = conversation.semantic_ref_index
    assert semantic_ref_index is not None

    all_refs: list[SemanticRef] = []
    all_terms: list[tuple[str, SemanticRefOrdinal]] = []
    base_ordinal = await semantic_refs.size()

    for msg_ord, chunk_ord, knowledge in items:
        refs, terms = _collect_knowledge_refs_and_terms(
            base_ordinal + len(all_refs),
            msg_ord,
            chunk_ord,
            knowledge,
        )
        all_refs.extend(refs)
        all_terms.extend(terms)

    if all_refs:
        await semantic_refs.extend(all_refs)
    if all_terms:
        await semantic_ref_index.add_terms_batch(all_terms)


def validate_entity(entity: ConcreteEntity) -> bool:
    return bool(entity.name)


async def add_knowledge_to_index(
    semantic_refs: ISemanticRefCollection,
    semantic_ref_index: ITermToSemanticRefIndex,
    message_ordinal: MessageOrdinal,
    knowledge: KnowledgeResponse,
) -> None:
    for entity in knowledge.entities:
        await add_entity(entity, semantic_refs, semantic_ref_index, message_ordinal)
    for action in knowledge.actions:
        await add_action(action, semantic_refs, semantic_ref_index, message_ordinal)
    for inverse_action in knowledge.inverse_actions:
        await add_action(
            inverse_action, semantic_refs, semantic_ref_index, message_ordinal
        )
    for topic in knowledge.topics:
        await add_topic(
            Topic(text=topic), semantic_refs, semantic_ref_index, message_ordinal
        )


async def add_metadata_to_index[TMessage: IMessage](
    messages: AsyncIterable[TMessage],
    semantic_refs: ISemanticRefCollection,
    semantic_ref_index: ITermToSemanticRefIndex,
    knowledge_validator: KnowledgeValidator | None = None,
) -> None:
    # Find the highest message ordinal already processed
    # by checking existing semantic refs
    start_from_ordinal = 0
    existing_ref_count = await semantic_refs.size()
    if existing_ref_count > 0:
        # Get the last semantic ref to find the highest processed message ordinal
        last_ref = await semantic_refs.get_item(existing_ref_count - 1)
        if last_ref.range and last_ref.range.start:
            start_from_ordinal = last_ref.range.start.message_ordinal + 1

    i = 0
    async for msg in messages:
        # Skip messages that were already processed
        if i < start_from_ordinal:
            i += 1
            continue

        knowledge_response = msg.get_knowledge()
        for entity in knowledge_response.entities:
            if knowledge_validator is None or knowledge_validator("entity", entity):
                await add_entity(entity, semantic_refs, semantic_ref_index, i)
        for action in knowledge_response.actions:
            if knowledge_validator is None or knowledge_validator("action", action):
                await add_action(action, semantic_refs, semantic_ref_index, i)
        for inverse_action in knowledge_response.inverse_actions:
            if knowledge_validator is None or knowledge_validator(
                "action", inverse_action
            ):
                await add_action(inverse_action, semantic_refs, semantic_ref_index, i)
        for topic_response in knowledge_response.topics:
            topic = Topic(text=topic_response)
            if knowledge_validator is None or knowledge_validator("topic", topic):
                await add_topic(topic, semantic_refs, semantic_ref_index, i)
        i += 1


def collect_facet_terms(facet: Facet | None) -> list[str]:
    """Collect terms from a facet without touching any index."""
    if facet is None:
        return []
    terms = [facet.name]
    if facet.value is not None:
        terms.append(str(facet.value))
    return terms


def collect_entity_terms(entity: ConcreteEntity) -> list[str]:
    """Collect all terms an entity would add to the semantic ref index."""
    terms = [entity.name]
    for t in entity.type:
        terms.append(t)
    if entity.facets:
        for facet in entity.facets:
            terms.extend(collect_facet_terms(facet))
    return terms


def collect_action_terms(action: Action) -> list[str]:
    """Collect all terms an action would add to the semantic ref index."""
    terms = [" ".join(action.verbs)]
    if action.subject_entity_name != "none":
        terms.append(action.subject_entity_name)
    if action.object_entity_name != "none":
        terms.append(action.object_entity_name)
    if action.indirect_object_entity_name != "none":
        terms.append(action.indirect_object_entity_name)
    if action.params:
        for param in action.params:
            if isinstance(param, str):
                terms.append(param)
            else:
                terms.append(param.name)
                if isinstance(param.value, str):
                    terms.append(param.value)
    terms.extend(collect_facet_terms(action.subject_entity_facet))
    return terms


def collect_knowledge_terms(knowledge: Knowledge) -> list[str]:
    """Collect all terms an indexed knowledge item adds to the semantic ref index.

    Extracted entities that fail `validate_entity` are never indexed; callers
    collecting terms for extracted knowledge must filter those out first.
    """
    if isinstance(knowledge, ConcreteEntity):
        return collect_entity_terms(knowledge)
    if isinstance(knowledge, Action):
        return collect_action_terms(knowledge)
    if isinstance(knowledge, Topic):
        return [knowledge.text]
    return []  # Tags are not added to the semantic ref index


def collect_related_terms_for_fuzzy_index(
    knowledge_items: Iterable[Knowledge],
) -> list[str]:
    """Collect the terms to add to the fuzzy related-terms index.

    These are the terms the knowledge items add to the semantic ref index,
    so the same knowledge yields the same fuzzy-index terms on every
    ingestion path. Each term is normalized with `normalize_term`; empty
    results are dropped and duplicates removed, keeping the first occurrence.
    """
    seen: set[str] = set()
    related_terms: list[str] = []
    for knowledge in knowledge_items:
        for term in collect_knowledge_terms(knowledge):
            canonical = normalize_term(term)
            if canonical and canonical not in seen:
                seen.add(canonical)
                related_terms.append(canonical)
    return related_terms


async def add_metadata_to_index_from_list[TMessage: IMessage](
    messages: list[TMessage],
    semantic_refs: ISemanticRefCollection,
    semantic_ref_index: ITermToSemanticRefIndex,
    start_from_ordinal: MessageOrdinal,
    knowledge_validator: KnowledgeValidator | None = None,
) -> None:
    """Extract metadata knowledge from a list of messages starting at ordinal."""
    next_ordinal = await semantic_refs.size()
    collected_refs: list[SemanticRef] = []
    collected_terms: list[tuple[str, SemanticRefOrdinal]] = []

    for i, msg in enumerate(messages, start_from_ordinal):
        knowledge_response = msg.get_knowledge()
        for entity in knowledge_response.entities:
            if knowledge_validator is None or knowledge_validator("entity", entity):
                ref = SemanticRef(
                    semantic_ref_ordinal=next_ordinal,
                    range=text_range_from_message_chunk(i),
                    knowledge=entity,
                )
                collected_refs.append(ref)
                for term in collect_entity_terms(entity):
                    collected_terms.append((term, next_ordinal))
                next_ordinal += 1
        for action in knowledge_response.actions:
            if knowledge_validator is None or knowledge_validator("action", action):
                ref = SemanticRef(
                    semantic_ref_ordinal=next_ordinal,
                    range=text_range_from_message_chunk(i),
                    knowledge=action,
                )
                collected_refs.append(ref)
                for term in collect_action_terms(action):
                    collected_terms.append((term, next_ordinal))
                next_ordinal += 1
        for inverse_action in knowledge_response.inverse_actions:
            if knowledge_validator is None or knowledge_validator(
                "action", inverse_action
            ):
                ref = SemanticRef(
                    semantic_ref_ordinal=next_ordinal,
                    range=text_range_from_message_chunk(i),
                    knowledge=inverse_action,
                )
                collected_refs.append(ref)
                for term in collect_action_terms(inverse_action):
                    collected_terms.append((term, next_ordinal))
                next_ordinal += 1
        for topic_response in knowledge_response.topics:
            topic = Topic(text=topic_response)
            if knowledge_validator is None or knowledge_validator("topic", topic):
                ref = SemanticRef(
                    semantic_ref_ordinal=next_ordinal,
                    range=text_range_from_message_chunk(i),
                    knowledge=topic,
                )
                collected_refs.append(ref)
                collected_terms.append((topic.text, next_ordinal))
                next_ordinal += 1

    if collected_refs:
        await semantic_refs.extend(collected_refs)
    if collected_terms:
        await semantic_ref_index.add_terms_batch(collected_terms)


class TermToSemanticRefIndex(ITermToSemanticRefIndex):
    _map: dict[str, list[ScoredSemanticRefOrdinal]]

    def __init__(self):
        super().__init__()
        self._map = {}

    async def size(self) -> int:
        return len(self._map)

    async def get_terms(self) -> list[str]:
        return list(self._map)

    async def clear(self) -> None:
        self._clear()

    def _clear(self) -> None:
        self._map.clear()

    async def add_term(
        self,
        term: str,
        semantic_ref_ordinal: SemanticRefOrdinal | ScoredSemanticRefOrdinal,
    ) -> str:
        term = self._prepare_term(term)
        if not term:
            return term
        if not isinstance(semantic_ref_ordinal, ScoredSemanticRefOrdinal):
            semantic_ref_ordinal = ScoredSemanticRefOrdinal(semantic_ref_ordinal, 1.0)
        existing = self._map.get(term)
        if existing is not None:
            existing.append(semantic_ref_ordinal)
        else:
            self._map[term] = [semantic_ref_ordinal]
        return term

    async def add_terms_batch(
        self,
        terms: Sequence[tuple[str, SemanticRefOrdinal | ScoredSemanticRefOrdinal]],
    ) -> None:
        for term, ordinal in terms:
            await self.add_term(term, ordinal)

    async def lookup_term(self, term: str) -> list[ScoredSemanticRefOrdinal] | None:
        return self._map.get(self._prepare_term(term)) or []

    async def remove_term(
        self, term: str, semantic_ref_ordinal: SemanticRefOrdinal
    ) -> None:
        term = self._prepare_term(term)
        if term in self._map:
            # Remove only the specific semantic ref ordinal, not the entire term
            scored_refs = self._map[term]
            self._map[term] = [
                ref
                for ref in scored_refs
                if ref.semantic_ref_ordinal != semantic_ref_ordinal
            ]
            # Clean up empty terms
            if not self._map[term]:
                del self._map[term]

    async def serialize(self) -> TermToSemanticRefIndexData:
        items: list[TermToSemanticRefIndexItemData] = []
        for term, scored_semantic_ref_ordinals in self._map.items():
            items.append(
                TermToSemanticRefIndexItemData(
                    term=term,
                    semanticRefOrdinals=[
                        s.serialize() for s in scored_semantic_ref_ordinals
                    ],
                )
            )
        return TermToSemanticRefIndexData(items=items)

    async def deserialize(self, data: TermToSemanticRefIndexData) -> None:
        self._clear()
        for index_item_data in data["items"]:
            term = index_item_data.get("term")
            if term is None:
                continue
            term = self._prepare_term(term)
            if not term:
                continue
            scored_refs = self._map.setdefault(term, [])
            # Raw terms that normalize to the same key may share ordinals.
            seen = {ref.semantic_ref_ordinal for ref in scored_refs}
            for s in index_item_data["semanticRefOrdinals"]:
                ref = ScoredSemanticRefOrdinal.deserialize(s)
                if ref.semantic_ref_ordinal not in seen:
                    seen.add(ref.semantic_ref_ordinal)
                    scored_refs.append(ref)

    def _prepare_term(self, term: str) -> str:
        return normalize_term(term)


# ...


async def build_semantic_ref[TMessage: IMessage](
    conversation: IConversation[TMessage, ITermToSemanticRefIndex],
    conversation_settings: ConversationSettings,
) -> None:
    await build_semantic_ref_index(
        conversation,
        conversation_settings.semantic_ref_index_settings,
    )
    if conversation.semantic_ref_index is not None:
        await secondary_index.build_secondary_indexes(
            conversation,
            conversation_settings,
        )


async def build_semantic_ref_index[TM: IMessage](
    conversation: IConversation[TM, ITermToSemanticRefIndex],
    settings: SemanticRefIndexSettings,
) -> None:
    # For LLM-based knowledge extraction, we need to track separately from metadata extraction
    # For now, always start from 0 to process all messages
    # TODO: Implement proper tracking of which messages have had LLM extraction
    await add_to_semantic_ref_index(conversation, settings, 0)


async def add_to_semantic_ref_index[
    TMessage: IMessage, TTermToSemanticRefIndex: ITermToSemanticRefIndex
](
    conversation: IConversation[TMessage, TTermToSemanticRefIndex],
    settings: SemanticRefIndexSettings,
    message_ordinal_start_at: MessageOrdinal,
) -> None:
    """Add semantic references to the conversation's semantic reference index."""
    if not settings.auto_extract_knowledge:
        return

    knowledge_extractor = (
        settings.knowledge_extractor or convknowledge.KnowledgeExtractor()
    )

    text_locations: list[TextLocation] = []
    message_ordinal = 0
    async for message in conversation.messages:
        if message_ordinal < message_ordinal_start_at:
            message_ordinal += 1
            continue
        for chunk_ordinal in range(len(message.text_chunks)):
            text_locations.append(
                TextLocation(
                    message_ordinal=message_ordinal,
                    chunk_ordinal=chunk_ordinal,
                )
            )
        message_ordinal += 1

    if text_locations:
        await add_batch_to_semantic_ref_index(
            conversation,
            text_locations,
            knowledge_extractor,
            concurrency=settings.concurrency,
        )


def verify_has_semantic_ref_index(conversation: IConversation) -> None:
    if conversation.secondary_indexes is None or conversation.semantic_refs is None:
        raise ValueError("Conversation does not have an index")


async def dump(
    semantic_ref_index: TermToSemanticRefIndex, semantic_refs: ISemanticRefCollection
) -> None:
    print("semantic_ref_index = {")
    for k, v in semantic_ref_index._map.items():
        print(f"    {k!r}: {v},")
    print("}\n")
    print("semantic_refs = []")
    async for semantic_ref in semantic_refs:
        print(f"    {semantic_ref},")
    print("]\n")
