# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Memory-based collection implementations."""

import operator
from typing import Iterable

from ...aitools.embeddings import NormalizedEmbedding
from ...knowpro.interfaces import (
    ICollection,
    IMessage,
    IMessageTextIndex,
    MessageOrdinal,
    SemanticRef,
    SemanticRefMetadata,
    SemanticRefOrdinal,
)


class MemoryCollection[T, TOrdinal: int](ICollection[T, TOrdinal]):
    """A generic in-memory (non-persistent) collection class."""

    def __init__(self, items: list[T] | None = None):
        self.items: list[T] = items or []

    async def size(self) -> int:
        return len(self.items)

    def __aiter__(self):
        """Return an async iterator over the collection."""
        return self._async_iterator()

    async def _async_iterator(self):
        """Async generator that yields items from the collection."""
        for item in self.items:
            yield item

    async def get_item(self, arg: int) -> T:
        """Retrieve an item by its ordinal."""
        return self.items[arg]

    async def get_slice(self, start: int, stop: int) -> list[T]:
        """Retrieve a slice of items."""
        return self.items[start:stop]

    async def get_multiple(self, arg: list[TOrdinal]) -> list[T]:
        """Retrieve multiple items by their ordinals."""
        size = len(self.items)
        ids = [operator.index(i) for i in arg]
        if not all((0 <= i < size) for i in ids):
            raise IndexError("One or more indices are out of bounds")
        return [self.items[ordinal] for ordinal in ids]

    @property
    def is_persistent(self) -> bool:
        return False

    async def append(self, item: T) -> None:
        """Append an item to the collection."""
        self.items.append(item)

    async def extend(self, items: Iterable[T]) -> None:
        """Extend the collection with multiple items."""
        self.items.extend(items)


class MemorySemanticRefCollection(MemoryCollection[SemanticRef, SemanticRefOrdinal]):
    """A collection of semantic references."""

    async def get_metadata_multiple(
        self, ordinals: list[SemanticRefOrdinal]
    ) -> list[SemanticRefMetadata]:
        size = len(self.items)
        ids = [operator.index(o) for o in ordinals]
        if not all((0 <= o < size) for o in ids):
            raise IndexError("One or more SemanticRef indices are out of bounds")
        return [
            SemanticRefMetadata(
                ordinal=o,
                range=self.items[o].range,
                knowledge_type=self.items[o].knowledge.knowledge_type,
            )
            for o in ids
        ]


class MemoryMessageCollection[TMessage: IMessage](
    MemoryCollection[TMessage, MessageOrdinal]
):
    """A collection of messages."""

    def __init__(
        self,
        items: list[TMessage] | None = None,
        message_text_index: IMessageTextIndex[TMessage] | None = None,
    ):
        super().__init__(items)
        self.message_text_index = message_text_index

    async def append(self, item: TMessage) -> None:
        msg_id = await self.size()
        self.items.append(item)
        if self.message_text_index is not None:
            await self.message_text_index.add_messages_starting_at(msg_id, [item])

    async def extend(
        self,
        items: Iterable[TMessage],
        chunk_embeddings: list[NormalizedEmbedding] | None = None,
        index_messages: bool = True,
    ) -> None:
        items_list = list(items)
        if not items_list:
            return
        current_size = await self.size()
        self.items.extend(items_list)
        if index_messages and self.message_text_index is not None:
            if chunk_embeddings is not None:
                await self.message_text_index.add_messages_starting_at_with_embeddings(
                    current_size,
                    items_list,
                    chunk_embeddings,
                )
            else:
                await self.message_text_index.add_messages_starting_at(
                    current_size,
                    items_list,
                )
