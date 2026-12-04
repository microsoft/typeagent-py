# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import numpy as np

from ...aitools.embeddings import NormalizedEmbedding
from ...aitools.vectorbase import TextEmbeddingIndexSettings, VectorBase
from ...knowpro.interfaces import (
    ConversationThreadData,
    IConversationThreads,
    ScoredThreadOrdinal,
    Thread,
    ThreadDataItem,
)


class ConversationThreads(IConversationThreads):
    threads: list[Thread]
    vector_base: VectorBase

    def __init__(self, settings: TextEmbeddingIndexSettings):
        self.threads = []
        self.vector_base = VectorBase(settings)

    async def add_thread(self, thread: Thread) -> None:
        assert len(self.threads) == len(self.vector_base)
        await self.vector_base.add_key(thread.description, cache=False)
        self.threads.append(thread)

    async def lookup_thread(
        self,
        thread_description: str,
        max_matches: int | None = None,
        threshold_score: float | None = None,
    ) -> list[ScoredThreadOrdinal]:
        matches = await self.vector_base.fuzzy_lookup(
            thread_description,
            max_matches,
            threshold_score,
        )
        return [
            ScoredThreadOrdinal(
                match.item,
                match.score,
            )
            for match in matches
        ]

    def clear(self) -> None:
        self.threads = []
        self.vector_base.clear()

    async def build_index(self) -> None:
        if not self.threads:
            self.vector_base.clear()
            return
        embeddings = await self.vector_base.get_embeddings(
            [t.description for t in self.threads], cache=False
        )
        self.vector_base.clear()
        self.vector_base.add_embeddings(None, embeddings)

    def serialize(self) -> ConversationThreadData[ThreadDataItem]:
        thread_data: list[ThreadDataItem] = []
        for i, thread in enumerate(self.threads):
            emb = self.vector_base.serialize_embedding_at(i)
            thread_data.append(
                ThreadDataItem(
                    thread=thread.serialize(),
                    embedding=emb.tolist() if emb is not None else None,
                )
            )

        return ConversationThreadData(threads=thread_data)

    def deserialize(self, data: ConversationThreadData[ThreadDataItem]) -> None:
        raw_items = data.get("threads")
        if raw_items is None:
            self.clear()
            return

        # Parse and validate everything before mutating existing state.
        new_threads: list[Thread] = []
        parsed_embeddings: list[NormalizedEmbedding | None] = []
        expected_dim: int | None = None
        for item in raw_items:
            raw_thread = item["thread"]
            thread = Thread.deserialize(raw_thread)
            raw_embedding = item.get("embedding")
            if raw_embedding is not None:
                emb_arr = np.asarray(raw_embedding, dtype=np.float32)
                if emb_arr.ndim != 1 or len(emb_arr) == 0:
                    raise ValueError(
                        f"Expected non-empty 1D embedding, got shape {emb_arr.shape}"
                    )
                if expected_dim is None:
                    expected_dim = len(emb_arr)
                elif len(emb_arr) != expected_dim:
                    raise ValueError(
                        f"Embedding size mismatch: expected {expected_dim}, "
                        f"got {len(emb_arr)}"
                    )
                parsed_embeddings.append(emb_arr)
            else:
                parsed_embeddings.append(None)
            new_threads.append(thread)

        present_count = sum(emb is not None for emb in parsed_embeddings)
        if 0 < present_count < len(new_threads):
            raise ValueError(
                "Thread embeddings must be provided for all threads or none"
            )

        new_vector_base = VectorBase(self.vector_base.settings)
        if present_count > 0:
            for thread, emb_arr in zip(new_threads, parsed_embeddings):
                assert emb_arr is not None
                new_vector_base.add_embedding(thread.description, emb_arr)

        self.threads = new_threads
        self.vector_base = new_vector_base
