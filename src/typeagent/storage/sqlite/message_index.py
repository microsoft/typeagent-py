# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""SQLite-based message text index implementation."""

import sqlite3
import typing

import numpy as np

from ...aitools.embeddings import NormalizedEmbedding
from ...aitools.vectorbase import ScoredInt, VectorBase
from ...knowpro.convsettings import MessageTextIndexSettings
from ...knowpro.interfaces import (
    IMessage,
    IMessageCollection,
    MessageOrdinal,
    MessageTextIndexData,
    ScoredMessageOrdinal,
    TextLocation,
    TextLocationData,
    TextToTextLocationIndexData,
)
from ...knowpro.text_location_index import ScoredTextLocation
from ...storage.memory.message_index import IMessageTextEmbeddingIndex
from .schema import deserialize_embedding, serialize_embedding

# Chunk IN (...) queries to stay within SQLite's SQLITE_MAX_VARIABLE_NUMBER
# (999 on older builds, 32766 on 3.32.0+).
_SQLITE_IN_CHUNK_SIZE = 500


class SqliteMessageTextIndex(IMessageTextEmbeddingIndex):
    """SQLite-backed message text index with embedding support."""

    def __init__(
        self,
        db: sqlite3.Connection,
        settings: MessageTextIndexSettings,
        message_collection: IMessageCollection | None = None,
    ):
        self.db = db
        self.settings = settings
        self._message_collection = message_collection
        self._vectorbase = VectorBase(settings=settings.embedding_index_settings)
        self.reload_from_db()

    def reload_from_db(self) -> None:
        """Rebuild the VectorBase from the MessageTextIndex table.

        The VectorBase is updated alongside the table writes, but a transaction
        rollback restores only the table. The constructor calls this, and so
        does the storage provider after a rollback, so VectorBase row i holds
        the embedding stored at index_position i.

        That mapping requires the index_position values to be 0..n-1 without
        gaps, which holds because positions are assigned from the VectorBase
        length and rows are only ever deleted all at once.
        """
        self._vectorbase.clear()
        cursor = self.db.cursor()
        cursor.execute(
            "SELECT index_position, embedding FROM MessageTextIndex "
            "ORDER BY index_position"
        )
        rows = cursor.fetchall()
        if rows:
            positions = [row[0] for row in rows]
            if positions != list(range(len(rows))):
                raise ValueError(
                    "MessageTextIndex index_position values are not contiguous "
                    f"from 0 (found {len(rows)} rows, positions {positions[0]}"
                    f"..{positions[-1]}); re-ingest to rebuild the index"
                )
            embeddings: list[NormalizedEmbedding] = [
                deserialize_embedding(row[1]) for row in rows
            ]
            embeddings_array = np.stack(embeddings, axis=0).astype(
                np.float32, copy=False
            )
            self._vectorbase.add_embeddings(None, embeddings_array)

    async def size(self) -> int:
        return self._size()

    def _size(self) -> int:
        cursor = self.db.cursor()
        cursor.execute("SELECT COUNT(*) FROM MessageTextIndex")
        return cursor.fetchone()[0]

    async def add_messages_starting_at(
        self,
        start_message_ordinal: int,
        messages: list[IMessage],
    ) -> None:
        """Add messages to the text index starting at the given ordinal."""
        chunks_to_embed: list[str] = []
        for _msg_ord, message in enumerate(messages, start_message_ordinal):
            for _chunk_ord, chunk in enumerate(message.text_chunks):
                chunks_to_embed.append(chunk)

        if not chunks_to_embed:
            return

        embeddings = await self._vectorbase.get_embeddings(
            chunks_to_embed,
            cache=False,
        )

        await self.add_messages_starting_at_with_embeddings(
            start_message_ordinal,
            messages,
            [embedding for embedding in embeddings],
        )

    async def add_messages_starting_at_with_embeddings(
        self,
        start_message_ordinal: int,
        messages: list[IMessage],
        chunk_embeddings: list[NormalizedEmbedding],
    ) -> None:
        """Add messages to the text index using precomputed chunk embeddings."""
        chunk_locations: list[tuple[int, int]] = []
        for msg_ord, message in enumerate(messages, start_message_ordinal):
            for chunk_ord, _chunk in enumerate(message.text_chunks):
                chunk_locations.append((msg_ord, chunk_ord))

        if len(chunk_locations) != len(chunk_embeddings):
            raise ValueError(
                "messages and chunk_embeddings produced different chunk counts: "
                f"{len(chunk_locations)} != {len(chunk_embeddings)}"
            )

        if not chunk_locations:
            return

        current_size = len(self._vectorbase)
        embedding_array = np.stack(chunk_embeddings, axis=0).astype(
            np.float32, copy=False
        )
        self._vectorbase.add_embeddings(None, embedding_array)

        insertion_data: list[tuple[int, int, bytes, int]] = []
        for idx, ((msg_ord, chunk_ord), embedding) in enumerate(
            zip(chunk_locations, chunk_embeddings)
        ):
            index_position = current_size + idx
            insertion_data.append(
                (msg_ord, chunk_ord, serialize_embedding(embedding), index_position)
            )

        # Bulk insert text chunks (without embeddings yet)
        cursor = self.db.cursor()
        if insertion_data:
            cursor.executemany(
                """
                INSERT INTO MessageTextIndex
                (msg_id, chunk_ordinal, embedding, index_position)
                VALUES (?, ?, ?, ?)
                """,
                insertion_data,
            )

    async def add_messages(
        self,
        messages: typing.Iterable[IMessage],
    ) -> None:
        """Add messages to the text index (backward compatibility method)."""
        message_list = list(messages)
        if not message_list:
            return

        # Check which messages are already indexed
        # Get the highest msg_id that's already in the index
        cursor = self.db.cursor()
        cursor.execute("SELECT MAX(msg_id) FROM MessageTextIndex")
        result = cursor.fetchone()[0]

        if result is None:
            # Index is empty, add all messages starting at 0
            start_ordinal = 0
        else:
            # Index has some entries, only add messages after the highest indexed msg_id
            start_ordinal = result + 1

        # Only add messages that aren't already indexed
        if start_ordinal < len(message_list):
            messages_to_add = message_list[start_ordinal:]
            await self.add_messages_starting_at(start_ordinal, messages_to_add)

    async def rebuild_from_all_messages(self) -> None:
        """Rebuild the entire message text index from all messages in the collection."""
        if self._message_collection is None:
            return

        # Clear existing index
        await self.clear()

        # Add all messages with their ordinals
        message_list = await self._message_collection.get_slice(
            0, await self._message_collection.size()
        )

        if message_list:
            await self.add_messages_starting_at(0, message_list)

        print(f"DEBUG: Rebuilt message text index with {await self.size()} entries")

    async def lookup_text(
        self, text: str, max_matches: int | None = None, min_score: float | None = None
    ) -> list[ScoredTextLocation]:
        """Look up text using VectorBase."""
        fuzzy_results = await self._vectorbase.fuzzy_lookup(
            text, max_hits=max_matches, min_score=min_score
        )
        return self._vectorbase_lookup_to_scored_locations(fuzzy_results)

    def _vectorbase_lookup_to_scored_locations(
        self,
        fuzzy_results: list[ScoredInt],
        predicate: typing.Callable[[MessageOrdinal], bool] | None = None,
    ) -> list[ScoredTextLocation]:
        """Convert VectorBase fuzzy results to scored text locations using optimized DB query."""
        if not fuzzy_results:
            return []

        # Fetch the rows corresponding to fuzzy_results
        cursor = self.db.cursor()
        index_positions = list(
            dict.fromkeys(scored_int.item for scored_int in fuzzy_results)
        )
        position_to_location: dict[int, tuple[int, int]] = {}
        for i in range(0, len(index_positions), _SQLITE_IN_CHUNK_SIZE):
            chunk = index_positions[i : i + _SQLITE_IN_CHUNK_SIZE]
            placeholders = ",".join("?" * len(chunk))
            cursor.execute(
                f"""
                SELECT msg_id, chunk_ordinal, index_position
                FROM MessageTextIndex
                WHERE index_position IN ({placeholders})
                """,
                chunk,
            )
            for msg_id, chunk_ordinal, index_position in cursor.fetchall():
                position_to_location[index_position] = (msg_id, chunk_ordinal)

        return self._build_scored_locations(
            fuzzy_results, position_to_location, predicate
        )

    def _build_scored_locations(
        self,
        fuzzy_results: list[ScoredInt],
        position_to_location: dict[int, tuple[int, int]],
        predicate: typing.Callable[[MessageOrdinal], bool] | None = None,
    ) -> list[ScoredTextLocation]:
        """Map scored VectorBase positions to ScoredTextLocation objects."""
        scored_locations: list[ScoredTextLocation] = []
        for scored_int in fuzzy_results:
            location = position_to_location.get(scored_int.item)
            if location is None:
                continue
            msg_id, chunk_ordinal = location
            if predicate is None or predicate(msg_id):
                text_location = TextLocation(
                    message_ordinal=msg_id,
                    chunk_ordinal=chunk_ordinal,
                )
                scored_locations.append(
                    ScoredTextLocation(text_location, scored_int.score)
                )

        return scored_locations

    def _scored_locations_to_message_ordinals(
        self,
        scored_locations: list[ScoredTextLocation],
        max_matches: int | None = None,
    ) -> list[ScoredMessageOrdinal]:
        """Convert scored text locations to scored message ordinals by grouping chunks."""
        # Group by message and take the best score per message
        message_scores: dict[int, float] = {}
        for scored_loc in scored_locations:
            msg_ord = scored_loc.text_location.message_ordinal
            if msg_ord not in message_scores:
                message_scores[msg_ord] = scored_loc.score
            else:
                # Take the best score for this message
                message_scores[msg_ord] = max(message_scores[msg_ord], scored_loc.score)

        # Convert to list and sort by score
        result = [
            ScoredMessageOrdinal(msg_ordinal, score)
            for msg_ordinal, score in message_scores.items()
        ]
        result.sort(key=lambda x: x.score, reverse=True)

        # Apply max_matches limit to final results
        if max_matches is not None:
            result = result[:max_matches]

        return result

    async def lookup_messages(
        self,
        message_text: str,
        max_matches: int | None = None,
        threshold_score: float | None = None,
    ) -> list[ScoredMessageOrdinal]:
        """Look up messages by text content."""
        if max_matches is None:
            max_matches = self.settings.embedding_index_settings.max_matches
        if threshold_score is None:
            threshold_score = self.settings.embedding_index_settings.min_score
        if len(self._vectorbase) == 0:
            return []
        embedding = await self.generate_embedding(message_text)
        return await self.lookup_by_embedding(
            embedding,
            max_matches=max_matches,
            threshold_score=threshold_score,
        )

    async def lookup_messages_in_subset(
        self,
        message_text: str,
        ordinals_to_search: list[MessageOrdinal],
        max_matches: int | None = None,
        threshold_score: float | None = None,
    ) -> list[ScoredMessageOrdinal]:
        """Look up messages in a subset of ordinals."""
        if max_matches is None:
            max_matches = self.settings.embedding_index_settings.max_matches
        if threshold_score is None:
            threshold_score = self.settings.embedding_index_settings.min_score
        if not ordinals_to_search or len(self._vectorbase) == 0:
            return []
        embedding = await self.generate_embedding(message_text)
        return await self.lookup_in_subset_by_embedding(
            embedding,
            ordinals_to_search,
            max_matches=max_matches,
            threshold_score=threshold_score,
        )

    async def generate_embedding(self, text: str) -> NormalizedEmbedding:
        """Generate an embedding for the given text."""
        return await self._vectorbase.get_embedding(text)

    async def lookup_by_embedding(
        self,
        text_embedding: NormalizedEmbedding,
        max_matches: int | None = None,
        threshold_score: float | None = None,
        predicate: typing.Callable[[MessageOrdinal], bool] | None = None,
    ) -> list[ScoredMessageOrdinal]:
        """Look up messages by embedding using optimized VectorBase similarity search."""
        vector_count = len(self._vectorbase)
        if vector_count == 0:
            return []
        # Search all indexed chunks above threshold before predicate filtering
        # and collapsing multi-chunk hits to one best score per message; passing
        # max_matches (or None, which VectorBase caps at 10) here would drop
        # valid matches before filtering or grouping.
        fuzzy_results = self._vectorbase.fuzzy_lookup_embedding(
            text_embedding,
            max_hits=vector_count,
            min_score=threshold_score,
        )
        scored_locations = self._vectorbase_lookup_to_scored_locations(
            fuzzy_results, predicate
        )
        return self._scored_locations_to_message_ordinals(scored_locations, max_matches)

    async def lookup_in_subset_by_embedding(
        self,
        text_embedding: NormalizedEmbedding,
        ordinals_to_search: list[MessageOrdinal],
        max_matches: int | None = None,
        threshold_score: float | None = None,
    ) -> list[ScoredMessageOrdinal]:
        """Look up messages in a subset by embedding."""
        if not ordinals_to_search or len(self._vectorbase) == 0:
            return []

        unique_ordinals = list(dict.fromkeys(ordinals_to_search))
        cursor = self.db.cursor()
        position_to_location: dict[int, tuple[int, int]] = {}
        for i in range(0, len(unique_ordinals), _SQLITE_IN_CHUNK_SIZE):
            chunk = unique_ordinals[i : i + _SQLITE_IN_CHUNK_SIZE]
            placeholders = ",".join("?" * len(chunk))
            cursor.execute(
                f"""
                SELECT msg_id, chunk_ordinal, index_position
                FROM MessageTextIndex
                WHERE msg_id IN ({placeholders}) AND index_position IS NOT NULL
                """,
                chunk,
            )
            for msg_id, chunk_ordinal, index_position in cursor.fetchall():
                position_to_location[index_position] = (msg_id, chunk_ordinal)

        if not position_to_location:
            return []

        subset_positions = list(position_to_location)
        fuzzy_results = self._vectorbase.fuzzy_lookup_embedding_in_subset(
            text_embedding,
            subset_positions,
            max_hits=len(subset_positions),
            min_score=threshold_score,
        )
        scored_locations = self._build_scored_locations(
            fuzzy_results, position_to_location
        )
        return self._scored_locations_to_message_ordinals(scored_locations, max_matches)

    async def is_empty(self) -> bool:
        """Check if the index is empty."""
        size = await self.size()
        return size == 0

    async def serialize(self) -> MessageTextIndexData:
        """Serialize the message text index."""
        # Get all data from the MessageTextIndex table
        cursor = self.db.cursor()
        cursor.execute("""
            SELECT msg_id, chunk_ordinal, embedding
            FROM MessageTextIndex
            ORDER BY msg_id, chunk_ordinal
        """)

        # Build the text locations and embeddings
        text_locations = []
        embeddings_list = []

        from ..sqlite.schema import deserialize_embedding

        for msg_id, chunk_ordinal, embedding_blob in cursor.fetchall():
            # Create text location data
            text_location = TextLocationData(
                messageOrdinal=msg_id, chunkOrdinal=chunk_ordinal
            )
            text_locations.append(text_location)

            if embedding_blob:
                embedding = deserialize_embedding(embedding_blob)
                embeddings_list.append(embedding)
            else:
                # Handle case where embedding is None
                embeddings_list.append(None)

        if text_locations:
            # Convert embeddings to numpy array if we have any
            valid_embeddings = [e for e in embeddings_list if e is not None]
            if valid_embeddings:
                embeddings_array = np.array(valid_embeddings, dtype=np.float32)
            else:
                embeddings_array = None

            index_data = TextToTextLocationIndexData(
                textLocations=text_locations, embeddings=embeddings_array
            )
            return MessageTextIndexData(indexData=index_data)

        return {}

    async def deserialize(self, data: MessageTextIndexData) -> None:
        """Deserialize message text index data."""
        cursor = self.db.cursor()

        # Clear existing data
        cursor.execute("DELETE FROM MessageTextIndex")
        self._vectorbase.clear()

        # Get the index data
        index_data = data.get("indexData")
        if not index_data:
            return

        text_locations = index_data.get("textLocations", [])
        if not text_locations:
            return

        embeddings = index_data.get("embeddings")
        if embeddings is None:
            return

        # Prepare all insertion data for bulk operation
        insertion_data: list[tuple[int, int, bytes, int]] = []
        for idx, (text_location, embedding) in enumerate(
            zip(text_locations, embeddings, strict=True)
        ):
            msg_id = text_location["messageOrdinal"]
            chunk_ordinal = text_location["chunkOrdinal"]
            assert embedding is not None
            embedding_blob = serialize_embedding(embedding)
            # Get the current VectorBase size to determine the index position
            current_size = len(self._vectorbase)
            index_position = current_size + idx
            insertion_data.append(
                (msg_id, chunk_ordinal, embedding_blob, index_position)
            )

        # Bulk insert all the data
        if insertion_data:
            cursor.executemany(
                """
                INSERT INTO MessageTextIndex
                (msg_id, chunk_ordinal, embedding, index_position)
                VALUES (?, ?, ?, ?)
                """,
                insertion_data,
            )

        # Update VectorBase
        self._vectorbase.add_embeddings(None, embeddings)

    async def clear(self) -> None:
        """Clear the message text index."""
        cursor = self.db.cursor()
        cursor.execute("DELETE FROM MessageTextIndex")
        self._vectorbase.clear()
