# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from email.header import Header
from email.message import Message
from typing import Any, cast

from typeagent.emails.email_ingest import (
    _import_address_headers,
    _merge_chunks,
    _split_into_paragraphs,
    _text_to_chunks,
    decode_encoded_words,
    get_forwarded_email_parts,
    get_last_response_in_thread,
    ingest_email_string,
    is_forwarded,
)


class TestMergeChunks:
    """Tests for _merge_chunks, specifically the separator-on-empty-chunk fix."""

    def test_no_leading_separator(self) -> None:
        """First chunk must NOT start with the separator."""
        result = list(_merge_chunks(["hello", "world"], "\n\n", 100))
        assert len(result) == 1
        assert result[0] == "hello\n\nworld"
        assert not result[0].startswith("\n")

    def test_no_leading_separator_after_yield(self) -> None:
        """After yielding a full chunk, the next chunk must not start with separator."""
        # Each piece is 5 chars; max_chunk_length=8 forces a split after each.
        pieces = ["aaaaa", "bbbbb", "ccccc"]
        result = list(_merge_chunks(pieces, "--", 8))
        for chunk in result:
            assert not chunk.startswith("--"), f"chunk {chunk!r} starts with separator"

    def test_single_chunk(self) -> None:
        result = list(_merge_chunks(["only"], "\n\n", 100))
        assert result == ["only"]

    def test_empty_input(self) -> None:
        result = list(_merge_chunks([], "\n\n", 100))
        assert result == []

    def test_exact_fit(self) -> None:
        """Two chunks that fit exactly within max_chunk_length."""
        # "ab" + "\n\n" + "cd" = 6 chars
        result = list(_merge_chunks(["ab", "cd"], "\n\n", 6))
        assert result == ["ab\n\ncd"]

    def test_overflow_splits(self) -> None:
        """Chunks that don't fit together should be yielded separately."""
        # "ab" + "\n\n" + "cd" = 6 chars, max is 5 -> must split
        result = list(_merge_chunks(["ab", "cd"], "\n\n", 5))
        assert result == ["ab", "cd"]

    def test_truncation_of_oversized_chunk(self) -> None:
        """A single chunk longer than max_chunk_length is truncated."""
        result = list(_merge_chunks(["abcdefghij"], "\n\n", 5))
        assert result == ["abcde"]

    def test_multiple_merges_and_splits(self) -> None:
        pieces = ["aa", "bb", "cccccc", "dd"]
        # "aa" + "--" + "bb" = 6, fits in 8
        # "cccccc" alone = 6, can't merge with previous (6+2+6=14>8), yield "aa--bb"
        # "cccccc" + "--" + "dd" = 10 > 8, yield "cccccc"
        # "dd" yielded at end
        result = list(_merge_chunks(pieces, "--", 8))
        assert result == ["aa--bb", "cccccc", "dd"]


class TestSplitIntoParagraphs:
    def test_basic_split(self) -> None:
        text = "para1\n\npara2\n\npara3"
        assert _split_into_paragraphs(text) == ["para1", "para2", "para3"]

    def test_multiple_newlines(self) -> None:
        text = "a\n\n\n\nb"
        assert _split_into_paragraphs(text) == ["a", "b"]

    def test_no_split(self) -> None:
        assert _split_into_paragraphs("single paragraph") == ["single paragraph"]

    def test_leading_trailing_newlines(self) -> None:
        text = "\n\nfoo\n\n"
        result = _split_into_paragraphs(text)
        assert "foo" in result
        assert "" not in result


class TestTextToChunks:
    def test_short_text_single_chunk(self) -> None:
        result = _text_to_chunks("short text", max_chunk_length=100)
        assert result == ["short text"]

    def test_long_text_splits(self) -> None:
        text = "para one\n\npara two\n\npara three"
        result = _text_to_chunks(text, max_chunk_length=15)
        assert len(result) > 1
        for chunk in result:
            assert not chunk.startswith("\n"), f"chunk {chunk!r} has leading newline"

    def test_no_leading_separator_in_any_chunk(self) -> None:
        """Regression: no chunk should start with the paragraph separator."""
        text = "A" * 50 + "\n\n" + "B" * 50 + "\n\n" + "C" * 50
        result = _text_to_chunks(text, max_chunk_length=60)
        for chunk in result:
            assert not chunk.startswith(
                "\n\n"
            ), f"chunk {chunk!r} has leading separator"


class TestEmailTimestampNormalization:
    """Email Date headers with different offsets must yield comparable timestamps."""

    @staticmethod
    def _timestamp(date_header: str) -> str | None:
        raw = f"From: a@example.com\nTo: b@example.com\nDate: {date_header}\nSubject: s\n\nbody\n"
        return ingest_email_string(raw, 1000).timestamp

    def test_offsets_normalized_to_utc(self) -> None:
        assert (
            self._timestamp("Mon, 1 Jan 2024 12:00:00 +0500") == "2024-01-01T07:00:00Z"
        )
        assert (
            self._timestamp("Mon, 1 Jan 2024 10:00:00 -0800") == "2024-01-01T18:00:00Z"
        )

    def test_lexicographic_order_is_chronological(self) -> None:
        a = self._timestamp("Mon, 1 Jan 2024 12:00:00 +0500")  # 07:00Z
        b = self._timestamp("Mon, 1 Jan 2024 08:00:00 +0000")  # 08:00Z
        assert a is not None and b is not None and a < b

    def test_unknown_zone_treated_as_utc(self) -> None:
        assert (
            self._timestamp("Mon, 1 Jan 2024 12:00:00 -0000") == "2024-01-01T12:00:00Z"
        )

    def test_malformed_date_returns_none_instead_of_raising(self) -> None:
        assert self._timestamp("not-a-date") is None
        assert self._timestamp("") is None
        assert self._timestamp("Mon, 32 Jan 2024 10:00:00 +0000") is None


class TestCrlfHandling:
    def test_split_into_paragraphs_supports_crlf(self) -> None:
        text = "para1\r\n\r\npara2\r\n\r\npara3"
        assert _split_into_paragraphs(text) == ["para1", "para2", "para3"]

    def test_text_to_chunks_preserves_all_crlf_paragraphs(self) -> None:
        text = "A" * 10 + "\r\n\r\n" + "B" * 10 + "\r\n\r\n" + "C" * 10
        result = _text_to_chunks(text, max_chunk_length=12)
        assert result == ["A" * 10, "B" * 10, "C" * 10]

    def test_text_to_chunks_exact_max_length_stays_single_chunk(self) -> None:
        text = "abcde\n\n\nfghij"
        assert _text_to_chunks(text, max_chunk_length=len(text)) == [text]

    def test_get_last_response_in_thread_strips_crlf_delimiters(self) -> None:
        reply_original = (
            "Thanks!\r\n\r\n-----Original Message-----\r\n"
            "From: bob@example.com\r\n\r\nOld body"
        )
        assert get_last_response_in_thread(reply_original) == "Thanks!"

        reply_underscores = "Thanks!\r\n\r\n__________\r\nOld body"
        assert get_last_response_in_thread(reply_underscores) == "Thanks!"


class TestAddressHeaderParsing:
    def test_preserves_quoted_display_name_with_comma(self) -> None:
        headers = ['"Doe, Jane" <jane@example.com>, "Smith, Bob" <bob@example.com>']
        assert _import_address_headers(headers) == [
            '"Doe, Jane" <jane@example.com>',
            '"Smith, Bob" <bob@example.com>',
        ]

    def test_preserves_escaped_quotes_and_comments_with_commas(self) -> None:
        headers = [
            '"Quote \\"A, B\\"" <ab@example.com>, Alice (Eng, Core) <alice@example.com>'
        ]
        assert _import_address_headers(headers) == [
            '"Quote \\"A, B\\"" <ab@example.com>',
            "Alice (Eng, Core) <alice@example.com>",
        ]

    def test_deduplicates_deterministically_in_first_seen_order(self) -> None:
        headers = [
            "bob@example.com, alice@example.com",
            "alice@example.com, carol@example.com",
        ]
        assert _import_address_headers(headers) == [
            "bob@example.com",
            "alice@example.com",
            "carol@example.com",
        ]


class TestHeaderDecodingAndForwarding:
    def test_decode_encoded_words_handles_unknown_charset_and_invalid_bytes(
        self,
    ) -> None:
        assert decode_encoded_words("=?x-unknown?b?SGVsbG8=?=") == "Hello"
        decoded = decode_encoded_words("Prefix =?utf-8?q?=FF?= Suffix")
        assert "Prefix" in decoded
        assert "Suffix" in decoded
        assert "\ufffd" in decoded

    def test_is_forwarded_handles_header_object_and_encoded_subject(self) -> None:
        msg_header = Message()
        msg_header["Subject"] = cast(Any, Header("Fwd: Project update", "utf-8"))
        assert is_forwarded(msg_header) is True

        msg_encoded = Message()
        msg_encoded["Subject"] = "=?utf-8?q?Fwd:_M=C3=BCnchen?="
        assert is_forwarded(msg_encoded) is True

        msg_plain = Message()
        msg_plain["Subject"] = "Re: Project update"
        assert is_forwarded(msg_plain) is False

    def test_get_forwarded_email_parts_ignores_inline_from_colon(self) -> None:
        text = (
            "From: alice@example.com\n\n"
            "Please collect the parcel from: reception.\n\n"
            "From: bob@example.com\n\n"
            "Earlier message"
        )
        parts = get_forwarded_email_parts(text)
        assert len(parts) == 2
        assert "Please collect the parcel from: reception." in parts[0]
        assert parts[1].startswith("From: bob@example.com")
