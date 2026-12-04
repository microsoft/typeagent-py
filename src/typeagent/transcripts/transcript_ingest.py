# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from datetime import timedelta
import os
import re

import webvtt

from ..knowpro.convsettings import ConversationSettings
from ..knowpro.interfaces import Datetime
from ..knowpro.universal_message import (
    ConversationMessage,
    ConversationMessageMeta,
    format_timestamp_utc,
    UNIX_EPOCH,
)
from ..storage.utils import create_storage_provider
from .transcript import Transcript


def webvtt_timestamp_to_seconds(timestamp: str) -> float:
    """Convert WebVTT timestamp (HH:MM:SS.mmm) to seconds."""
    parts = timestamp.split(":")
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return float(hours) * 3600 + float(minutes) * 60 + float(seconds)
    elif len(parts) == 2:
        minutes, seconds = parts
        return float(minutes) * 60 + float(seconds)
    else:
        return float(timestamp)


# Speaker patterns for text-based fallback detection.
# Pattern 1: "SPEAKER: text" or "Speaker Name: text" (single-line name, not a URL).
_SPEAKER_COLON_PATTERN = re.compile(
    r"^([A-Z][A-Za-z0-9'.-]*(?:[ \t]+(?:[A-Z][A-Za-z0-9'.-]*|[0-9]+|van|von|de|del|la|da|di)){0,4}):(?!//)\s*(.*)$",
    re.DOTALL,
)
# Pattern 2: "[Speaker] text" or "(Speaker) text" (matching delimiters only).
_SPEAKER_BRACKET_PATTERN = re.compile(
    r"^(?:\[([^\]\n]+)\]|\(([^)\n]+)\))\s*(.*)$",
    re.DOTALL,
)
# Pattern 3: "- Speaker: text" (single-line name, not a URL).
_SPEAKER_DASH_PATTERN = re.compile(
    r"^-[ \t]*([^:\n]+?):(?!//)\s*(.*)$",
    re.DOTALL,
)


def extract_speaker_from_text(text: str) -> tuple[str | None, str]:
    """
    Extract speaker name from text if present.
    Returns tuple of (speaker_name, remaining_text).

    Handles patterns like:
    - "SPEAKER: text"
    - "Speaker Name: text"
    - "[Speaker] text"
    - "- Speaker: text"
    """
    text = text.strip()

    # Pattern 1: "SPEAKER:" or "Speaker Name:"
    speaker_colon_match = _SPEAKER_COLON_PATTERN.match(text)
    if speaker_colon_match:
        speaker = speaker_colon_match.group(1).strip()
        remaining = speaker_colon_match.group(2).strip()
        if speaker:
            return speaker, remaining

    # Pattern 2: "[Speaker]" or "(Speaker)"
    bracket_match = _SPEAKER_BRACKET_PATTERN.match(text)
    if bracket_match:
        raw_speaker = bracket_match.group(1) or bracket_match.group(2)
        speaker = raw_speaker.strip()
        remaining = bracket_match.group(3).strip()
        if speaker:
            return speaker, remaining

    # Pattern 3: "- Speaker:"
    dash_match = _SPEAKER_DASH_PATTERN.match(text)
    if dash_match:
        speaker = dash_match.group(1).strip()
        remaining = dash_match.group(2).strip()
        if speaker:
            return speaker, remaining

    # No speaker pattern found
    return None, text


# Opening voice tag, optionally with classes: <v Speaker> or <v.loud Speaker>.
# Class names exclude "." and the speaker starts with a non-space, so each
# input splits only one way (no exponential backtracking on a failed match).
_VOICE_TAG_PATTERN = re.compile(r"<v(?:\.[^\s>.]+)*\s+([^\s>][^>]*)>", re.IGNORECASE)
_VOICE_CLOSE_PATTERN = re.compile(r"</v\s*>", re.IGNORECASE)
# Any other cue markup: </v>, <i>, <b>, <c.class>, <00:00:01.500>, ...
_CUE_TAG_PATTERN = re.compile(r"<[^<>]*>")


def _strip_cue_tags(text: str) -> str:
    return _CUE_TAG_PATTERN.sub("", text).strip()


def parse_voice_tags(raw_text: str) -> list[tuple[str | None, str]]:
    """
    Parse WebVTT voice tags from raw caption text.

    Returns a list of (speaker, text) tuples, one for each voice segment in the caption.

    WebVTT voice tags can be in the format:
    - <v Speaker>Text</v>
    - <v Speaker>Text (no closing tag)
    - <v.class Speaker>Text

    Multiple voice tags can exist in a single caption, and this function extracts all of them.
    Each segment runs until a closing </v> tag or the next voice tag; text after </v>
    before the next voice tag becomes an unattributed segment with speaker=None. Other
    cue markup inside it (such as <i>, <b>, <c.class> or timestamp tags) is removed while
    keeping its text. Text before the first voice tag becomes a segment with no speaker.

    Args:
        raw_text: Raw caption text that may contain <v> tags

    Returns:
        List of (speaker, text) tuples. If no voice tags found, returns
        [(None, text)] with the cue markup removed.
    """
    matches = list(_VOICE_TAG_PATTERN.finditer(raw_text))

    if not matches:
        # No voice tags found, return the text with no speaker
        return [(None, _strip_cue_tags(raw_text))]

    results: list[tuple[str | None, str]] = []
    leading_text = _strip_cue_tags(raw_text[: matches[0].start()])
    if leading_text:
        results.append((None, leading_text))
    for i, match in enumerate(matches):
        segment_end = matches[i + 1].start() if i + 1 < len(matches) else None
        segment = raw_text[match.end() : segment_end]
        close_match = _VOICE_CLOSE_PATTERN.search(segment)
        if close_match is not None:
            voice_text = _strip_cue_tags(segment[: close_match.start()])
            trailing_text = _strip_cue_tags(segment[close_match.end() :])
        else:
            voice_text = _strip_cue_tags(segment)
            trailing_text = ""
        if voice_text:  # Only add non-empty text
            results.append((match.group(1).strip(), voice_text))
        if trailing_text:
            results.append((None, trailing_text))

    return results if results else [(None, _strip_cue_tags(raw_text))]


async def ingest_vtt_transcript(
    vtt_file_path: str,
    settings: ConversationSettings,
    transcript_name: str | None = None,
    start_date: Datetime | None = None,
    merge_consecutive_same_speaker: bool = True,
    use_text_based_speaker_detection: bool = False,
    dbname: str | None = None,
) -> Transcript:
    """
    Import a WebVTT transcript file into a Transcript object.

    Args:
        vtt_file_path: Path to the .vtt file
        settings: Conversation settings
        transcript_name: Name for the transcript (defaults to filename)
        start_date: Base datetime for absolute timestamps.
                   If None, uses Unix epoch (1970-01-01 00:00:00 UTC),
                   preserving relative timing while signaling that the actual
                   date is unknown (Unix "timestamp left at zero" convention).
        merge_consecutive_same_speaker: Whether to merge consecutive captions from same speaker
        use_text_based_speaker_detection: Whether to parse speaker names from text patterns (default: False)
                                          When False, only WebVTT <v> voice tags are used for speaker detection
        dbname: Database name

    Returns:
        Transcript object with imported data
    """
    # Parse the VTT file
    try:
        vtt = webvtt.read(vtt_file_path)
    except Exception as e:
        raise RuntimeError(f"Failed to parse VTT file {vtt_file_path}: {e}")

    if not transcript_name:
        transcript_name = os.path.splitext(os.path.basename(vtt_file_path))[0]

    # Use Unix epoch if no start_date provided (Easter egg!)
    base_date = start_date if start_date is not None else UNIX_EPOCH

    messages: list[ConversationMessage] = []
    current_speaker = None
    current_text_chunks = []
    current_start_time = None  # Keep for determining message start

    for caption in vtt:
        # Skip empty captions
        if not caption.text.strip():
            continue

        # Parse raw text for voice tags (handles multiple speakers per cue)
        raw_text = getattr(caption, "raw_text", caption.text)
        voice_segments = parse_voice_tags(raw_text)

        # Optionally fallback to text-based speaker detection for segments without speaker
        if use_text_based_speaker_detection:
            processed_segments = []
            for speaker, text in voice_segments:
                if speaker is None:
                    speaker, text = extract_speaker_from_text(text)
                processed_segments.append((speaker, text))
            voice_segments = processed_segments

        # Convert WebVTT timestamps
        start_time = caption.start

        # Process each voice segment in this caption
        for speaker, text in voice_segments:
            if not text.strip():
                continue

            # If we should merge consecutive captions from the same speaker
            if (
                merge_consecutive_same_speaker
                and speaker == current_speaker
                and current_text_chunks
            ):
                # Merge with current message (keep first caption's start time)
                current_text_chunks.append(text)
            else:
                # Save previous message if it exists
                if current_text_chunks and current_start_time is not None:
                    combined_text = " ".join(current_text_chunks).strip()
                    if combined_text:  # Only add non-empty messages
                        # Calculate absolute timestamp from WebVTT offset
                        offset_seconds = webvtt_timestamp_to_seconds(current_start_time)
                        timestamp = format_timestamp_utc(
                            base_date + timedelta(seconds=offset_seconds)
                        )

                        metadata = ConversationMessageMeta(
                            speaker=current_speaker,
                            recipients=[],  # Transcripts have no specific recipients
                        )
                        message = ConversationMessage(
                            text_chunks=[combined_text],
                            metadata=metadata,
                            timestamp=timestamp,  # Set during ingestion!
                        )
                        messages.append(message)

                # Start new message
                current_speaker = speaker
                current_text_chunks = [text] if text.strip() else []
                current_start_time = start_time

    # Don't forget the last message
    if current_text_chunks and current_start_time is not None:
        combined_text = " ".join(current_text_chunks).strip()
        if combined_text:
            # Calculate absolute timestamp from WebVTT offset
            offset_seconds = webvtt_timestamp_to_seconds(current_start_time)
            timestamp = format_timestamp_utc(
                base_date + timedelta(seconds=offset_seconds)
            )

            metadata = ConversationMessageMeta(
                speaker=current_speaker,
                recipients=[],
            )
            message = ConversationMessage(
                text_chunks=[combined_text],
                metadata=metadata,
                timestamp=timestamp,
            )
            messages.append(message)

    # Create storage provider
    provider = await create_storage_provider(
        settings.message_text_index_settings,
        settings.related_term_index_settings,
        dbname,
        ConversationMessage,
    )
    # Attach provider to settings to prevent garbage collection
    settings.storage_provider = provider

    # Create transcript first
    transcript = await Transcript.create(
        settings,
        name=transcript_name,
        tags=[transcript_name, "vtt-transcript"],
    )

    # Add messages with indexing to build embeddings (supports incremental import)
    await transcript.add_messages_with_indexing(messages)

    # No more generate_timestamps() - timestamps are set during ingestion!

    return transcript


def get_transcript_speakers(
    vtt_file_path: str, use_text_based_detection: bool = False
) -> set[str]:
    """
    Extract all unique speakers from a VTT file.

    Args:
        vtt_file_path: Path to the .vtt file
        use_text_based_detection: Whether to parse speaker names from text patterns (default: False)
                                   When False, only WebVTT <v> voice tags are used

    Returns:
        Set of speaker names found in the transcript
    """
    try:
        vtt = webvtt.read(vtt_file_path)
    except Exception as e:
        raise RuntimeError(f"Failed to parse VTT file {vtt_file_path}: {e}")

    speakers = set()
    for caption in vtt:
        # Parse raw text for voice tags (handles multiple speakers per cue)
        raw_text = getattr(caption, "raw_text", caption.text)
        voice_segments = parse_voice_tags(raw_text)

        # Optionally fallback to text-based speaker detection
        if use_text_based_detection:
            for speaker, text in voice_segments:
                if speaker is None:
                    speaker, _ = extract_speaker_from_text(text)
                if speaker:
                    speakers.add(speaker)
        else:
            for speaker, _ in voice_segments:
                if speaker:
                    speakers.add(speaker)

    return speakers


def get_transcript_duration(vtt_file_path: str) -> float:
    """
    Get the total duration of a VTT transcript in seconds.

    Args:
        vtt_file_path: Path to the .vtt file

    Returns:
        Duration in seconds
    """
    try:
        vtt = webvtt.read(vtt_file_path)
    except Exception as e:
        raise RuntimeError(f"Failed to parse VTT file {vtt_file_path}: {e}")

    if not vtt:
        return 0.0

    # Find the latest end timestamp across non-empty cues (handles overlapping cues).
    return max(
        (
            webvtt_timestamp_to_seconds(caption.end)
            for caption in vtt
            if caption.text.strip()
        ),
        default=0.0,
    )
