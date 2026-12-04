# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from datetime import datetime, timezone
from email import message_from_string
from email.errors import HeaderParseError
from email.header import decode_header, Header, make_header
from email.message import Message
from email.utils import parsedate_to_datetime
from pathlib import Path
import re
from typing import Iterable, overload

from ..knowpro.universal_message import format_timestamp_utc
from .email_message import EmailMessage, EmailMessageMeta


def decode_encoded_words(value: str) -> str:
    """Decode text that may contain RFC 2047 encoded words."""
    if not value:
        return ""

    try:
        parts = decode_header(value)
    except (HeaderParseError, ValueError):
        return value

    try:
        return str(make_header(parts))
    except (HeaderParseError, LookupError, UnicodeDecodeError, ValueError):
        normalized: list[tuple[bytes | str, str | None]] = []
        for part, charset in parts:
            if isinstance(part, bytes):
                encoding = charset or "latin-1"
                try:
                    decoded = part.decode(encoding, errors="replace")
                except LookupError:
                    decoded = part.decode("latin-1")
                normalized.append((decoded.encode("utf-8"), "utf-8"))
            else:
                normalized.append((part, charset))
        return str(make_header(normalized))


# Coerce an email header value to str or None.
#  msg.get() can return an email.header.Header object instead of a plain str when the header contains RFC 2047 encoded words.
#  Pydantic expects str, so we normalise here.


@overload
def _header_to_str(value: str | Header | None, default: str) -> str: ...


@overload
def _header_to_str(value: str | Header | None) -> str | None: ...


def _header_to_str(
    value: str | Header | None, default: str | None = None
) -> str | None:
    if value is None:
        return default
    return str(value)


def ingest_emails_from_dir(
    dir_path: str, max_chunk_length: int = 4096
) -> Iterable[EmailMessage]:
    for file_path in Path(dir_path).iterdir():
        if file_path.is_file():
            yield ingest_email_from_file(str(file_path.resolve()), max_chunk_length)


# Imports an email file (.eml) as a list of EmailMessage objects
def ingest_email_from_file(
    file_path: str, max_chunk_length: int = 4096
) -> EmailMessage:
    email_string: str = ""
    with open(file_path, "r") as f:
        email_string = f.read()

    email = ingest_email_string(email_string, max_chunk_length)
    email.src_url = file_path
    return email


# Imports a single email MIME string and returns an EmailMessage object
def ingest_email_string(
    email_string: str, max_chunk_length: int = 4096
) -> EmailMessage:
    msg: Message = message_from_string(email_string)
    email: EmailMessage = ingest_email_message(msg, max_chunk_length)
    return email


def ingest_forwarded_email_string(
    email_string: str, max_chunk_length: int = 4096
) -> list[EmailMessage]:
    msg_parts = get_forwarded_email_parts(email_string)
    return [
        ingest_email_string(part, max_chunk_length)
        for part in msg_parts
        if len(part) > 0
    ]


# Imports an email.message.Message object and returns an EmailMessage object
# If the message is a reply, returns only the latest response.
def ingest_email_message(msg: Message, max_chunk_length: int) -> EmailMessage:
    # Extract metadata from headers.
    # msg.get() can return a Header object instead of str for encoded headers,
    # so coerce all values to str.
    email_meta = EmailMessageMeta(
        sender=_header_to_str(msg.get("From"), ""),
        recipients=_import_address_headers(msg.get_all("To", [])),
        cc=_import_address_headers(msg.get_all("Cc", [])),
        bcc=_import_address_headers(msg.get_all("Bcc", [])),
        subject=_header_to_str(msg.get("Subject")),
        id=_header_to_str(msg.get("Message-ID")),
    )
    timestamp: str | None = None
    timestamp_date = _header_to_str(msg.get("Date"))
    if timestamp_date:
        try:
            parsed_date = parsedate_to_datetime(timestamp_date)
        except (TypeError, ValueError):
            parsed_date = None
        if parsed_date is not None:
            if parsed_date.tzinfo is None:
                # RFC 5322 "-0000": time is UTC but the origin zone is unknown.
                parsed_date = parsed_date.replace(tzinfo=timezone.utc)
            try:
                # Normalize to UTC so timestamps sort lexicographically across senders.
                timestamp = format_timestamp_utc(parsed_date)
            except (OverflowError, ValueError):
                timestamp = None

    # Get email body.
    # If the email was a reply, then ensure we only pick up the latest response
    body = _extract_email_body(msg)
    if body is None:
        body = ""
    elif is_reply(msg):
        body = get_last_response_in_thread(body)

    if email_meta.subject is not None:
        body = decode_encoded_words(email_meta.subject) + "\n\n" + body

    body_chunks = _text_to_chunks(body, max_chunk_length)
    email: EmailMessage = EmailMessage(
        metadata=email_meta, text_chunks=body_chunks, timestamp=timestamp
    )
    return email


def is_reply(msg: Message) -> bool:
    return msg.get("In-Reply-To") is not None or msg.get("References") is not None


def is_forwarded(msg: Message) -> bool:
    subject = (
        decode_encoded_words(_header_to_str(msg.get("Subject"), "")).strip().upper()
    )
    return subject.startswith("FW:") or subject.startswith("FWD:")


# Return all sub-parts of a forwarded email text in MIME format
def get_forwarded_email_parts(email_text: str) -> list[str]:
    # Forwarded emails often start with "From:" lines, so we can split on those
    split_delimiter = re.compile(r"(?=^From:)", re.IGNORECASE | re.MULTILINE)
    parts: list[str] = split_delimiter.split(email_text)
    return _remove_empty_strings(parts)


# Precompiled regex for reply/forward delimiters and quoted reply headers
_THREAD_DELIMITERS = re.compile(
    "|".join(
        [
            r"^from: .+$",  # From: someone
            r"^sent: .+$",  # Sent: ...
            r"^to: .+$",  # To: ...
            r"^subject: .+$",  # Subject: ...
            r"^-{2,}\s*Original Message\s*-{2,}\r?$",  # -----Original Message-----
            r"^-{2,}\s*Forwarded by.*$",  # ----- Forwarded by
            r"^_{5,}\r?$",  # _________
            r"^on .+wrote:\s*(?:\r?\n\s*)+>",  # On ... wrote: followed by quoted text
        ]
    ),
    re.IGNORECASE | re.MULTILINE,
)

# Precompiled regex for trailing line delimiters (underscores, dashes, equals, spaces)
_TRAILING_LINE_DELIMITERS = re.compile(r"[\r\n][_\-= ]+\s*$")


# Simple way to get the last response on an email thread in MIME format
def get_last_response_in_thread(email_text: str) -> str:
    if not email_text:
        return ""

    match = _THREAD_DELIMITERS.search(email_text)
    if match:
        email_text = email_text[: match.start()]

    email_text = email_text.strip()
    # Remove trailing line delimiters (e.g. underscores, dashes, equals)
    _TRAILING_LINE_DELIMITER_REGEX = _TRAILING_LINE_DELIMITERS
    email_text = _TRAILING_LINE_DELIMITER_REGEX.sub("", email_text)
    return email_text


# Extracts the plain text body from an email.message.Message object.
def _extract_email_body(msg: Message) -> str:
    """Extracts the plain text body from an email.message.Message object."""
    if msg.is_multipart():
        parts: list[str] = []
        for part in msg.walk():
            if part.get_content_type() == "text/plain" and not part.get_filename():
                text: str = _decode_email_payload(part)
                if text:
                    parts.append(text)
        return "\n".join(parts)
    else:
        return _decode_email_payload(msg)


def _decode_email_payload(part: Message) -> str:
    """Decodes the payload of an email part to a string using its charset."""
    payload = part.get_payload(decode=True)
    if payload is None:
        # Try non-decoded payload (may be str)
        payload = part.get_payload(decode=False)
        if isinstance(payload, str):
            return payload
        return ""
    if isinstance(payload, bytes):
        charset = part.get_content_charset() or "latin-1"
        try:
            return payload.decode(charset, errors="replace")
        except LookupError:
            # Unknown encoding (e.g. iso-8859-8-i); fall back to latin-1
            # which accepts all 256 byte values without loss.
            return payload.decode("latin-1")
    if isinstance(payload, str):
        return payload
    return ""


def _split_address_header(header: str) -> list[str]:
    """Split a comma-separated address header outside quotes, comments, and angle brackets."""
    addresses: list[str] = []
    current: list[str] = []
    in_quotes = False
    angle_depth = 0
    comment_depth = 0
    escaped = False

    for ch in header:
        if escaped:
            current.append(ch)
            escaped = False
            continue
        if ch == "\\" and (in_quotes or comment_depth > 0):
            current.append(ch)
            escaped = True
            continue
        if ch == '"' and comment_depth == 0:
            in_quotes = not in_quotes
            current.append(ch)
            continue
        if not in_quotes:
            if ch == "(":
                comment_depth += 1
            elif ch == ")" and comment_depth > 0:
                comment_depth -= 1
            elif comment_depth == 0:
                if ch == "<":
                    angle_depth += 1
                elif ch == ">" and angle_depth > 0:
                    angle_depth -= 1
                elif ch == "," and angle_depth == 0:
                    addresses.append("".join(current))
                    current = []
                    continue
        current.append(ch)

    if current:
        addresses.append("".join(current))
    return addresses


def _import_address_headers(headers: list[str]) -> list[str]:
    if not headers:
        return []
    unique_addresses: list[str] = []
    seen: set[str] = set()
    for header in headers:
        if header:
            addresses = _remove_empty_strings(_split_address_header(str(header)))
            for address in addresses:
                if address not in seen:
                    seen.add(address)
                    unique_addresses.append(address)

    return unique_addresses


def _remove_empty_strings(strings: list[str]) -> list[str]:
    non_empty: list[str] = []
    for s in strings:
        s = s.strip()
        if len(s) > 0:
            non_empty.append(s)
    return non_empty


def _text_to_chunks(text: str, max_chunk_length: int) -> list[str]:
    if len(text) <= max_chunk_length:
        return [text]

    paragraphs = _split_into_paragraphs(text)
    return list(_merge_chunks(paragraphs, "\n\n", max_chunk_length))


def _split_into_paragraphs(text: str) -> list[str]:
    return _remove_empty_strings(re.split(r"(?:\r?\n){2,}", text))


def _merge_chunks(
    chunks: Iterable[str], separator: str, max_chunk_length: int
) -> Iterable[str]:
    sep_length = len(separator)
    cur_chunk: str = ""
    for new_chunk in chunks:
        cur_length = len(cur_chunk)
        new_length = len(new_chunk)
        if new_length > max_chunk_length:
            # Truncate
            new_chunk = new_chunk[0:max_chunk_length]
            new_length = len(new_chunk)

        if cur_length + (new_length + sep_length) > max_chunk_length:
            if cur_length > 0:
                yield cur_chunk
            cur_chunk = new_chunk
        else:
            if cur_chunk:
                cur_chunk += separator
            cur_chunk += new_chunk

    if (len(cur_chunk)) > 0:
        yield cur_chunk


def email_matches_date_filter(
    timestamp: str | None,
    start_date: datetime | None,
    stop_date: datetime | None,
) -> bool:
    """Check whether an email's ISO timestamp passes the date filters.

    The range is half-open: [start_date, stop_date).
    Emails without a parseable timestamp are always included.
    """
    if timestamp is None:
        return True
    try:
        email_dt = datetime.fromisoformat(timestamp)
    except ValueError:
        return True
    # Treat offset-naive timestamps as local time for comparison
    if email_dt.tzinfo is None:
        email_dt = email_dt.astimezone()
    if start_date and email_dt < start_date:
        return False
    if stop_date and email_dt >= stop_date:
        return False
    return True
