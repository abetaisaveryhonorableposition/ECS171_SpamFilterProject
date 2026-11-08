"""Shared record schema, label handling, and RFC email parsing helpers"""

from __future__ import annotations

from email import policy
from email.message import Message
from email.parser import BytesParser
from html.parser import HTMLParser
from typing import Any


OUTPUT_COLUMNS = (
    "source",
    "original_id",
    "label",
    "subject",
    "body",
    "text",
)


class _HTMLTextExtractor(HTMLParser):
    _BLOCK_TAGS = {
        "address", "article", "br", "dd", "div", "dl", "dt", "h1", "h2",
        "h3", "h4", "h5", "h6", "hr", "li", "ol", "p", "pre", "section",
        "table", "td", "th", "tr", "ul",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() in self._BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() in self._BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def normalize_label(value: Any) -> int:
    """Map common ham and spam labels to 0 and 1 and reject unknown values."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)

    text = str(value or "").strip().casefold().replace("_", " ")
    if text in {"ham", "not spam", "non spam", "nospam", "false"}:
        return 0
    if text in {"spam", "junk", "true"}:
        return 1
    try:
        numeric = float(text)
    except ValueError as exc:
        raise ValueError(f"Unrecognized email label: {value!r}") from exc
    if numeric in (0.0, 1.0):
        return int(numeric)
    raise ValueError(f"Unrecognized email label: {value!r}")


def _clean_cell(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n").strip()


def _decode_text_part(part: Message) -> str:
    try:
        content = part.get_content()
        if isinstance(content, str):
            return content
        if isinstance(content, bytes):
            payload = content
        else:
            payload = part.get_payload(decode=True)
    except (KeyError, LookupError, TypeError, UnicodeError):
        payload = part.get_payload(decode=True)

    if payload is None:
        raw_payload = part.get_payload()
        return raw_payload if isinstance(raw_payload, str) else ""

    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("utf-8", errors="replace")


def _html_to_text(fragment: str) -> str:
    parser = _HTMLTextExtractor()
    try:
        parser.feed(fragment)
        parser.close()
    except (AssertionError, ValueError):
        return fragment
    return "".join(parser.parts)


def parse_email_bytes(raw_message: bytes) -> tuple[str, str]:
    """return a decoded subject and readable body from an RFC email message"""
    message = BytesParser(policy=policy.default).parsebytes(raw_message)
    subject = _clean_cell(message.get("subject"))
    plain_parts: list[str] = []
    html_parts: list[str] = []

    def visit(part: Message) -> None:
        if part.get_content_disposition() == "attachment":
            return
        if part.is_multipart():
            for child in part.iter_parts():
                visit(child)
            return

        content_type = part.get_content_type().casefold()
        if content_type == "text/plain":
            plain_parts.append(_decode_text_part(part))
        elif content_type == "text/html":
            html_parts.append(_decode_text_part(part))

    visit(message)
    if plain_parts:
        body = "\n".join(plain_parts)
    elif html_parts:
        body = "\n".join(_html_to_text(fragment) for fragment in html_parts)
    else:
        body = ""
    return subject, _clean_cell(body)


def make_record(
    source: str,
    original_id: str,
    label: Any,
    subject: Any,
    body: Any,
) -> dict[str, Any]:
    """build a row with the canonical schema and normalized label."""
    normalized_subject = _clean_cell(subject)
    normalized_body = _clean_cell(body)
    combined_text = " ".join(f"{normalized_subject} {normalized_body}".split())
    return {
        "source": source,
        "original_id": str(original_id),
        "label": normalize_label(label),
        "subject": normalized_subject,
        "body": normalized_body,
        "text": combined_text,
    }
