"""Shared record schema, label handling, and RFC email parsing helpers"""

from __future__ import annotations

from dataclasses import dataclass
from email import policy
from email.message import Message
from email.parser import BytesParser
from html.parser import HTMLParser
from typing import Any
import re
import unicodedata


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
        self.ignored_tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() in {"script", "style"}:
            self.ignored_tags.append(tag.casefold())
            return
        if self.ignored_tags:
            return
        if tag.casefold() in self._BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.casefold()
        if self.ignored_tags:
            if tag in self.ignored_tags:
                self.ignored_tags.pop()
            return
        if tag in self._BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.ignored_tags:
            self.parts.append(data)


@dataclass(frozen=True)
class ParsedEmail:
    subject_raw: str
    body_raw: str
    body_mime_type: str
    email_from_raw: str
    email_to_raw: str
    parse_status: str
    parse_error: str
    attachments_excluded: int
    decode_replacements: int
    decisions: tuple[str, ...]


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


def html_to_text(fragment: str) -> str:
    """Remove HTML markup while preserving readable text and block breaks."""
    return _html_to_text(fragment)


def parse_email_bytes_detailed(raw_message: bytes) -> ParsedEmail:
    """Decode MIME text without cleaning it, retaining fields for later audit."""
    try:
        message = BytesParser(policy=policy.default).parsebytes(raw_message)
    except Exception as exc:  # email parsing is intentionally fault-tolerant per row
        fallback = raw_message.decode("utf-8", errors="replace")
        return ParsedEmail(
            subject_raw="",
            body_raw=fallback,
            body_mime_type="unknown",
            email_from_raw="",
            email_to_raw="",
            parse_status="error",
            parse_error=f"{type(exc).__name__}: {exc}",
            attachments_excluded=0,
            decode_replacements=fallback.count("\ufffd"),
            decisions=("MIME parsing failed; preserved a UTF-8 replacement-decoded fallback",),
        )

    plain_parts: list[str] = []
    html_parts: list[str] = []
    attachments_excluded = 0
    decode_replacements = 0
    body_errors: list[str] = []

    def safe_header(name: str) -> tuple[str, str]:
        try:
            return str(message.get(name, "")), ""
        except Exception as exc:
            raw_values = [
                value
                for key, value in message.raw_items()
                if key.casefold() == name.casefold()
            ]
            return "\n".join(raw_values), f"header-{name}: {type(exc).__name__}"

    def visit(part: Message) -> None:
        nonlocal attachments_excluded, decode_replacements
        try:
            if part.get_content_disposition() == "attachment":
                attachments_excluded += 1
                return
            if part.is_multipart():
                for child in part.iter_parts():
                    visit(child)
                return

            content_type = part.get_content_type().casefold()
            if content_type not in {"text/plain", "text/html"}:
                return
            content = _decode_text_part(part)
            decode_replacements += content.count("\ufffd")
            if content_type == "text/plain":
                plain_parts.append(content)
            else:
                html_parts.append(content)
        except Exception as exc:
            body_errors.append(f"MIME body part: {type(exc).__name__}")

    visit(message)
    if plain_parts:
        body_raw = "\n".join(plain_parts)
        body_mime_type = "text/plain"
        decisions = ["selected text/plain MIME parts; ignored alternative HTML when plain text was available"]
    elif html_parts:
        body_raw = "\n".join(html_parts)
        body_mime_type = "text/html"
        decisions = ["selected text/html MIME parts; raw HTML retained in body_raw"]
    else:
        body_raw = ""
        body_mime_type = ""
        decisions = ["no text/plain or text/html MIME body was available"]

    defects: list[str] = []

    def collect_defects(part: Message) -> None:
        defects.extend(type(defect).__name__ for defect in getattr(part, "defects", ()))
        if part.is_multipart():
            for child in part.iter_parts():
                collect_defects(child)

    try:
        collect_defects(message)
    except Exception as exc:
        defects.append(f"defect-scan-{type(exc).__name__}")

    subject, subject_error = safe_header("subject")
    email_from, from_error = safe_header("from")
    email_to, to_error = safe_header("to")
    defects.extend(error for error in (subject_error, from_error, to_error) if error)
    defects.extend(body_errors)
    decode_replacements += sum(
        value.count("\ufffd") for value in (subject, email_from, email_to)
    )
    if attachments_excluded:
        decisions.append(f"excluded {attachments_excluded} MIME attachment(s) from body text")
    if decode_replacements:
        decisions.append(f"preserved {decode_replacements} Unicode replacement character(s) from decoding")
    parse_error = "; ".join(defects)
    status = "warning" if defects else "ok"
    if defects:
        decisions.append(f"MIME parser reported defects: {parse_error}")
    return ParsedEmail(
        subject_raw=subject,
        body_raw=body_raw,
        body_mime_type=body_mime_type,
        email_from_raw=email_from,
        email_to_raw=email_to,
        parse_status=status,
        parse_error=parse_error,
        attachments_excluded=attachments_excluded,
        decode_replacements=decode_replacements,
        decisions=tuple(decisions),
    )


_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HTML_TAG = re.compile(r"</?[A-Za-z][^>]*>")


def clean_text_field(value: Any, *, html: bool = False) -> tuple[str, list[str]]:
    original = "" if value is None else str(value)
    text = original
    decisions: list[str] = []

    if html or _HTML_TAG.search(text):
        stripped = _html_to_text(text)
        if stripped != text:
            decisions.append("stripped HTML tags and script/style content")
        text = stripped

    normalized_lines = text.replace("\r\n", "\n").replace("\r", "\n")
    if normalized_lines != text:
        decisions.append("normalized line endings to LF")
    text = normalized_lines

    normalized_unicode = unicodedata.normalize("NFC", text)
    if normalized_unicode != text:
        decisions.append("normalized Unicode to NFC")
    text = normalized_unicode

    text, removed_controls = _CONTROL_CHARACTERS.subn(" ", text)
    if removed_controls:
        decisions.append(f"replaced {removed_controls} control character(s) with spaces")

    collapsed = " ".join(text.split())
    if collapsed != text:
        decisions.append("collapsed whitespace runs and trimmed surrounding whitespace")
    return collapsed, decisions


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
