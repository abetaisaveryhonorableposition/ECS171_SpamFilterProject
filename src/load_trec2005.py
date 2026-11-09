"""Stream TREC 2005 messages using exactly one selected index."""

from __future__ import annotations

import posixpath
import tarfile
from pathlib import Path
from typing import Iterator

from .common import make_record, normalize_label, parse_email_bytes


TREC_ROOT = "trec05p-1"
TREC_SUBSETS = ("full", "ham25", "ham50", "spam25", "spam50")


def _read_index(
    index_member_name: str,
    index_bytes: bytes,
) -> dict[str, tuple[int, str]]:
    labels: dict[str, tuple[int, str]] = {}
    for line_number, raw_line in enumerate(index_bytes.splitlines(), start=1):
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2:
            raise ValueError(
                f"Malformed TREC index line {line_number} in {index_member_name}: {line!r}"
            )
        label_text, relative_path = fields
        normalized_path = posixpath.normpath(
            posixpath.join(posixpath.dirname(index_member_name), relative_path)
        )
        if not normalized_path.startswith(f"{TREC_ROOT}/data/"):
            raise ValueError(
                f"Index path escapes the corpus data directory: {relative_path!r}"
            )
        if normalized_path in labels:
            raise ValueError(
                f"Duplicate path in TREC index {index_member_name}: {relative_path}"
            )
        labels[normalized_path] = (normalize_label(label_text), relative_path)
    return labels


def iter_raw_records(
    archive_path: str | Path,
    *,
    subset: str = "full",
) -> Iterator[dict[str, object]]:
    """Yield raw messages from exactly one TREC 2005 index.

    Only the chosen subset's index is applied. In particular, this function
    never joins `full` with any of the overlapping proportion-based subsets.
    """
    if subset not in TREC_SUBSETS:
        choices = ", ".join(TREC_SUBSETS)
        raise ValueError(f"Unknown TREC 2005 subset {subset!r}; choose one of: {choices}")




    path = Path(archive_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    index_member_name = f"{TREC_ROOT}/{subset}/index"
    labels: dict[str, tuple[int, str]] | None = None
    seen: set[str] = set()


    with tarfile.open(path, mode="r|gz") as archive:
        for member in archive:
            if member.name == index_member_name:
                labels = _read_index(index_member_name, archive.fileobj.read(member.size))
                continue
            if labels is None or not member.isfile():
                continue
            indexed = labels.get(member.name)
            if indexed is None:
                continue

            raw_message = archive.fileobj.read(member.size)
            if len(raw_message) != member.size:
                raise ValueError(f"Truncated indexed TREC message: {member.name}")
            label, relative_path = indexed
            seen.add(member.name)
            yield {
                "source": "trec2005",
                "original_id": f"{subset}:{relative_path}",
                "label_raw": label,
                "message_bytes": raw_message,
            }

    if labels is None:
        raise ValueError(f"TREC subset index not found in archive: {index_member_name}")
    missing = labels.keys() - seen
    if missing:
        preview = ", ".join(sorted(missing)[:5])
        raise ValueError(
            f"{len(missing)} indexed TREC messages are missing from the archive: {preview}"
        )


def iter_records(
    archive_path: str | Path,
    *,
    subset: str = "full",
) -> Iterator[dict[str, object]]:
    for raw_record in iter_raw_records(archive_path, subset=subset):
        subject, body = parse_email_bytes(raw_record["message_bytes"])
        yield make_record(
            source="trec2005",
            original_id=str(raw_record["original_id"]),
            label=raw_record["label_raw"],
            subject=subject,
            body=body,
        )
