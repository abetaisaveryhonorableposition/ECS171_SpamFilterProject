"""Stream and normalize the SpamAssassin Public Corpus archives"""

from __future__ import annotations

import hashlib
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterator

from .common import make_record, parse_email_bytes


_HAM_FOLDERS = {"easy_ham", "easy_ham_2", "hard_ham", "hard_ham_2"}
_SPAM_FOLDERS = {"spam", "spam_2"}


@dataclass
class SpamAssassinStats:
    archives_seen: int = 0
    messages_seen: int = 0
    duplicates_skipped: int = 0
    messages_emitted: int = 0


def _label_from_member(member_name: str) -> int | None:
    for part in PurePosixPath(member_name).parts:
        folder = part.casefold()
        if folder in _SPAM_FOLDERS:
            return 1
        if folder in _HAM_FOLDERS:
            return 0
    return None


def iter_raw_records(archive_dir: str | Path) -> Iterator[dict[str, object]]:
    directory = Path(archive_dir)
    archives = sorted(directory.glob("*.tar.bz2"))
    if not archives:
        raise FileNotFoundError(f"No .tar.bz2 archives found in {directory}")

    for archive_path in archives:
        with tarfile.open(archive_path, mode="r:bz2") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                label = _label_from_member(member.name)
                if label is None:
                    continue
                stream = archive.extractfile(member)
                if stream is None:
                    continue
                with stream:
                    raw_message = stream.read()
                yield {
                    "source": "spamassassin",
                    "original_id": f"{archive_path.name}::{member.name}",
                    "label_raw": label,
                    "message_bytes": raw_message,
                }


def iter_records(
    archive_dir: str | Path,
    *,
    deduplicate: bool = True,
    stats: SpamAssassinStats | None = None,
) -> Iterator[dict[str, object]]:
    """Yield messages from all tar.bz2 archives, deduplicating exact copies.
    Archives and members are visited in sorted archive name order and archive
    member order. The first byte identical copy is retained for stable IDs
    """
    directory = Path(archive_dir)
    archives = sorted(directory.glob("*.tar.bz2"))
    if not archives:
        raise FileNotFoundError(f"No .tar.bz2 archives found in {directory}")

    counters = stats if stats is not None else SpamAssassinStats()
    seen_digests: set[bytes] = set()

    for archive_path in archives:
        counters.archives_seen += 1
        with tarfile.open(archive_path, mode="r:bz2") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                label = _label_from_member(member.name)
                if label is None:
                    continue
                stream = archive.extractfile(member)
                if stream is None:
                    continue
                with stream:
                    raw_message = stream.read()

                counters.messages_seen += 1
                digest = hashlib.sha256(raw_message).digest()
                if deduplicate and digest in seen_digests:
                    counters.duplicates_skipped += 1
                    continue
                seen_digests.add(digest)

                subject, body = parse_email_bytes(raw_message)
                record = make_record(
                    source="spamassassin",
                    original_id=f"{archive_path.name}::{member.name}",
                    label=label,
                    subject=subject,
                    body=body,
                )
                counters.messages_emitted += 1
                yield record
