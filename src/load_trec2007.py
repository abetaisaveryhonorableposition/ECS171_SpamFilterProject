"""Read the preprocessed TREC 2007 CSV stored inside its Kaggle ZIP."""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path
from typing import Iterator

from .common import make_record


CSV_MEMBER_NAME = "processed_data.csv"


def iter_raw_records(archive_path: str | Path) -> Iterator[dict[str, object]]:
    """Yield source CSV fields without cleaning or dropping duplicate rows."""
    path = Path(archive_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    csv.field_size_limit(100_000_000)
    with zipfile.ZipFile(path) as archive:
        try:
            member = archive.getinfo(CSV_MEMBER_NAME)
        except KeyError as exc:
            raise ValueError(f"{CSV_MEMBER_NAME} not found in {path}") from exc

        with archive.open(member, mode="r") as binary_stream:
            text_stream = io.TextIOWrapper(
                binary_stream,
                encoding="utf-8-sig",
                errors="replace",
                newline="",
            )
            reader = csv.DictReader(text_stream)
            columns = {name.strip().casefold(): name for name in (reader.fieldnames or []) if name}
            required = {"label", "subject", "message"}
            missing = required - columns.keys()
            if missing:
                raise ValueError(
                    f"Missing required columns in {CSV_MEMBER_NAME}: {', '.join(sorted(missing))}"
                )

            for row_number, row in enumerate(reader, start=1):
                yield {
                    "source": "trec2007",
                    "original_id": f"{CSV_MEMBER_NAME}:{row_number:06d}",
                    "label_raw": row.get(columns["label"]),
                    "subject_raw": row.get(columns["subject"]),
                    "body_raw": row.get(columns["message"]),
                    "email_to_raw": row.get(columns.get("email_to", "")),
                    "email_from_raw": row.get(columns.get("email_from", "")),
                }


def iter_records(archive_path: str | Path) -> Iterator[dict[str, object]]:
    """Yield the legacy normalized schema from the Kaggle CSV."""
    for raw_record in iter_raw_records(archive_path):
        yield make_record(
            source="trec2007",
            original_id=str(raw_record["original_id"]),
            label=raw_record["label_raw"],
            subject=raw_record["subject_raw"],
            body=raw_record["body_raw"],
        )
