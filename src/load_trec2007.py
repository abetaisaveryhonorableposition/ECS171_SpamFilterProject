"""Read the preprocessed TREC 2007 CSV stored inside its Kaggle ZIP."""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path
from typing import Iterator

from .common import make_record


CSV_MEMBER_NAME = "processed_data.csv"


def iter_records(archive_path: str | Path) -> Iterator[dict[str, object]]:
    """Yield normalized records directly from `processed_data.csv` in the ZIP."""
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
            columns = {name.casefold(): name for name in (reader.fieldnames or [])}
            required = {"label", "subject", "message"}
            missing = required - columns.keys()
            if missing:
                raise ValueError(
                    f"Missing required columns in {CSV_MEMBER_NAME}: {', '.join(sorted(missing))}"
                )

            for row_number, row in enumerate(reader, start=1):
                yield make_record(
                    source="trec2007",
                    original_id=f"{CSV_MEMBER_NAME}:{row_number:06d}",
                    label=row.get(columns["label"]),
                    subject=row.get(columns["subject"]),
                    body=row.get(columns["message"]),
                )
