"""makes the cleaned csv for each corpus"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Iterator

from .common import clean_text_field, normalize_label, parse_email_bytes_detailed
from .load_spamassassin import iter_raw_records as iter_spamassassin_raw
from .load_trec2005 import TREC_SUBSETS, iter_raw_records as iter_trec2005_raw
from .load_trec2007 import iter_raw_records as iter_trec2007_raw


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_NAMES = {
    "spamassassin": "spamassassin_clean.csv",
    "trec2005": "trec2005_clean.csv",
    "trec2007": "trec2007_clean.csv",
}
OUTPUT_COLUMNS = (
    "source",
    "original_id",
    "label",
    "label_raw",
    "subject_raw",
    "body_raw",
    "text_raw",
    "subject_clean",
    "body_clean",
    "text_clean",
    "email_from_raw",
    "email_to_raw",
    "parse_status",
    "parse_error",
    "decode_replacements",
    "label_status",
    "empty_fields",
    "content_sha256",
    "is_duplicate",
    "duplicate_of",
    "duplicate_group_size",
    "label_conflict",
    "cleaning_decisions",
)


def _source_records(raw_dir: Path, trec2005_subset: str) -> Iterator[tuple[str, Iterator[dict[str, object]]]]:
    yield "spamassassin", iter_spamassassin_raw(raw_dir / "spamassassin_public_corpus")
    yield "trec2005", iter_trec2005_raw(
        raw_dir / "trec_spam_track_2005" / "trec05p-1.tgz",
        subset=trec2005_subset,
    )
    yield "trec2007", iter_trec2007_raw(
        raw_dir
        / "preprocessed_trec_2007_kaggle"
        / "preprocessed-trec-2007-public-corpus-dataset.zip"
    )


def _as_text(value: Any) -> str:
    return "" if value is None else str(value)


def _prepare_row(raw_record: dict[str, object]) -> dict[str, Any]:
    source = str(raw_record["source"])
    original_id = str(raw_record["original_id"])
    label_raw = raw_record.get("label_raw")
    decisions: list[str] = []

    try:
        label: int | str = normalize_label(label_raw)
        label_status = "normalized"
        decisions.append(f"normalized source label {_as_text(label_raw)!r} to {label}")
    except ValueError as exc:
        label = ""
        label_status = "invalid"
        decisions.append(f"label could not be normalized: {exc}")

    if isinstance(raw_record.get("message_bytes"), bytes):
        parsed = parse_email_bytes_detailed(raw_record["message_bytes"])
        subject_raw = parsed.subject_raw
        body_raw = parsed.body_raw
        email_from_raw = parsed.email_from_raw
        email_to_raw = parsed.email_to_raw
        body_mime_type = parsed.body_mime_type
        parse_status = parsed.parse_status
        parse_error = parsed.parse_error
        decode_replacements = parsed.decode_replacements
        decisions.extend(parsed.decisions)
        decisions.insert(0, "input parsed as an RFC email using Python email.policy.default")
    else:
        subject_raw = _as_text(raw_record.get("subject_raw"))
        body_raw = _as_text(raw_record.get("body_raw"))
        email_from_raw = _as_text(raw_record.get("email_from_raw"))
        email_to_raw = _as_text(raw_record.get("email_to_raw"))
        body_mime_type = ""
        parse_status = "preprocessed_csv"
        parse_error = ""
        decode_replacements = sum(
            value.count("\ufffd")
            for value in (subject_raw, body_raw, email_from_raw, email_to_raw)
        )
        decisions.append("subject and message retained from the preprocessed source CSV")
        if decode_replacements:
            decisions.append(
                f"preserved {decode_replacements} Unicode replacement character(s) from CSV decoding"
            )

    subject_clean, subject_decisions = clean_text_field(subject_raw)
    body_clean, body_decisions = clean_text_field(
        body_raw,
        html=body_mime_type == "text/html",
    )
    decisions.extend(f"subject: {item}" for item in subject_decisions)
    decisions.extend(f"body: {item}" for item in body_decisions)

    raw_parts = [part for part in (subject_raw, body_raw) if part]
    text_raw = "\n\n".join(raw_parts)
    text_clean = " ".join(part for part in (subject_clean, body_clean) if part)
    empty_fields = [
        field
        for field, value in (
            ("subject", subject_clean),
            ("body", body_clean),
            ("text", text_clean),
        )
        if not value
    ]
    if empty_fields:
        decisions.append("empty after cleaning: " + ", ".join(empty_fields))

    signature = ""
    if subject_clean or body_clean:
        signature_input = f"{subject_clean.casefold()}\0{body_clean.casefold()}"
        signature = hashlib.sha256(signature_input.encode("utf-8", errors="replace")).hexdigest()

    return {
        "source": source,
        "original_id": original_id,
        "label": label,
        "label_raw": _as_text(label_raw),
        "subject_raw": subject_raw,
        "body_raw": body_raw,
        "text_raw": text_raw,
        "subject_clean": subject_clean,
        "body_clean": body_clean,
        "text_clean": text_clean,
        "email_from_raw": email_from_raw,
        "email_to_raw": email_to_raw,
        "parse_status": parse_status,
        "parse_error": parse_error,
        "decode_replacements": decode_replacements,
        "label_status": label_status,
        "empty_fields": ",".join(empty_fields),
        "content_sha256": signature,
        "cleaning_decisions": decisions,
    }


def _duplicate_metadata(
    raw_dir: Path,
    trec2005_subset: str,
) -> tuple[dict[str, str], Counter[str], dict[str, set[int]]]:
    first_by_hash: dict[str, str] = {}
    group_sizes: Counter[str] = Counter()
    labels_by_hash: dict[str, set[int]] = defaultdict(set)

    for _, records in _source_records(raw_dir, trec2005_subset):
        for raw_record in records:
            row = _prepare_row(raw_record)
            signature = row["content_sha256"]
            if not signature:
                continue
            row_id = f"{row['source']}::{row['original_id']}"
            first_by_hash.setdefault(signature, row_id)
            group_sizes[signature] += 1
            if row["label"] in (0, 1):
                labels_by_hash[signature].add(row["label"])

    return first_by_hash, group_sizes, labels_by_hash


def _raw_fingerprint(raw_dir: Path, trec2005_subset: str) -> str:
    digest = hashlib.sha256(trec2005_subset.encode("utf-8"))
    for path in sorted(item for item in raw_dir.rglob("*") if item.is_file()):
        stat = path.stat()
        relative = path.relative_to(raw_dir).as_posix()
        digest.update(f"{relative}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode("utf-8"))
    return digest.hexdigest()


def _cached_duplicate_metadata(
    raw_dir: Path,
    processed_dir: Path,
    trec2005_subset: str,
) -> tuple[dict[str, str], Counter[str], dict[str, set[int]]]:
    cache_path = processed_dir / ".cleaning_index.pkl"
    fingerprint = _raw_fingerprint(raw_dir, trec2005_subset)
    if cache_path.is_file():
        try:
            with cache_path.open("rb") as stream:
                cached = pickle.load(stream)
            if cached.get("fingerprint") == fingerprint:
                return (
                    cached["first_by_hash"],
                    cached["group_sizes"],
                    cached["labels_by_hash"],
                )
        except (OSError, EOFError, pickle.PickleError, AttributeError, KeyError):
            pass

    metadata = _duplicate_metadata(raw_dir, trec2005_subset)
    temporary_cache = cache_path.with_name(cache_path.name + ".tmp")
    try:
        with temporary_cache.open("wb") as stream:
            pickle.dump(
                {
                    "fingerprint": fingerprint,
                    "first_by_hash": metadata[0],
                    "group_sizes": metadata[1],
                    "labels_by_hash": metadata[2],
                },
                stream,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        temporary_cache.replace(cache_path)
    except Exception:
        temporary_cache.unlink(missing_ok=True)
        raise
    return metadata


def build_clean_datasets(
    *,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    trec2005_subset: str = "full",
) -> dict[str, Any]:
    if trec2005_subset not in TREC_SUBSETS:
        choices = ", ".join(TREC_SUBSETS)
        raise ValueError(f"Unknown TREC 2005 subset {trec2005_subset!r}; choose one of: {choices}")

    raw_root = Path(raw_dir)
    output_root = Path(processed_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    first_by_hash, group_sizes, labels_by_hash = _cached_duplicate_metadata(
        raw_root,
        output_root,
        trec2005_subset,
    )

    output_paths = {source: output_root / name for source, name in OUTPUT_NAMES.items()}
    temporary_paths = {
        source: path.with_name(path.name + ".tmp")
        for source, path in output_paths.items()
    }
    temporary_report = output_root / "cleaning_report.json.tmp"
    stats: dict[str, Counter[str]] = {source: Counter() for source in OUTPUT_NAMES}
    conflict_groups: set[str] = {
        signature for signature, labels in labels_by_hash.items() if len(labels) > 1
    }

    try:
        with ExitStack() as stack:
            writers: dict[str, csv.DictWriter] = {}
            for source, temp_path in temporary_paths.items():
                stream = stack.enter_context(temp_path.open("w", encoding="utf-8", newline=""))
                writer = csv.DictWriter(
                    stream,
                    fieldnames=OUTPUT_COLUMNS,
                    extrasaction="raise",
                    quoting=csv.QUOTE_MINIMAL,
                    quotechar='"',
                    doublequote=True,
                    escapechar="\\",
                    lineterminator="\n",
                )
                writer.writeheader()
                writers[source] = writer

            for source, records in _source_records(raw_root, trec2005_subset):
                writer = writers[source]
                for raw_record in records:
                    row = _prepare_row(raw_record)
                    signature = row["content_sha256"]
                    row_id = f"{source}::{row['original_id']}"
                    duplicate_of = first_by_hash.get(signature, "") if signature else ""
                    is_duplicate = bool(signature and duplicate_of != row_id)
                    label_conflict = bool(signature and signature in conflict_groups)
                    row["is_duplicate"] = int(is_duplicate)
                    row["duplicate_of"] = duplicate_of if is_duplicate else ""
                    row["duplicate_group_size"] = group_sizes.get(signature, 1) if signature else 1
                    row["label_conflict"] = int(label_conflict)

                    decisions = row["cleaning_decisions"]
                    if is_duplicate:
                        decisions.append(f"duplicate content; first record is {duplicate_of}")
                    if label_conflict:
                        labels = ",".join(str(label) for label in sorted(labels_by_hash[signature]))
                        decisions.append(f"duplicate content has conflicting normalized labels: {labels}")
                    row["cleaning_decisions"] = json.dumps(
                        decisions,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    try:
                        writer.writerow(row)
                    except csv.Error as exc:
                        raise ValueError(
                            f"CSV serialization failed for {source}::{row['original_id']}: {exc}"
                        ) from exc

                    source_stats = stats[source]
                    source_stats["rows"] += 1
                    source_stats["parse_failures"] += row["parse_status"] == "error"
                    source_stats["parser_warnings"] += row["parse_status"] == "warning"
                    source_stats["decode_replacements"] += row["decode_replacements"]
                    source_stats["invalid_labels"] += row["label_status"] == "invalid"
                    source_stats["empty_subject_rows"] += "subject" in row["empty_fields"].split(",")
                    source_stats["empty_body_rows"] += "body" in row["empty_fields"].split(",")
                    source_stats["empty_text_rows"] += "text" in row["empty_fields"].split(",")
                    source_stats["duplicate_rows"] += is_duplicate
                    source_stats["label_conflict_rows"] += label_conflict

        for source, temp_path in temporary_paths.items():
            temp_path.replace(output_paths[source])

        report = {
            "trec2005_subset": trec2005_subset,
            "raw_data_modified": False,
            "rows_dropped": 0,
            "duplicate_signature_groups": sum(size > 1 for size in group_sizes.values()),
            "duplicate_rows_retained": sum(max(0, size - 1) for size in group_sizes.values()),
            "label_conflict_groups": len(conflict_groups),
            "outputs": {
                source: {"path": str(output_paths[source]), **dict(stats[source])}
                for source in OUTPUT_NAMES
            },
            "cleaning_rules": [
                "MIME messages are parsed with Python email.policy.default and declared charsets.",
                "For multipart alternatives, text/plain is preferred; otherwise raw text/html is retained and stripped only in body_clean.",
                "MIME attachments are excluded from extracted body text and counted in cleaning_decisions.",
                "TREC 2007 subject/message values are retained from its preprocessed CSV; they are not reparsed as MIME.",
                "Raw decoded fields are kept in subject_raw, body_raw, and text_raw.",
                "text_raw is the decoded raw subject and body joined with two line feeds; the individual raw columns preserve each field separately.",
                "Clean fields normalize line endings to LF, Unicode to NFC, replace C0/DEL controls with spaces, strip HTML, and collapse whitespace.",
                "Unicode replacement characters are preserved and recorded when decoding encountered them.",
                "Empty fields, parser failures/warnings, invalid labels, duplicate content, and label conflicts are retained and flagged.",
                "Duplicates use SHA-256 over case-folded cleaned subject and body; all rows remain in their source CSV.",
                "A label conflict is flagged for every row in a duplicate-content group containing both normalized labels 0 and 1.",
            ],
        }
        with temporary_report.open("w", encoding="utf-8", newline="") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary_report.replace(output_root / "cleaning_report.json")
        (output_root / ".cleaning_index.pkl").unlink(missing_ok=True)
    except Exception:
        for path in temporary_paths.values():
            path.unlink(missing_ok=True)
        temporary_report.unlink(missing_ok=True)
        raise

    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--trec2005-subset", choices=TREC_SUBSETS, default="full")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = build_clean_datasets(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        trec2005_subset=args.trec2005_subset,
    )
    for source, details in report["outputs"].items():
        print(
            f"{source}: {details['rows']:,} rows; "
            f"{details['duplicate_rows']:,} duplicates; "
            f"{details['label_conflict_rows']:,} rows with label conflicts; "
            f"{details['parse_failures']:,} parse failures"
        )
        print(f"  {details['path']}")
    print(f"Decision summary: {args.processed_dir / 'cleaning_report.json'}")


if __name__ == "__main__":
    main()
