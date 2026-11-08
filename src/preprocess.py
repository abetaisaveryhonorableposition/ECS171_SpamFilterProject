"""build the canonical processed CSV from all three downloaded sources"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterator

from .common import OUTPUT_COLUMNS
from .load_spamassassin import SpamAssassinStats, iter_records as iter_spamassassin
from .load_trec2005 import TREC_SUBSETS, iter_records as iter_trec2005
from .load_trec2007 import iter_records as iter_trec2007


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "combined_emails.csv"


def _source_rows(
    raw_dir: Path,
    trec2005_subset: str,
    spamassassin_stats: SpamAssassinStats,
) -> list[tuple[str, Iterator[dict[str, object]]]]:
    return [
        (
            "spamassassin",
            iter_spamassassin(
                raw_dir / "spamassassin_public_corpus",
                stats=spamassassin_stats,
            ),
        ),
        (
            "trec2005",
            iter_trec2005(
                raw_dir / "trec_spam_track_2005" / "trec05p-1.tgz",
                subset=trec2005_subset,
            ),
        ),
        (
            "trec2007",
            iter_trec2007(
                raw_dir
                / "preprocessed_trec_2007_kaggle"
                / "preprocessed-trec-2007-public-corpus-dataset.zip"
            ),
        ),
    ]


def build_processed_dataset(
    *,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    output_path: str | Path = DEFAULT_OUTPUT,
    trec2005_subset: str = "full",
) -> dict[str, int]:
    """Stream all loaders into one CSV and atomically replace the destination"""
    raw_root = Path(raw_dir)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_name(output.name + ".tmp")
    spamassassin_stats = SpamAssassinStats()
    counts: dict[str, int] = {}

    try:
        with temporary_output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS, extrasaction="raise")
            writer.writeheader()
            for source, records in _source_rows(
                raw_root,
                trec2005_subset,
                spamassassin_stats,
            ):
                count = 0
                for record in records:
                    if tuple(record.keys()) != OUTPUT_COLUMNS:
                        raise ValueError(f"Loader {source} returned an unexpected schema")
                    writer.writerow(record)
                    count += 1
                counts[source] = count
        temporary_output.replace(output)
    except Exception:
        temporary_output.unlink(missing_ok=True)
        raise

    counts["spamassassin_duplicates_skipped"] = spamassassin_stats.duplicates_skipped
    return counts


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Directory containing the three raw dataset folders (default: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--trec2005-subset",
        choices=TREC_SUBSETS,
        default="full",
        help="Use exactly one TREC 2005 index; defaults to full",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    counts = build_processed_dataset(
        raw_dir=args.raw_dir,
        output_path=args.output,
        trec2005_subset=args.trec2005_subset,
    )
    print(f"SpamAssassin rows: {counts['spamassassin']:,}")
    print(f"TREC 2005 ({args.trec2005_subset}) rows: {counts['trec2005']:,}")
    print(f"TREC 2007 rows: {counts['trec2007']:,}")
    print(f"SpamAssassin exact duplicates skipped: {counts['spamassassin_duplicates_skipped']:,}")
    print(f"Wrote {sum(counts[key] for key in ('spamassassin', 'trec2005', 'trec2007')):,} rows to {args.output}")


if __name__ == "__main__":
    main()
