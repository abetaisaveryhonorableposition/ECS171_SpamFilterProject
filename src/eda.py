from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "report"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "figures"
SOURCES = ("spamassassin", "trec2005", "trec2007")
SOURCE_LABELS = {
    "spamassassin": "SpamAssassin",
    "trec2005": "TREC 2005",
    "trec2007": "TREC 2007",
}
LABELS = ((0, "Ham"), (1, "Spam"))
PALETTE = {"Ham": "#2878B5", "Spam": "#D9534F"}
REQUIRED_COLUMNS = {
    "source",
    "original_id",
    "label",
    "label_status",
    "subject_raw",
    "body_raw",
    "text_clean",
    "parse_status",
    "empty_fields",
    "content_sha256",
    "is_duplicate",
    "label_conflict",
}
URL_RE = re.compile(r"(?i)(?:https?://|ftp://|www\.)[^\s<>\"']+")
HTML_RE = re.compile(
    r"(?is)<!doctype\s+html|<\s*(?:html|head|body|a|img|table|div|p|br|span|style|script)\b"
)
TOKEN_RE = re.compile(r"[^\W_]{2,}", flags=re.UNICODE)
STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been
    before being below between both but by can did do does doing down during each
    few for from further had has have having he her here hers herself him himself
    his how i if in into is it its itself just me more most my myself no nor not
    of off on once only or other our ours ourselves out over own same she should
    so some such than that the their theirs them themselves then there these they
    this those through to too under until up very was we were what when where which
    while who whom why will with you your yours yourself yourselves re fw fwd
    http https www com net org html mail email subject nbsp amp font table img
    click unsubscribe message original received wrote
    """.split()
)
NUL_MARKER = "\u2400"


class _NullSafeLines:
    """Replace raw NUL bytes with a visible marker while CSV parsing in memory."""

    def __init__(self, stream: Any) -> None:
        self.stream = stream
        self.nul_characters = 0

    def __iter__(self):
        for line in self.stream:
            self.nul_characters += line.count("\x00")
            yield line.replace("\x00", NUL_MARKER)


def _safe_int(value: Any) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return -1


def _read_source_csv(
    source: str,
    processed_dir: Path,
    cleaning_report: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], Counter[str]]:
    path = processed_dir / f"{source}_clean.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing cleaned dataset: {path}")

    report_source = cleaning_report["outputs"][source]
    quality: Counter[str] = Counter()
    class_counts: Counter[int] = Counter()
    content_counts: Counter[str] = Counter()
    label_conflict_hashes: set[str] = set()
    url_by_label: Counter[int] = Counter()
    html_by_label: Counter[int] = Counter()
    lengths: list[dict[str, Any]] = []
    spam_words: Counter[str] = Counter()
    ham_words: Counter[str] = Counter()
    spam_token_count = 0
    ham_token_count = 0
    word_email_counts: Counter[int] = Counter()

    csv.field_size_limit(100_000_000)
    with path.open("r", encoding="utf-8", newline="") as stream:
        safe_stream = _NullSafeLines(stream)
        reader = csv.DictReader(safe_stream)
        columns = set(reader.fieldnames or ())
        missing_columns = REQUIRED_COLUMNS - columns
        if missing_columns:
            raise ValueError(
                f"{path.name} is missing required columns: {', '.join(sorted(missing_columns))}"
            )

        for row_number, row in enumerate(reader, start=2):
            quality["cleaned_email_count"] += 1
            quality["source_mismatch_rows"] += row.get("source", "") != source
            quality["missing_id_rows"] += not bool((row.get("original_id") or "").strip())

            subject = row.get("subject_clean") or ""
            body_raw = row.get("body_raw") or ""
            text_clean = row.get("text_clean") or ""
            quality["missing_subject_rows"] += not bool(subject.strip())
            quality["missing_body_rows"] += not bool((row.get("body_clean") or "").strip())
            quality["missing_text_rows"] += not bool(text_clean.strip())
            quality["rows_with_any_missing_text"] += not bool(text_clean.strip())
            quality["missing_label_rows"] += row.get("label_status") == "invalid"
            quality["parse_failures"] += row.get("parse_status") == "error"
            quality["parser_warnings"] += row.get("parse_status") == "warning"
            quality["decode_replacement_characters"] += _safe_int(
                row.get("decode_replacements")
            ) if _safe_int(row.get("decode_replacements")) > 0 else 0
            quality["duplicate_rows_flagged"] += _safe_int(row.get("is_duplicate")) == 1
            quality["label_conflict_rows"] += _safe_int(row.get("label_conflict")) == 1

            signature = (row.get("content_sha256") or "").strip()
            if signature:
                content_counts[signature] += 1
                if _safe_int(row.get("label_conflict")) == 1:
                    label_conflict_hashes.add(signature)

            label = _safe_int(row.get("label"))
            if label not in (0, 1):
                quality["invalid_label_rows"] += 1
                continue
            class_counts[label] += 1

            has_url = bool(URL_RE.search(body_raw))
            has_html = bool(HTML_RE.search(body_raw))
            quality["emails_with_url"] += has_url
            quality["emails_with_html"] += has_html
            url_by_label[label] += has_url
            html_by_label[label] += has_html

            word_count = len(text_clean.split())
            lengths.append(
                {
                    "Dataset": SOURCE_LABELS[source],
                    "Label": "Spam" if label == 1 else "Ham",
                    "word_count": word_count,
                    "word_count_log": math.log1p(word_count),
                }
            )

            if _safe_int(row.get("is_duplicate")) == 1 or _safe_int(row.get("label_conflict")) == 1:
                continue
            tokens = [
                token.casefold()
                for token in TOKEN_RE.findall(text_clean)
                if token.casefold() not in STOPWORDS and not token.isdecimal()
            ]
            if label == 1:
                spam_words.update(tokens)
                spam_token_count += len(tokens)
            else:
                ham_words.update(tokens)
                ham_token_count += len(tokens)
            word_email_counts[label] += 1

    quality["raw_nul_characters"] = safe_stream.nul_characters

    quality["ham_count"] = class_counts[0]
    quality["spam_count"] = class_counts[1]
    quality["valid_label_count"] = class_counts[0] + class_counts[1]
    quality["unique_content_count"] = len(content_counts)
    quality["duplicate_groups_within_source"] = sum(count > 1 for count in content_counts.values())
    quality["label_conflict_groups_present"] = len(label_conflict_hashes)
    quality["duplicate_rows_from_groups"] = sum(
        count - 1 for count in content_counts.values() if count > 1
    )

    quality["raw_email_count"] = int(report_source["rows"])
    quality["raw_parse_failures"] = int(report_source["parse_failures"])
    quality["cleaner_invalid_labels"] = int(report_source["invalid_labels"])

    source_data = {
        "class_counts": class_counts,
        "url_by_label": url_by_label,
        "html_by_label": html_by_label,
        "lengths": lengths,
        "spam_words": spam_words,
        "ham_words": ham_words,
        "spam_token_count": spam_token_count,
        "ham_token_count": ham_token_count,
        "word_email_counts": word_email_counts,
        "content_counts": content_counts,
        "label_conflict_hashes": label_conflict_hashes,
    }
    return quality, lengths, source_data


def _quality_rows(
    per_source: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source in SOURCES:
        quality = per_source[source]
        valid_labels = quality["valid_label_count"]
        cleaned = quality["cleaned_email_count"]
        row = {
            "source": source,
            "raw_email_count": quality["raw_email_count"],
            "cleaned_email_count": cleaned,
            "rows_dropped": quality["raw_email_count"] - cleaned,
            "ham_count": quality["ham_count"],
            "spam_count": quality["spam_count"],
            "ham_percent": 100.0 * quality["ham_count"] / valid_labels if valid_labels else 0.0,
            "spam_percent": 100.0 * quality["spam_count"] / valid_labels if valid_labels else 0.0,
            "missing_subject_rows": quality["missing_subject_rows"],
            "missing_body_rows": quality["missing_body_rows"],
            "missing_text_rows": quality["missing_text_rows"],
            "missing_label_rows": quality["missing_label_rows"],
            "missing_id_rows": quality["missing_id_rows"],
            "parse_failures": quality["parse_failures"],
            "parser_warnings": quality["parser_warnings"],
            "decode_replacement_characters": quality["decode_replacement_characters"],
            "raw_nul_characters": quality["raw_nul_characters"],
            "duplicate_rows_flagged": quality["duplicate_rows_flagged"],
            "duplicate_groups_within_source": quality["duplicate_groups_within_source"],
            "unique_content_count": quality["unique_content_count"],
            "label_conflict_rows": quality["label_conflict_rows"],
            "label_conflict_groups_present": quality["label_conflict_groups_present"],
            "emails_with_url": quality["emails_with_url"],
            "url_percent": 100.0 * quality["emails_with_url"] / cleaned if cleaned else 0.0,
            "emails_with_html": quality["emails_with_html"],
            "html_percent": 100.0 * quality["emails_with_html"] / cleaned if cleaned else 0.0,
            "source_mismatch_rows": quality["source_mismatch_rows"],
        }
        rows.append(row)
    return rows


def _write_quality_table(rows: list[dict[str, Any]], report_dir: Path) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "data_quality.csv"
    markdown_path = report_dir / "data_quality.md"
    columns = list(rows[0])
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    display_columns = (
        "source",
        "raw_email_count",
        "cleaned_email_count",
        "ham_count",
        "spam_count",
        "ham_percent",
        "spam_percent",
        "missing_subject_rows",
        "missing_body_rows",
        "missing_text_rows",
        "parse_failures",
        "parser_warnings",
        "duplicate_rows_flagged",
        "label_conflict_rows",
    )
    lines = [
        "# Data quality summary",
        "",
        "Rows are retained in the cleaned datasets; duplicates and label conflicts are flagged rather than removed.",
        "",
        "| Source | Raw | Cleaned | Ham | Spam | Ham % | Spam % | Missing subject | Missing body | Missing text | Parse failures | Parser warnings | Duplicate rows | Conflict rows |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        values = []
        for key in display_columns:
            value = row[key]
            if key in {"ham_percent", "spam_percent"}:
                values.append(f"{value:.2f}%")
            elif isinstance(value, int):
                values.append(f"{value:,}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "`parse_failures` counts rows with fatal MIME parse errors. `parser_warnings` counts recoverable MIME defects.",
            "Raw NUL character counts by source: "
            + "; ".join(
                f"{row['source']}={row['raw_nul_characters']:,}" for row in rows
            )
            + f". They are preserved in raw columns; EDA uses {NUL_MARKER} only while reading.",
            "URL and HTML frequencies use the raw body and are reported in `data_quality.csv`.",
        ]
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_class_distribution(
    per_source: dict[str, dict[str, Any]],
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(SOURCES))
    bottom = np.zeros(len(SOURCES))
    for label, name in LABELS:
        counts = np.array([per_source[source]["class_counts"][label] for source in SOURCES])
        totals = np.array([per_source[source]["class_counts"][0] + per_source[source]["class_counts"][1] for source in SOURCES])
        percentages = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0) * 100
        bars = ax.bar(x, percentages, bottom=bottom, label=name, color=PALETTE[name], width=0.62)
        for bar, count, percent, base in zip(bars, counts, percentages, bottom):
            if percent >= 6:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    base + percent / 2,
                    f"{percent:.1f}%\n({count:,})",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                )
        bottom += percentages

    totals = [
        per_source[source]["class_counts"][0] + per_source[source]["class_counts"][1]
        for source in SOURCES
    ]
    ax.set_xticks(x, [f"{SOURCE_LABELS[s]}\nn={n:,}" for s, n in zip(SOURCES, totals)])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of labeled emails")
    ax.set_title("Class Distribution by Dataset")
    ax.legend(title="Class", loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_email_length(length_rows: list[dict[str, Any]], path: Path) -> None:
    frame = pd.DataFrame(length_rows)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(
        data=frame,
        x="Dataset",
        y="word_count_log",
        hue="Label",
        order=[SOURCE_LABELS[source] for source in SOURCES],
        hue_order=["Ham", "Spam"],
        palette=PALETTE,
        whis=(5, 95),
        showfliers=False,
        width=0.68,
        ax=ax,
    )
    maximum = max((row["word_count"] for row in length_rows), default=1)
    tick_values = [0, 1, 10, 100, 1_000, 10_000, 100_000]
    tick_values = [value for value in tick_values if value <= max(maximum, 1)]
    if 0 not in tick_values:
        tick_values.insert(0, 0)
    ax.set_yticks([math.log1p(value) for value in tick_values], [f"{value:,}" for value in tick_values])
    ax.set_ylim(-0.06, math.log1p(max(maximum, 1)) * 1.08)
    ax.set_xlabel("")
    ax.set_ylabel("Words in cleaned email (log scale)")
    ax.set_title("Email Length by Dataset and Label")
    ax.text(
        0.01,
        0.98,
        "Boxes show IQR; whiskers span the 5th–95th percentiles; outliers hidden.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#555555",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(title="Class", loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_url_html_frequency(
    per_source: dict[str, dict[str, Any]],
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3), sharey=True)
    x = np.arange(len(SOURCES))
    width = 0.34
    for ax, key, title in (
        (axes[0], "url_by_label", "Emails containing a URL"),
        (axes[1], "html_by_label", "Emails containing HTML markup"),
    ):
        for offset, (label, name) in zip((-width / 2, width / 2), LABELS):
            rates = []
            for source in SOURCES:
                total = per_source[source]["class_counts"][label]
                positive = per_source[source][key][label]
                rates.append(100.0 * positive / total if total else 0.0)
            bars = ax.bar(
                x + offset,
                rates,
                width,
                label=name,
                color=PALETTE[name],
            )
            for bar, rate in zip(bars, rates):
                if rate >= 0.5:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.6,
                        f"{rate:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        rotation=0,
                    )
        ax.set_xticks(x, [SOURCE_LABELS[source] for source in SOURCES], rotation=12, ha="right")
        ax.set_title(title)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Emails with feature (%)")
    axes[1].legend(title="Class", frameon=False, loc="upper right")
    fig.suptitle("URL / HTML Frequency by Dataset and Label", y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_common_words(
    per_source: dict[str, dict[str, Any]],
    path: Path,
    top_n: int = 15,
) -> None:
    token_totals = {
        label: sum(per_source[source][f"{name.casefold()}_token_count"] for source in SOURCES)
        for label, name in LABELS
    }
    valid_mail_counts = {
        label: sum(per_source[source]["word_email_counts"][label] for source in SOURCES)
        for label, _ in LABELS
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    max_rate = 0.0
    terms_by_label: dict[int, list[tuple[str, float, int]]] = {}
    for label, _ in LABELS:
        counter: Counter[str] = Counter()
        for source in SOURCES:
            counter.update(per_source[source]["spam_words" if label == 1 else "ham_words"])
        denominator = token_totals[label]
        top = [
            (word, count * 1_000_000 / denominator if denominator else 0.0, count)
            for word, count in counter.most_common(top_n)
        ]
        terms_by_label[label] = top
        max_rate = max(max_rate, max((rate for _, rate, _ in top), default=0.0))

    for ax, (label, name) in zip(axes, LABELS):
        top = terms_by_label[label]
        words = [item[0] for item in reversed(top)]
        rates = [item[1] for item in reversed(top)]
        bars = ax.barh(words, rates, color=PALETTE[name])
        for bar, (_, _, count) in zip(bars, reversed(top)):
            ax.text(
                bar.get_width() + max_rate * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{count:,}",
                va="center",
                fontsize=8,
            )
        ax.set_title(f"{name} (n={valid_mail_counts[label]:,} labeled emails)")
        ax.set_xlabel("Occurrences per million non-stopword tokens")
        ax.set_xlim(0, max_rate * 1.22 if max_rate else 1)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle(
        "Common Words in Spam vs. Ham\nUnique emails only; conflicting-label and duplicate rows excluded",
        y=1.02,
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_eda(
    *,
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
) -> dict[str, Any]:
    processed_root = Path(processed_dir)
    report_root = Path(report_dir)
    figures_root = Path(figures_dir)
    report_path = processed_root / "cleaning_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing cleaning report: {report_path}")
    with report_path.open("r", encoding="utf-8") as stream:
        cleaning_report = json.load(stream)

    figures_root.mkdir(parents=True, exist_ok=True)
    combined_lengths: list[dict[str, Any]] = []
    per_source: dict[str, dict[str, Any]] = {}
    quality_counters: dict[str, Counter[str]] = {}
    for source in SOURCES:
        quality, lengths, source_data = _read_source_csv(
            source,
            processed_root,
            cleaning_report,
        )
        per_source[source] = source_data
        quality_counters[source] = quality
        combined_lengths.extend(lengths)

    quality_rows = _quality_rows(quality_counters)
    _write_quality_table(quality_rows, report_root)

    _plot_class_distribution(
        per_source,
        figures_root / "class_distribution_by_dataset.png",
    )
    _plot_email_length(
        combined_lengths,
        figures_root / "email_length_by_dataset_and_label.png",
    )
    _plot_url_html_frequency(
        per_source,
        figures_root / "url_html_frequency.png",
    )
    _plot_common_words(
        per_source,
        figures_root / "common_words_spam_vs_ham.png",
    )

    summary = {
        "rows": {source: quality_counters[source]["cleaned_email_count"] for source in SOURCES},
        "valid_label_counts": {
            source: {
                "ham": per_source[source]["class_counts"][0],
                "spam": per_source[source]["class_counts"][1],
            }
            for source in SOURCES
        },
        "quality_table": str(report_root / "data_quality.csv"),
        "figures": [
            str(figures_root / "class_distribution_by_dataset.png"),
            str(figures_root / "email_length_by_dataset_and_label.png"),
            str(figures_root / "url_html_frequency.png"),
            str(figures_root / "common_words_spam_vs_ham.png"),
        ],
    }
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = run_eda(
        processed_dir=args.processed_dir,
        report_dir=args.report_dir,
        figures_dir=args.figures_dir,
    )
    for source in SOURCES:
        counts = summary["valid_label_counts"][source]
        print(
            f"{SOURCE_LABELS[source]}: {summary['rows'][source]:,} rows; "
            f"Ham={counts['ham']:,}, Spam={counts['spam']:,}"
        )
    print(f"Data quality table: {summary['quality_table']}")
    for figure in summary["figures"]:
        print(f"Figure: {figure}")


if __name__ == "__main__":
    main()
