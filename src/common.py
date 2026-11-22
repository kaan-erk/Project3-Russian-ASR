"""Shared manifest, Russian normalization, and edit-distance utilities."""

import csv
import re
import unicodedata
from pathlib import Path


RUSSIAN_TOKENS = re.compile(r"[а-я0-9]+")


def normalize_russian(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join(RUSSIAN_TOKENS.findall(text))


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(not row.get("path") or not normalize_russian(row.get("sentence", "")) for row in rows):
        raise ValueError(f"Invalid manifest: {path}")
    if len({row["path"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate paths in manifest: {path}")
    return rows


def edit_distance(reference, prediction) -> int:
    previous = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, 1):
        current = [i]
        for j, actual in enumerate(prediction, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (expected != actual)))
        previous = current
    return previous[-1]


def error_counts(reference: str, prediction: str) -> tuple[int, int, int, int]:
    reference = normalize_russian(reference)
    prediction = normalize_russian(prediction)
    ref_words, pred_words = reference.split(), prediction.split()
    ref_chars, pred_chars = reference.replace(" ", ""), prediction.replace(" ", "")
    return (
        edit_distance(ref_words, pred_words),
        len(ref_words),
        edit_distance(ref_chars, pred_chars),
        len(ref_chars),
    )
