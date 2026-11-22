"""Audit audio integrity, speaker separation, durations, and transcript overlap."""

import csv
import json
from pathlib import Path

import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "data" / "manifests"
AUDIO = ROOT / "data" / "audio"


def normalized(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split())


def main():
    split_rows = {}
    speakers = {}
    sentences = {}
    audio_cache = {}
    errors = []
    for split in ("train", "validation", "test"):
        with (MANIFESTS / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        split_rows[split] = rows
        speakers[split] = {row["client_id"] for row in rows}
        sentences[split] = {normalized(row["sentence"]) for row in rows}
        for row in rows:
            path = AUDIO / row["path"]
            if not path.is_file() or not path.stat().st_size:
                errors.append(f"missing_or_empty:{row['path']}")
                continue
            if path.name not in audio_cache:
                try:
                    info = sf.info(path)
                    if info.channels != 1 or info.frames <= 0:
                        errors.append(f"invalid_audio:{path.name}")
                    audio_cache[path.name] = info.frames / info.samplerate
                except Exception as exc:
                    errors.append(f"decode_error:{path.name}:{exc}")

    report = {
        "audio_files_checked": len(audio_cache),
        "audio_errors": errors,
        "splits": {},
        "speaker_overlap": {
            "train_validation": len(speakers["train"] & speakers["validation"]),
            "train_test": len(speakers["train"] & speakers["test"]),
            "validation_test": len(speakers["validation"] & speakers["test"]),
        },
        "exact_test_sentences_in_train": len(sentences["test"] & sentences["train"]),
        "exact_validation_sentences_in_train": len(sentences["validation"] & sentences["train"]),
    }
    for split, rows in split_rows.items():
        seconds = sum(audio_cache.get(row["path"], 0) for row in rows)
        report["splits"][split] = {
            "speakers": len(speakers[split]),
            "utterances": len(rows),
            "actual_audio_seconds": round(seconds, 3),
            "actual_audio_hours": round(seconds / 3600, 4),
        }
    report["total_actual_audio_hours"] = round(
        sum(item["actual_audio_seconds"] for item in report["splits"].values()) / 3600, 4
    )
    target = MANIFESTS / "audit_report.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors or any(report["speaker_overlap"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
