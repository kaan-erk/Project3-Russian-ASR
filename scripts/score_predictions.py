"""Score one or more prediction files with the shared Russian WER/CER policy."""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import error_counts, read_manifest  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference_rows = read_manifest(args.manifest)
    references = {row["path"]: row["sentence"] for row in reference_rows}
    results = []
    for prediction_file in sorted(args.runs.glob("*/predictions.csv")):
        with prediction_file.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        predictions = {row["path"]: row["prediction"] for row in rows}
        if predictions.keys() != references.keys():
            raise ValueError(f"Prediction IDs do not match test manifest: {prediction_file}")
        word_errors = reference_words = character_errors = reference_characters = 0
        for path, reference in references.items():
            counts = error_counts(reference, predictions[path])
            word_errors += counts[0]
            reference_words += counts[1]
            character_errors += counts[2]
            reference_characters += counts[3]
        metadata_file = prediction_file.parent / "run.json"
        metadata = json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.exists() else {}
        results.append({
            "system": prediction_file.parent.name,
            "role": metadata.get("role", "baseline"),
            "checkpoint": metadata.get("checkpoint", ""),
            "revision": metadata.get("revision", ""),
            "test_utterances": len(references),
            "reference_words": reference_words,
            "word_errors": word_errors,
            "wer_pct": round(100 * word_errors / reference_words, 2),
            "reference_characters": reference_characters,
            "character_errors": character_errors,
            "cer_pct": round(100 * character_errors / reference_characters, 2),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(results[0]) if results else ["system", "role", "checkpoint", "revision"]
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
