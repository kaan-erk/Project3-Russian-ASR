"""Create a deterministic, speaker-disjoint 20-hour Russian Common Voice subset."""

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "metadata"
OUT = ROOT / "data" / "manifests"
SEED = 220901564
TARGET_SECONDS = 20 * 3600
TARGETS = {"train": 14 * 3600, "validation": 3 * 3600, "test": 3 * 3600}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (META / "clip_durations.tsv").open(encoding="utf-8", newline="") as stream:
        durations = {
            row["clip"]: float(row["duration[ms]"]) / 1000
            for row in csv.DictReader(stream, delimiter="\t")
        }
    with (META / "train.tsv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))

    by_speaker = defaultdict(list)
    for row in rows:
        if row["client_id"] and row["path"] in durations and row["sentence"].strip():
            row["duration_seconds"] = durations[row["path"]]
            by_speaker[row["client_id"]].append(row)

    speaker_ids = sorted(by_speaker)
    random.Random(SEED).shuffle(speaker_ids)
    selected, elapsed = [], 0.0
    for speaker in speaker_ids:
        selected.append(speaker)
        elapsed += sum(row["duration_seconds"] for row in by_speaker[speaker])
        if elapsed >= TARGET_SECONDS:
            break

    assignments = {name: [] for name in TARGETS}
    totals = {name: 0.0 for name in TARGETS}
    for speaker in sorted(selected, key=lambda s: -sum(r["duration_seconds"] for r in by_speaker[s])):
        split = max(TARGETS, key=lambda name: (TARGETS[name] - totals[name]) / TARGETS[name])
        assignments[split].append(speaker)
        totals[split] += sum(row["duration_seconds"] for row in by_speaker[speaker])

    fields = ["client_id", "path", "sentence", "duration_seconds"]
    report = {"seed": SEED, "source_pool": "Common Voice 21.0 Russian train split", "splits": {}}
    for split, speakers in assignments.items():
        split_rows = [row for speaker in speakers for row in by_speaker[speaker]]
        with (OUT / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(split_rows)
        report["splits"][split] = {
            "speakers": len(speakers),
            "utterances": len(split_rows),
            "seconds": round(sum(row["duration_seconds"] for row in split_rows), 3),
        }
    selected_paths = sorted(
        f"ru_train_0/{row['path']}"
        for speakers in assignments.values()
        for speaker in speakers
        for row in by_speaker[speaker]
    )
    (OUT / "selected_tar_paths.txt").write_text(
        "\n".join(selected_paths) + "\n", encoding="utf-8"
    )
    report["total_seconds"] = round(sum(v["seconds"] for v in report["splits"].values()), 3)
    report["selection_sha256"] = hashlib.sha256(
        "\n".join(sorted(selected)).encode("utf-8")
    ).hexdigest()
    (OUT / "dataset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
