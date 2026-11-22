"""Run Qwen3-ASR on the fixed Russian test manifest."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "work" / "asr-qwen-deps"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import read_manifest  # noqa: E402
from qwen_asr import Qwen3ASRModel  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    if args.limit:
        rows = rows[:args.limit]
    model = Qwen3ASRModel.from_pretrained(
        args.model,
        dtype=torch.float16,
        device_map="cuda",
        max_inference_batch_size=args.batch_size,
        max_new_tokens=128,
    )
    predictions = []
    started = time.time()
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        outputs = model.transcribe(
            [str(args.audio_dir / row["path"]) for row in batch], language="Russian"
        )
        predictions.extend(output.text for output in outputs)
        if len(predictions) % 160 == 0:
            print(f"qwen3-asr-0.6b: {len(predictions)}/{len(rows)}", flush=True)
    destination = args.runs / "qwen3-asr-0.6b"
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("path", "reference", "prediction"))
        writer.writeheader()
        for row, prediction in zip(rows, predictions, strict=True):
            writer.writerow({"path": row["path"], "reference": row["sentence"], "prediction": prediction})
    metadata = {
        "role": "baseline", "checkpoint": "Qwen/Qwen3-ASR-0.6B",
        "revision": Path(args.model).name, "test_utterances": len(rows),
        "runtime_seconds": round(time.time() - started, 3), "device": "cuda",
    }
    (destination / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
