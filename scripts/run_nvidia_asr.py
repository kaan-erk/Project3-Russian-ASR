"""Run Transformers-native NVIDIA Canary or Parakeet checkpoints."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoProcessor, CanaryForConditionalGeneration, ParakeetForTDT

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import read_manifest  # noqa: E402


def load_audio(path: Path):
    audio, rate = sf.read(path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(1)
    return resample_poly(audio, 16000, rate).astype(np.float32) if rate != 16000 else audio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("parakeet", "canary"), required=True)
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
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model_class = ParakeetForTDT if args.kind == "parakeet" else CanaryForConditionalGeneration
    model = model_class.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float16
    ).to("cuda").eval()
    predictions = []
    started = time.time()
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            audio = [load_audio(args.audio_dir / row["path"]) for row in batch]
            if args.kind == "canary":
                inputs = processor.apply_transcription_request(
                    audio=audio, source_language="ru", target_language="ru",
                    punctuation=True, sampling_rate=16000, padding=True,
                )
            else:
                inputs = processor(audio=audio, sampling_rate=16000, return_tensors="pt", padding=True)
            inputs = {key: value.to("cuda") for key, value in inputs.items() if torch.is_tensor(value)}
            if "input_features" in inputs:
                inputs["input_features"] = inputs["input_features"].to(torch.float16)
            ids = model.generate(**inputs, max_new_tokens=128)
            sequences = ids.sequences if hasattr(ids, "sequences") else ids
            predictions.extend(processor.batch_decode(sequences, skip_special_tokens=True))
            if len(predictions) % 160 == 0:
                print(f"{args.kind}: {len(predictions)}/{len(rows)}", flush=True)
    name = "parakeet-tdt-v3" if args.kind == "parakeet" else "canary-1b-v2"
    checkpoint = "nvidia/parakeet-tdt-0.6b-v3" if args.kind == "parakeet" else "nvidia/canary-1b-v2"
    destination = args.runs / name
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("path", "reference", "prediction"))
        writer.writeheader()
        for row, prediction in zip(rows, predictions, strict=True):
            writer.writerow({"path": row["path"], "reference": row["sentence"], "prediction": prediction})
    metadata = {"role": "baseline", "checkpoint": checkpoint, "revision": Path(args.model).name,
                "test_utterances": len(rows), "runtime_seconds": round(time.time() - started, 3), "device": "cuda"}
    (destination / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
