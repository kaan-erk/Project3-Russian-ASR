"""Run Russian Transformers CTC or Whisper checkpoints on a fixed manifest."""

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
from transformers import AutoModelForCTC, AutoModelForSpeechSeq2Seq, AutoProcessor, Wav2Vec2Processor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import read_manifest  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]


def load_audio(path: Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != 16000:
        audio = resample_poly(audio, 16000, rate).astype(np.float32)
    return audio


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--kind", choices=("ctc", "whisper"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--adapter")
    args = parser.parse_args()

    rows = read_manifest(args.manifest)
    if args.limit:
        rows = rows[:args.limit]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = (Wav2Vec2Processor.from_pretrained(args.checkpoint)
                 if args.kind == "ctc" else AutoProcessor.from_pretrained(args.checkpoint))
    model_class = AutoModelForCTC if args.kind == "ctc" else AutoModelForSpeechSeq2Seq
    model_kwargs = {"torch_dtype": dtype}
    if args.kind == "ctc":
        model_kwargs["use_safetensors"] = False
    model = model_class.from_pretrained(args.checkpoint, **model_kwargs).to(device).eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).to(device).eval()
    revision = getattr(model.config, "_commit_hash", None) or "main"
    predictions = []
    started = time.time()
    with torch.inference_mode():
        for index, batch in enumerate(batches(rows, args.batch_size), 1):
            audio = [load_audio(args.audio_dir / row["path"]) for row in batch]
            if args.kind == "ctc":
                inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
                input_values = inputs.input_values.to(device, dtype=dtype)
                attention_mask = getattr(inputs, "attention_mask", None)
                output = model(input_values, attention_mask=attention_mask.to(device) if attention_mask is not None else None)
                text = processor.batch_decode(output.logits.argmax(dim=-1))
            else:
                inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
                features = inputs.input_features.to(device, dtype=dtype)
                mask = getattr(inputs, "attention_mask", None)
                generated = model.generate(
                    features,
                    attention_mask=mask.to(device) if mask is not None else None,
                    language="ru",
                    task="transcribe",
                    max_new_tokens=128,
                )
                text = processor.batch_decode(generated, skip_special_tokens=True)
            predictions.extend(text)
            if index % 20 == 0:
                print(f"{args.name}: {len(predictions)}/{len(rows)}", flush=True)

    destination = args.runs / args.name
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("path", "reference", "prediction"))
        writer.writeheader()
        for row, prediction in zip(rows, predictions, strict=True):
            writer.writerow({"path": row["path"], "reference": row["sentence"], "prediction": prediction})
    metadata = {
        "role": "baseline",
        "checkpoint": args.checkpoint + (" + " + args.adapter if args.adapter else ""),
        "revision": revision,
        "kind": args.kind,
        "test_utterances": len(rows),
        "runtime_seconds": round(time.time() - started, 3),
        "device": device,
        "role": "contribution" if args.adapter else "baseline",
    }
    (destination / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
