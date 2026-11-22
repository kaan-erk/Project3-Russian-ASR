# Russian Automatic Speech Recognition Benchmark

This project benchmarks classical, CTC, attention encoder-decoder, transducer, self-supervised and multilingual pretrained ASR systems on one speaker-disjoint Russian test set. It also reports a separately trained Whisper Small LoRA adapter as the group contribution.

## Dataset

The corpus is a reproducible 20.11-hour subset of Mozilla Common Voice 21.0 Russian (CC0). It contains 14,040 utterances from 172 speakers. The fixed seed is `220901564`; every speaker belongs to exactly one split.

| Split | Speakers | Utterances | Actual hours |
|---|---:|---:|---:|
| Train | 120 | 9,902 | 14.0501 |
| Validation | 26 | 2,202 | 3.0371 |
| Test | 26 | 1,936 | 3.0181 |

Speaker overlap is zero. One normalized test sentence and one validation sentence also occur verbatim in train; this is reported but no speaker is shared. The committed selection and audit scripts reproduce these checks. Audio is decoded from the original mono MP3 recordings and resampled to 16 kHz inside each model runner.

## Evaluation

Every system uses the same 1,936 test recordings and 18,096 reference words. Text is Unicode-normalized, lower-cased, `ё` is mapped to `е`, punctuation is removed, and only Russian letters and digits are scored. WER is word-level Levenshtein distance divided by reference words. CER is character-level distance after removing spaces, divided by reference characters. Lower is better.

| System | Role | WER | CER |
|---|---|---:|---:|
| Parakeet TDT 0.6B v3 | Baseline | **3.34%** | **0.80%** |
| Canary 1B v2 | Baseline | 7.41% | 2.09% |
| wav2vec 2.0 XLSR-53 + CTC | Baseline | 8.03% | 1.80% |
| Qwen3-ASR 0.6B | Baseline | 12.31% | 3.79% |
| Whisper Small | Baseline | 14.84% | 4.19% |
| Whisper Small + Russian LoRA | **Contribution** | 15.07% | 4.35% |
| HuBERT + CTC | Baseline | 53.70% | 10.77% |
| MFCC + GMM-HMM | Baseline | 99.96% | 94.67% |

The rank-8 LoRA adapter updated Whisper decoder query/value projections for 16 optimizer steps. It consumed 64 training examples from a deterministic 128-example training pool. The loss decreased, but test WER increased by 0.23 percentage points; this short run did not improve generalization and is reported separately from baselines.

## Repository structure

- `data/metadata/`: original Common Voice TSV metadata.
- `data/manifests/`: deterministic split manifests and audit reports.
- `data/audio/`: the selected 14,040 raw MP3 recordings.
- `scripts/select_speaker_subset.py`: fixed-seed speaker grouping and split creation.
- `scripts/audit_dataset.py`: audio integrity, duration, speaker overlap and sentence-overlap audit.
- `scripts/run_*.py`: reproducible baseline and contribution inference runners.
- `scripts/train_whisper_lora.py`: LoRA training contribution.
- `scripts/score_predictions.py`: shared WER/CER scorer.
- `config/baselines.json`: exact baseline registry.
- `models/whisper-russian-lora/`: trained adapter and training history.
- `runs/`: exact predictions and run metadata.
- `results/evaluation.csv`: consolidated measured results.
- `contributions/`: one contribution statement per member.

## Exact checkpoints

The measured pretrained checkpoints are `openai/whisper-small`, `jonatasgrosman/wav2vec2-large-xlsr-53-russian`, `jonatasgrosman/exp_w2v2t_ru_hubert_s451`, `nvidia/canary-1b-v2`, `nvidia/parakeet-tdt-0.6b-v3`, and `Qwen/Qwen3-ASR-0.6B`. Exact cached revisions are recorded in each `runs/<system>/run.json` and the result CSV. Model support evidence is in `docs/model_support.md`.

## Reproduction

Run the scripts with Python 3.11, PyTorch, Transformers, PEFT, SciPy and SoundFile. Recreate the split with `python scripts/select_speaker_subset.py`, audit it with `python scripts/audit_dataset.py`, execute the desired model runner, and score all completed runs with `python scripts/score_predictions.py data/manifests/test.csv runs --output results/evaluation.csv`.

Dataset: Mozilla Common Voice, CC0. Code: MIT License. Metrics follow the Hugging Face Audio Course, Chapter 5, Evaluation.
