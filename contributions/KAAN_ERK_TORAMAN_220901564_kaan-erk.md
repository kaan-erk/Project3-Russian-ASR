# 👤 Kaan Erk Toraman — `220901564` — [@kaan-erk](https://github.com/kaan-erk)

> **Role:** Project Lead, End-to-End Pipeline Implementation & Model Training  
> **Status:** ✅ Completed

---

## 📋 Overview of Completed Contributions

Kaan led the end-to-end engineering, implementation, and experimental execution of the Russian ASR benchmark, building the data selection pipeline, audit tools, shared normalization and scoring core, multi-family baseline inference runners, classical GMM-HMM training, Whisper LoRA fine-tuning, and presentation generation.

---

## 🛠️ Key Responsibilities & Deliverables

- **Dataset Engineering & Leakage Audits:**
  - Implemented `scripts/select_speaker_subset.py` (fixed seed `220901564`) to construct the 20.11-hour, 172-speaker, 14,040-utterance corpus from Mozilla Common Voice 21.0 Russian.
  - Built `scripts/audit_dataset.py` to verify audio integrity, split durations, and zero speaker leakage across Train, Validation, and Test splits.
- **Shared Core, Normalization & Evaluation Pipeline:**
  - Developed `src/common.py`, `scripts/score_predictions.py`, and `tests/test_metrics.py` implementing Cyrillic text normalization (`ё` → `е`, lowercase, punctuation stripping) and exact Levenshtein WER/CER computation across 1,936 test utterances (18,096 reference words).
- **Baseline Runners & Classical Model Training:**
  - Implemented and executed inference pipelines for `Parakeet TDT 0.6B v3` (3.34% WER), `Canary 1B v2` (7.41% WER), `wav2vec 2.0 XLSR-53 + CTC` (8.03% WER), `Qwen3-ASR 0.6B` (12.31% WER), `Whisper Small` (14.84% WER), and `HuBERT + CTC` (53.70% WER).
  - Implemented and trained the classical `MFCC + GMM-HMM` baseline (`scripts/run_gmm_hmm.py`).
- **Group Contribution — Whisper Small Russian LoRA:**
  - Implemented `scripts/train_whisper_lora.py` and trained a rank-8 LoRA adapter on Whisper Small decoder `q_proj`/`v_proj` layers (`models/whisper-russian-lora/`), evaluating and reporting its test performance (15.07% WER / 4.35% CER).
- **Documentation & Presentation Automation:**
  - Authored core documentation and built `scripts/create_presentation.mjs` to programmatically generate the project presentation. AI coding assistance was used for implementation and drafting; all reported metrics come from executed local runs.

---

## 📁 Related Repository Artifacts

| Artifact / File | Contribution Scope |
| :--- | :--- |
| `src/common.py` & `tests/test_metrics.py` | Core Russian text normalization, audio loading, and metric unit tests |
| `scripts/select_speaker_subset.py` & `audit_dataset.py` | Deterministic speaker-disjoint dataset curation and audit pipeline |
| `scripts/run_*.py` & `scripts/score_predictions.py` | End-to-end execution and scoring of all 7 baselines + 1 contribution |
| `scripts/train_whisper_lora.py` & `models/whisper-russian-lora/` | LoRA fine-tuning pipeline and saved adapter artifacts |
| `results/evaluation.csv` & `scripts/create_presentation.mjs` | Consolidated benchmark metrics and automated slide generation |
