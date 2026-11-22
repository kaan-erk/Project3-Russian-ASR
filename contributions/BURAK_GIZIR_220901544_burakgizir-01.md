# 👤 Burak Gizir — `220901544` — [@burakgizir-01](https://github.com/burakgizir-01)

> **Role:** Baseline Model Support, Checkpoint Registry & Reproducibility Verification  
> **Status:** ✅ Completed

---

## 📋 Overview of Completed Contributions

Burak completed the technical review of baseline ASR architectures, documented the exact pretrained checkpoints and revision hashes, and verified the execution and reproducibility of the CTC and pretrained ASR inference runners.

---

## 🛠️ Key Responsibilities & Deliverables

- **Baseline Model Support & Architecture Review:**
  - Audited Russian language support, tokenizer configurations, and acoustic front-ends across classical, CTC, self-supervised, transducer, and encoder-decoder baselines (`docs/model_support.md`).
  - Verified model coverage for `wav2vec 2.0 XLSR-53 + CTC`, `HuBERT + CTC`, `Whisper Small`, `Parakeet TDT 0.6B v3`, `Canary 1B v2`, and `Qwen3-ASR 0.6B`.
- **Exact Checkpoint & Revision Documentation:**
  - Structured and verified the central baseline registry (`config/baselines.json`) and documented exact Hugging Face / NeMo checkpoint identifiers and Git commit revisions in `runs/<system>/run.json`.
- **Runner Reproducibility & Smoke Checks:**
  - Validated consistent 16 kHz mono resampling and deterministic batch inference across `scripts/run_transformers_asr.py`, `scripts/run_nvidia_asr.py`, and `scripts/run_qwen_asr.py`.
  - Confirmed that smoke runs (`runs-smoke/`) and full 1,936-utterance evaluation runs (`runs/`) produce consistent, reproducible prediction schemas (`predictions.csv`).

---

## 📁 Related Repository Artifacts

| Artifact / File | Contribution Scope |
| :--- | :--- |
| `config/baselines.json` | Central registry of baseline architectures and model IDs |
| `docs/model_support.md` | Documentation of Russian acoustic/linguistic model support |
| `scripts/run_transformers_asr.py` | Verification of CTC (`wav2vec2`, `HuBERT`) and `Whisper` runners |
| `scripts/run_nvidia_asr.py` & `run_qwen_asr.py` | Reproducibility checks for NeMo (`Parakeet`, `Canary`) and `Qwen3-ASR` |
| `runs/*/run.json` | Audit of recorded checkpoint revisions and runtime metadata |
